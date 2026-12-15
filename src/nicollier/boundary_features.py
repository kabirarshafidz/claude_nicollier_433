"""Candidate boundaries and their features.

A segment boundary of the archivists is almost always also a visual cut, but
only a small fraction of the visual cuts are segment boundaries. We
therefore (1) generate generous candidates from the shot detectors and
(2) describe each candidate with features at several time scales, so that a
classifier can tell an editorial boundary from an ordinary change of shot.

Feature groups (prefix of the feature columns, see ``feature_groups``; used for ablations):
    cut       strength of the local visual transition
    color     color histogram change over 1, 5 and 20 s
    sem       SigLIP 2 embedding change over 2, 5, 15 and 60 s
    audio     speech around the candidate, silence gap, language change
    temp      neighbouring shot lengths, density of cuts, position
    concept   zero-shot similarity of the 5 s before / after with text
              prompts describing each category (title card, press
              conference, astronauts in orbit...), and its change
    speaker   change of voice (WavLM x-vectors) across the candidate
    topic     change of the transcript content (multilingual-E5) over 30
              and 90 s, in the spirit of TextTiling (Hearst, 1997)
    caption   overlaid text appearing after the candidate (edge density of
              the lower third and of the middle of the image)
    novelty   is the content after the candidate new, or already seen /
              heard in the minutes before? Mean over the frames (speech
              chunks) after the candidate of 1 - max cosine similarity to
              the context before, and the reverse (does the content before
              continue after?). Alternating shots of one interview are
              not new; a new program or interviewee is.
    aevent    audio events (AudioSet classes from AST, scripts/run_audio_events.py):
              music, jingle, test tone, applause, silence, speech before /
              after the candidate, change and novelty of the sound profile
    face      faces (MTCNN + FaceNet embeddings, scripts/run_faces.py):
              presence before / after, change of the faces across the
              candidate, and novelty of the faces after it (same idea)
    judge     zero-shot Qwen3-VL answer to "does a new segment start here?"
              given the frames and the speech around the candidate
              (scripts/judge_boundaries.py): log-odds, margin over neighbours
    judge2    second judge (4 keyframes, 30 s of speech): "is the same item
              continuing?"
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nicollier.cuts import dark_run_boundaries, histogram_distance, peak_times
from nicollier.labels import Reference
from nicollier.metrics import match_boundaries

DARK_LEVEL = 24.0


@dataclass
class VideoSignals:
    file_id: str
    duration: float
    times: np.ndarray  # (N,) frame times
    dist: np.ndarray  # (N,) histogram distance to the previous frame
    single: np.ndarray  # (N,) TransNetV2 transition probability
    many: np.ndarray  # (N,) TransNetV2 "inside a transition" probability
    luma: np.ndarray  # (N,)
    luma_std: np.ndarray  # (N,)
    hist_cum: np.ndarray  # (N + 1, B) cumulative histograms
    ktimes: np.ndarray  # (K,) keyframe times
    emb_cum: np.ndarray  # (K + 1, D) cumulative SigLIP embeddings
    speech: pd.DataFrame  # start, end, lang, lang_prob
    chunk_mid: np.ndarray | None = None  # (M,) midpoints of the speech chunks, sorted
    spk: np.ndarray | None = None  # (M, 512) speaker embeddings
    txt: np.ndarray | None = None  # (M, 768) transcript embeddings
    cap_times: np.ndarray | None = None  # (K,) keyframe times
    cap_bands: np.ndarray | None = None  # (K, 3) edge density top / middle / lower third
    emb: np.ndarray | None = None  # (K, D) L2-normalized SigLIP embeddings
    face_times: np.ndarray | None = None  # (F,) keyframe time of each detected face, sorted
    face_emb: np.ndarray | None = None  # (F, 512) L2-normalized face embeddings
    ae_times: np.ndarray | None = None  # (A,) centers of the audio event windows
    ae_probs: np.ndarray | None = None  # (A, 527) AudioSet class probabilities
    ae_labels: list | None = None  # class names
    judge_times: np.ndarray | None = None  # (C,) candidate times scored by the zero-shot judge, sorted
    judge_logodds: np.ndarray | None = None  # (C,) log-odds that a new segment starts there
    judge2_times: np.ndarray | None = None  # (C,) same, second judge (v2)
    judge2_logodds: np.ndarray | None = None  # (C,) log-odds that the same item continues


def load_signals(out: Path, file_id: str, duration: float) -> VideoSignals:
    z = np.load(out / "frames" / f"{file_id}_feats.npz")
    times = z["times"].astype(np.float64)
    hist = z["hist"].astype(np.float32)
    t = np.load(out / "transnet" / f"{file_id}.npz")
    if len(t["single"]) != len(times):
        raise ValueError(f"{file_id}: transnet and frame arrays differ in length")
    s = np.load(out / "siglip" / f"{file_id}.npz")
    emb = s["emb"].astype(np.float32)
    whisper = out / "whisper" / f"{file_id}.json"
    rows = json.loads(whisper.read_text()) if whisper.exists() else []
    speech = pd.DataFrame(rows, columns=["start", "end", "lang", "lang_prob", "text"]).drop(columns="text")
    return VideoSignals(
        file_id=file_id,
        duration=duration,
        times=times,
        dist=histogram_distance(hist),
        single=t["single"].astype(np.float32),
        many=t["many"].astype(np.float32),
        luma=z["luma_mean"].astype(np.float32),
        luma_std=z["luma_std"].astype(np.float32),
        hist_cum=np.vstack([np.zeros((1, hist.shape[1]), np.float32), np.cumsum(hist, axis=0)]),
        ktimes=s["times"].astype(np.float64),
        emb_cum=np.vstack([np.zeros((1, emb.shape[1]), np.float32), np.cumsum(emb, axis=0)]),
        speech=speech.sort_values("start").reset_index(drop=True),
        emb=_normalize(emb),
        **_optional_signals(out, file_id),
    )


def _optional_signals(out: Path, file_id: str) -> dict:
    extra: dict = {}
    se = out / "speech_emb" / f"{file_id}.npz"
    if se.exists():
        z = np.load(se)
        mid = (z["start"] + z["end"]) / 2
        order = np.argsort(mid)
        extra.update(
            chunk_mid=mid[order], spk=z["spk"].astype(np.float32)[order], txt=z["txt"].astype(np.float32)[order]
        )
    faces = out / "faces" / f"{file_id}.npz"
    if faces.exists():
        z = np.load(faces)
        order = np.argsort(z["times"], kind="stable")
        extra.update(
            face_times=z["times"].astype(np.float64)[order], face_emb=_normalize(z["emb"].astype(np.float32)[order])
        )
    ae = out / "audio_events" / f"{file_id}.npz"
    if ae.exists():
        z = np.load(ae)
        extra.update(
            ae_times=z["times"].astype(np.float64),
            ae_probs=z["probs"].astype(np.float32),
            ae_labels=json.loads((out / "audio_events" / "labels.json").read_text()),
        )
    for name, folder in (("judge", "boundary_judge"), ("judge2", "boundary_judge_v2")):
        path = out / folder / f"{file_id}.npz"
        if path.exists():
            z = np.load(path)
            order = np.argsort(z["times"])
            extra[f"{name}_times"] = z["times"].astype(np.float64)[order]
            extra[f"{name}_logodds"] = z["logodds"].astype(np.float32)[order]
    cap = out / "captions" / f"{file_id}.npz"
    if cap.exists():
        z = np.load(cap)
        extra.update(cap_times=z["times"].astype(np.float64), cap_bands=z["bands"].astype(np.float32))
    return extra


def generate_candidates(
    v: VideoSignals, transnet_thr: float = 0.05, hist_thr: float = 0.1, min_gap: float = 0.5
) -> np.ndarray:
    """Union of TransNetV2 peaks, histogram peaks and ends of dark runs,
    merged when closer than ``min_gap`` seconds."""
    score = np.maximum(v.single, np.where(v.dist >= hist_thr, v.dist, 0.0))
    peaks = peak_times(v.times, score, threshold=min(transnet_thr, hist_thr), min_gap=min_gap)
    dark = dark_run_boundaries(v.times, v.luma, level=DARK_LEVEL, min_length=0.1)
    merged: list[float] = []
    for t in np.sort(np.concatenate([peaks, dark])):
        if not merged or t - merged[-1] >= min_gap:
            merged.append(t)
    return np.asarray(merged)


def _window_mean(cum: np.ndarray, grid: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the rows whose time is in [a, b), via cumulative sums; also the counts."""
    i = np.searchsorted(grid, a, side="left")
    j = np.searchsorted(grid, b, side="left")
    n = (j - i).astype(np.float32)
    mean = (cum[j] - cum[i]) / np.maximum(n, 1)[:, None]
    return mean, n


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


NOVELTY_VISUAL = (10.0, (120.0, 600.0))  # window after the candidate, contexts
NOVELTY_SPEECH = (30.0, (300.0,))


def novelty_features(
    times: np.ndarray, emb: np.ndarray, cand: np.ndarray, after: float, contexts: tuple[float, ...], prefix: str
) -> dict[str, np.ndarray]:
    """Novelty of the content after each candidate with respect to the context
    before it (``fwd``), and of the content before with respect to the context
    after (``back``). ``emb`` rows are L2-normalized, ``times`` sorted."""
    out: dict[str, np.ndarray] = {}
    a0 = np.searchsorted(times, cand, side="left")
    a1 = np.searchsorted(times, cand + after, side="left")
    b0 = np.searchsorted(times, cand - after, side="left")
    for c in contexts:
        c0 = np.searchsorted(times, cand - c, side="left")
        c1 = np.searchsorted(times, cand + c, side="left")
        fwd = np.full(len(cand), np.nan, dtype=np.float32)
        back = np.full(len(cand), np.nan, dtype=np.float32)
        for k in range(len(cand)):
            if a1[k] > a0[k] and a0[k] > c0[k]:
                fwd[k] = 1.0 - (emb[a0[k] : a1[k]] @ emb[c0[k] : a0[k]].T).max(axis=1).mean()
            if a0[k] > b0[k] and c1[k] > a0[k]:
                back[k] = 1.0 - (emb[b0[k] : a0[k]] @ emb[a0[k] : c1[k]].T).max(axis=1).mean()
        out[f"{prefix}_{c:g}s_fwd"] = fwd
        out[f"{prefix}_{c:g}s_back"] = back
    return out


AUDIO_EVENT_CLASSES = {
    "music": ("Music",),
    "jingle": ("Theme music", "Jingle (music)"),
    "tone": ("Sine wave", "Beep, bleep"),
    "applause": ("Applause",),
    "silence": ("Silence",),
    "speech": ("Speech",),
}


def audio_event_features(times: np.ndarray, probs: np.ndarray, labels: list, cand: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    cum = np.vstack([np.zeros((1, probs.shape[1]), np.float32), np.cumsum(probs, axis=0)])
    before, _ = _window_mean(cum, times, cand - 6.0, cand)
    after, _ = _window_mean(cum, times, cand, cand + 6.0)
    index = {name: i for i, name in enumerate(labels)}
    for key, names in AUDIO_EVENT_CLASSES.items():
        cols = [index[n] for n in names if n in index]
        if not cols:
            continue
        b, a = before[:, cols].max(axis=1), after[:, cols].max(axis=1)
        out[f"aevent_{key}_before"] = b
        out[f"aevent_{key}_after"] = a
        out[f"aevent_{key}_delta"] = a - b
    out["aevent_change_6s"] = _cosine_distance(before, after)
    b15, _ = _window_mean(cum, times, cand - 16.0, cand)
    a15, _ = _window_mean(cum, times, cand, cand + 16.0)
    out["aevent_change_16s"] = _cosine_distance(b15, a15)
    out.update(novelty_features(times, _normalize(np.sqrt(probs)), cand, 10.0, (120.0,), "aevent_novelty"))
    return out


FACE_WINDOW = 5.0
NOVELTY_FACE = (10.0, (300.0,))


def face_features(
    ktimes: np.ndarray, face_times: np.ndarray, face_emb: np.ndarray, cand: np.ndarray
) -> dict[str, np.ndarray]:
    """Faces around each candidate. ``face_times`` sorted (several faces may share a keyframe)."""
    out: dict[str, np.ndarray] = {}
    with_face = np.unique(face_times)
    for side, (a, b) in (("before", (cand - FACE_WINDOW, cand)), ("after", (cand, cand + FACE_WINDOW))):
        n_key = np.searchsorted(ktimes, b, side="left") - np.searchsorted(ktimes, a, side="left")
        n_face = np.searchsorted(with_face, b, side="left") - np.searchsorted(with_face, a, side="left")
        out[f"face_present_{side}"] = (n_face / np.maximum(n_key, 1)).astype(np.float32)
    if len(face_times):
        cum = np.vstack([np.zeros((1, face_emb.shape[1]), np.float32), np.cumsum(face_emb, axis=0)])
        before, _ = _window_mean(cum, face_times, cand - FACE_WINDOW, cand)
        after, _ = _window_mean(cum, face_times, cand, cand + FACE_WINDOW)
        out["face_change_5s"] = _cosine_distance(before, after)
        out.update(novelty_features(face_times, face_emb, cand, NOVELTY_FACE[0], NOVELTY_FACE[1], "face_novelty"))
    else:
        out["face_change_5s"] = np.full(len(cand), np.nan, dtype=np.float32)
        for c in NOVELTY_FACE[1]:
            for d in ("fwd", "back"):
                out[f"face_novelty_{c:g}s_{d}"] = np.full(len(cand), np.nan, dtype=np.float32)
    return out


JUDGE_WINDOW = 10.0


def judge_features(
    jtimes: np.ndarray, logodds: np.ndarray, cand: np.ndarray, prefix: str = "judge"
) -> dict[str, np.ndarray]:
    """Judge log-odds at each candidate (NaN if it was not scored) and its
    margin over the best other scored candidate within +-JUDGE_WINDOW s."""
    n = len(jtimes)
    i = np.clip(np.searchsorted(jtimes, cand), 0, max(n - 1, 0))
    j = np.clip(i - 1, 0, max(n - 1, 0))
    if n == 0:
        nan = np.full(len(cand), np.nan, dtype=np.float32)
        return {f"{prefix}_logodds": nan, f"{prefix}_margin_10s": nan.copy()}
    nearest = np.where(np.abs(jtimes[i] - cand) <= np.abs(jtimes[j] - cand), i, j)
    found = np.abs(jtimes[nearest] - cand) < 1e-3
    score = np.where(found, logodds[nearest], np.nan).astype(np.float32)
    margin = np.full(len(cand), np.nan, dtype=np.float32)
    lo = np.searchsorted(jtimes, cand - JUDGE_WINDOW, side="left")
    hi = np.searchsorted(jtimes, cand + JUDGE_WINDOW, side="right")
    for k in np.flatnonzero(found):
        others = np.r_[logodds[lo[k] : nearest[k]], logodds[nearest[k] + 1 : hi[k]]]
        if len(others):
            margin[k] = score[k] - others.max()
    return {f"{prefix}_logodds": score, f"{prefix}_margin_10s": margin}


def _cosine_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    nx = np.linalg.norm(x, axis=1)
    ny = np.linalg.norm(y, axis=1)
    d = 1.0 - (x * y).sum(axis=1) / np.maximum(nx * ny, 1e-8)
    d[(nx == 0) | (ny == 0)] = np.nan
    return d


def _speech_time(t: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Total speech duration in [0, t]."""
    if len(starts) == 0:
        return np.zeros_like(t)
    return np.clip(t[:, None] - starts[None, :], 0, (ends - starts)[None, :]).sum(axis=1)


def candidate_features(
    v: VideoSignals, cand: np.ndarray, prompts: tuple[np.ndarray, np.ndarray] | None = None
) -> pd.DataFrame:
    """``prompts``: (embeddings (P, D), category of each prompt (P,)) for the concept features."""
    f: dict[str, np.ndarray] = {}
    n = len(v.times)
    idx = np.clip(np.searchsorted(v.times, cand - 1e-6), 0, n - 1)

    # cut: local transition strength (+-3 frames)
    def local(arr, k, reducer):
        return np.array([reducer(arr[max(i - k, 0) : i + k + 1]) for i in idx], dtype=np.float32)

    f["cut_transnet"] = local(v.single, 3, np.max)
    f["cut_transnet_many"] = local(v.many, 5, np.mean)
    f["cut_hist"] = local(v.dist, 3, np.max)
    dark = (v.luma < DARK_LEVEL).astype(np.float32)
    dark_cum = np.concatenate([[0.0], np.cumsum(dark)])
    for w in (0.5, 2.0):
        m, _ = _window_mean(dark_cum[:, None], v.times, cand - w, cand)
        f[f"cut_dark_before_{w:g}s"] = m[:, 0]
    std_cum = np.concatenate([[0.0], np.cumsum(v.luma_std)])
    m, _ = _window_mean(std_cum[:, None], v.times, cand, cand + 2.0)
    f["cut_lumastd_after"] = m[:, 0]

    # color: histogram change between the windows before and after
    for w in (1.0, 5.0, 20.0):
        before, _ = _window_mean(v.hist_cum, v.times, cand - w, cand)
        after, _ = _window_mean(v.hist_cum, v.times, cand, cand + w)
        f[f"color_change_{w:g}s"] = 0.5 * np.abs(before - after).sum(axis=1)

    # semantic: SigLIP embedding change
    for w in (2.0, 5.0, 15.0, 60.0):
        before, nb = _window_mean(v.emb_cum, v.ktimes, cand - w, cand)
        after, na = _window_mean(v.emb_cum, v.ktimes, cand, cand + w)
        f[f"sem_change_{w:g}s"] = _cosine_distance(before, after)

    # concept: zero-shot category evidence before / after the candidate
    if prompts is not None:
        p_emb, p_cat = prompts
        before, _ = _window_mean(v.emb_cum, v.ktimes, cand - 5.0, cand)
        after, _ = _window_mean(v.emb_cum, v.ktimes, cand, cand + 5.0)

        def normalize(x):
            return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

        sb, sa = normalize(before) @ p_emb.T, normalize(after) @ p_emb.T
        for c in dict.fromkeys(p_cat.tolist()):
            cols = p_cat == c
            key = "".join(ch for ch in c.lower() if ch.isalnum())
            b, a = sb[:, cols].max(axis=1), sa[:, cols].max(axis=1)
            f[f"concept_{key}_before"] = b
            f[f"concept_{key}_after"] = a
            f[f"concept_{key}_delta"] = np.abs(a - b)

    # audio
    starts = v.speech["start"].to_numpy(float)
    ends = v.speech["end"].to_numpy(float)
    for w in (3.0, 10.0):
        f[f"audio_speech_before_{w:g}s"] = (_speech_time(cand, starts, ends) - _speech_time(cand - w, starts, ends)) / w
        f[f"audio_speech_after_{w:g}s"] = (_speech_time(cand + w, starts, ends) - _speech_time(cand, starts, ends)) / w
    gap = np.zeros(len(cand), dtype=np.float32)
    lang_change = np.zeros(len(cand), dtype=np.float32)
    if len(starts):
        langs = v.speech["lang"].to_numpy()
        for k, t in enumerate(cand):
            inside = (starts <= t) & (ends > t)
            prev = np.flatnonzero(ends <= t)
            nxt = np.flatnonzero(starts >= t)
            if not inside.any():
                p_end = ends[prev[-1]] if len(prev) else 0.0
                n_start = starts[nxt[0]] if len(nxt) else v.duration
                gap[k] = n_start - p_end
            if len(prev) and len(nxt) and t - ends[prev[-1]] < 10 and starts[nxt[0]] - t < 10:
                lang_change[k] = float(langs[prev[-1]] != langs[nxt[0]])
    else:
        gap[:] = v.duration
    f["audio_silence_gap"] = gap
    f["audio_lang_change"] = lang_change

    # speaker and topic: embeddings of the speech chunks before / after
    if v.chunk_mid is not None and len(v.chunk_mid):
        spk_cum = np.vstack([np.zeros((1, v.spk.shape[1]), np.float32), np.cumsum(v.spk, axis=0)])
        txt_cum = np.vstack([np.zeros((1, v.txt.shape[1]), np.float32), np.cumsum(v.txt, axis=0)])
        before, _ = _window_mean(spk_cum, v.chunk_mid, cand - 30.0, cand)
        after, _ = _window_mean(spk_cum, v.chunk_mid, cand, cand + 30.0)
        f["speaker_change_30s"] = _cosine_distance(before, after)
        i_prev = np.searchsorted(v.chunk_mid, cand) - 1
        i_next = i_prev + 1
        ok = (i_prev >= 0) & (i_next < len(v.chunk_mid))
        adj = np.full(len(cand), np.nan, dtype=np.float32)
        adj[ok] = 1.0 - (v.spk[i_prev[ok]] * v.spk[i_next[ok]]).sum(axis=1)
        f["speaker_change_adjacent"] = adj
        for w in (30.0, 90.0):
            before, _ = _window_mean(txt_cum, v.chunk_mid, cand - w, cand)
            after, _ = _window_mean(txt_cum, v.chunk_mid, cand, cand + w)
            f[f"topic_change_{w:g}s"] = _cosine_distance(before, after)
    else:
        for name in ("speaker_change_30s", "speaker_change_adjacent", "topic_change_30s", "topic_change_90s"):
            f[name] = np.full(len(cand), np.nan, dtype=np.float32)

    # caption: overlaid text appearing just after the candidate
    if v.cap_times is not None and len(v.cap_times):
        bands_cum = np.vstack([np.zeros((1, 3), np.float32), np.cumsum(v.cap_bands, axis=0)])
        before, _ = _window_mean(bands_cum, v.cap_times, cand - 5.0, cand)
        after, _ = _window_mean(bands_cum, v.cap_times, cand, cand + 5.0)
        f["caption_lower_after"] = after[:, 2]
        f["caption_lower_delta"] = after[:, 2] - before[:, 2]
        f["caption_middle_after"] = after[:, 1]
        f["caption_middle_delta"] = after[:, 1] - before[:, 1]
    else:
        for name in ("caption_lower_after", "caption_lower_delta", "caption_middle_after", "caption_middle_delta"):
            f[name] = np.full(len(cand), np.nan, dtype=np.float32)

    # novelty: new content, or content already seen / heard just before?
    if v.emb is not None:
        f.update(novelty_features(v.ktimes, v.emb, cand, NOVELTY_VISUAL[0], NOVELTY_VISUAL[1], "novelty_visual"))
    if v.chunk_mid is not None and len(v.chunk_mid):
        for name, x in (("novelty_speaker", v.spk), ("novelty_topic", v.txt)):
            f.update(novelty_features(v.chunk_mid, _normalize(x), cand, NOVELTY_SPEECH[0], NOVELTY_SPEECH[1], name))
    else:
        for name in ("novelty_speaker", "novelty_topic"):
            for c in NOVELTY_SPEECH[1]:
                for d in ("fwd", "back"):
                    f[f"{name}_{c:g}s_{d}"] = np.full(len(cand), np.nan, dtype=np.float32)

    # aevent: sound profile (music, jingles, test tones...) around the candidate
    if v.ae_times is not None:
        f.update(audio_event_features(v.ae_times, v.ae_probs, v.ae_labels, cand))

    # face: presence, change and novelty of the faces around the candidate
    if v.face_times is not None:
        f.update(face_features(v.ktimes, v.face_times, v.face_emb, cand))

    # judge: zero-shot "does a new segment start here?" (scripts/judge_boundaries.py)
    if v.judge_times is not None:
        f.update(judge_features(v.judge_times, v.judge_logodds, cand))
    if v.judge2_times is not None:
        f.update(judge_features(v.judge2_times, v.judge2_logodds, cand, prefix="judge2"))

    # temporal
    prev_c = np.concatenate([[0.0], cand[:-1]])
    next_c = np.concatenate([cand[1:], [v.duration]])
    f["temp_shot_before"] = cand - prev_c
    f["temp_shot_after"] = next_c - cand
    f["temp_cut_density_60s"] = (np.searchsorted(cand, cand + 30) - np.searchsorted(cand, cand - 30)).astype(np.float32)
    f["temp_rel_position"] = cand / max(v.duration, 1e-6)
    f["temp_time_from_start"] = cand
    f["temp_time_to_end"] = v.duration - cand

    table = pd.DataFrame(f)
    table.insert(0, "time", cand)
    table.insert(0, "file_id", v.file_id)
    return table


def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for c in columns:
        prefix = c.split("_")[0]
        if prefix in (
            "cut",
            "color",
            "sem",
            "audio",
            "temp",
            "concept",
            "speaker",
            "topic",
            "caption",
            "novelty",
            "face",
            "aevent",
            "judge",
            "judge2",
        ):
            groups.setdefault(prefix, []).append(c)
    return groups


def label_candidates(cand: np.ndarray, ref: Reference, tol: float) -> np.ndarray:
    """1 = matched to a required boundary, 0 = negative, -1 = unknown (excluded).

    Unknown: candidates inside non-indexed gaps, near optional gap edges, or
    near a required boundary that another candidate already matched.
    """
    y = np.zeros(len(cand), dtype=np.int8)
    matched = [p for p, _ in match_boundaries(cand, ref.required, tol)]
    y[matched] = 1
    for a, b in ref.ignore:
        y[(cand > a + tol) & (cand < b - tol)] = -1
    for boundary in np.concatenate([ref.optional, ref.required]):
        near = (np.abs(cand - boundary) <= tol) & (y == 0)
        y[near] = -1
    return y
