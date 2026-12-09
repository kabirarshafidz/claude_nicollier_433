"""Features of a segment (any time interval of a video) for the category
classifier. Used both on the archivists' segments (training, evaluation)
and on predicted segments (end-to-end pipeline)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = ("fr", "de", "en", "it")


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def load_speech_embeddings(out: Path, file_id: str):
    """Midpoints of the Whisper chunks, their speaker (WavLM) and text (E5)
    embeddings, L2-normalized and sorted by time; None if missing."""
    path = out / "speech_emb" / f"{file_id}.npz"
    if not path.exists():
        return None
    z = np.load(path)
    mid = (z["start"] + z["end"]) / 2
    order = np.argsort(mid)
    return mid[order], _normalize(z["spk"].astype(np.float32)[order]), _normalize(z["txt"].astype(np.float32)[order])


def speaker_dynamics(spk: np.ndarray, duration: float, max_chunks: int = 400) -> dict[str, float]:
    """How many different voices, and how often the voice changes: a press
    conference has many voices and frequent turns, a narrated program few."""
    n = len(spk)
    if n > max_chunks:
        spk = spk[np.linspace(0, n - 1, max_chunks).round().astype(int)]
    spread = float(1 - (spk @ spk.T)[np.triu_indices(len(spk), 1)].mean()) if len(spk) > 1 else 0.0
    adjacent = float(1 - (spk[1:] * spk[:-1]).sum(axis=1).mean()) if len(spk) > 1 else 0.0
    return {"spk_spread": spread, "spk_turn_change": adjacent, "chunks_per_min": n / max(duration, 1e-6) * 60}


def segment_text_embeddings(out: Path, file_id: str, spans: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mean E5 embedding of the speech of each segment (zeros if silent) and of the whole video."""
    speech = load_speech_embeddings(out, file_id)
    dim = 768
    if speech is None or len(speech[0]) == 0:
        return np.zeros((len(spans), dim), np.float32), np.zeros(dim, np.float32)
    mid, _, txt = speech
    rows = []
    for a, b in zip(spans["start"], spans["end"]):
        k = (mid >= a) & (mid < b)
        rows.append(
            _normalize(txt[k].mean(axis=0, keepdims=True))[0] if k.any() else np.zeros(txt.shape[1], np.float32)
        )
    return np.vstack(rows) if rows else np.zeros((0, txt.shape[1]), np.float32), _normalize(
        txt.mean(axis=0, keepdims=True)
    )[0]


def video_segment_features(
    out: Path, file_id: str, spans: pd.DataFrame, duration: float, texts
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Rows of features, mean SigLIP embedding of each segment, video embedding.

    ``spans`` has ``start`` and ``end`` (seconds); any other column (row,
    category...) is copied to the output rows.
    """
    prompt_emb = texts["prompt_emb"]
    prompt_cat = texts["prompt_category"]
    categories = list(dict.fromkeys(prompt_cat.tolist()))
    s = np.load(out / "siglip" / f"{file_id}.npz")
    kt, emb = s["times"], s["emb"].astype(np.float32)
    z = np.load(out / "frames" / f"{file_id}_feats.npz")
    ft, luma, luma_std = z["times"], z["luma_mean"].astype(np.float32), z["luma_std"].astype(np.float32)
    hist = z["hist"].astype(np.float32)
    dist = np.zeros(len(hist), np.float32)
    dist[1:] = 0.5 * np.abs(np.diff(hist, axis=0)).sum(axis=1)
    speech = json.loads((out / "whisper" / f"{file_id}.json").read_text())
    voices = load_speech_embeddings(out, file_id)

    # video context: what the whole tape looks and sounds like
    vm = emb.mean(axis=0)
    vm /= max(np.linalg.norm(vm), 1e-8)
    v_speech = {l: 0.0 for l in LANGS}
    for r in speech:
        if r["lang"] in v_speech:
            v_speech[r["lang"]] += r["end"] - r["start"]
    v_total = sum(r["end"] - r["start"] for r in speech)
    video_ctx = {
        "video_duration_log": np.log1p(duration),
        "video_speech_frac": v_total / max(duration, 1e-6),
        **{f"video_lang_{l}": v_speech[l] / max(duration, 1e-6) for l in LANGS},
    }  # no segment count: it would come from the annotation, unknown for a new tape
    if voices is not None:
        video_ctx.update({f"video_{k}": v for k, v in speaker_dynamics(voices[1], duration).items()})
    video_sims = prompt_emb @ vm
    for c in categories:
        video_ctx[f"video_zs_{c}"] = float(video_sims[prompt_cat == c].max())
    vlm = out / "category_vlm" / f"{file_id}.npz"
    if vlm.exists():  # zero-shot Qwen3-VL tape category (scripts/run_category_vlm.py)
        z = np.load(vlm)
        for c, p in zip(z["classes"], z["probs"].mean(axis=0)):
            video_ctx[f"{VLM_PREFIX}{c}"] = float(p)

    rows, embs = [], []
    extra_cols = [c for c in spans.columns if c not in ("start", "end")]
    for seg in spans.itertuples(index=False):
        a, b = seg.start, seg.end
        k = (kt >= a) & (kt < b)
        if not k.any():
            k = np.zeros(len(kt), bool)
            k[np.argmin(np.abs(kt - (a + b) / 2))] = True
        m = emb[k].mean(axis=0)
        m /= max(np.linalg.norm(m), 1e-8)
        fr = (ft >= a) & (ft < b)
        dur = max(b - a, 1e-3)
        lang_time = dict.fromkeys(LANGS, 0.0)
        other, total_speech = 0.0, 0.0
        for r in speech:
            ov = max(0.0, min(b, r["end"]) - max(a, r["start"]))
            total_speech += ov
            if r["lang"] in lang_time:
                lang_time[r["lang"]] += ov
            else:
                other += ov
        sims = prompt_emb @ m
        row = {"file_id": file_id, "start": a, "end": b, **{c: getattr(seg, c) for c in extra_cols}}
        row.update(
            {
                "duration_log": np.log1p(dur),
                "rel_start": a / max(duration, 1e-6),
                "speech_frac": total_speech / dur,
                **{f"lang_{l}": lang_time[l] / dur for l in LANGS},
                "lang_other": other / dur,
                "cuts_per_min": float((dist[fr] > 0.3).sum()) / dur * 60 if fr.any() else 0.0,
                "dark_frac": float((luma[fr] < 24).mean()) if fr.any() else 0.0,
                "luma_std_mean": float(luma_std[fr].mean()) if fr.any() else 0.0,
                "sem_spread": float(1 - (emb[k] @ m).mean()),
            }
        )
        for c in categories:
            row[f"zs_{c}"] = float(sims[prompt_cat == c].max())
        if voices is not None:
            inside = (voices[0] >= a) & (voices[0] < b)
            row.update(speaker_dynamics(voices[1][inside], dur))
        row.update(video_ctx)
        row["sim_to_video"] = float(m @ vm)
        rows.append(row)
        embs.append(m)
    return rows, np.vstack(embs) if embs else np.zeros((0, emb.shape[1]), np.float32), vm


# Column sets of the category models (see scripts/train_categories.py).
VLM_PREFIX = "video_vlm_"
NON_FEATURES = ("file_id", "row", "category", "start", "end", "sim_to_video", "pred", "key", "fold")


def column_sets(table: pd.DataFrame, classes: list[str], vlm: bool = False) -> tuple[list[str], list[str], list[str]]:
    """Hand-crafted, zero-shot and video-context columns; the zero-shot VLM tape
    columns are part of the video context only with ``vlm`` (method C10)."""
    zs = [c for c in table.columns if c.startswith("zs_") and c[3:] in classes]
    hand = [
        c for c in table.columns if c not in NON_FEATURES and not c.startswith("zs_") and not c.startswith("video_")
    ]
    video = [c for c in table.columns if c.startswith("video_") and (vlm or not c.startswith(VLM_PREFIX))]
    return hand, zs, video + ["sim_to_video"]
