import numpy as np
import pandas as pd
import pytest

from nicollier.boundary_features import (
    VideoSignals,
    _speech_time,
    _window_mean,
    candidate_features,
    feature_groups,
    generate_candidates,
    label_candidates,
)
from nicollier.labels import Reference


def test_window_mean_uses_half_open_windows():
    times = np.arange(10, dtype=float)
    values = np.arange(10, dtype=np.float32)[:, None]
    cum = np.vstack([[0.0], np.cumsum(values, axis=0)])
    mean, n = _window_mean(cum, times, np.array([2.0, 8.5]), np.array([5.0, 20.0]))
    np.testing.assert_allclose(mean[:, 0], [3.0, 9.0])
    np.testing.assert_allclose(n, [3, 1])


def test_speech_time():
    starts, ends = np.array([1.0, 5.0]), np.array([2.0, 7.0])
    np.testing.assert_allclose(_speech_time(np.array([0.0, 1.5, 4.0, 6.0, 10.0]), starts, ends), [0, 0.5, 1, 2, 3])


def test_label_candidates():
    ref = Reference(np.array([10.0, 30.0]), np.array([50.0, 90.0]), [(50.0, 90.0)])
    cand = np.array([10.2, 10.8, 20.0, 29.5, 50.3, 70.0, 95.0])
    y = label_candidates(cand, ref, tol=1.0)
    # 10.2 matched, 10.8 near an already matched boundary, 20 negative, 29.5 matched,
    # 50.3 near an optional edge, 70 inside the gap, 95 negative
    np.testing.assert_array_equal(y, [1, -1, 0, 1, -1, -1, 0])


def _toy_signals():
    fps, seconds = 10, 60
    n = fps * seconds
    times = np.arange(n) / fps
    hist = np.zeros((n, 4), np.float32)
    hist[: n // 2, 0] = 1.0
    hist[n // 2 :, 1] = 1.0
    single = np.zeros(n, np.float32)
    single[n // 2] = 0.9
    emb = np.zeros((seconds, 3), np.float32)
    emb[: seconds // 2, 0] = 1.0
    emb[seconds // 2 :, 1] = 1.0
    dist = np.zeros(n, np.float32)
    dist[n // 2] = 1.0
    return VideoSignals(
        file_id="toy",
        duration=float(seconds),
        times=times,
        dist=dist,
        single=single,
        many=single,
        luma=np.full(n, 100.0, np.float32),
        luma_std=np.full(n, 10.0, np.float32),
        hist_cum=np.vstack([np.zeros((1, 4), np.float32), np.cumsum(hist, axis=0)]),
        ktimes=np.arange(seconds, dtype=float),
        emb_cum=np.vstack([np.zeros((1, 3), np.float32), np.cumsum(emb, axis=0)]),
        speech=pd.DataFrame({"start": [5.0, 35.0], "end": [25.0, 55.0], "lang": ["fr", "de"], "lang_prob": [0.9, 0.9]}),
    )


def test_candidates_and_features_on_a_toy_video():
    v = _toy_signals()
    cand = generate_candidates(v)
    np.testing.assert_allclose(cand, [30.0])
    feats = candidate_features(v, cand)
    row = feats.iloc[0]
    assert row["cut_transnet"] == pytest.approx(0.9)
    assert row["color_change_5s"] == pytest.approx(1.0)
    assert row["sem_change_15s"] == pytest.approx(1.0)
    assert row["audio_silence_gap"] == pytest.approx(10.0)
    assert row["audio_lang_change"] == 1.0
    assert set(feature_groups(list(feats.columns))) == {
        "cut",
        "color",
        "sem",
        "audio",
        "temp",
        "speaker",
        "topic",
        "caption",
        "novelty",
    }
    assert np.isnan(row["speaker_change_30s"])  # no speech embeddings in the toy video


def test_speaker_and_caption_features():
    v = _toy_signals()
    v.chunk_mid = np.array([15.0, 45.0])
    v.spk = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
    v.txt = np.array([[1.0, 0.0], [1.0, 0.0]], np.float32)
    v.cap_times = np.arange(60, dtype=float)
    bands = np.zeros((60, 3), np.float32)
    bands[30:33, 2] = 0.5  # a caption appears in the lower third right after the cut
    v.cap_bands = bands
    row = candidate_features(v, np.array([30.0])).iloc[0]
    assert row["speaker_change_adjacent"] == pytest.approx(1.0)
    assert row["speaker_change_30s"] == pytest.approx(1.0)
    assert row["topic_change_30s"] == pytest.approx(0.0)
    assert row["caption_lower_delta"] == pytest.approx(0.3)
