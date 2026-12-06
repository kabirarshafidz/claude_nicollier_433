"""Baseline boundary detectors working on the per-frame features of
``video.extract_features``. All return boundary times in seconds: the time of
the first frame after the boundary."""

from __future__ import annotations

import numpy as np


def histogram_distance(hist: np.ndarray, lag: int = 1) -> np.ndarray:
    """Total variation distance between the histograms of frames t and t - lag.

    Value in [0, 1]; the first ``lag`` frames get 0.
    """
    h = hist.astype(np.float32)
    d = np.zeros(len(h), dtype=np.float32)
    if len(h) > lag:
        d[lag:] = 0.5 * np.abs(h[lag:] - h[:-lag]).sum(axis=1)
    return d


def peak_times(times: np.ndarray, scores: np.ndarray, threshold: float, min_gap: float = 0.5) -> np.ndarray:
    """Times of local maxima of ``scores`` above ``threshold``, at least
    ``min_gap`` seconds apart (the highest peak wins)."""
    above = np.flatnonzero(scores >= threshold)
    if len(above) == 0:
        return np.empty(0)
    order = above[np.argsort(-scores[above], kind="stable")]
    lo = np.searchsorted(times, times - min_gap, side="right")
    hi = np.searchsorted(times, times + min_gap, side="left")
    suppressed = np.zeros(len(times), dtype=bool)
    kept: list[int] = []
    for idx in order:
        if suppressed[idx]:
            continue
        kept.append(idx)
        suppressed[lo[idx] : hi[idx]] = True
    return np.sort(times[kept])


def uniform_boundaries(duration: float, period: float) -> np.ndarray:
    return np.arange(period, duration, period)


def dark_run_boundaries(
    times: np.ndarray, luma_mean: np.ndarray, level: float = 20.0, min_length: float = 0.2
) -> np.ndarray:
    """Boundaries at the end of every run of dark frames lasting at least ``min_length`` s.

    Program changes on tapes are often separated by a few black frames; the
    new segment starts with the first non-dark frame.
    """
    dark = luma_mean.astype(np.float32) < level
    if not dark.any():
        return np.empty(0)
    edges = np.diff(np.concatenate([[0], dark.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)  # index of first non-dark frame
    out = []
    for s, e in zip(starts, ends):
        if e >= len(times):
            continue
        if times[e] - times[s] >= min_length:
            out.append(times[e])
    return np.asarray(out)
