"""Second-stage features of a boundary candidate: how its first-stage score
compares with the scores of the candidates around it (stacking).

A candidate with a high score is a weaker boundary if a stronger candidate
sits 3 s away, and a stronger one if it is the only peak in a minute. The
first-stage classifier scores each candidate alone; these features let a
second classifier use that context.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (5.0, 15.0, 60.0)


def video_context(times: np.ndarray, scores: np.ndarray, windows=WINDOWS) -> dict[str, np.ndarray]:
    """Context features for the candidates of one video (any order)."""
    order = np.argsort(times, kind="stable")
    t, s = times[order], scores[order]
    n = len(t)
    feats = {"ctx_score": s.copy()}
    for w in windows:
        lo = np.searchsorted(t, t - w, side="left")
        hi = np.searchsorted(t, t + w, side="right")
        mx, mean, rank = np.zeros(n), np.zeros(n), np.zeros(n)
        for i in range(n):
            others = np.concatenate([s[lo[i] : i], s[i + 1 : hi[i]]])
            if len(others):
                mx[i] = others.max()
                mean[i] = others.mean()
                rank[i] = (others > s[i]).sum()
        feats[f"ctx_max_{w:g}s"] = mx
        feats[f"ctx_margin_{w:g}s"] = s - mx
        feats[f"ctx_mean_{w:g}s"] = mean
        feats[f"ctx_rank_{w:g}s"] = rank
    # distance to the nearest candidate with a higher score (capped at 10 min)
    dist = np.full(n, 600.0)
    for i in range(n):
        higher = np.flatnonzero(s > s[i])
        if len(higher):
            dist[i] = min(600.0, float(np.abs(t[higher] - t[i]).min()))
    feats["ctx_log_dist_higher"] = np.log1p(dist)
    inverse = np.empty(n, dtype=int)
    inverse[order] = np.arange(n)
    return {k: v[inverse] for k, v in feats.items()}


def context_table(table: pd.DataFrame, scores: np.ndarray, rows: np.ndarray | None = None) -> pd.DataFrame:
    """Context features for ``rows`` of the candidate table (default: all), computed per video."""
    rows = np.arange(len(table)) if rows is None else np.asarray(rows)
    out = pd.DataFrame(index=table.index[rows])
    sub = table.iloc[rows]
    for f, idx in sub.groupby("file_id").indices.items():
        pos = rows[idx]
        feats = video_context(table["time"].to_numpy()[pos], scores[pos])
        for k, v in feats.items():
            out.loc[table.index[pos], k] = v
    return out
