"""One object per video: frame rate, duration, indexed segments and reference
boundaries, plus the cross-validation folds (split by video, never by segment,
so that no video is seen in training and evaluation at the same time)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nicollier.labels import Reference, build_reference, group_by_file, load_segments, segments_to_seconds


@dataclass
class VideoInfo:
    file_id: str
    fps: float
    duration: float
    spans: pd.DataFrame  # start, end (seconds), category, row
    reference: Reference


def load_dataset(labels: str | Path, meta: str | Path, contiguity_tol: float = 1.0) -> dict[str, VideoInfo]:
    """``meta`` is the ``video_meta.csv`` written by ``scripts/probe_videos.py``."""
    segments, issues = load_segments(labels)
    if issues:
        raise ValueError(f"{len(issues)} rows of the index cannot be parsed; run scripts/audit_labels.py")
    meta_table = pd.read_csv(meta, dtype={"file_id": str}).set_index("file_id")
    videos = {}
    for file_id, segs in group_by_file(segments).items():
        if file_id not in meta_table.index:
            continue
        fps = float(meta_table.loc[file_id, "fps"])
        duration = float(meta_table.loc[file_id, "duration"])
        spans = segments_to_seconds(segs, fps)
        reference = build_reference(spans, contiguity_tol=contiguity_tol, duration=duration)
        videos[file_id] = VideoInfo(file_id, fps, duration, spans, reference)
    return videos


def make_folds(file_ids: list[str], k: int = 5, seed: int = 0) -> dict[str, int]:
    """Deterministic assignment of videos to ``k`` folds."""
    ids = sorted(file_ids, key=lambda x: (len(x), x))
    order = np.random.default_rng(seed).permutation(len(ids))
    return {ids[i]: rank % k for rank, i in enumerate(order)}
