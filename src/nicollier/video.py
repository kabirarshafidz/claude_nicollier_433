"""Video decoding and cheap per-frame features.

Every frame is decoded once and reduced to:

* a 48x27 RGB thumbnail (the input size of TransNetV2),
* a joint HSV color histogram (8 hue x 4 saturation x 4 value bins),
* the mean and standard deviation of the luma (black frames, test patterns).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import av
import numpy as np

HIST_BINS = (8, 4, 4)
WORK_SIZE = (96, 54)  # width, height used for the histograms
THUMB_SIZE = (48, 27)


def iter_frames(path: str | Path, width: int, height: int, chunk: int = 1024) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(times, frames)`` chunks: times in seconds, frames uint8 (n, h, w, 3)."""
    with av.open(str(path), metadata_errors="replace") as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        times: list[float] = []
        frames: list[np.ndarray] = []
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            times.append(float(frame.time))
            frames.append(frame.to_ndarray(width=width, height=height, format="rgb24"))
            if len(frames) == chunk:
                yield np.asarray(times), np.stack(frames)
                times, frames = [], []
        if frames:
            yield np.asarray(times), np.stack(frames)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorized RGB (uint8) to HSV in [0, 1)."""
    x = rgb.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    maxc = x.max(axis=-1)
    minc = x.min(axis=-1)
    delta = maxc - minc
    safe = np.where(delta > 0, delta, 1.0)
    h = np.where(
        maxc == r, (g - b) / safe, np.where(maxc == g, 2.0 + (b - r) / safe, 4.0 + (r - g) / safe)
    )
    h = np.where(delta > 0, (h / 6.0) % 1.0, 0.0)
    s = np.where(maxc > 0, delta / np.where(maxc > 0, maxc, 1.0), 0.0)
    return np.stack([h, s, maxc], axis=-1)


def hsv_histograms(rgb: np.ndarray, bins: tuple[int, int, int] = HIST_BINS) -> np.ndarray:
    """Normalized joint HSV histogram of each frame: (n, prod(bins)) float32."""
    hsv = rgb_to_hsv(rgb)
    n = hsv.shape[0]
    idx = np.zeros(hsv.shape[:-1], dtype=np.int64)
    for channel, b in enumerate(bins):
        q = np.minimum((hsv[..., channel] * b).astype(np.int64), b - 1)
        idx = idx * b + q
    idx = idx.reshape(n, -1)
    size = int(np.prod(bins))
    offsets = (np.arange(n) * size)[:, None]
    hist = np.bincount((idx + offsets).ravel(), minlength=n * size).reshape(n, size)
    return (hist / idx.shape[1]).astype(np.float32)


def luma_stats(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    flat = y.reshape(len(y), -1)
    return flat.mean(axis=1), flat.std(axis=1)


def extract_features(path: str | Path) -> dict[str, np.ndarray]:
    """Decode a whole video and return its per-frame arrays."""
    out: dict[str, list[np.ndarray]] = {"times": [], "thumbs": [], "hist": [], "luma_mean": [], "luma_std": []}
    tw, th = THUMB_SIZE
    for times, frames in iter_frames(path, *WORK_SIZE):
        out["times"].append(times)
        # 2x2 average pooling: 96x54 -> 48x27
        thumbs = frames.reshape(len(frames), th, 2, tw, 2, 3).mean(axis=(2, 4)).round().astype(np.uint8)
        out["thumbs"].append(thumbs)
        out["hist"].append(hsv_histograms(frames).astype(np.float16))
        mean, std = luma_stats(frames)
        out["luma_mean"].append(mean.astype(np.float16))
        out["luma_std"].append(std.astype(np.float16))
    return {k: np.concatenate(v) if v else np.empty(0) for k, v in out.items()}
