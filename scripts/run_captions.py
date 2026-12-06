"""On-screen text cues from the keyframes (CPU): density of strong horizontal
gradients in horizontal bands of the image. Overlaid text (the name caption
of a new interviewee in the lower third, a title card in the middle) makes
this density jump.

For each ``<out>/keyframes/<id>_key.npz`` writes ``<out>/captions/<id>.npz``
with ``times`` and ``bands`` (n, 3): edge density of the top (5-25 % of the
height), middle (35-65 %) and lower third (68-92 %) bands.

Usage:
    python scripts/run_captions.py --out outputs --workers 32
"""

from __future__ import annotations

import argparse
import io
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

BANDS = ((0.05, 0.25), (0.35, 0.65), (0.68, 0.92))
EDGE = 40  # gray level difference between horizontal neighbours


def edge_bands(gray: np.ndarray) -> np.ndarray:
    grad = np.abs(np.diff(gray.astype(np.int16), axis=1)) > EDGE
    h = gray.shape[0]
    return np.array([grad[int(a * h) : int(b * h)].mean() for a, b in BANDS], dtype=np.float32)


def process(path: Path, dest: Path) -> int:
    z = np.load(path)
    offsets, jpeg = z["offsets"], z["jpeg"]
    bands = np.zeros((len(offsets) - 1, len(BANDS)), np.float32)
    for i in range(len(offsets) - 1):
        image = Image.open(io.BytesIO(jpeg[offsets[i] : offsets[i + 1]].tobytes())).convert("L")
        image.draft("L", (image.width // 2, image.height // 2))
        bands[i] = edge_bands(np.asarray(image.resize((360, 270))))
    np.savez(dest / f"{path.name[:-8]}.npz", times=z["times"], bands=bands)
    return len(bands)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    dest = args.out / "captions"
    dest.mkdir(parents=True, exist_ok=True)
    files = sorted((args.out / "keyframes").glob("*_key.npz"), key=lambda p: -p.stat().st_size)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        n = sum(pool.map(process, files, [dest] * len(files)))
    print(f"DONE {n} keyframes of {len(files)} videos in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
