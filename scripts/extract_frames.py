"""Decode every video once and store per-frame features.

For each ``<id>.mp4`` writes into ``<out>/frames/``:
    <id>_thumbs.npy   uint8 (n, 27, 48, 3)  input of TransNetV2
    <id>_feats.npz    times, hist (HSV), luma_mean, luma_std

Prints progress and timing only (no content).

Usage:
    python scripts/extract_frames.py --videos data/videos --out outputs --workers 16
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from nicollier.video import extract_features


def process(video: Path, out_dir: Path) -> tuple[str, int, float]:
    start = time.time()
    feats = extract_features(video)
    np.save(out_dir / f"{video.stem}_thumbs.npy", feats.pop("thumbs"))
    np.savez(out_dir / f"{video.stem}_feats.npz", **feats)
    return video.stem, len(feats["times"]), time.time() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", nargs="*", help="video ids to process (default: all)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = args.out / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(args.videos.glob("*.mp4"), key=lambda p: -p.stat().st_size)  # longest first
    if args.only:
        videos = [v for v in videos if v.stem in set(args.only)]
    if not args.overwrite:
        videos = [v for v in videos if not (out_dir / f"{v.stem}_feats.npz").exists()]
    print(f"videos to process: {len(videos)} with {args.workers} workers", flush=True)

    total_frames, t0 = 0, time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, v, out_dir): v for v in videos}
        for i, future in enumerate(as_completed(futures), 1):
            video = futures[future]
            try:
                stem, n, seconds = future.result()
                total_frames += n
                print(
                    f"[{i}/{len(videos)}] {stem}: {n} frames in {seconds:.0f} s ({n / max(seconds, 1e-9):.0f} fps)",
                    flush=True,
                )
            except Exception as error:
                print(f"[{i}/{len(videos)}] {video.stem}: FAILED {type(error).__name__}: {error}", flush=True)
    print(f"DONE {total_frames} frames in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
