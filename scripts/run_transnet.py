"""TransNetV2 shot transition scores for every frame (GPU).

Reads ``<out>/frames/<id>_thumbs.npy`` (48x27 RGB) and writes
``<out>/transnet/<id>.npz`` with two float16 arrays aligned with the frames
of ``<id>_feats.npz``:
    single   probability that a transition is centered on this frame
    many     probability that this frame belongs to a (gradual) transition

Same windowing as the reference implementation (windows of 100 frames,
stride 50, the 50 central predictions are kept), but many windows are
processed in one batch.

Reference: Soucek and Lokoc, "TransNet V2: An effective deep network
architecture for fast shot transition detection", 2020.

Usage:
    python scripts/run_transnet.py --out outputs [--batch 64]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transnetv2_pytorch import TransNetV2

WINDOW, STRIDE, MARGIN = 100, 50, 25


def transnet_scores(
    model: torch.nn.Module, thumbs: np.ndarray, device: str, batch: int
) -> tuple[np.ndarray, np.ndarray]:
    n = len(thumbs)
    pad_end = MARGIN + STRIDE - (n % STRIDE if n % STRIDE else STRIDE)
    frames = np.concatenate([np.repeat(thumbs[:1], MARGIN, 0), thumbs, np.repeat(thumbs[-1:], pad_end, 0)])
    starts = np.arange(0, len(frames) - WINDOW + 1, STRIDE)
    single, many = [], []
    with torch.inference_mode():
        for i in range(0, len(starts), batch):
            x = np.stack([frames[s : s + WINDOW] for s in starts[i : i + batch]])
            one_hot, extra = model(torch.from_numpy(x).to(device))
            single.append(torch.sigmoid(one_hot[:, MARGIN : MARGIN + STRIDE, 0]).reshape(-1).cpu())
            many.append(torch.sigmoid(extra["many_hot"][:, MARGIN : MARGIN + STRIDE, 0]).reshape(-1).cpu())
    return torch.cat(single).numpy()[:n], torch.cat(many).numpy()[:n]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    frames_dir = args.out / "frames"
    dest = args.out / "transnet"
    dest.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TransNetV2(device=device).to(device).eval()
    # A video is complete once its _feats.npz exists (written after the thumbnails).
    thumbs_files = sorted(
        p for p in frames_dir.glob("*_thumbs.npy") if (frames_dir / f"{p.name[:-11]}_feats.npz").exists()
    )
    todo = [p for p in thumbs_files if args.overwrite or not (dest / f"{p.name[:-11]}.npz").exists()]
    print(f"device {device}; videos to process: {len(todo)}", flush=True)
    t0, total = time.time(), 0
    for i, path in enumerate(todo, 1):
        start = time.time()
        thumbs = np.load(path)
        single, many = transnet_scores(model, thumbs, device, args.batch)
        np.savez(dest / f"{path.name[:-11]}.npz", single=single.astype(np.float16), many=many.astype(np.float16))
        total += len(thumbs)
        took = time.time() - start
        print(f"[{i}/{len(todo)}] {path.name[:-11]}: {len(thumbs)} frames, {len(thumbs) / took:.0f} fps", flush=True)
    print(f"DONE {total} frames in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
