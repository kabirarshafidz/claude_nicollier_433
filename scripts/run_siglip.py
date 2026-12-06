"""SigLIP 2 image embeddings of the keyframes (one per second, GPU).

Reads ``<out>/keyframes/<id>_key.npz`` and writes ``<out>/siglip/<id>.npz``
with ``times`` (n,) and ``emb`` (n, d) float16, L2-normalized, so that the
cosine similarity between two keyframes (or a keyframe and a text query
embedded with the same model) is a dot product.

Reference: Tschannen et al., "SigLIP 2: Multilingual vision-language encoders
with improved semantic understanding, localization, and dense features", 2025.

Usage:
    python scripts/run_siglip.py --out outputs [--model google/siglip2-so400m-patch16-256]
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoProcessor

DEFAULT_MODEL = "google/siglip2-so400m-patch16-256"


class Keyframes(Dataset):
    def __init__(self, path: Path, processor):
        z = np.load(path)
        self.offsets, self.jpeg = z["offsets"], z["jpeg"]
        self.processor = processor

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> torch.Tensor:
        blob = self.jpeg[self.offsets[i] : self.offsets[i + 1]].tobytes()
        image = Image.open(io.BytesIO(blob)).convert("RGB")
        return self.processor(images=image, return_tensors="pt")["pixel_values"][0]


def image_features(model, pixels: torch.Tensor) -> torch.Tensor:
    out = model.get_image_features(pixel_values=pixels)
    if not isinstance(out, torch.Tensor):  # newer transformers return a ModelOutput
        out = out.pooler_output
    return torch.nn.functional.normalize(out.float(), dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    src, dest = args.out / "keyframes", args.out / "siglip"
    dest.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, dtype=torch.float16 if device == "cuda" else torch.float32)
    model = model.to(device).eval()

    # Keyframes of a video are complete once its audio file exists (written after them).
    files = sorted(p for p in src.glob("*_key.npz") if (args.out / "audio" / f"{p.name[:-8]}.wav").exists())
    todo = [p for p in files if args.overwrite or not (dest / f"{p.name[:-8]}.npz").exists()]
    print(f"model {args.model} on {device}; videos to process: {len(todo)}", flush=True)
    t0, total = time.time(), 0
    for i, path in enumerate(todo, 1):
        start = time.time()
        loader = DataLoader(Keyframes(path, processor.image_processor), batch_size=args.batch, num_workers=args.workers)
        embs = []
        with torch.inference_mode():
            for pixels in loader:
                embs.append(image_features(model, pixels.to(device, dtype=model.dtype)).cpu())
        emb = torch.cat(embs).numpy().astype(np.float16) if embs else np.empty((0, 0), np.float16)
        np.savez(dest / f"{path.name[:-8]}.npz", times=np.load(path)["times"], emb=emb)
        total += len(emb)
        took = time.time() - start
        print(f"[{i}/{len(todo)}] {path.name[:-8]}: {len(emb)} keyframes, {len(emb) / took:.0f} img/s", flush=True)
    print(f"DONE {total} keyframes in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
