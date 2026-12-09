"""Face embeddings of the keyframes (one per second, GPU), for the boundary
classifier: a new interviewee is a new face, while the alternating shots of
one interview show the same faces again.

Detector: MTCNN (Zhang et al., 2016). Embedding: FaceNet-style
InceptionResnetV1 trained on VGGFace2 (Schroff et al., 2015; Cao et al.,
2018), both from the facenet-pytorch package. The features only compare
faces of the same tape with each other (same / different); no face is ever
matched to a name or to any external identity database.

Writes ``<out>/faces/<id>.npz``: ``times`` (F,) keyframe time of each face,
``area`` (F,) box area / image area, ``prob`` (F,) detection confidence,
``emb`` (F, 512) float16 L2-normalized. These are biometric templates: they
stay in the private project folder and are deleted with the data.
Prints counts only.

Usage:
    python scripts/run_faces.py --out outputs [--shard 0 --num-shards 4]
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


class Keyframes(Dataset):
    def __init__(self, path: Path):
        z = np.load(path)
        self.times, self.offsets, self.jpeg = z["times"], z["offsets"], z["jpeg"]

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int):
        blob = self.jpeg[self.offsets[i] : self.offsets[i + 1]].tobytes()
        return float(self.times[i]), Image.open(io.BytesIO(blob)).convert("RGB")


def collate(batch):
    return [t for t, _ in batch], [im for _, im in batch]


def main() -> None:
    from facenet_pytorch import MTCNN, InceptionResnetV1

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--min-prob", type=float, default=0.95)
    parser.add_argument("--min-size", type=int, default=40, help="minimum face size in pixels")
    parser.add_argument("--max-faces", type=int, default=3, help="largest faces kept per keyframe")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--test-batches", type=int, default=0, help="smoke test: stop after this many batches, write nothing"
    )
    args = parser.parse_args()
    dest = args.out / "faces"
    dest.mkdir(parents=True, exist_ok=True)
    paths = sorted((args.out / "keyframes").glob("*_key.npz"))[args.shard :: args.num_shards]
    mtcnn = MTCNN(keep_all=True, min_face_size=args.min_size, device=args.device, post_process=True)
    net = InceptionResnetV1(pretrained="vggface2").eval().to(args.device)
    t0, n_frames, n_faces = time.time(), 0, 0
    for path in paths:
        file_id = path.name.removesuffix("_key.npz")
        out_path = dest / f"{file_id}.npz"
        if out_path.exists():
            continue
        loader = DataLoader(Keyframes(path), batch_size=args.batch, num_workers=args.workers, collate_fn=collate)
        times, areas, probs, embs = [], [], [], []
        for n_batch, (batch_times, images) in enumerate(loader, 1):
            boxes, conf = mtcnn.detect(images)
            kept, kept_prob = [], []
            for b, p in zip(boxes, conf):
                if b is None:
                    kept.append(None)
                    kept_prob.append(None)
                    continue
                size = np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
                ok = np.flatnonzero((p >= args.min_prob) & (size >= args.min_size))
                ok = ok[np.argsort(-size[ok])][: args.max_faces]
                kept.append(b[ok] if len(ok) else None)
                kept_prob.append(p[ok] if len(ok) else None)
            crops = mtcnn.extract(images, kept, None)
            batch_crops = []
            for t, b, p, c, im in zip(batch_times, kept, kept_prob, crops, images):
                if b is None or c is None:
                    continue
                w, h = im.size
                times += [t] * len(b)
                areas += list((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / (w * h))
                probs += list(p)
                batch_crops.append(c.reshape(-1, 3, 160, 160))
            if batch_crops:
                with torch.inference_mode():
                    e = net(torch.cat(batch_crops).to(args.device)).float()
                embs.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
            n_frames += len(images)
            if args.test_batches and n_batch >= args.test_batches:
                print(
                    f"smoke test: {n_frames} keyframes, {len(times)} faces, "
                    f"{n_frames / (time.time() - t0):.1f} keyframes/s, emb rows {sum(len(x) for x in embs)}"
                )
                return
        emb = np.vstack(embs).astype(np.float16) if embs else np.zeros((0, 512), np.float16)
        np.savez(
            out_path,
            times=np.asarray(times, np.float64),
            area=np.asarray(areas, np.float32),
            prob=np.asarray(probs, np.float32),
            emb=emb,
        )
        n_faces += len(emb)
        print(
            f"{file_id}: done   total {n_frames} keyframes, {n_faces} faces, "
            f"{n_frames / (time.time() - t0):.0f} keyframes/s",
            flush=True,
        )
    print(f"DONE shard {args.shard}: {n_frames} keyframes, {n_faces} faces in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
