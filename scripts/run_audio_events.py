"""Audio event probabilities (AudioSet ontology, 527 classes) every 2 s, GPU.

Model: Audio Spectrogram Transformer fine-tuned on AudioSet (Gong et al.,
2021), "MIT/ast-finetuned-audioset-10-10-0.4593". Windows of 4 s with a hop
of 2 s over the 16 kHz track. Music, jingles, test tones of the color bars,
applause or silence mark program starts and cutaways, which the speech
features alone do not see.

Writes ``<out>/audio_events/<id>.npz`` with ``times`` (window centers) and
``probs`` (n, 527) float16, and ``<out>/audio_events/labels.json`` (class
names of the model). Prints counts only.

Usage:
    python scripts/run_audio_events.py --out outputs [--shard 0 --num-shards 4]
"""

from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import ASTFeatureExtractor, ASTForAudioClassification

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000
WINDOW, HOP = 4.0, 2.0


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


class Windows(Dataset):
    def __init__(self, audio: np.ndarray, extractor):
        self.audio, self.fe = audio, extractor
        n = max(1, int(np.ceil((len(audio) / SR - WINDOW) / HOP)) + 1)
        self.starts = np.arange(n) * HOP

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> torch.Tensor:
        a = int(self.starts[i] * SR)
        chunk = self.audio[a : a + int(WINDOW * SR)]
        return self.fe(chunk, sampling_rate=SR, return_tensors="pt")["input_values"][0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    dest = args.out / "audio_events"
    dest.mkdir(parents=True, exist_ok=True)
    fe = ASTFeatureExtractor.from_pretrained(MODEL)
    model = ASTForAudioClassification.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    (dest / "labels.json").write_text(json.dumps(labels))
    paths = sorted((args.out / "audio").glob("*.wav"))[args.shard :: args.num_shards]
    t0, total = time.time(), 0
    for path in paths:
        out_path = dest / f"{path.stem}.npz"
        if out_path.exists():
            continue
        ds = Windows(read_wav(path), fe)
        probs = []
        for x in DataLoader(ds, batch_size=args.batch, num_workers=args.workers):
            with torch.inference_mode():
                probs.append(torch.sigmoid(model(x.to("cuda", torch.float16)).logits.float()).cpu().numpy())
        np.savez(out_path, times=(ds.starts + WINDOW / 2).astype(np.float64), probs=np.vstack(probs).astype(np.float16))
        total += len(ds)
        print(f"{path.stem}: done   {total} windows, {total / (time.time() - t0):.0f} windows/s", flush=True)
    print(f"DONE shard {args.shard}: {total} windows in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
