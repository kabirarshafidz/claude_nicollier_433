"""Speaker and transcript embeddings of every Whisper speech chunk (GPU).

For each ``<out>/whisper/<id>.json`` writes ``<out>/speech_emb/<id>.npz``:
    start, end   chunk times (s)
    spk          (n, 512) speaker embedding (WavLM x-vector), L2-normalized
    txt          (n, 768) multilingual sentence embedding of the transcript
                 (multilingual-E5, "passage:" prefix), L2-normalized

They feed two boundary features targeting consecutive segments of the same
category (interview of A, then of B): speaker change and topic change, and
the transcript side of the hybrid text-to-segment search.

References: Chen et al., "WavLM: Large-scale self-supervised pre-training
for full stack speech processing", 2022; Wang et al., "Multilingual E5 text
embeddings", 2024.

Usage:
    python scripts/run_speech_embeddings.py --out outputs
"""

from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer, WavLMForXVector

SPEAKER_MODEL = "microsoft/wavlm-base-plus-sv"
TEXT_MODEL = "intfloat/multilingual-e5-base"
SR = 16000
MAX_CLIP = 12.0  # seconds of audio used per chunk for the speaker embedding


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


@torch.inference_mode()
def speaker_embeddings(fe, model, clips: list[np.ndarray], batch: int = 32) -> np.ndarray:
    order = np.argsort([len(c) for c in clips])
    out = np.zeros((len(clips), model.config.xvector_output_dim), np.float32)
    for i in range(0, len(order), batch):
        idx = order[i : i + batch]
        inputs = fe(
            [clips[j] for j in idx], sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True
        )
        emb = model(**{k: v.to("cuda") for k, v in inputs.items()}).embeddings
        out[idx] = torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy()
    return out


@torch.inference_mode()
def text_embeddings(tok, model, texts: list[str], prefix: str = "passage: ", batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(
            [prefix + t for t in texts[i : i + batch]],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        enc = {k: v.to("cuda") for k, v in enc.items()}
        hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        out.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.config.hidden_size), np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    dest = args.out / "speech_emb"
    dest.mkdir(parents=True, exist_ok=True)
    fe = AutoFeatureExtractor.from_pretrained(SPEAKER_MODEL)
    spk_model = WavLMForXVector.from_pretrained(SPEAKER_MODEL).to("cuda").eval()
    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    txt_model = AutoModel.from_pretrained(TEXT_MODEL, dtype=torch.float16).to("cuda").eval()

    files = sorted((args.out / "whisper").glob("*.json"))
    todo = [p for p in files if args.overwrite or not (dest / f"{p.stem}.npz").exists()]
    print(f"videos to process: {len(todo)}", flush=True)
    t0 = time.time()
    for i, path in enumerate(todo, 1):
        rows = json.loads(path.read_text())
        audio = load_wav(args.out / "audio" / f"{path.stem}.wav")
        clips = []
        for r in rows:
            mid = (r["start"] + r["end"]) / 2
            a = max(r["start"], mid - MAX_CLIP / 2)
            b = min(r["end"], mid + MAX_CLIP / 2)
            clip = audio[int(a * SR) : int(b * SR)]
            clips.append(clip if len(clip) >= SR // 2 else np.pad(clip, (0, SR // 2 - len(clip))))
        spk = speaker_embeddings(fe, spk_model, clips) if clips else np.zeros((0, 512), np.float32)
        txt = (
            text_embeddings(tok, txt_model, [r["text"] or "." for r in rows])
            if rows
            else np.zeros((0, 768), np.float32)
        )
        np.savez(
            dest / f"{path.stem}.npz",
            start=np.array([r["start"] for r in rows]),
            end=np.array([r["end"] for r in rows]),
            spk=spk.astype(np.float16),
            txt=txt.astype(np.float16),
        )
        print(f"[{i}/{len(todo)}] {path.stem}: {len(rows)} chunks", flush=True)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
