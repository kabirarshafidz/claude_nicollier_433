"""Speech detection, transcription and per-chunk language identification (GPU).

Reads ``<out>/audio/<id>.wav`` (16 kHz mono) and writes
``<out>/whisper/<id>.json``: a list of speech chunks (at most 30 s each) with
start, end, text, detected language and its probability. Transcripts are
archive content: they stay on SCITAS and this script only prints counts.

Pipeline:
1. Silero voice activity detection (CPU) finds the speech regions and splits
   them into chunks of at most 29 s;
2. Whisper large-v3-turbo (PyTorch, fp16) identifies the language of each
   chunk from the first decoder step, then transcribes it. Languages are
   identified per chunk because interviews switch between French, German,
   English and Italian inside one video.

(faster-whisper's CTranslate2 backend fails on the MIG GPU slices of Kuma,
hence the PyTorch implementation.)

References: Radford et al., "Robust speech recognition via large-scale weak
supervision", 2023; Silero Team, "Silero VAD", 2021.

Usage:
    python scripts/run_whisper.py --out outputs [--shard 0 --num-shards 2]
"""

from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch
from faster_whisper.vad import VadOptions, get_speech_timestamps
from transformers import WhisperForConditionalGeneration, WhisperProcessor

MODEL = "openai/whisper-large-v3-turbo"
SR = 16000


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def speech_chunks(audio: np.ndarray, merge_gap: float = 0.3, max_len: float = 29.0) -> list[tuple[float, float]]:
    """Speech regions in seconds, merged when close, split at ``max_len``."""
    options = VadOptions(min_silence_duration_ms=500, speech_pad_ms=200, max_speech_duration_s=max_len)
    regions = [(r["start"] / SR, r["end"] / SR) for r in get_speech_timestamps(audio, options)]
    merged: list[tuple[float, float]] = []
    for start, end in regions:
        if merged and start - merged[-1][1] <= merge_gap and end - merged[-1][0] <= max_len:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


class Transcriber:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.processor = WhisperProcessor.from_pretrained(MODEL)
        self.model = WhisperForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float16).to(device).eval()
        self.sot = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        lang_to_id = self.model.generation_config.lang_to_id  # {"<|en|>": 50259, ...}
        self.lang_codes = [token.strip("<|>") for token in lang_to_id]
        self.lang_ids = torch.tensor(list(lang_to_id.values()), device=device)

    @torch.inference_mode()
    def __call__(self, clips: list[np.ndarray]) -> list[tuple[str, float, str]]:
        feats = self.processor.feature_extractor(clips, sampling_rate=SR, return_tensors="pt").input_features
        feats = feats.to(self.device, dtype=torch.float16)
        encoder_out = self.model.model.encoder(feats)
        start = torch.full((len(clips), 1), self.sot, device=self.device)
        logits = self.model(encoder_outputs=encoder_out, decoder_input_ids=start).logits[:, -1, :]
        probs = torch.softmax(logits[:, self.lang_ids].float(), dim=-1)
        best = probs.argmax(dim=-1)
        langs = [self.lang_codes[i] for i in best.tolist()]
        lang_probs = probs.max(dim=-1).values.tolist()
        texts = []
        for lang in sorted(set(langs)):  # generate per language so the language token is forced
            idx = [i for i, l in enumerate(langs) if l == lang]
            out = self.model.generate(
                input_features=feats[idx], language=lang, task="transcribe", num_beams=1, max_new_tokens=220
            )
            for i, text in zip(idx, self.processor.batch_decode(out, skip_special_tokens=True)):
                texts.append((i, text.strip()))
        text_by_index = dict(texts)
        return [(langs[i], lang_probs[i], text_by_index[i]) for i in range(len(clips))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--limit-seconds", type=float, default=None, help="debug: only the first N seconds")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    src, dest = args.out / "audio", args.out / "whisper"
    dest.mkdir(parents=True, exist_ok=True)

    transcriber = Transcriber()
    files = sorted(src.glob("*.wav"), key=lambda p: -p.stat().st_size)[args.shard :: args.num_shards]
    if args.only:
        files = [p for p in files if p.stem in set(args.only)]
    todo = [p for p in files if args.overwrite or not (dest / f"{p.stem}.json").exists()]
    print(f"shard {args.shard}/{args.num_shards}: {len(todo)} files", flush=True)
    t0 = time.time()
    for i, path in enumerate(todo, 1):
        start = time.time()
        audio = load_wav(path)
        if args.limit_seconds:
            audio = audio[: int(args.limit_seconds * SR)]
        chunks = speech_chunks(audio)
        rows = []
        for b in range(0, len(chunks), args.batch):
            batch = chunks[b : b + args.batch]
            clips = [audio[int(s * SR) : int(e * SR)] for s, e in batch]
            for (s, e), (lang, prob, text) in zip(batch, transcriber(clips)):
                rows.append(
                    {"start": round(s, 2), "end": round(e, 2), "lang": lang, "lang_prob": round(prob, 3), "text": text}
                )
        (dest / f"{path.stem}.json").write_text(json.dumps(rows, ensure_ascii=False))
        minutes = len(audio) / SR / 60
        took = time.time() - start
        speech = sum(r["end"] - r["start"] for r in rows) / 60
        print(
            f"[{i}/{len(todo)}] {path.stem}: {minutes:.1f} min audio, {speech:.1f} min speech, "
            f"{len(rows)} chunks, {minutes * 60 / took:.0f}x real time",
            flush=True,
        )
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
