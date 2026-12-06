"""Zero-shot tape category evidence from Qwen3-VL-8B (features for C10).

Each tape is cut into ``CHUNKS`` equal parts. For each part, the model sees 4
keyframes spread over it and the first words spoken in it, and answers a
multiple-choice question whose options were written from the category names
only (like the SigLIP prompts of nicollier/prompts.py). The probabilities of
the answer letters at the first answer token (one forward pass) are the
features; they never depend on a label or on the segmentation.

Writes ``<out>/category_vlm/<file_id>.npz`` (starts, ends, probs (CHUNKS, 4),
classes). Aggregate timings only on stdout.

Usage:
    python scripts/run_category_vlm.py --meta outputs/video_meta.csv --out outputs
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nicollier.describe import segment_images, segment_transcript

VLM = "Qwen/Qwen3-VL-8B-Instruct"
SYSTEM = "You are an archivist cataloguing the video archive of the Swiss astronaut Claude Nicollier."
CHUNKS = 6
CLASSES = ("Conférence", "Entraînement", "Espace", "Programme")
OPTIONS = (
    "a press conference, a lecture or a talk in front of an audience",
    "astronaut training: simulators, training pool, training facilities",
    "spaceflight: launch, landing, astronauts in orbit, views of the Earth from space",
    "a television programme, documentary, news report or interview",
)
LETTERS = ("A", "B", "C", "D")


def build_messages(images, transcript: str) -> list[dict]:
    options = "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, OPTIONS))
    text = (
        "These frames and this speech excerpt come from one part of a video tape in the archive.\n"
        f'Speech: "{transcript or "(no speech)"}"\n'
        f"Which kind of footage is it?\n{options}\nAnswer with one letter."
    )
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(VLM)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(VLM, dtype=torch.bfloat16).to("cuda").eval()
    letter_ids = [processor.tokenizer.encode(l, add_special_tokens=False)[0] for l in LETTERS]
    meta = pd.read_csv(args.meta, dtype={"file_id": str})
    dest = args.out / "category_vlm"
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n, row in enumerate(meta.itertuples(), 1):
        f = row.file_id
        key_path = args.out / "keyframes" / f"{f}_key.npz"
        if (dest / f"{f}.npz").exists() or not key_path.exists():
            continue
        key = dict(np.load(key_path))
        speech = json.loads((args.out / "whisper" / f"{f}.json").read_text())
        duration = float(key["times"][-1]) + 1.0
        edges = np.linspace(0.0, duration, CHUNKS + 1)
        batch = []
        for a, b in zip(edges[:-1], edges[1:]):
            transcript, _ = segment_transcript(speech, a, b, max_words=80)
            batch.append(build_messages(segment_images(key, a, b, k=4, max_side=384), transcript))
        inputs = processor.apply_chat_template(
            batch, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True
        ).to("cuda")
        with torch.inference_mode():
            logits = model(**inputs, logits_to_keep=1).logits[:, -1].float()
        probs = torch.softmax(logits[:, letter_ids], dim=-1).cpu().numpy()
        np.savez(dest / f"{f}.npz", starts=edges[:-1], ends=edges[1:], probs=probs, classes=np.array(CLASSES))
        if n % 10 == 0:
            print(f"[{n}/{len(meta)}] {(time.time() - t0) / n:.1f} s per tape", flush=True)
    print(f"DONE: {len(list(dest.glob('*.npz')))} tapes in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
