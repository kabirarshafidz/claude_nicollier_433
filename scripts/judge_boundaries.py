"""Zero-shot boundary judge: does a new catalogue segment start at a candidate?

For each boundary candidate (rows of ``<out>/cache/candidates.pkl``), Qwen3-VL-8B
is asked a yes / no question about the content around the candidate. The score
is the log-odds of "Yes" against "No" at the first answer token (one forward
pass, no generation). The judge is frozen and never sees a label, so its score
is an ordinary label-free feature for the cross-validated boundary classifier.

Variants:
  v1  keyframe just before and just after, 15 s of speech on each side:
      "does a new segment start here?"  -> <out>/boundary_judge/, group ``judge``
  v2  keyframes about 6 s and 2 s before, 2 s and 6 s after, 30 s of speech on
      each side: "is it the same item continuing?" -> <out>/boundary_judge_v2/,
      group ``judge2``

Writes ``<file_id>.npz`` (times, logodds), aggregate timings only on stdout.

Usage:
    python scripts/judge_boundaries.py --out outputs [--variant v2] [--shard 0 --num-shards 4] [--rows rows.npy]
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

VLM = "Qwen/Qwen3-VL-8B-Instruct"
SYSTEM = "You are an archivist cataloguing the video archive of the Swiss astronaut Claude Nicollier."
CONTEXT = 15.0  # seconds of speech on each side (v1)
MAX_WORDS = 40
CONTEXT_V2, MAX_WORDS_V2 = 30.0, 80
OFFSETS_V2 = (-6.0, -2.0, 2.0, 6.0)  # keyframes of v2, relative to the candidate
MAX_SIDE = 384
BATCH = 8
QUESTION = (
    "Archivists split each tape into segments. A new segment starts when the content changes: another programme "
    "or report, another interview or interviewee, a speech, a title card, credits, a test pattern, a countdown or "
    "black leader. A camera cut inside the same report, interview or scene is not a new segment.\n"
    "Does a new segment start at this edit point? Answer Yes or No."
)
QUESTION_V2 = (
    "Is the content after the edit point the continuation of the same item as before it (the same report, "
    "interview, speech, event, title sequence or test pattern)? Answer Yes or No."
)


def keyframe(key: dict, i: int) -> Image.Image:
    blob = key["jpeg"][key["offsets"][i] : key["offsets"][i + 1]].tobytes()
    image = Image.open(io.BytesIO(blob)).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


def frame_pair(times: np.ndarray, t: float) -> tuple[int, int]:
    """Index of the last keyframe before ``t`` and of the first one after it."""
    after = int(np.searchsorted(times, t + 0.25, side="left"))
    before = int(np.searchsorted(times, t - 0.25, side="right")) - 1
    n = len(times)
    return min(max(before, 0), n - 1), min(after, n - 1)


def frames_around(times: np.ndarray, t: float, offsets=OFFSETS_V2) -> list[int]:
    """For each offset, the keyframe nearest to ``t + offset`` on the same side of ``t``."""
    before, after = frame_pair(times, t)
    out = []
    for o in offsets:
        i = int(np.argmin(np.abs(times - (t + o))))
        out.append(min(i, before) if o < 0 else max(i, after))
    return out


def speech_around(rows: list[dict], t: float, context: float = CONTEXT, max_words: int = MAX_WORDS) -> tuple[str, str]:
    """Last words spoken in [t - context, t) and first words in [t, t + context)."""
    before = [r["text"] for r in rows if r["end"] > t - context and r["start"] < t]
    after = [r["text"] for r in rows if r["start"] < t + context and r["end"] > t]
    wb = " ".join(before).split()[-max_words:]
    wa = " ".join(after).split()[:max_words]
    return " ".join(wb) or "(no speech)", " ".join(wa) or "(no speech)"


def build_messages(img_before, img_after, speech_before, speech_after) -> list[dict]:
    text = (
        "The first image is the last frame before an edit point in a video tape from the archive, the second image "
        "is the first frame after it.\n"
        f'Speech just before the edit point: "{speech_before}"\n'
        f'Speech just after the edit point: "{speech_after}"\n' + QUESTION
    )
    content = [
        {"type": "image", "image": img_before},
        {"type": "image", "image": img_after},
        {"type": "text", "text": text},
    ]
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]


def build_messages_v2(images, speech_before, speech_after) -> list[dict]:
    text = (
        "Images 1 and 2 are frames from about 6 s and 2 s before an edit point in a video tape from the archive; "
        "images 3 and 4 are frames from about 2 s and 6 s after it.\n"
        f'Speech in the 30 s before the edit point: "{speech_before}"\n'
        f'Speech in the 30 s after the edit point: "{speech_after}"\n' + QUESTION_V2
    )
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]


def candidate_messages(variant: str, key: dict, rows: list[dict], t: float) -> list[dict]:
    if variant == "v1":
        i, j = frame_pair(key["times"], t)
        return build_messages(keyframe(key, i), keyframe(key, j), *speech_around(rows, t))
    images = [keyframe(key, i) for i in frames_around(key["times"], t)]
    return build_messages_v2(images, *speech_around(rows, t, CONTEXT_V2, MAX_WORDS_V2))


class Judge:
    def __init__(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(VLM)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(VLM, dtype=torch.bfloat16).to("cuda").eval()
        tok = self.processor.tokenizer
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes")]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no")]

    def __call__(self, batch: list[list[dict]]) -> np.ndarray:
        """Scores of a batch; halves it on a CUDA out-of-memory error."""
        try:
            return self._forward(batch)
        except self.torch.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            half = len(batch) // 2
            return np.concatenate([self(batch[:half]), self(batch[half:])])

    def _forward(self, batch: list[list[dict]]) -> np.ndarray:
        inputs = self.processor.apply_chat_template(
            batch, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True
        ).to("cuda")
        with self.torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1).logits[:, -1].float()
        logp = self.torch.log_softmax(logits, dim=-1)
        yes = self.torch.logsumexp(logp[:, self.yes], dim=-1)
        no = self.torch.logsumexp(logp[:, self.no], dim=-1)
        return (yes - no).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--rows", type=Path, default=None, help="optional .npy of candidate rows to score (pilot)")
    parser.add_argument("--variant", choices=["v1", "v2"], default="v1")
    args = parser.parse_args()
    name = "boundary_judge" + ("" if args.variant == "v1" else "_v2")
    dest = args.out / (name if args.rows is None else name + "_pilot")
    dest.mkdir(parents=True, exist_ok=True)

    cand = pd.read_pickle(args.out / "cache" / "candidates.pkl")[["file_id", "time"]]
    if args.rows is not None:
        cand = cand.iloc[np.load(args.rows)]
    files = sorted(cand["file_id"].unique())[args.shard :: args.num_shards]
    judge = Judge()
    t0, done = time.time(), 0
    total = int(cand["file_id"].isin(files).sum())
    for f in files:
        path = dest / f"{f}.npz"
        times = np.sort(cand.loc[cand["file_id"] == f, "time"].to_numpy(float))
        if path.exists():
            old = np.load(path)
            if np.isin(times, old["times"]).all():
                done += len(times)
                continue
        key = dict(np.load(args.out / "keyframes" / f"{f}_key.npz"))
        rows = json.loads((args.out / "whisper" / f"{f}.json").read_text())
        scores = np.zeros(len(times), dtype=np.float32)
        for s in range(0, len(times), BATCH):
            batch = [candidate_messages(args.variant, key, rows, t) for t in times[s : s + BATCH]]
            scores[s : s + BATCH] = judge(batch)
        np.savez(path, times=times, logodds=scores)
        done += len(times)
        rate = (time.time() - t0) / max(done, 1)
        print(f"[{done}/{total}] {rate:.3f} s per candidate, ETA {(total - done) * rate / 60:.0f} min", flush=True)
    print(f"DONE shard {args.shard}: {total} candidates in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
