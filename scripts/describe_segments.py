"""Catalogue descriptions of the indexed segments (oracle segmentation).

Configurations (``--config``):
  nn         D0  copy the description of the most similar segment (mean
                 SigLIP embedding) from the other cross-validation folds
  ocr        read the text visible on screen in each segment (Qwen3-VL);
             input of the VLM configurations below
  vlm_plain  D1  Qwen3-VL sees the keyframes only
  vlm_full   D2  keyframes + on-screen text + title card of the program +
                 Whisper transcript + predicted category + 3 descriptions of
                 the most similar segments of the training folds (style)
  vlm_no_ocr, vlm_no_speech, vlm_no_examples   ablations of D2
  vlm_fields D3  same inputs as D2, but the VLM only extracts fields (what
                 happens, title, producer, year) and the code writes them in
                 the archivists' template; the spoken language comes from
                 Whisper (named when speech covers >= 30 % of the segment).
                 See scripts/compose_descriptions.py for D4 (propagation).

All inputs of a segment come from other videos (examples, category model) or
from the video itself (frames, speech, text on screen): no reference
description of a held-out video is ever shown to the model.

With ``--segments pred`` the same configurations describe the segments
predicted by the end-to-end pipeline (``cache/pred_segments.pkl``, written by
scripts/pipeline_e2e.py), to fill the catalogue. Examples and the D0 answer
then come from the archivists' segments of the other folds.

Writes ``<out>/describe[_pred]/<config>[_shard<i>].json`` mapping segment keys
(index row, or ``<file>:<k>`` for predicted segments) to {"en", "fr"}
(archive content: stays on SCITAS). Prints counts only.

Usage:
    python scripts/describe_segments.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs --config vlm_full [--shard 0 --num-shards 2] \
        [--segments pred]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nicollier.dataset import load_dataset, make_folds
from nicollier.describe import (
    LANG_NAMES,
    compose_description,
    parse_fields,
    parse_json_answer,
    segment_images,
    segment_transcript,
    speech_fraction,
)
from nicollier.labels import read_label_table

VLM = "Qwen/Qwen3-VL-8B-Instruct"
SYSTEM = "You are an archivist cataloguing the video archive of the Swiss astronaut Claude Nicollier."
OCR_PROMPT = (
    "Transcribe exactly all the text that is visible in these video frames (titles, captions, names, dates). "
    "Write each distinct text once, one per line. If there is no text at all, answer NONE."
)


class VLMRunner:
    def __init__(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(VLM)
        self.model = AutoModelForImageTextToText.from_pretrained(VLM, dtype=torch.bfloat16).to("cuda").eval()

    def __call__(self, images, prompt: str, max_new_tokens: int) -> str:
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content},
        ]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to("cuda")
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()


def build_prompt(config, seg, ocr_text, program_title, transcript, lang, category, examples) -> str:
    lines = ["Write a one-sentence catalogue description of this video segment."]
    if config != "vlm_plain":
        lines.append(f"Predicted segment category: {category}.")
    if config not in ("vlm_plain", "vlm_no_ocr"):
        lines.append(f"Text visible on screen in this segment: {ocr_text or 'none'}.")
        lines.append(f"Text of the title card of the program this segment belongs to: {program_title or 'unknown'}.")
    if config not in ("vlm_plain", "vlm_no_speech"):
        if transcript:
            lines.append(f"Speech transcript (language: {LANG_NAMES.get(lang, lang)}): {transcript}")
        else:
            lines.append("There is no speech in this segment.")
    if config not in ("vlm_plain", "vlm_no_examples") and examples:
        lines.append("Catalogue descriptions of similar segments from other videos, to follow their style:")
        lines += [f"- {e}" for e in examples]
    lines.append(
        "Describe what happens (who, what, where) and, if there is speech, in which language. If the title card "
        "gives a program title, producer or date, add them in the style of the examples. Never invent names, "
        'titles or dates. Answer only with JSON: {"en": "<English description>", "fr": "<French description>"}'
    )
    return "\n".join(lines)


LANG_MIN_SPEECH = 0.3  # name the spoken language when speech covers this share of the segment


def build_fields_prompt(ocr_text, program_title, transcript, lang, category, examples) -> str:
    lines = [
        "Extract catalogue fields for this video segment.",
        f"Predicted segment category: {category}.",
        f"Text visible on screen in this segment: {ocr_text or 'none'}.",
        f"Text of the title card of the program this segment belongs to: {program_title or 'unknown'}.",
    ]
    if transcript:
        lines.append(f"Speech transcript (language: {LANG_NAMES.get(lang, lang)}): {transcript}")
    else:
        lines.append("There is no speech in this segment.")
    if examples:
        lines.append("Catalogue descriptions of similar segments from other videos (style only, not facts):")
        lines += [f"- {e}" for e in examples]
    lines.append(
        "Answer only with JSON with these keys:\n"
        '"what_en": what happens in this segment, at most 10 words, like the first sentence of the examples, '
        "without title, date or language;\n"
        '"what_fr": the same in French;\n'
        '"title": the program title exactly as written on the title card or on screen, "" if none is visible;\n'
        '"producer": the producer or broadcaster written on screen, "" if none;\n'
        '"year": the year written on screen, "" if none.\n'
        "Never invent a title, a producer or a year."
    )
    return "\n".join(lines)


def load_segments_to_describe(args, videos, folds):
    """Reference segments (with descriptions) and the segments to describe."""
    ref = pd.read_pickle(args.out / "cache" / "segments.pkl")
    ref_emb = np.load(args.out / "cache" / "segment_emb.npy")
    index = read_label_table(args.labels).set_index("row")
    ref["fold"] = ref["file_id"].map(folds)
    ref["desc_en"] = index.loc[ref["row"], "desc_en"].to_numpy()
    ref["desc_fr"] = index.loc[ref["row"], "desc_fr"].to_numpy()
    spans = {f: v.spans.set_index("row") for f, v in videos.items()}
    ref["start"] = [spans[f].loc[r, "start"] for f, r in zip(ref["file_id"], ref["row"])]
    ref["end"] = [spans[f].loc[r, "end"] for f, r in zip(ref["file_id"], ref["row"])]
    if args.segments == "oracle":
        segs, emb = ref.copy(), ref_emb
        segs["key"] = segs["row"].astype(str)
        oof = pd.read_pickle(args.out / "cache" / "category_oof.pkl")
        category = {str(k): v for k, v in oof.items()}
    else:
        segs = pd.read_pickle(args.out / "cache" / "pred_segments.pkl").reset_index(drop=True)
        emb = np.load(args.out / "cache" / "pred_segment_emb.npy")
        segs["fold"] = segs["file_id"].map(folds)
        category = dict(zip(segs["key"], segs["pred"]))
    return ref.reset_index(drop=True), ref_emb, segs.reset_index(drop=True), emb, category


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--config",
        required=True,
        choices=["nn", "ocr", "vlm_plain", "vlm_full", "vlm_no_ocr", "vlm_no_speech", "vlm_no_examples", "vlm_fields"],
    )
    parser.add_argument("--segments", choices=["oracle", "pred"], default="oracle")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    dest = args.out / ("describe" if args.segments == "oracle" else "describe_pred")
    dest.mkdir(parents=True, exist_ok=True)
    suffix = f"_shard{args.shard}" if args.num_shards > 1 else ""
    out_path = dest / f"{args.config}{suffix}.json"

    videos = load_dataset(args.labels, args.meta)
    folds = make_folds(list(videos))
    ref, ref_emb, segs, emb, category = load_segments_to_describe(args, videos, folds)

    # nearest reference segments of the other folds (examples for the VLM, or the D0 answer)
    sims = emb @ ref_emb.T
    other_fold = segs["fold"].to_numpy()[:, None] != ref["fold"].to_numpy()[None, :]
    sims = np.where(other_fold, sims, -np.inf)
    neighbours = np.argsort(-sims, axis=1)[:, :20]

    order = np.arange(len(segs))[args.shard :: args.num_shards]
    if args.limit:
        order = order[: args.limit]
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    if args.config == "nn":
        for i in order:
            j = neighbours[i, 0]
            results[segs.at[i, "key"]] = {"en": ref.at[j, "desc_en"], "fr": ref.at[j, "desc_fr"]}
        out_path.write_text(json.dumps(results, ensure_ascii=False))
        print(f"nn: {len(results)} descriptions")
        return

    runner = VLMRunner()
    key_cache: dict[str, dict] = {}
    speech_cache: dict[str, list] = {}
    ocr: dict[str, str] = {}
    if args.config not in ("ocr", "vlm_plain", "vlm_no_ocr"):
        # The OCR pass runs on several shards: wait until it covers every segment.
        while True:
            ocr = {}
            for p in sorted(dest.glob("ocr*.json")):
                ocr.update(json.loads(p.read_text()))
            if len(ocr) >= len(segs):
                break
            print(f"waiting for the OCR pass ({len(ocr)}/{len(segs)} segments)", flush=True)
            time.sleep(120)
    if args.config == "vlm_plain":
        category = None

    t0 = time.time()
    for n, i in enumerate(order, 1):
        key = segs.at[i, "key"]
        if key in results:
            continue
        f = segs.at[i, "file_id"]
        if f not in key_cache:
            key_cache.clear()
            key_cache[f] = dict(np.load(args.out / "keyframes" / f"{f}_key.npz"))
            speech_cache[f] = json.loads((args.out / "whisper" / f"{f}.json").read_text())
        start, end = segs.at[i, "start"], segs.at[i, "end"]
        if args.config == "ocr":
            images = segment_images(key_cache[f], start, min(end, start + 20.0), k=3, max_side=768)
            text = runner(images, OCR_PROMPT, max_new_tokens=120)
            results[key] = "" if text.strip().upper().startswith("NONE") else text.strip()
        else:
            images = segment_images(key_cache[f], start, end, k=4)
            transcript, lang = segment_transcript(speech_cache[f], start, end)
            # program title card: on-screen text of the latest earlier segment predicted "Plan de coupe"
            same_video = segs[(segs["file_id"] == f) & (segs["start"] < start)].sort_values("start")
            program_title = ""
            for k in same_video["key"].iloc[::-1]:
                if category is not None and category.get(k, "") == "Plan de coupe" and ocr.get(k):
                    program_title = ocr[k]
                    break
            examples = [ref.at[j, "desc_en"] for j in neighbours[i, :3]]
            cat = category.get(key, "unknown") if category is not None else ""
            if args.config == "vlm_fields":
                prompt = build_fields_prompt(ocr.get(key, ""), program_title, transcript, lang, cat, examples)
                fields = parse_fields(runner(images, prompt, max_new_tokens=160))
                frac = speech_fraction(speech_cache[f], start, end)
                results[key] = {
                    **compose_description(fields, lang if frac >= LANG_MIN_SPEECH else ""),
                    "fields": fields,
                    "lang": lang,
                    "speech_frac": round(frac, 3),
                }
            else:
                prompt = build_prompt(
                    args.config, segs.loc[i], ocr.get(key, ""), program_title, transcript, lang, cat, examples
                )
                results[key] = parse_json_answer(runner(images, prompt, max_new_tokens=200))
        if n % 25 == 0:
            out_path.write_text(json.dumps(results, ensure_ascii=False))
            print(f"[{n}/{len(order)}] {(time.time() - t0) / n:.1f} s per segment", flush=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False))
    print(f"DONE {args.config}: {len(results)} segments in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
