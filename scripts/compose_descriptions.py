"""D4: structured descriptions (D3, ``vlm_fields``) with program continuity.

The archivists repeat the title, producer and year of a program on every
segment that belongs to it (74 % of consecutive titled segments share the
title of the previous one). When the VLM finds no title on a segment, D4
reuses the last title, producer and year extracted earlier in the same video.
Only generated fields are propagated: no reference description is used.

D4b also fills the year and the producer at the video level (most frequent
value extracted in the video): in the references, 95 of the 99 videos with
dated descriptions have a single year, and 82 of the 89 videos with a
producer a single producer.

D5 replaces the producer by the prediction of the tape-level producer
classifier (scripts/predict_producer.py, out of fold) when it has one.

D6 (hybrid) keeps the facts of D5 but, for the segments predicted as
cutaways ("Plan de coupe": test patterns, title cards, countdowns, whose
descriptions are formulaic), takes the "what happens" part from the
description of the most similar segment of the other folds (the D0 answer,
``nn.json``); D6all does it for every segment (ablation).

Writes ``<out>/describe[_pred]/vlm_fields_prop.json`` (D4),
``vlm_fields_video.json`` (D4b), ``vlm_fields_producer.json`` (D5),
``vlm_hybrid.json`` (D6) and ``vlm_hybrid_all.json`` (D6all).
Prints counts only.

Usage:
    python scripts/compose_descriptions.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs [--segments pred]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from nicollier.dataset import load_dataset
from nicollier.describe import compose_description, what_part

LANG_MIN_SPEECH = 0.3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--segments", choices=["oracle", "pred"], default="oracle")
    args = parser.parse_args()
    dest = args.out / ("describe" if args.segments == "oracle" else "describe_pred")
    raw: dict[str, dict] = {}
    for path in sorted(dest.glob("vlm_fields_shard*.json")):
        raw.update(json.loads(path.read_text()))
    if args.segments == "oracle":
        videos = load_dataset(args.labels, args.meta)
        ordered = [[str(r) for r in v.spans.sort_values("start")["row"]] for v in videos.values()]
    else:
        pred = pd.read_pickle(args.out / "cache" / "pred_segments.pkl")
        ordered = [list(g.sort_values("start")["key"]) for _, g in pred.groupby("file_id")]
    producer_path = dest / "producer_oof.json"
    tape_producer = json.loads(producer_path.read_text()) if producer_path.exists() else {}
    file_of = {}
    if args.segments == "oracle":
        for f, v in videos.items():
            file_of.update({str(r): f for r in v.spans["row"]})
    else:
        file_of = dict(zip(pred["key"], pred["file_id"]))
    nn_path = dest / "nn.json"
    nn = json.loads(nn_path.read_text()) if nn_path.exists() else {}
    if args.segments == "oracle":
        oof = pd.read_pickle(args.out / "cache" / "category_oof.pkl")
        category = {str(k): v for k, v in oof.items()}
    else:
        category = dict(zip(pred["key"], pred["pred"]))
    result, result_year, result_prod, inherited, video_year = {}, {}, {}, 0, 0
    result_hybrid, result_hybrid_all = {}, {}
    for keys in ordered:
        majority = {}
        for field in ("year", "producer"):
            values = [raw[k]["fields"][field] for k in keys if k in raw and raw[k]["fields"][field]]
            majority[field] = Counter(values).most_common(1)[0][0] if values else ""
        memory = {"title": "", "producer": "", "year": ""}
        for key in keys:
            r = raw.get(key)
            if r is None:
                continue
            fields = dict(r["fields"])
            if fields["title"]:
                memory = {k: fields[k] for k in memory}
            elif memory["title"]:
                inherited += 1
                fields["title"] = memory["title"]
                fields["producer"] = fields["producer"] or memory["producer"]
            lang = r["lang"] if r["speech_frac"] >= LANG_MIN_SPEECH else ""
            with_year = dict(
                fields, year=fields["year"] or majority["year"], producer=fields["producer"] or majority["producer"]
            )
            video_year += bool(with_year["year"]) and not fields["year"]
            if not fields["year"]:
                fields["year"] = memory["year"]
            result[key] = compose_description(fields, lang)
            result_year[key] = compose_description(with_year, lang)
            predicted = tape_producer.get(file_of.get(key, ""), "")
            d5 = dict(with_year, producer=predicted or with_year["producer"])
            result_prod[key] = compose_description(d5, lang)
            if key in nn:
                borrowed = dict(d5, what_en=what_part(nn[key]["en"]), what_fr=what_part(nn[key]["fr"]))
                result_hybrid_all[key] = compose_description(borrowed, lang)
                result_hybrid[key] = (
                    result_hybrid_all[key] if category.get(key) == "Plan de coupe" else result_prod[key]
                )
    (dest / "vlm_fields_prop.json").write_text(json.dumps(result, ensure_ascii=False))
    (dest / "vlm_fields_video.json").write_text(json.dumps(result_year, ensure_ascii=False))
    if tape_producer:
        (dest / "vlm_fields_producer.json").write_text(json.dumps(result_prod, ensure_ascii=False))
    if nn and tape_producer:
        (dest / "vlm_hybrid.json").write_text(json.dumps(result_hybrid, ensure_ascii=False))
        (dest / "vlm_hybrid_all.json").write_text(json.dumps(result_hybrid_all, ensure_ascii=False))
    print(f"D4: {len(result)} segments, title inherited on {inherited}; D4b: video year added on {video_year}")


if __name__ == "__main__":
    main()
