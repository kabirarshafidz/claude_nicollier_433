"""End-to-end evaluation of the descriptions of the final catalogue.

Each reference segment of the archivists (rare categories excluded) is
paired with the predicted segment that contains its midpoint; the predicted
segment's generated description is scored against the reference with the
same metrics as eval_descriptions.py (chrF, title, language, year, producer).
This measures descriptions and segmentation together, as a user of the
catalogue would see them. The same pairing applied to the D0 answers of
the predicted segments (nn.json) gives the end-to-end baseline.

With --semantic, also the multilingual-E5 similarity of eval_descriptions.py
(sem, sem_shuf, sem_resc per language; shuffled references come from other
videos; needs torch and transformers: run on Kuma). --text-model siglip2
uses the SigLIP 2 text encoder instead (robustness check) and writes
catalogue_descriptions_siglip2.csv.

Usage:
    python scripts/eval_catalogue.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs [--configs nn vlm_hybrid] [--semantic] [--text-model e5] \
        [--results DIR]
Prints aggregate numbers only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu

from nicollier.dataset import load_dataset
from nicollier.describe import language_mentioned, producer_scores, title_correct, title_found, year_scores
from nicollier.labels import read_label_table
from nicollier.prompts import RARE_CATEGORIES
from nicollier.semantic import EMBEDDERS, get_embedder, pair_similarities, summarize


def rate(items):
    items = [x for x in items if x is not None]
    return float(np.mean(items)) if items else np.nan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--configs", nargs="+", default=["nn", "vlm_fields_producer", "vlm_hybrid"])
    parser.add_argument("--semantic", action="store_true", help="add the E5 semantic similarity columns")
    parser.add_argument(
        "--text-model",
        choices=sorted(EMBEDDERS),
        default="e5",
        help="text encoder of --semantic (default e5; other models add a suffix to the CSV name)",
    )
    parser.add_argument("--results", type=Path, help="folder of the result CSV (default: <out>/results)")
    args = parser.parse_args()
    results = args.results or args.out / "results"
    videos = load_dataset(args.labels, args.meta)
    index = read_label_table(args.labels).set_index("row")
    pred = pd.read_pickle(args.out / "cache" / "pred_segments.pkl")
    pairs = []  # (reference row, predicted key)
    groups = []  # video of each pair, for the shuffled references of --semantic
    for f, v in videos.items():
        p = pred[pred["file_id"] == f].sort_values("start")
        starts, keys = p["start"].to_numpy(), p["key"].to_numpy()
        for seg in v.spans.itertuples():
            if seg.category in RARE_CATEGORIES:
                continue
            i = int(np.searchsorted(starts, (seg.start + seg.end) / 2, side="right")) - 1
            pairs.append((int(seg.row), keys[max(i, 0)]))
            groups.append(f)
    ref_en = [str(index.loc[r, "desc_en"]) for r, _ in pairs]
    ref_fr = [str(index.loc[r, "desc_fr"]) for r, _ in pairs]
    embed = get_embedder(args.text_model)
    ref_emb = {"en": embed(ref_en), "fr": embed(ref_fr)} if args.semantic else {}
    rows = []
    for config in args.configs:
        path = args.out / "describe_pred" / f"{config}.json"
        if not path.exists():
            continue
        desc = json.loads(path.read_text())
        hyp_en = [desc[k]["en"] for _, k in pairs]
        hyp_fr = [desc[k]["fr"] for _, k in pairs]
        yrs = [year_scores(a, b) for a, b in zip(ref_en, hyp_en)]
        prods = [producer_scores(a, b) for a, b in zip(ref_en, hyp_en)]
        row = {
            "config": config,
            "chrF_en": sacrebleu.corpus_chrf(hyp_en, [ref_en]).score,
            "chrF_fr": sacrebleu.corpus_chrf(hyp_fr, [ref_fr]).score,
            "title_recall": rate(title_found(a, b) for a, b in zip(ref_en, hyp_en)),
            "title_precision": rate(title_correct(a, b) for a, b in zip(ref_en, hyp_en)),
            "language_acc": rate(language_mentioned(a, b) for a, b in zip(ref_en, hyp_en)),
            "year_recall": rate(y[0] for y in yrs),
            "year_precision": rate(y[1] for y in yrs),
            "producer_recall": rate(p[0] for p in prods),
            "producer_precision": rate(p[1] for p in prods),
        }
        for lang, hyp in (("en", hyp_en), ("fr", hyp_fr)) if args.semantic else ():
            sim, shuf = pair_similarities(embed(hyp), ref_emb[lang], groups)
            row.update({k.replace("sem", f"sem_{lang}", 1): v for k, v in summarize(sim, shuf).items()})
        rows.append(row)
    table = pd.DataFrame(rows)
    print(f"reference segments paired with a predicted segment: {len(pairs)}")
    with pd.option_context("display.width", 250):
        print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    results.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.text_model == "e5" else f"_{args.text_model}"
    table.to_csv(results / f"catalogue_descriptions{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
