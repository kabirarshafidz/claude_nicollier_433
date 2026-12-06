"""Score the generated descriptions against the archivists' descriptions.

Metrics, on the segments described by every configuration:
  chrF (en / fr)   character n-gram F-score (Popovic, 2015), corpus level
  title recall     share of references with a quoted program title whose
                   title appears in the generated description
  title precision  share of generated descriptions stating a quoted title
                   whose title is the reference's one (a copied or invented
                   title counts as wrong)
  language acc.    share of references mentioning a spoken language
                   ("in German") whose generated description mentions it too
  year recall / precision   same idea for the year of the program
  producer recall / precision   same idea for the producer ("prod. X")

Prints aggregate numbers only.

Usage:
    python scripts/eval_descriptions.py --labels data/Indexation_selection.csv --out outputs \
        [--configs nn vlm_plain vlm_full]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu

from nicollier.describe import language_mentioned, producer_scores, title_correct, title_found, year_scores
from nicollier.labels import read_label_table
from nicollier.prompts import RARE_CATEGORIES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--configs", nargs="*", help="restrict to these configurations (default: all found)")
    parser.add_argument("--paired", nargs=2, metavar=("A", "B"),
                        help="paired bootstrap over videos of configuration B against A")
    args = parser.parse_args()
    index = read_label_table(args.labels).set_index("row")
    outputs: dict[str, dict] = defaultdict(dict)
    for path in sorted((args.out / "describe").glob("*.json")):
        config = path.stem.split("_shard")[0]
        if config.startswith("ocr") or (args.configs and config not in args.configs):
            continue
        outputs[config].update(json.loads(path.read_text()))
    if not outputs:
        print("no descriptions found")
        return
    common = sorted(set.intersection(*(set(v) for v in outputs.values())), key=int)
    print(f"configurations: {sorted(outputs)}   segments described by all: {len(common)}")
    rows = []
    for config, desc in sorted(outputs.items()):
        hyp_en = [desc[r]["en"] for r in common]
        hyp_fr = [desc[r]["fr"] for r in common]
        ref_en = [index.loc[int(r), "desc_en"] for r in common]
        ref_fr = [index.loc[int(r), "desc_fr"] for r in common]
        titles = [title_found(re, he) for re, he in zip(ref_en, hyp_en)]
        langs = [language_mentioned(re, he) for re, he in zip(ref_en, hyp_en)]
        precision = [title_correct(re, he) for re, he in zip(ref_en, hyp_en)]
        yrs = [year_scores(re, he) for re, he in zip(ref_en, hyp_en)]
        prods = [producer_scores(re, he) for re, he in zip(ref_en, hyp_en)]
        titles = [t for t in titles if t is not None]
        langs = [l for l in langs if l is not None]
        precision = [t for t in precision if t is not None]
        year_rec = [y[0] for y in yrs if y[0] is not None]
        year_prec = [y[1] for y in yrs if y[1] is not None]
        rows.append({
            "config": config,
            "chrF_en": sacrebleu.corpus_chrf(hyp_en, [ref_en]).score,
            "chrF_fr": sacrebleu.corpus_chrf(hyp_fr, [ref_fr]).score,
            "title_recall": float(np.mean(titles)) if titles else np.nan,
            "n_titles": len(titles),
            "title_precision": float(np.mean(precision)) if precision else np.nan,
            "n_stated": len(precision),
            "language_acc": float(np.mean(langs)) if langs else np.nan,
            "n_lang": len(langs),
            "year_recall": float(np.mean(year_rec)) if year_rec else np.nan,
            "year_precision": float(np.mean(year_prec)) if year_prec else np.nan,
            "producer_recall": float(np.mean([p[0] for p in prods if p[0] is not None])),
            "producer_precision": float(np.mean([p[1] for p in prods if p[1] is not None] or [np.nan])),
            "mean_words_en": float(np.mean([len(h.split()) for h in hyp_en])),
        })
    table = pd.DataFrame(rows)
    ref_words = np.mean([len(index.loc[int(r), "desc_en"].split()) for r in common])
    with pd.option_context("display.width", 250):
        print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"mean words of the references (en): {ref_words:.1f}")
    cats = index.loc[[int(r) for r in common], "category"]
    print("segments by category:", cats.value_counts().to_dict(), " rare:", int(cats.isin(RARE_CATEGORIES).sum()))
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "results" / "descriptions.csv", index=False)
    if args.paired:
        paired_bootstrap(args.paired, outputs, common, index)


def _metrics(desc: dict, rows: list[str], index) -> dict[str, float]:
    hyp = [desc[r]["en"] for r in rows]
    ref = [index.loc[int(r), "desc_en"] for r in rows]
    def rate(items):
        items = [x for x in items if x is not None]
        return float(np.mean(items)) if items else np.nan
    return {
        "chrF_en": sacrebleu.corpus_chrf(hyp, [ref]).score,
        "title_recall": rate(title_found(a, b) for a, b in zip(ref, hyp)),
        "language_acc": rate(language_mentioned(a, b) for a, b in zip(ref, hyp)),
        "year_recall": rate(year_scores(a, b)[0] for a, b in zip(ref, hyp)),
        "producer_recall": rate(producer_scores(a, b)[0] for a, b in zip(ref, hyp)),
    }


def paired_bootstrap(pair, outputs, common, index, n: int = 500, seed: int = 0) -> None:
    """95 % interval of the difference B - A of each metric, resampling videos."""
    a, b = pair
    by_video: dict[str, list[str]] = defaultdict(list)
    for r in common:
        by_video[str(index.loc[int(r), "file_id"])].append(r)
    videos = sorted(by_video)
    rng = np.random.default_rng(seed)
    diffs = defaultdict(list)
    for _ in range(n):
        rows = [r for i in rng.integers(0, len(videos), len(videos)) for r in by_video[videos[i]]]
        ma, mb = _metrics(outputs[a], rows, index), _metrics(outputs[b], rows, index)
        for k in ma:
            diffs[k].append(mb[k] - ma[k])
    print(f"\npaired bootstrap over {len(videos)} videos, {b} minus {a}:")
    for k, d in diffs.items():
        d = np.array(d)
        print(f"  {k:16s} 95% CI [{np.nanquantile(d, 0.025):+.3f}, {np.nanquantile(d, 0.975):+.3f}]   "
              f"P(B > A) {np.mean(d > 0):.3f}")


if __name__ == "__main__":
    main()
