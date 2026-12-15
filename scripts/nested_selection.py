"""Nested selection of the boundary classifier on the final feature set (base groups + zero-shot judge).

`tune_boundaries.py` chose the base configuration (GB-slow) on an older feature set and one CV split;
GB-bag, the mean of five GB-slow models with different seeds, each drawing half of the features at
every split, became the final classifier after a comparison on the five CV splits. Here the choice is
redone on the final features, inside the training videos only: in each outer fold, every candidate
classifier is scored by inner 4-fold cross-validation on the training videos (F1 at 2 s of the best
operating point), and the candidate with the highest inner F1 is the one whose held-out scores are
used for that fold. The F1 of this nested selection estimates the whole procedure, choice included;
each candidate is also evaluated as a fixed choice on the same outer folds.

Same data, folds and feature columns as `compare_feature_sets.py --mode base --extra judge`.

Usage:
    python scripts/nested_selection.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs [--extra judge] [--seed 0]
Writes <out>/results/nested_selection_seed<seed>.csv. Prints and saves aggregate numbers only.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_feature_sets import BASE  # noqa: E402
from train_boundaries import evaluate_scores, make_model, paired_bootstrap, search_operating_point  # noqa: E402
from tune_boundaries import inner_and_test_scores  # noqa: E402

from nicollier.boundary_features import feature_groups  # noqa: E402
from nicollier.dataset import load_dataset, make_folds  # noqa: E402

CANDIDATES = ("LR", "GB", "GB-deep", "GB-slow", "GB-bag")
NESTED = "nested selection"
REFERENCE = "GB-bag"
COLUMNS = ["method", "seed", "F1@1s", "F1@2s", "F1@5s", "P@2s", "R@2s", "times_chosen", "chosen"]


def candidate_model(name: str):
    """Unfitted classifier of a candidate: GB-deep is the "deep" configuration of tune_boundaries.GRID."""
    if name == "GB-deep":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=600,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=0,
        )
    return make_model(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--extra", nargs="*", default=["judge"], help="groups added to the base set")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    videos = load_dataset(args.labels, args.meta)
    table = pd.read_pickle(args.out / "cache" / "candidates.pkl")
    videos = {f: v for f, v in videos.items() if f in set(table["file_id"])}
    folds = make_folds(list(videos), k=5, seed=args.seed)
    groups = feature_groups([c for c in table.columns if c not in ("file_id", "time", "label")])
    used = BASE + tuple(args.extra)
    columns = [c for g in used for c in groups.get(g, [])]
    y = table["label"].to_numpy()
    labelled = y >= 0
    files = np.array(list(videos))
    print(
        f"seed {args.seed}   videos: {len(videos)}   candidates: {len(table)}   features: {len(columns)}"
        f"   groups: {' + '.join(used)}",
        flush=True,
    )

    start = time.time()
    fold_scores = {name: {} for name in CANDIDATES}
    nested, chosen = {}, []
    for k in sorted(set(folds.values())):
        train_files = [f for f in files if folds[f] != k]
        test_files = [f for f in files if folds[f] == k]
        inner_f1 = {}
        for name in CANDIDATES:
            s_inner, s_test = inner_and_test_scores(
                table, columns, y, labelled, train_files, test_files, k, lambda n=name: candidate_model(n)
            )
            fold_scores[name][k] = (train_files, test_files, s_inner, s_test)
            inner_f1[name] = search_operating_point(table, s_inner, videos, train_files)[2]
        best = max(CANDIDATES, key=lambda n: inner_f1[n])  # first maximum in CANDIDATES order on ties
        chosen.append(best)
        nested[k] = fold_scores[best][k]
        f1s = "  ".join(f"{n}={inner_f1[n]:.3f}" for n in CANDIDATES)
        print(f"  fold {k}: inner F1@2s  {f1s}  -> chosen {best}  ({time.time() - start:.0f} s)", flush=True)

    results = {name: evaluate_scores(name, table, videos, fold_scores[name], start) for name in CANDIDATES}
    results[NESTED] = evaluate_scores(NESTED, table, videos, nested, start)
    p = paired_bootstrap(results[NESTED]["_per_video"], results[REFERENCE]["_per_video"])
    print(f"choices over the outer folds: {', '.join(chosen)}")
    print(f"P(F1@2s of {NESTED} > fixed {REFERENCE}) over video resamples: {p:.3f}")

    rows = []
    for name, r in results.items():
        is_nested = name == NESTED
        rows.append(
            {
                "method": name,
                "seed": args.seed,
                **{m: r[m] for m in ("F1@1s", "F1@2s", "F1@5s", "P@2s", "R@2s")},
                "times_chosen": np.nan if is_nested else chosen.count(name),
                "chosen": ",".join(chosen) if is_nested else "",
            }
        )
    res = pd.DataFrame(rows, columns=COLUMNS)
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    path = args.out / "results" / f"nested_selection_seed{args.seed}.csv"
    res.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
