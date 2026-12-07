"""Training, validation and test F1 of one boundary classifier.

Same protocol as `train_boundaries.run_method`: outer 5-fold cross-validation by
video; inside each outer training set, an inner 4-fold cross-validation gives
out-of-fold scores used to choose the operating point (threshold and minimum
gap); the model refit on the whole outer training set scores the held-out
videos. With the operating point of each outer fold, three sets are scored and
their counts are summed over the outer folds (micro F1):
  train       the refit model applied to its own training videos (all their candidates);
  validation  the inner out-of-fold scores of the training videos;
  test        the refit model applied to the held-out videos (the number reported by
              `compare_feature_sets.py --mode base` for the same kind, groups and seed).
Each video is a training video in 4 of the 5 outer folds, so it is counted 4 times
in train and validation, and once in test.

Usage:
    python scripts/train_vs_validation.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs [--kind GB-bag] [--extra judge] [--seed 0]
Writes <out>/results/train_vs_validation_<kind>_seed<seed>.csv (rows train, validation, test).
Prints and saves aggregate numbers only.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_feature_sets import BASE  # noqa: E402
from train_boundaries import EVAL_TOLS, choose_operating_point, make_model, predict_boundaries  # noqa: E402

from nicollier.boundary_features import feature_groups  # noqa: E402
from nicollier.dataset import load_dataset, make_folds  # noqa: E402
from nicollier.metrics import Counts, evaluate_boundaries  # noqa: E402

SPLITS = ("train", "validation", "test")
COLUMNS = ("kind", "features", "seed", "split", "F1@1s", "F1@2s", "F1@5s", "P@2s", "R@2s")


def count_boundaries(table: pd.DataFrame, scores: np.ndarray, videos, files, threshold: float, gap: float) -> dict:
    """Counts per evaluation tolerance, summed over ``files``, of the boundaries predicted from ``scores``."""
    totals = {tol: Counts(0, 0, 0) for tol in EVAL_TOLS}
    times = table["time"].to_numpy()
    for f in files:
        rows = np.flatnonzero((table["file_id"] == f).to_numpy())
        pred = predict_boundaries(times[rows], scores[rows], threshold, gap)
        for tol in EVAL_TOLS:
            totals[tol] = totals[tol] + evaluate_boundaries(pred, videos[f].reference, tol=tol)
    return totals


def train_validation_test(table: pd.DataFrame, columns: list[str], kind: str, videos, folds: dict) -> tuple[dict, list]:
    """Counts per split and tolerance, summed over the outer folds, and the (fold, threshold, gap) of each fold.

    The loops are those of ``train_boundaries.run_method``, so the test counts are identical to it."""
    train_rows = table["label"].to_numpy() >= 0
    y = table["label"].to_numpy()
    files = np.array(list(videos))
    totals = {split: {tol: Counts(0, 0, 0) for tol in EVAL_TOLS} for split in SPLITS}
    chosen = []
    for k in sorted(set(folds.values())):
        train_files = [f for f in files if folds[f] != k]
        test_files = [f for f in files if folds[f] == k]
        inner = make_folds(train_files, k=4, seed=k + 1)
        scores_inner = np.zeros(len(table))
        for j in range(4):
            fit_files = [f for f in train_files if inner[f] != j]
            pred_files = [f for f in train_files if inner[f] == j]
            fit = table["file_id"].isin(fit_files).to_numpy() & train_rows
            pred = table["file_id"].isin(pred_files).to_numpy()
            model = make_model(kind).fit(table.loc[fit, columns], y[fit])
            scores_inner[pred] = model.predict_proba(table.loc[pred, columns])[:, 1]
        fit = table["file_id"].isin(train_files).to_numpy() & train_rows
        model = make_model(kind).fit(table.loc[fit, columns], y[fit])
        scores_refit = np.zeros(len(table))
        for scored_files in (test_files, train_files):
            rows = table["file_id"].isin(scored_files).to_numpy()
            scores_refit[rows] = model.predict_proba(table.loc[rows, columns])[:, 1]
        thr, gap = choose_operating_point(table, scores_inner, videos, train_files)
        chosen.append((k, thr, gap))
        for split, scores, split_files in (
            ("train", scores_refit, train_files),
            ("validation", scores_inner, train_files),
            ("test", scores_refit, test_files),
        ):
            counts = count_boundaries(table, scores, videos, split_files, thr, gap)
            totals[split] = {tol: totals[split][tol] + counts[tol] for tol in EVAL_TOLS}
    return totals, chosen


def result_rows(totals: dict, kind: str, features: str, seed: int) -> pd.DataFrame:
    """One row per split, in the order of SPLITS."""
    rows = []
    for split in SPLITS:
        c = totals[split]
        rows.append(
            {
                "kind": kind,
                "features": features,
                "seed": seed,
                "split": split,
                "F1@1s": c[1.0].f1,
                "F1@2s": c[2.0].f1,
                "F1@5s": c[5.0].f1,
                "P@2s": c[2.0].precision,
                "R@2s": c[2.0].recall,
            }
        )
    return pd.DataFrame(rows, columns=list(COLUMNS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--kind", default="GB-bag")
    parser.add_argument("--extra", nargs="*", default=["judge"], help="groups added to the base set")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    start = time.time()
    videos = load_dataset(args.labels, args.meta)
    table = pd.read_pickle(args.out / "cache" / "candidates.pkl")
    videos = {f: v for f, v in videos.items() if f in set(table["file_id"])}
    folds = make_folds(list(videos), k=5, seed=args.seed)
    groups = feature_groups([c for c in table.columns if c not in ("file_id", "time", "label")])
    columns = [c for g in BASE + tuple(args.extra) for c in groups.get(g, [])]
    features = " + ".join(("base",) + tuple(args.extra))
    print(f"{args.kind}, {features}, seed {args.seed}: {len(videos)} videos, {len(columns)} features", flush=True)
    totals, chosen = train_validation_test(table, columns, args.kind, videos, folds)
    for k, thr, gap in chosen:
        print(f"  outer fold {k}: threshold {thr:.4f}, gap {gap:g} s", flush=True)
    res = result_rows(totals, args.kind, features, args.seed)
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out / "results" / f"train_vs_validation_{args.kind}_seed{args.seed}.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"done in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
