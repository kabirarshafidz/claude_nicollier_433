"""Two-stage (stacked) boundary classifier.

Stage 1 is the GB model of train_boundaries.py (kind GB, without temporal
features; the final boundary classifier is GB-bag). Stage 2 is a second GB
model that sees, for each candidate, the stage-1 scores of the candidates
around it (nicollier.boundary_context), with or without the original
features.

Nesting (no score of a held-out video is used to fit anything):
  outer fold k: stage-1 out-of-fold scores on the training videos (inner
  4-fold CV) are the stage-2 training inputs; stage-2 inner out-of-fold
  scores choose the threshold and the gap; stage 1 refit on all training
  videos scores the test videos, then stage 2 refit on all training videos.

Usage:
    python scripts/train_boundaries_context.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs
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
from train_boundaries import (  # noqa: E402
    boundary_types,
    evaluate_scores,
    make_model,
    paired_bootstrap,
    run_method,
)

from nicollier.boundary_context import context_table  # noqa: E402
from nicollier.boundary_features import feature_groups  # noqa: E402
from nicollier.dataset import load_dataset, make_folds  # noqa: E402

FINAL_DROP_GROUPS = ("temp",)


def _fit_predict(table, X, y, fit_mask, pred_mask, kind="GB"):
    model = make_model(kind).fit(X[fit_mask], y[fit_mask])
    return model, model.predict_proba(X[pred_mask])[:, 1]


def stacked_fold_scores(table, columns, videos, folds, use_original=True):
    """Fold scores of the two-stage model (see the module docstring)."""
    y = table["label"].to_numpy()
    labelled = y >= 0
    files = np.array(list(videos))
    X1 = table[columns]
    fold_scores = {}
    for k in sorted(set(folds.values())):
        train_files = [f for f in files if folds[f] != k]
        test_files = [f for f in files if folds[f] == k]
        is_train = table["file_id"].isin(train_files).to_numpy()
        is_test = table["file_id"].isin(test_files).to_numpy()
        inner = make_folds(train_files, k=4, seed=k + 1)
        inner_fold = table["file_id"].map(inner).to_numpy()
        # stage 1: out-of-fold scores on the training videos, refit for the test videos
        s1 = np.zeros(len(table))
        for j in range(4):
            fit = is_train & (inner_fold != j) & labelled
            pred = is_train & (inner_fold == j)
            _, s1[pred] = _fit_predict(table, X1, y, fit, pred)
        _, s1[is_test] = _fit_predict(table, X1, y, is_train & labelled, is_test)
        # stage 2 inputs (context of the stage-1 scores, per video)
        ctx = context_table(table, s1, np.flatnonzero(is_train | is_test))
        X2 = ctx.reindex(table.index)
        if use_original:
            X2 = pd.concat([X1, X2], axis=1)
        s2_inner = np.zeros(len(table))
        for j in range(4):
            fit = is_train & (inner_fold != j) & labelled
            pred = is_train & (inner_fold == j)
            _, s2_inner[pred] = _fit_predict(table, X2, y, fit, pred)
        s2_test = np.zeros(len(table))
        _, s2_test[is_test] = _fit_predict(table, X2, y, is_train & labelled, is_test)
        fold_scores[k] = (train_files, test_files, s2_inner, s2_test)
        print(f"    fold {k} done", flush=True)
    return fold_scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    videos = load_dataset(args.labels, args.meta)
    table = pd.read_pickle(args.out / "cache" / "candidates.pkl")
    videos = {f: v for f, v in videos.items() if f in set(table["file_id"])}
    folds = make_folds(list(videos))
    columns = [c for c in table.columns if c not in ("file_id", "time", "label")]
    drop = {c for g in FINAL_DROP_GROUPS for c in feature_groups(columns).get(g, [])}
    final_cols = [c for c in columns if c not in drop]
    print(f"videos: {len(videos)}   candidates: {len(table)}   features: {len(final_cols)}", flush=True)

    results = [run_method("GB final (stage 1 only)", table, final_cols, "GB", videos, folds)]
    for use_original, name in ((False, "stacked: context of scores only"), (True, "stacked: context + features")):
        start = time.time()
        fs = stacked_fold_scores(table, final_cols, videos, folds, use_original)
        results.append(evaluate_scores(name, table, videos, fs, start))

    base = results[0]
    for r in results[1:]:
        p = paired_bootstrap(r["_per_video"], base["_per_video"])
        print(f"  P(F1@2s of '{r['method']}' > stage 1) over video resamples: {p:.3f}")
    best = max(results, key=lambda r: r["F1@2s"])
    print(f"\nRecall at 2 s by boundary type ({best['method']}):")
    print(boundary_types(videos, best["_predictions"]).to_string(float_format=lambda x: f"{x:.3f}"))
    res = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out / "results" / "boundaries_stacked.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + res.drop(columns="operating_points").to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
