"""Nested hyper-parameter selection and ensembling for the boundary classifier.

For every outer fold, each configuration of a small grid is scored by the
micro F1 (at 2 s) of its inner 4-fold out-of-fold predictions on the outer
training videos, at its best operating point; the winner is refit on all
outer training videos and applied to the held-out videos. The held-out
videos never influence the choice. Also compared: the average of the GB and
LR probabilities (same nesting).

Usage:
    python scripts/tune_boundaries.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs
Prints and saves aggregate numbers only.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_boundaries import (  # noqa: E402
    evaluate_scores,
    make_model,
    paired_bootstrap,
    run_method,
    search_operating_point,
)

from nicollier.boundary_features import feature_groups  # noqa: E402
from nicollier.dataset import load_dataset, make_folds  # noqa: E402

FINAL_DROP_GROUPS = ("temp",)
GRID = {
    "base": dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0),
    "slow": dict(learning_rate=0.03, max_iter=800, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0),
    "deep": dict(learning_rate=0.05, max_iter=600, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=1.0),
    "balanced": dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
                     class_weight="balanced"),
}


def gb(params):
    return HistGradientBoostingClassifier(random_state=0, **params)


def inner_and_test_scores(table, columns, y, labelled, train_files, test_files, k, factory):
    """Inner out-of-fold scores on the training videos and test scores of a refit model."""
    is_train = table["file_id"].isin(train_files).to_numpy()
    is_test = table["file_id"].isin(test_files).to_numpy()
    inner = table["file_id"].map(make_folds(train_files, k=4, seed=k + 1)).to_numpy()
    s_inner, s_test = np.zeros(len(table)), np.zeros(len(table))
    X = table[columns]
    for j in range(4):
        fit, pred = is_train & (inner != j) & labelled, is_train & (inner == j)
        s_inner[pred] = factory().fit(X[fit], y[fit]).predict_proba(X[pred])[:, 1]
    s_test[is_test] = factory().fit(X[is_train & labelled], y[is_train & labelled]).predict_proba(X[is_test])[:, 1]
    return s_inner, s_test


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
    cols = [c for c in columns if c not in drop]
    y = table["label"].to_numpy()
    labelled = y >= 0
    files = np.array(list(videos))
    print(f"videos: {len(videos)}   candidates: {len(table)}   features: {len(cols)}", flush=True)

    results = [run_method("GB final (fixed hyper-parameters)", table, cols, "GB", videos, folds)]
    start = time.time()
    tuned, ensemble, picks = {}, {}, []
    for k in sorted(set(folds.values())):
        train_files = [f for f in files if folds[f] != k]
        test_files = [f for f in files if folds[f] == k]
        best = None
        scores = {}
        for name, params in GRID.items():
            s_inner, s_test = inner_and_test_scores(table, cols, y, labelled, train_files, test_files, k,
                                                    lambda p=params: gb(p))
            scores[name] = (s_inner, s_test)
            _, _, f1 = search_operating_point(table, s_inner, videos, train_files)
            if best is None or f1 > best[0]:
                best = (f1, name)
        picks.append(best[1])
        tuned[k] = (train_files, test_files, *scores[best[1]])
        lr_inner, lr_test = inner_and_test_scores(table, cols, y, labelled, train_files, test_files, k,
                                                  lambda: make_model("LR"))
        g_inner, g_test = scores["base"]
        ensemble[k] = (train_files, test_files, (g_inner + lr_inner) / 2, (g_test + lr_test) / 2)
        print(f"    fold {k}: chosen {best[1]} (inner F1 {best[0]:.3f})", flush=True)
    results.append(evaluate_scores("GB nested tuning", table, videos, tuned, start))
    results.append(evaluate_scores("mean of GB and LR probabilities", table, videos, ensemble, start))
    print(f"configurations chosen: {dict(Counter(picks))}")
    for r in results[1:]:
        p = paired_bootstrap(r["_per_video"], results[0]["_per_video"])
        print(f"  P(F1@2s of '{r['method']}' > fixed GB) over video resamples: {p:.3f}")
    res = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out / "results" / "boundaries_tuned.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + res.drop(columns="operating_points").to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
