"""Baselines for segment boundary detection, evaluated by 5-fold
cross-validation over videos.

Each baseline has one or two hyperparameters. For every fold, they are chosen
to maximize the micro F1 on the four training folds, then the method is
scored on the held-out fold. Counts are summed over the held-out folds.

Also reports how well the archivists' boundaries align with visual cuts
(distance to the nearest histogram peak), globally and per video, to detect
files whose index is shifted in time.

Prints and saves aggregate numbers only.

Usage:
    python scripts/eval_baselines.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --frames outputs/frames --out outputs/results [--seed S]
With --seed S, the videos are split into folds with seed S (the splits of the
classifiers are seeds 0 to 4) and the table is written to baselines_seed<S>.csv;
without it, seed 0 and baselines.csv.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from nicollier.cuts import dark_run_boundaries, histogram_distance, peak_times, uniform_boundaries
from nicollier.dataset import load_dataset, make_folds
from nicollier.metrics import Counts, evaluate_boundaries

TOLERANCES = (1.0, 2.0, 5.0)


def cross_validate(name, grid, predict, videos, folds, tol):
    """``predict(file_id, params) -> boundaries``. Returns summed test counts and chosen params."""
    cache = {}
    for file_id in videos:
        for params in grid:
            pred = predict(file_id, params)
            cache[file_id, params] = evaluate_boundaries(pred, videos[file_id].reference, tol=tol)
    total, chosen = Counts(0, 0, 0), []
    for k in sorted(set(folds.values())):
        train = [f for f in videos if folds[f] != k]
        test = [f for f in videos if folds[f] == k]
        best = max(grid, key=lambda p: sum((cache[f, p] for f in train), Counts(0, 0, 0)).f1)
        chosen.append(best)
        total = total + sum((cache[f, best] for f in test), Counts(0, 0, 0))
    return {"method": name, "tol": tol, **total.as_dict(), "params": chosen}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=None, help="CV split seed; writes baselines_seed<S>.csv")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    videos = load_dataset(args.labels, args.meta)
    videos = {f: v for f, v in videos.items() if (args.frames / f"{f}_feats.npz").exists()}
    folds = make_folds(list(videos), seed=0 if args.seed is None else args.seed)
    n_req = sum(len(v.reference.required) for v in videos.values())
    print(f"videos with features: {len(videos)}   required boundaries: {n_req}")

    feats = {}
    for f in videos:
        z = np.load(args.frames / f"{f}_feats.npz")
        feats[f] = {
            "times": z["times"].astype(np.float64),
            "dist": histogram_distance(z["hist"]),
            "luma": z["luma_mean"].astype(np.float32),
        }

    # ---- alignment of the index with visual cuts -------------------------
    print("\n== Distance from each required boundary to the nearest visual cut (hist peak >= 0.15) ==")
    rows = []
    for f, v in videos.items():
        cuts = peak_times(feats[f]["times"], feats[f]["dist"], 0.15)
        for b in v.reference.required:
            if len(cuts):
                j = np.argmin(np.abs(cuts - b))
                rows.append({"file_id": f, "signed": cuts[j] - b})
    align = pd.DataFrame(rows)
    a = align["signed"].abs()
    for t in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        print(f"  within {t:4.2f} s: {100 * (a <= t).mean():5.1f} %")
    per_file = align.groupby("file_id")["signed"].agg(["median", "count"])
    near = align[a <= 5.0].groupby("file_id")["signed"].median()
    shifted = near[near.abs() > 0.5]
    print(f"  files with |median signed offset| > 0.5 s (among cuts within 5 s): {len(shifted)}")
    for f, off in shifted.sort_values().items():
        print(f"    file {f}: median offset {off:+.2f} s over {int(per_file.loc[f, 'count'])} boundaries")
    align.to_csv(args.out / "alignment.csv", index=False)

    # ---- baselines -------------------------------------------------------
    hist_grid = [(t,) for t in np.round(np.concatenate([np.arange(0.10, 0.95, 0.05), [0.95, 0.97, 0.99]]), 2)]
    dark_grid = list(itertools.product([16.0, 24.0, 32.0], [0.1, 0.3, 1.0]))
    unif_grid = [(p,) for p in (10.0, 30.0, 60.0, 120.0, 300.0, 600.0)]

    def hist_pred(f, p):
        return peak_times(feats[f]["times"], feats[f]["dist"], p[0])

    def dark_pred(f, p):
        return dark_run_boundaries(feats[f]["times"], feats[f]["luma"], level=p[0], min_length=p[1])

    def union_pred(f, p):
        return np.union1d(hist_pred(f, (p[0],)), dark_pred(f, (24.0, p[1])))

    union_grid = list(itertools.product([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99], [0.1, 0.3, 1.0]))

    results = []
    for tol in TOLERANCES:
        results.append(
            cross_validate(
                "B0 uniform", unif_grid, lambda f, p: uniform_boundaries(videos[f].duration, p[0]), videos, folds, tol
            )
        )
        results.append(cross_validate("B1 histogram cuts", hist_grid, hist_pred, videos, folds, tol))
        results.append(cross_validate("B2 dark frames", dark_grid, dark_pred, videos, folds, tol))
        results.append(cross_validate("B1+B2 union", union_grid, union_pred, videos, folds, tol))
    table = pd.DataFrame(results)
    pd.set_option("display.width", 200)
    print("\n== Cross-validated boundary detection (micro over held-out folds) ==")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    table.to_csv(args.out / ("baselines.csv" if args.seed is None else f"baselines_seed{args.seed}.csv"), index=False)

    # ---- candidate recall: ceiling for a classifier on top of cuts -------
    print("\n== Candidate recall (share of required boundaries with a candidate within tol) ==")
    total_minutes = sum(v.duration for v in videos.values()) / 60
    for thr in (0.1, 0.15, 0.2, 0.3, 0.5):
        cands = {f: np.union1d(hist_pred(f, (thr,)), dark_pred(f, (24.0, 0.1))) for f in videos}
        n_c = sum(len(c) for c in cands.values())
        line = f"  hist >= {thr:.2f} + dark: {n_c / total_minutes:6.1f} candidates/min"
        for tol in TOLERANCES:
            c = sum((evaluate_boundaries(cands[f], videos[f].reference, tol=tol) for f in videos), Counts(0, 0, 0))
            line += f"   recall@{tol:.0f}s={c.recall:.3f}"
        print(line)


if __name__ == "__main__":
    main()
