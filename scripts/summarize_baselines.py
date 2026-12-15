"""Summary of the boundary baselines over CV seeds.

Reads the result files written by `eval_baselines.py --seed <s>`
(baselines_seed<s>.csv: B0, B1, B2 and their union, one row per tolerance) and by
`train_boundaries.py --baselines-only --seed <s>` (boundary_baselines_seed<s>.csv:
B3 and B4), and reports, for each baseline, the number of seeds and the mean and
sample standard deviation over the seeds of the F1 at 1, 2 and 5 s and of the
precision and recall at 2 s (the metrics of summarize_models.py).

Usage:
    python scripts/summarize_baselines.py --results-dir outputs/results \
        [--seeds 0 1 2 3 4] [--out outputs/results/baselines_seeds.csv]
Prints and saves aggregate numbers only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

METRICS = ("F1@1s", "F1@2s", "F1@5s", "P@2s", "R@2s")
TOLERANCES = (1.0, 2.0, 5.0)


def frame_baselines(table: pd.DataFrame) -> pd.DataFrame:
    """One row per method from the table of eval_baselines.py, which has one row per method and tolerance."""
    missing = [c for c in ("method", "tol", "precision", "recall", "f1") if c not in table.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    rows = []
    for method, group in table.groupby("method", sort=False):
        by_tol = group.set_index("tol")
        if by_tol.index.duplicated().any():
            raise ValueError(f"{method}: several rows for the same tolerance")
        absent = [t for t in TOLERANCES if t not in by_tol.index]
        if absent:
            raise ValueError(f"{method}: no row for tolerance {absent}")
        rows.append(
            {
                "method": method,
                "F1@1s": by_tol.loc[1.0, "f1"],
                "F1@2s": by_tol.loc[2.0, "f1"],
                "F1@5s": by_tol.loc[5.0, "f1"],
                "P@2s": by_tol.loc[2.0, "precision"],
                "R@2s": by_tol.loc[2.0, "recall"],
            }
        )
    return pd.DataFrame(rows)


def load_seed(results_dir: Path, seed: int) -> pd.DataFrame:
    """All baselines of one CV seed: one row per method with the seed and the metrics of METRICS."""
    frames = frame_baselines(pd.read_csv(results_dir / f"baselines_seed{seed}.csv"))
    candidates = pd.read_csv(results_dir / f"boundary_baselines_seed{seed}.csv")
    missing = [c for c in ("method",) + METRICS if c not in candidates.columns]
    if missing:
        raise ValueError(f"missing columns in boundary_baselines_seed{seed}.csv: {missing}")
    table = pd.concat([frames, candidates[["method", *METRICS]]], ignore_index=True)
    table.insert(1, "seed", seed)
    return table


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """One row per method, in order of first appearance: number of seeds, mean and sample std of each metric."""
    missing = [c for c in ("method", "seed") + METRICS if c not in results.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    duplicated = results.duplicated(subset=["method", "seed"], keep=False)
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} rows share the same (method, seed)")
    grouped = results.groupby("method", sort=False)
    out = grouped["seed"].count().rename("n_seeds").to_frame()
    for m in METRICS:
        out[f"{m}_mean"] = grouped[m].mean()
        out[f"{m}_std"] = grouped[m].std(ddof=1)
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mean and standard deviation of the boundary baselines over seeds.")
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    results = pd.concat([load_seed(args.results_dir, s) for s in args.seeds], ignore_index=True)
    summary = summarize(results)
    out = args.out if args.out is not None else args.results_dir / "baselines_seeds.csv"
    summary.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
