"""Summary of the nested selection of the boundary classifier over CV seeds.

Reads the result files written by `nested_selection.py --seed <s>` (one row per candidate
classifier evaluated as a fixed choice, plus one row for the nested selection). Reports, per
method, the number of seeds, the mean and sample standard deviation of the F1 at 2 s, the
mean F1 at 1 s and 5 s, and the number of outer folds the candidate was chosen in, summed over
the seeds (NaN for the nested selection itself). The best mean F1 at 2 s comes first.

Usage:
    python scripts/summarize_nested.py --results-dir outputs/results \
        [--pattern "nested_selection_seed*.csv"] [--out outputs/results/nested_selection.csv]
Prints and saves aggregate numbers only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

NESTED = "nested selection"
METRIC = "F1@2s"
COLUMNS = ["method", "n_seeds", "F1@2s_mean", "F1@2s_std", "F1@1s_mean", "F1@5s_mean", "times_chosen"]


def load_results(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Concatenate the result files."""
    paths = list(paths)
    if not paths:
        raise ValueError("no result files to load")
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """One row per method over the seeds; best mean F1 at 2 s first, ties by method name."""
    missing = [c for c in ("method", "seed", "F1@1s", "F1@2s", "F1@5s", "times_chosen") if c not in results.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    duplicated = results.duplicated(subset=["method", "seed"], keep=False)
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} rows share the same (method, seed)")
    grouped = results.groupby("method")
    out = pd.DataFrame(
        {
            "n_seeds": grouped["seed"].count(),
            "F1@2s_mean": grouped["F1@2s"].mean(),
            "F1@2s_std": grouped["F1@2s"].std(ddof=1),
            "F1@1s_mean": grouped["F1@1s"].mean(),
            "F1@5s_mean": grouped["F1@5s"].mean(),
            "times_chosen": grouped["times_chosen"].sum(min_count=1),
        }
    ).reset_index()
    out.loc[out["method"] == NESTED, "times_chosen"] = np.nan
    out = out.sort_values(["F1@2s_mean", "method"], ascending=[False, True], kind="stable").reset_index(drop=True)
    return out[COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--pattern", default="nested_selection_seed*.csv")
    parser.add_argument("--out", type=Path, default=None, help="default: <results-dir>/nested_selection.csv")
    args = parser.parse_args()
    out_path = args.out or args.results_dir / "nested_selection.csv"
    paths = sorted(args.results_dir.glob(args.pattern))
    if not paths:
        parser.error(f"no file matches {args.pattern!r} in {args.results_dir}")
    results = load_results(paths)
    table = summarize(results)
    print(f"{len(paths)} result files, {len(results)} rows")
    pd.set_option("display.width", 250)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
