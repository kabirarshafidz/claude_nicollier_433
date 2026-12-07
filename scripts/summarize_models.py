"""Summary of the boundary model comparison over CV seeds.

Reads the result files written by `compare_feature_sets.py --mode base --kind <K>
--extra judge --seed <s>` (one row per file) and reports, for each classifier kind
and feature set, the number of seeds and the mean and sample standard deviation of
each metric over the seeds, best mean F1 at 2 s first. Older result files have no
`kind` column: the kind is then read from the file name.

Usage:
    python scripts/summarize_models.py --results-dir outputs/results \
        [--pattern "feature_sets_base_*+judge_seed*.csv"] [--out outputs/results/model_comparison.csv]
Prints and saves aggregate numbers only.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

METRICS = ("F1@1s", "F1@2s", "F1@5s", "P@2s", "R@2s")
PREFIX = "feature_sets_base_"
KEYS = ("kind", "features")


def kind_from_filename(name: str | Path) -> str:
    """Classifier kind in a result file name, e.g. "GB-bag" in feature_sets_base_GB-bag+judge_seed3.csv."""
    stem = Path(name).name
    if not stem.startswith(PREFIX):
        raise ValueError(f"not a base feature-set result file: {stem}")
    kind = re.split(r"[+_]", stem[len(PREFIX) :], maxsplit=1)[0]
    if not kind:
        raise ValueError(f"no classifier kind in file name: {stem}")
    return kind


def load_results(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Concatenate result files; add the kind from the file name when the column is missing."""
    paths = list(paths)
    if not paths:
        raise ValueError("no result files to load")
    tables = []
    for path in paths:
        table = pd.read_csv(path)
        if "kind" not in table.columns:
            position = table.columns.get_loc("features") + 1 if "features" in table.columns else 0
            table.insert(position, "kind", kind_from_filename(path))
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """One row per (kind, features): number of seeds, mean and sample std of each metric, best F1@2s first."""
    missing = [c for c in KEYS + ("seed",) + METRICS if c not in results.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    duplicated = results.duplicated(subset=list(KEYS) + ["seed"], keep=False)
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} rows share the same (kind, features, seed)")
    grouped = results.groupby(list(KEYS), sort=False)
    out = grouped["seed"].count().rename("n_seeds").to_frame()
    for m in METRICS:
        out[f"{m}_mean"] = grouped[m].mean()
        out[f"{m}_std"] = grouped[m].std(ddof=1)
    out = out.reset_index().sort_values("F1@2s_mean", ascending=False, kind="stable")
    return out.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--pattern", default="feature_sets_base_*+judge_seed*.csv")
    parser.add_argument("--out", type=Path, default=None, help="default: <results-dir>/model_comparison.csv")
    args = parser.parse_args()
    out_path = args.out or args.results_dir / "model_comparison.csv"
    paths = sorted(args.results_dir.glob(args.pattern))
    if not paths:
        parser.error(f"no file matches {args.pattern!r} in {args.results_dir}")
    summary = summarize(load_results(paths))
    print(f"{len(paths)} result files")
    pd.set_option("display.width", 250)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
