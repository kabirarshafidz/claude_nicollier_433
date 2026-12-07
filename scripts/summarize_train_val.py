"""Summary of training, validation and test F1 at 2 s over CV seeds.

Reads the result files written by `train_vs_validation.py` (rows train,
validation, test for one classifier kind and one seed) and reports, for each
kind and feature set, the number of seeds and the mean and sample standard
deviation over the seeds of the train, validation and test F1 at 2 s, and of the
gap train - test (computed per seed). Best mean test F1 first.

Usage:
    python scripts/summarize_train_val.py --results-dir outputs/results \
        [--pattern "train_vs_validation_*_seed*.csv"] [--out outputs/results/train_vs_validation.csv]
Prints and saves aggregate numbers only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd

SPLITS = ("train", "validation", "test")
KEYS = ["kind", "features"]
METRIC = "F1@2s"


def load_results(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Concatenate result files."""
    paths = list(paths)
    if not paths:
        raise ValueError("no result files to load")
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """One row per (kind, features): n_seeds, then mean and sample std of train, validation, test and gap."""
    missing = [c for c in KEYS + ["seed", "split", METRIC] if c not in results.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    unknown = sorted(set(results["split"]) - set(SPLITS))
    if unknown:
        raise ValueError(f"unknown splits: {unknown}")
    index = KEYS + ["seed", "split"]
    duplicated = results.duplicated(subset=index, keep=False)
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} rows share the same (kind, features, seed, split)")
    wide = results.set_index(index)[METRIC].unstack("split").reindex(columns=list(SPLITS))
    incomplete = wide.isna().any(axis=1)
    if incomplete.any():
        raise ValueError(f"{int(incomplete.sum())} (kind, features, seed) without a value for each of {SPLITS}")
    wide["gap"] = wide["train"] - wide["test"]
    grouped = wide.groupby(level=KEYS, sort=False)
    out = grouped["train"].count().rename("n_seeds").to_frame()
    for name in SPLITS + ("gap",):
        out[f"{name}_mean"] = grouped[name].mean()
        out[f"{name}_std"] = grouped[name].std(ddof=1)
    out = out.reset_index().sort_values(["test_mean", "kind"], ascending=[False, True], kind="stable")
    return out.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--pattern", default="train_vs_validation_*_seed*.csv")
    parser.add_argument("--out", type=Path, default=None, help="default: <results-dir>/train_vs_validation.csv")
    args = parser.parse_args()
    out_path = args.out or args.results_dir / "train_vs_validation.csv"
    paths = sorted(args.results_dir.glob(args.pattern))
    if not paths:
        parser.error(f"no file matches {args.pattern!r} in {args.results_dir}")
    summary = summarize(load_results(paths))
    print(f"{len(paths)} result files, F1 at 2 s")
    pd.set_option("display.width", 250)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
