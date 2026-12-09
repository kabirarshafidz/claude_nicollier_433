"""Comparison of reproduced result tables with reference ones.

For each result file (CSV of aggregate numbers), checks that the reproduced
table has the columns and rows of the reference one and the same values:
numeric columns within a tolerance (NaN on both sides counts as equal), any
other column as identical strings (a value missing on both sides counts as
equal: with pandas 3, a missing text value stays NaN, and NaN is never equal
to NaN). Columns added since the reference was written are allowed and listed.

Usage:
    python scripts/compare_results.py --reference <reference results folder> \
        --reproduced <reproduced results folder> [--files a.csv b.csv ...] [--tol 0.001]
Prints one line per file and `<k> of <n> files reproduced within <tol>`; exit code
0 if every file is the same, else 1. Prints aggregate numbers only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

SAME = "same"
DEFAULT_FILES = (
    "boundaries.csv",
    "baselines.csv",
    *(f"feature_sets_base_GB-bag+judge_seed{seed}.csv" for seed in range(5)),
    "categories.csv",
    "retrieval.csv",
    "end_to_end.csv",
    "descriptions.csv",
    "catalogue_descriptions.csv",
)
COLUMNS = ["file", "status", "max_abs_diff", "extra_columns"]


def _as_strings(column: pd.Series) -> list[str | None]:
    """Values as strings; a missing value becomes None, so it equals only another missing value."""
    return [None if pd.isna(v) else str(v) for v in column]


def _numeric_diff(reference: pd.Series, reproduced: pd.Series) -> float:
    """Largest absolute difference; NaN on both sides counts as equal, on one side as inf."""
    x, y = reference.to_numpy(dtype=float), reproduced.to_numpy(dtype=float)
    if not len(x):
        return 0.0
    equal = (x == y) | (np.isnan(x) & np.isnan(y))
    diff = np.where(equal, 0.0, np.abs(x - y))
    return float(np.nan_to_num(diff, nan=np.inf).max())


def compare_frames(reference: pd.DataFrame, reproduced: pd.DataFrame, tol: float = 1e-3) -> dict:
    """Status, largest numeric difference and extra columns of ``reproduced`` against ``reference``."""
    extra = ", ".join(str(c) for c in reproduced.columns if c not in reference.columns)
    missing = [str(c) for c in reference.columns if c not in reproduced.columns]
    if missing:
        return {"status": f"missing columns: {', '.join(missing)}", "max_abs_diff": np.nan, "extra_columns": extra}
    if len(reference) != len(reproduced):
        status = f"different rows ({len(reference)} vs {len(reproduced)})"
        return {"status": status, "max_abs_diff": np.nan, "extra_columns": extra}
    max_diff, strings_equal = 0.0, True
    for c in reference.columns:
        a, b = reference[c].reset_index(drop=True), reproduced[c].reset_index(drop=True)
        if is_numeric_dtype(a) and is_numeric_dtype(b):
            max_diff = max(max_diff, _numeric_diff(a, b))
        elif _as_strings(a) != _as_strings(b):
            strings_equal = False
    status = SAME if strings_equal and max_diff <= tol else "different"
    return {"status": status, "max_abs_diff": max_diff, "extra_columns": extra}


def compare_files(reference_dir: str | Path, reproduced_dir: str | Path, names, tol: float = 1e-3) -> pd.DataFrame:
    """One row per file name, in the given order: file, status, max_abs_diff, extra_columns."""
    rows = []
    for name in names:
        reference, reproduced = Path(reference_dir) / name, Path(reproduced_dir) / name
        if not reference.exists():
            rows.append({"file": name, "status": "missing reference file", "max_abs_diff": np.nan, "extra_columns": ""})
        elif not reproduced.exists():
            rows.append(
                {"file": name, "status": "missing reproduced file", "max_abs_diff": np.nan, "extra_columns": ""}
            )
        else:
            rows.append({"file": name, **compare_frames(pd.read_csv(reference), pd.read_csv(reproduced), tol=tol)})
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reproduced", required=True, type=Path)
    parser.add_argument("--files", nargs="+", default=list(DEFAULT_FILES))
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args(argv)
    out = compare_files(args.reference, args.reproduced, args.files, tol=args.tol)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    same = int((out["status"] == SAME).sum())
    print(f"{same} of {len(out)} files reproduced within {args.tol:g}")
    return 0 if same == len(out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
