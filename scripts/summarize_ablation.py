"""Summary of the leave-one-group-out ablation of the final boundary model over CV seeds.

Reads the result files written by `compare_feature_sets.py --mode drop --kind GB-bag
--extra judge --seed <s>` (one row for the full model, "base", and one row per removed
feature group, "base without <group>"). For each seed, the effect of a group is
`delta = F1@2s(base without group) - F1@2s(base)` on the same CV split. Reports, per
group, the number of seeds, the mean F1 at 2 s without the group, the mean and sample
standard deviation of delta, and the number of seeds where removing the group lowers
the F1 (delta < 0). The most useful group (most negative mean delta) comes first.

Usage:
    python scripts/summarize_ablation.py --results-dir outputs/results \
        [--pattern "feature_sets_drop_GB-bag+judge_seed*.csv"] [--out outputs/results/ablation_summary.csv]
Prints and saves aggregate numbers only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd

FULL = "base"
DROP_PREFIX = "base without "
METRIC = "F1@2s"
COLUMNS = ["removed_group", "n_seeds", f"{METRIC}_mean", "delta_mean", "delta_std", "n_seeds_worse"]
ZERO = 1e-12


def removed_group(features: str) -> str | None:
    """Group removed in a feature-set name: "base without cut" -> "cut"; "base" (full model) -> None."""
    if features == FULL:
        return None
    if features.startswith(DROP_PREFIX) and features[len(DROP_PREFIX) :]:
        return features[len(DROP_PREFIX) :]
    raise ValueError(f"not an ablation feature set: {features!r}")


def load_results(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Concatenate the result files."""
    paths = list(paths)
    if not paths:
        raise ValueError("no result files to load")
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def ablation_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per removed group, with deltas to the full model paired by seed; most useful group first."""
    missing = [c for c in ("features", "seed", METRIC) if c not in results.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    duplicated = results.duplicated(subset=["features", "seed"], keep=False)
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} rows share the same (features, seed)")
    groups = results["features"].map(removed_group)
    is_full = groups.isna()
    full = results.loc[is_full].set_index("seed")[METRIC]
    no_full = sorted(set(results["seed"]) - set(full.index))
    if no_full:
        raise ValueError(f"no full-model ('{FULL}') row for seeds {no_full}")
    drops = results.loc[~is_full, ["seed", METRIC]].assign(removed_group=groups[~is_full])
    drops["delta"] = drops[METRIC] - drops["seed"].map(full)
    grouped = drops.groupby("removed_group")
    out = pd.DataFrame(
        {
            "n_seeds": grouped["seed"].count(),
            f"{METRIC}_mean": grouped[METRIC].mean(),
            "delta_mean": grouped["delta"].mean(),
            "delta_std": grouped["delta"].std(ddof=1),
            "n_seeds_worse": grouped["delta"].agg(lambda d: int((d < -ZERO).sum())),
        }
    ).reset_index()
    out = out.sort_values(["delta_mean", "removed_group"], kind="stable").reset_index(drop=True)
    return out[COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--pattern", default="feature_sets_drop_GB-bag+judge_seed*.csv")
    parser.add_argument("--out", type=Path, default=None, help="default: <results-dir>/ablation_summary.csv")
    args = parser.parse_args()
    out_path = args.out or args.results_dir / "ablation_summary.csv"
    paths = sorted(args.results_dir.glob(args.pattern))
    if not paths:
        parser.error(f"no file matches {args.pattern!r} in {args.results_dir}")
    results = load_results(paths)
    table = ablation_table(results)
    full = results.loc[results["features"] == FULL, METRIC]
    print(f"{len(paths)} result files, {len(results)} rows")
    print(f"full model: mean {METRIC} = {full.mean():.3f} over {len(full)} seeds")
    pd.set_option("display.width", 250)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
