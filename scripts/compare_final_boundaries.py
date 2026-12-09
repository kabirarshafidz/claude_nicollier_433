"""Paired comparison of two boundary models on the same CV splits.

For each fold seed, both models are evaluated with the nested protocol of
scripts/train_boundaries.py on the same 5-fold split; the paired bootstrap
over videos (2000 resamples) gives P(F1@2s of B > F1@2s of A).

Default: A = GB-slow on the base features (final model of 27.11),
B = GB-bag on the base features + the zero-shot judge (final model of 28.11).

Usage:
    python scripts/compare_final_boundaries.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs --seed 0
Prints and saves aggregate numbers only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_feature_sets import BASE  # noqa: E402
from train_boundaries import paired_bootstrap, run_method  # noqa: E402

from nicollier.boundary_features import feature_groups  # noqa: E402
from nicollier.dataset import load_dataset, make_folds  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--a", nargs=2, default=["GB-slow", ""], metavar=("KIND", "EXTRA"))
    parser.add_argument("--b", nargs=2, default=["GB-bag", "judge"], metavar=("KIND", "EXTRA"))
    args = parser.parse_args()
    videos = load_dataset(args.labels, args.meta)
    table = pd.read_pickle(args.out / "cache" / "candidates.pkl")
    videos = {f: v for f, v in videos.items() if f in set(table["file_id"])}
    folds = make_folds(list(videos), k=5, seed=args.seed)
    groups = feature_groups([c for c in table.columns if c not in ("file_id", "time", "label")])
    results = {}
    for name, (kind, extra) in (("A", args.a), ("B", args.b)):
        used = BASE + tuple(g for g in extra.split("+") if g)
        cols = [c for g in used for c in groups[g]]
        results[name] = run_method(
            f"{name}: {kind} {'+'.join(used[len(BASE):]) or 'base'} [seed {args.seed}]",
            table,
            cols,
            kind,
            videos,
            folds,
        )
    p = paired_bootstrap(results["B"]["_per_video"], results["A"]["_per_video"])
    a, b = results["A"]["F1@2s"], results["B"]["F1@2s"]
    print(f"seed {args.seed}: F1@2s A {a:.3f}  B {b:.3f}  delta {b - a:+.3f}  P(B > A) over video resamples {p:.3f}")
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "seed": args.seed,
                "A": " ".join(args.a).strip(),
                "B": " ".join(args.b).strip(),
                "F1@2s_A": a,
                "F1@2s_B": b,
                "P_B_better": p,
            }
        ]
    ).to_csv(args.out / "results" / f"boundaries_paired_seed{args.seed}.csv", index=False)


if __name__ == "__main__":
    main()
