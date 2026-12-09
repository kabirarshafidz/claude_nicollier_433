"""Forward comparison of the feature groups added for same-category
boundaries, with repeated cross-validation to reduce the variance of the
estimate (the 95 % bootstrap interval of one CV run is about +-0.09).

Each feature set is evaluated with the final classifier (GB-slow, no
temporal features) on 3 different 5-fold splits of the videos (seeds 0, 1,
2); we report the mean and the spread of F1 at 2 s over the splits.

Usage:
    python scripts/compare_feature_sets.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs [--seed 0]
Prints and saves aggregate numbers only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_boundaries  # noqa: E402
from train_boundaries import boundary_types, run_method  # noqa: E402

from nicollier.boundary_features import feature_groups  # noqa: E402
from nicollier.dataset import load_dataset, make_folds  # noqa: E402

BASE = ("cut", "color", "sem", "concept", "audio", "speaker", "topic", "caption")
STEPS = (
    ("base (round 3, no temporal)", ()),
    ("+ novelty", ("novelty",)),
    ("+ novelty + face", ("novelty", "face")),
    ("+ novelty + face + audio events", ("novelty", "face", "aevent")),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kind", default="GB-slow")
    parser.add_argument(
        "--mode",
        choices=["forward", "drop", "base"],
        default="forward",
        help="forward: add the new groups; drop: remove each base group in turn; base: base set only",
    )
    parser.add_argument("--extra", nargs="*", default=[], help="groups added to the base set in every run")
    parser.add_argument(
        "--gaps",
        nargs="*",
        type=float,
        default=None,
        help="candidate minimum gaps of the operating-point search (default: train_boundaries.GAPS)",
    )
    args = parser.parse_args()
    if args.gaps:
        train_boundaries.GAPS = tuple(args.gaps)
    videos = load_dataset(args.labels, args.meta)
    table = pd.read_pickle(args.out / "cache" / "candidates.pkl")
    videos = {f: v for f, v in videos.items() if f in set(table["file_id"])}
    folds = make_folds(list(videos), k=5, seed=args.seed)
    groups = feature_groups([c for c in table.columns if c not in ("file_id", "time", "label")])
    rows = []
    base = BASE + tuple(args.extra)
    if args.mode == "forward":
        sets = [(name, BASE + extra) for name, extra in STEPS if all(g in groups for g in extra)]
    elif args.mode == "base":
        sets = [(" + ".join(("base",) + tuple(args.extra)), base)]
    else:
        sets = [("base", base)] + [(f"base without {g}", tuple(x for x in base if x != g)) for g in base]
    for name, used in sets:
        cols = [c for g in used for c in groups.get(g, [])]
        r = run_method(f"{name} [seed {args.seed}]", table, cols, args.kind, videos, folds)
        types = boundary_types(videos, r["_predictions"])["recall@2s"].to_dict()
        rows.append(
            {
                "features": name,
                "kind": args.kind,
                "seed": args.seed,
                "n_features": len(cols),
                "F1@1s": r["F1@1s"],
                "F1@2s": r["F1@2s"],
                "F1@5s": r["F1@5s"],
                "P@2s": r["P@2s"],
                "R@2s": r["R@2s"],
                "recall_same_category": types.get("same content category"),
                "recall_cutaway_other": types.get("cutaway <-> other"),
            }
        )
    res = pd.DataFrame(rows)
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    suffix = {"forward": "", "drop": "_drop", "base": "_base"}[args.mode]
    if args.mode == "base" or args.extra:
        suffix += f"_{args.kind}" + "".join(f"+{g}" for g in args.extra)
    if args.gaps:
        suffix += "_gaps" + "-".join(f"{g:g}" for g in args.gaps)
    res.to_csv(args.out / "results" / f"feature_sets{suffix}_seed{args.seed}.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
