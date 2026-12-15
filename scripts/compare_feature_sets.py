"""Boundary classifier on chosen feature groups, evaluated on one 5-fold split of the videos.

This script evaluates the final boundary model (GB-bag on the base groups + the zero-shot judge) and
the comparisons made with it. Every feature set is evaluated with the nested protocol of
`train_boundaries.run_method` (outer 5-fold CV by video on the split of ``--seed``; threshold and
minimum gap chosen by an inner 4-fold CV on the training videos), with the classifier ``--kind``
(a kind of `train_boundaries.make_model`, default GB-slow). One split gives a noisy estimate: the
experiments run it for several seeds and report the mean over the seeds.

Modes (``--mode``):
  base     one feature set: the base groups (BASE: cut, color, sem, concept, audio, speaker, topic,
           caption) plus the groups given in ``--extra``;
  drop     that set, then that set without each of its groups in turn (leave-one-group-out ablation);
  forward  (default) the base groups, then + novelty, + novelty + face, + novelty + face + aevent
           (only the steps whose groups are in the candidate table); ``--extra`` only changes the
           file name in this mode.
``--gaps`` replaces the candidate minimum gaps of the operating-point search (train_boundaries.GAPS).

Writes one row per feature set (number of features, F1 at 1, 2 and 5 s, precision and recall at
2 s, recall at 2 s of the "same content category" and "cutaway <-> other" boundaries) to
  <out>/results/feature_sets_base_<kind>[+<extra>...]_seed<seed>.csv   (--mode base)
  <out>/results/feature_sets_drop[_<kind>+<extra>...]_seed<seed>.csv   (--mode drop)
  <out>/results/feature_sets[_<kind>+<extra>...]_seed<seed>.csv        (--mode forward)
where the part in brackets is present when ``--extra`` is given; with ``--gaps``,
`_gaps<g1>-<g2>...` is added before `_seed`.

Usage (the final model, as in slurm/reproduce.sbatch, step 3, which runs it for --seed 0 to 4):
    python scripts/compare_feature_sets.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs --mode base --kind GB-bag --extra judge --seed 0
Other calls: slurm/model_comparison.sbatch and slurm/class_weighting.sbatch (--mode base --extra judge;
kinds LR, GB, GB-slow, GB-bag and LR-bal, GB-bag-bal), slurm/ablation.sbatch (--mode drop).
All options: [--mode forward|base|drop] [--kind <kind>] [--extra <group> ...] [--seed <s>]
[--gaps <seconds> ...].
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
