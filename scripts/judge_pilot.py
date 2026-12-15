"""Pilot of the zero-shot boundary judge, before scoring all candidates.

``select``: out-of-fold scores of GB-slow, the boundary classifier at the time of the
pilot (the final one is GB-bag), on the base features (5 folds by video, CV seed 0);
in the videos of one fold (``--fold``, default 1), keep the candidates whose score is
in the top ``--top`` fraction (default 0.15, where the decisions are made).
Writes the row indices and the out-of-fold scores to ``<out>/boundary_judge_pilot/``.

``analyze``: on those candidates, does the judge add information to the
classifier? ROC AUC and average precision of the classifier alone, the judge
alone, and a logistic regression on both (leave-one-video-out). Aggregates only.

Usage:
    python scripts/judge_pilot.py select --labels ... --meta ... --out outputs
    python scripts/judge_pilot.py analyze --out outputs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_boundaries import make_model  # noqa: E402

from nicollier.boundary_features import feature_groups  # noqa: E402
from nicollier.dataset import load_dataset, make_folds  # noqa: E402

BASE = ("cut", "color", "sem", "concept", "audio", "speaker", "topic", "caption")


def select(args) -> None:
    videos = load_dataset(args.labels, args.meta)
    table = pd.read_pickle(args.out / "cache" / "candidates.pkl")
    files = [f for f in videos if f in set(table["file_id"])]
    folds = make_folds(files, k=5, seed=0)
    groups = feature_groups([c for c in table.columns if c not in ("file_id", "time", "label")])
    cols = [c for g in BASE for c in groups[g]]
    y = table["label"].to_numpy()
    oof = np.zeros(len(table))
    fold_of = table["file_id"].map(folds).to_numpy()
    for k in range(5):
        fit = (fold_of != k) & (y >= 0)
        model = make_model("GB-slow").fit(table.loc[fit, cols], y[fit])
        oof[fold_of == k] = model.predict_proba(table.loc[fold_of == k, cols])[:, 1]
    pilot = np.flatnonzero(fold_of == args.fold)
    keep = pilot[oof[pilot] >= np.quantile(oof[pilot], 1 - args.top)]
    dest = args.out / "boundary_judge_pilot"
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / "rows.npy", keep)
    np.save(dest / "oof.npy", oof)
    lab = y[keep]
    print(
        f"pilot: {fold_of[pilot].size} candidates in {len(set(table['file_id'].iloc[pilot]))} videos, kept {len(keep)} "
        f"(positives {(lab == 1).sum()} of {(y[pilot] == 1).sum()}, excluded {(lab == -1).sum()})"
    )


def analyze(args) -> None:
    dest = args.out / "boundary_judge_pilot"
    table = pd.read_pickle(args.out / "cache" / "candidates.pkl")[["file_id", "time", "label"]]
    rows, oof = np.load(dest / "rows.npy"), np.load(dest / "oof.npy")
    sub = table.iloc[rows].copy()
    sub["gb"] = oof[rows]
    judged = []
    for f, g in sub.groupby("file_id"):
        p = dest / f"{f}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        score = dict(zip(np.round(d["times"], 4), d["logodds"]))
        judged.append(g.assign(judge=[score.get(round(t, 4), np.nan) for t in g["time"]]))
    sub = pd.concat(judged).dropna(subset=["judge"])
    sub = sub[sub["label"] >= 0]
    y = sub["label"].to_numpy()
    gb_logit = np.log(np.clip(sub["gb"], 1e-6, 1 - 1e-6) / np.clip(1 - sub["gb"], 1e-6, 1))
    X = np.column_stack([gb_logit, sub["judge"]])
    both = np.zeros(len(sub))
    for f in sub["file_id"].unique():
        test = (sub["file_id"] == f).to_numpy()
        both[test] = LogisticRegression().fit(X[~test], y[~test]).predict_proba(X[test])[:, 1]
    print(f"judged {len(sub)} candidates in {sub['file_id'].nunique()} videos, positives {int(y.sum())}")
    for name, s in (
        ("classifier (OOF)", sub["gb"]),
        ("judge alone", sub["judge"]),
        ("both (LR, leave-video-out)", both),
    ):
        print(f"  {name:28s} AUC {roc_auc_score(y, s):.3f}   AP {average_precision_score(y, s):.3f}")
    print(
        f"  judge log-odds: mean on positives {sub['judge'][y == 1].mean():+.2f}, negatives {sub['judge'][y == 0].mean():+.2f}"
    )
    # fixed mixtures (no fitting): does any weight on the judge help the classifier's ranking?
    z = (sub["judge"] - sub["judge"].mean()) / sub["judge"].std()
    zg = (gb_logit - gb_logit.mean()) / gb_logit.std()
    for w in (0.0, 0.1, 0.2, 0.35, 0.5):
        s = zg + w * z
        print(
            f"  classifier + {w:.2f} x judge (standardized)  AUC {roc_auc_score(y, s):.3f}   AP {average_precision_score(y, s):.3f}"
        )
    # where the classifier hesitates (middle third of its scores), does the judge separate?
    q1, q2 = np.quantile(sub["gb"], [1 / 3, 2 / 3])
    mid = ((sub["gb"] >= q1) & (sub["gb"] <= q2)).to_numpy()
    if 0 < y[mid].sum() < mid.sum():
        print(
            f"  middle third ({mid.sum()} candidates, {int(y[mid].sum())} positives): classifier AUC "
            f"{roc_auc_score(y[mid], sub['gb'][mid]):.3f}, judge AUC {roc_auc_score(y[mid], sub['judge'][mid]):.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["select", "analyze"])
    parser.add_argument("--labels")
    parser.add_argument("--meta")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--top", type=float, default=0.15)
    args = parser.parse_args()
    select(args) if args.mode == "select" else analyze(args)


if __name__ == "__main__":
    main()
