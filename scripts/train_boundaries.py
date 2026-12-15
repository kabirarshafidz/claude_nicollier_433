"""Learned segment boundary detection: candidates + classifier.

Protocol (no information from a held-out video is ever used):
  * outer 5-fold cross-validation over videos;
  * inside each outer training set, an inner 4-fold cross-validation gives
    out-of-fold probabilities used to choose the decision threshold and the
    minimum gap between two boundaries (non-maximum suppression);
  * the model is then refit on the whole outer training set and applied to
    the held-out videos.
Counts are summed over the held-out videos (micro precision / recall / F1).

Compared methods:
  B3  TransNetV2 peaks, threshold tuned like the classifiers
  B4  SigLIP semantic change over 15 s, unsupervised score, threshold tuned
  LR  logistic regression on all candidate features
  GB  gradient boosted trees on all candidate features (+ ablations)

Prints and saves aggregate numbers only.

Usage:
    python scripts/train_boundaries.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs [--ablation] [--rebuild [--features-only]]
    python scripts/train_boundaries.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs --baselines-only --seed S
The second form scores only B3 and B4, on the folds of CV seed S (the splits of
the classifiers are seeds 0 to 4), and writes results/boundary_baselines_seed<S>.csv.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nicollier.boundary_features import (
    candidate_features,
    feature_groups,
    generate_candidates,
    label_candidates,
    load_signals,
)
from nicollier.cuts import peak_times
from nicollier.ensemble import AveragedClassifier
from nicollier.dataset import load_dataset, make_folds
from nicollier.metrics import Counts, evaluate_boundaries

# Primary metric: F1 at 2 s (chosen before looking at classifier results);
# 1 s is strict, 5 s is the tolerance of the TRECVID story segmentation task.
TRAIN_TOL = 2.0
EVAL_TOLS = (1.0, 2.0, 5.0)
GAPS = (1.0, 3.0, 10.0)
LOG_COLUMNS = (
    "temp_shot_before",
    "temp_shot_after",
    "temp_time_from_start",
    "temp_time_to_end",
    "audio_silence_gap",
    "temp_cut_density_60s",
)


def build_table(args, videos) -> pd.DataFrame:
    cache = args.out / "cache" / "candidates.pkl"
    if cache.exists() and not args.rebuild:
        return pd.read_pickle(cache)
    texts = np.load(args.out / "text" / "siglip_texts.npz")
    prompts = (texts["prompt_emb"], texts["prompt_category"])
    tables = []
    for k, (f, v) in enumerate(videos.items(), 1):
        signals = load_signals(args.out, f, v.duration)
        cand = generate_candidates(signals)
        table = candidate_features(signals, cand, prompts)
        table["label"] = label_candidates(cand, v.reference, TRAIN_TOL)
        tables.append(table)
        if k % 20 == 0:
            print(f"  features: {k}/{len(videos)} videos", flush=True)
    table = pd.concat(tables, ignore_index=True)
    for c in LOG_COLUMNS:
        table[c] = np.log1p(table[c].clip(lower=0))
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_pickle(cache)
    return table


def _gb_slow(seed: int = 0, max_features: float = 1.0, class_weight=None):
    return HistGradientBoostingClassifier(
        max_iter=800,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
        max_features=max_features,
        random_state=seed,
        class_weight=class_weight,
    )


def make_model(kind: str):
    """LR, GB (default hyper-parameters) or GB-slow (the configuration chosen
    in 4 of the 5 outer folds by the nested tuning of scripts/tune_boundaries.py).
    GB-slow-mf: GB-slow with half of the features drawn at each split;
    GB-bag: mean of 5 GB-slow-mf with different seeds.
    LR-bal and GB-bag-bal: LR and GB-bag with class_weight="balanced" (class weighting check)."""
    if kind == "LR":
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)
        )
    if kind == "LR-bal":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"),
        )
    if kind == "GB-slow":
        return _gb_slow()
    if kind == "GB-slow-mf":
        return _gb_slow(max_features=0.5)
    if kind == "GB-bag":
        return AveragedClassifier([_gb_slow(seed=s, max_features=0.5) for s in range(5)])
    if kind == "GB-bag-bal":
        return AveragedClassifier([_gb_slow(seed=s, max_features=0.5, class_weight="balanced") for s in range(5)])
    if kind == "GB-bag10":
        return AveragedClassifier([_gb_slow(seed=s, max_features=0.5) for s in range(10)])
    return HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0
    )


def predict_boundaries(times: np.ndarray, scores: np.ndarray, threshold: float, gap: float) -> np.ndarray:
    return peak_times(times, scores, threshold, min_gap=gap)


def choose_operating_point(table: pd.DataFrame, scores: np.ndarray, videos, files) -> tuple[float, float]:
    """Threshold and gap maximizing the micro F1 (at TRAIN_TOL) over ``files``."""
    thr, gap, _ = search_operating_point(table, scores, videos, files)
    return thr, gap


def search_operating_point(table: pd.DataFrame, scores: np.ndarray, videos, files) -> tuple[float, float, float]:
    """(threshold, gap, micro F1 at TRAIN_TOL) of the best operating point over ``files``."""
    mask = table["file_id"].isin(files).to_numpy()
    levels = np.linspace(0.5, 0.9995, 60)
    thresholds = np.unique(np.quantile(scores[mask], levels))
    groups = {f: np.flatnonzero((table["file_id"] == f).to_numpy()) for f in files}
    best, best_f1 = (thresholds[0], GAPS[0]), -1.0
    for gap in GAPS:
        for thr in thresholds:
            total = Counts(0, 0, 0)
            for f, rows in groups.items():
                pred = predict_boundaries(table["time"].to_numpy()[rows], scores[rows], thr, gap)
                total = total + evaluate_boundaries(pred, videos[f].reference, tol=TRAIN_TOL)
            if total.f1 > best_f1:
                best, best_f1 = (float(thr), gap), total.f1
    return best[0], best[1], best_f1


def run_method(name, table, columns, kind, videos, folds, score_column=None):
    """Outer CV. ``kind`` is a kind of ``make_model`` (LR, LR-bal, GB, GB-slow, GB-slow-mf, GB-bag,
    GB-bag-bal, GB-bag10; any other name gives GB), or None for an unsupervised score column."""
    start = time.time()
    train_rows = table["label"].to_numpy() >= 0
    y = table["label"].to_numpy()
    files = np.array(list(videos))
    fold_scores = {}
    for k in sorted(set(folds.values())):
        train_files = [f for f in files if folds[f] != k]
        test_files = [f for f in files if folds[f] == k]
        if kind is None:
            scores_inner = table[score_column].fillna(0).to_numpy()
            scores_test = scores_inner
        else:
            inner = make_folds(train_files, k=4, seed=k + 1)
            scores_inner = np.zeros(len(table))
            for j in range(4):
                fit_files = [f for f in train_files if inner[f] != j]
                pred_files = [f for f in train_files if inner[f] == j]
                fit = table["file_id"].isin(fit_files).to_numpy() & train_rows
                pred = table["file_id"].isin(pred_files).to_numpy()
                model = make_model(kind).fit(table.loc[fit, columns], y[fit])
                scores_inner[pred] = model.predict_proba(table.loc[pred, columns])[:, 1]
            fit = table["file_id"].isin(train_files).to_numpy() & train_rows
            model = make_model(kind).fit(table.loc[fit, columns], y[fit])
            scores_test = np.zeros(len(table))
            test = table["file_id"].isin(test_files).to_numpy()
            scores_test[test] = model.predict_proba(table.loc[test, columns])[:, 1]
        fold_scores[k] = (train_files, test_files, scores_inner, scores_test)
    return evaluate_scores(name, table, videos, fold_scores, start)


def evaluate_scores(name, table, videos, fold_scores, start):
    """Operating point chosen on the inner scores of each outer training set,
    then boundaries of the held-out videos, summed over the outer folds.
    ``fold_scores`` maps a fold to (train_files, test_files, inner scores, test scores)."""
    totals = {tol: Counts(0, 0, 0) for tol in EVAL_TOLS}
    per_video: dict[str, Counts] = {}
    predictions: dict[str, np.ndarray] = {}
    chosen = []
    for k, (train_files, test_files, scores_inner, scores_test) in sorted(fold_scores.items()):
        thr, gap = choose_operating_point(table, scores_inner, videos, train_files)
        chosen.append((round(thr, 4), gap))
        for f in test_files:
            rows = np.flatnonzero((table["file_id"] == f).to_numpy())
            pred = predict_boundaries(table["time"].to_numpy()[rows], scores_test[rows], thr, gap)
            predictions[f] = pred
            for tol in EVAL_TOLS:
                c = evaluate_boundaries(pred, videos[f].reference, tol=tol)
                totals[tol] = totals[tol] + c
                if tol == 2.0:
                    per_video[f] = c
    out = {"method": name}
    for tol in EVAL_TOLS:
        c = totals[tol]
        out.update({f"P@{tol:g}s": c.precision, f"R@{tol:g}s": c.recall, f"F1@{tol:g}s": c.f1})
    out["tp@2s"], out["fp@2s"], out["fn@2s"] = totals[2.0].tp, totals[2.0].fp, totals[2.0].fn
    lo, hi = bootstrap_f1(per_video)
    out["F1@2s_CI95"] = f"[{lo:.3f}, {hi:.3f}]"
    out["operating_points"] = chosen
    out["_per_video"] = per_video
    out["_predictions"] = predictions
    print(
        f"  {name:38s} F1@1s={out['F1@1s']:.3f}  F1@2s={out['F1@2s']:.3f}  F1@5s={out['F1@5s']:.3f}  ({time.time() - start:.0f} s)",
        flush=True,
    )
    return out


def bootstrap_f1(per_video: dict[str, Counts], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the micro F1 when resampling videos with replacement."""
    counts = np.array([[c.tp, c.fp, c.fn] for c in per_video.values()], dtype=float)
    rng = np.random.default_rng(seed)
    f1s = []
    for _ in range(n):
        tp, fp, fn = counts[rng.integers(0, len(counts), len(counts))].sum(axis=0)
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.quantile(f1s, 0.025)), float(np.quantile(f1s, 0.975))


def paired_bootstrap(a: dict[str, Counts], b: dict[str, Counts], n: int = 2000, seed: int = 0) -> float:
    """Share of video resamples where method a has a higher micro F1 than b."""
    files = sorted(a)
    ca = np.array([[a[f].tp, a[f].fp, a[f].fn] for f in files], dtype=float)
    cb = np.array([[b[f].tp, b[f].fp, b[f].fn] for f in files], dtype=float)
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(n):
        idx = rng.integers(0, len(files), len(files))
        ta, fa, na = ca[idx].sum(axis=0)
        tb, fb, nb = cb[idx].sum(axis=0)
        wins += 2 * ta / max(2 * ta + fa + na, 1) > 2 * tb / max(2 * tb + fb + nb, 1)
    return wins / n


def boundary_types(videos, predictions: dict[str, np.ndarray], tol: float = 2.0) -> pd.DataFrame:
    """Recall of the required boundaries by the categories on both sides."""
    rows = []
    for f, v in videos.items():
        spans = v.spans.sort_values("start").reset_index(drop=True)
        for k in range(len(spans) - 1):
            prev, nxt = spans.loc[k], spans.loc[k + 1]
            if nxt["start"] - prev["end"] > 1.0:
                continue
            t = (prev["end"] + nxt["start"]) / 2
            a, b = prev["category"], nxt["category"]
            if "Plan de coupe" in (a, b):
                kind = "cutaway <-> other" if a != b else "cutaway <-> cutaway"
            else:
                kind = "same content category" if a == b else "different content categories"
            pred = predictions.get(f, np.empty(0))
            rows.append({"type": kind, "found": bool(len(pred)) and bool(np.min(np.abs(pred - t)) <= tol)})
    table = pd.DataFrame(rows)
    return table.groupby("type")["found"].agg(["count", "mean"]).rename(columns={"mean": f"recall@{tol:g}s"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--features-only", action="store_true", help="build the candidate table and stop")
    parser.add_argument("--seed", type=int, default=0, help="CV split seed (default 0)")
    parser.add_argument("--baselines-only", action="store_true", help="score B3 and B4 only")
    args = parser.parse_args()

    videos = load_dataset(args.labels, args.meta)
    needed = ("frames/{}_feats.npz", "transnet/{}.npz", "siglip/{}.npz", "whisper/{}.json")
    videos = {f: v for f, v in videos.items() if all((args.out / p.format(f)).exists() for p in needed)}
    folds = make_folds(list(videos), seed=args.seed)
    print(f"videos with all signals: {len(videos)}", flush=True)

    table = build_table(args, videos)
    columns = [c for c in table.columns if c not in ("file_id", "time", "label")]
    n_req = sum(len(v.reference.required) for v in videos.values())
    total_min = sum(v.duration for v in videos.values()) / 60
    print(
        f"candidates: {len(table)} ({len(table) / total_min:.1f}/min)   positives: {(table['label'] == 1).sum()} "
        f"of {n_req} required boundaries   excluded: {(table['label'] == -1).sum()}   features: {len(columns)}"
    )
    for tol in EVAL_TOLS:
        c = sum(
            (
                evaluate_boundaries(table.loc[table["file_id"] == f, "time"].to_numpy(), v.reference, tol=tol)
                for f, v in videos.items()
            ),
            Counts(0, 0, 0),
        )
        print(f"candidate recall@{tol:g}s (ceiling): {c.recall:.3f}")
    if args.features_only:
        return

    baselines = [
        run_method("B3 TransNetV2 peaks", table, columns, None, videos, folds, score_column="cut_transnet"),
        run_method(
            "B4 SigLIP change 15 s (unsupervised)", table, columns, None, videos, folds, score_column="sem_change_15s"
        ),
    ]
    if args.baselines_only:
        res = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in baselines])
        res.insert(1, "seed", args.seed)
        (args.out / "results").mkdir(parents=True, exist_ok=True)
        res.to_csv(args.out / "results" / f"boundary_baselines_seed{args.seed}.csv", index=False)
        pd.set_option("display.width", 250)
        print("\n" + res.drop(columns="operating_points").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        return
    results = baselines + [
        run_method("LR all features", table, columns, "LR", videos, folds),
        run_method("GB all features", table, columns, "GB", videos, folds),
    ]
    if args.ablation:
        groups = feature_groups(columns)
        for g, cols in groups.items():
            results.append(
                run_method(f"GB without {g}", table, [c for c in columns if c not in cols], "GB", videos, folds)
            )
        for g, cols in groups.items():
            results.append(run_method(f"GB only {g}", table, cols, "GB", videos, folds))

    by_name = {r["method"]: r for r in results}
    best = max(results, key=lambda r: r["F1@2s"])
    print(f"\nbest method at 2 s: {best['method']}")
    for other in ("B4 SigLIP change 15 s (unsupervised)", "LR all features", "GB all features"):
        if other != best["method"]:
            p = paired_bootstrap(best["_per_video"], by_name[other]["_per_video"])
            print(f"  P(F1@2s of best > {other}) over video resamples: {p:.3f}")
    print("\nRecall at 2 s by boundary type (best method):")
    print(boundary_types(videos, best["_predictions"]).to_string(float_format=lambda x: f"{x:.3f}"))

    res = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    res.to_csv(
        args.out / "results" / ("boundaries.csv" if args.seed == 0 else f"boundaries_seed{args.seed}.csv"), index=False
    )
    pd.set_option("display.width", 250)
    print("\n" + res.drop(columns="operating_points").to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
