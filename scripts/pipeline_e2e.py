"""End-to-end pipeline: predicted boundaries -> predicted segments ->
predicted categories, evaluated by cross-validation over videos, and the
catalogue in the format of the archivists' index.

Temporal evaluation: every second of indexed time (rare categories
excluded) is labelled with the category of its true segment and with the
category of the predicted segment containing it. We compare
  E0  one segment per video (whole tape classified at once)
  E1  archivists' segments + predicted categories (oracle segmentation)
  E2  predicted segments + predicted categories (full pipeline)

Writes (on SCITAS):
  outputs/catalogue/catalogue_predicted.xlsx   out-of-fold catalogue (no descriptions)
  outputs/cache/pred_segments.pkl, pred_segment_emb.npy   predicted segments
  outputs/models/boundary_model.pkl, category_model.pkl  (all videos)
Prints aggregate numbers only.

Usage:
    python scripts/pipeline_e2e.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_boundaries import make_model, run_method  # noqa: E402

from nicollier.boundary_features import feature_groups  # noqa: E402
from nicollier.category_model import HierarchicalCategoryModel  # noqa: E402
from nicollier.catalogue import catalogue_table, segment_key  # noqa: E402
from nicollier.dataset import load_dataset, make_folds  # noqa: E402
from nicollier.prompts import RARE_CATEGORIES  # noqa: E402
from nicollier.segments import segment_text_embeddings, video_segment_features  # noqa: E402

# Final boundary model: round-3 features without the temporal ones (they hurt
# in every ablation round); the novelty, face and audio-event groups lowered
# the mean F1 over repeated CV splits (scripts/compare_feature_sets.py). The
# zero-shot judge group (scripts/judge_boundaries.py) raised it on each of 5
# splits (GB-bag: 0.456 -> 0.466); the second judge (judge2) added nothing (0.466).
FINAL_DROP_GROUPS = ("temp", "novelty", "face", "aevent", "judge2")
# GB-slow was chosen by the nested tuning (scripts/tune_boundaries.py); the
# bagged GB-slow beat it on each of 5 repeated CV splits (mean F1@2s 0.456 vs 0.441).
FINAL_KIND = "GB-bag"


def spans_from_boundaries(boundaries: np.ndarray, duration: float) -> pd.DataFrame:
    edges = np.concatenate([[0.0], np.sort(boundaries[(boundaries > 0) & (boundaries < duration)]), [duration]])
    return pd.DataFrame({"start": edges[:-1], "end": edges[1:]})


def per_second(spans: pd.DataFrame, labels: np.ndarray, grid: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(spans["start"].to_numpy(), grid, side="right") - 1
    return labels[np.clip(idx, 0, len(labels) - 1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--kind", default=FINAL_KIND, help="boundary classifier (default: the final one)")
    parser.add_argument("--drop-groups", nargs="*", default=list(FINAL_DROP_GROUPS))
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="write results/end_to_end_<kind>.csv only (keep the catalogue, segments and models)",
    )
    args = parser.parse_args()
    videos = load_dataset(args.labels, args.meta)
    folds = make_folds(list(videos))
    texts = np.load(args.out / "text" / "siglip_texts.npz")
    meta = pd.read_csv(args.meta, dtype={"file_id": str}).set_index("file_id")

    # 1. out-of-fold boundaries of the final boundary model
    table = pd.read_pickle(args.out / "cache" / "candidates.pkl")
    columns = [c for c in table.columns if c not in ("file_id", "time", "label")]
    drop = {c for g in args.drop_groups for c in feature_groups(columns).get(g, [])}
    final_cols = [c for c in columns if c not in drop]
    print(f"boundary model {args.kind}, {len(final_cols)} features (dropped groups: {', '.join(args.drop_groups)})")
    result = run_method(f"{args.kind} final", table, final_cols, args.kind, videos, folds)
    boundaries = result["_predictions"]

    # 2. segment features: archivists' segments, predicted segments, whole videos
    acc = {name: ([], [], [], []) for name in ("oracle", "pred", "whole")}
    for f, v in videos.items():
        _, tvm = segment_text_embeddings(args.out, f, v.spans[["start", "end"]])
        for name, spans in (
            ("oracle", v.spans[["start", "end", "row", "category"]]),
            ("pred", spans_from_boundaries(boundaries[f], v.duration)),
            ("whole", pd.DataFrame({"start": [0.0], "end": [v.duration]})),
        ):
            r, e, vm = video_segment_features(args.out, f, spans, v.duration, texts)
            acc[name][0].extend(r)
            acc[name][1].append(e)
            acc[name][2].append(np.repeat(vm[None, :], len(r), axis=0))
            acc[name][3].append(np.repeat(tvm[None, :], len(r), axis=0))
    (
        (oracle, oracle_emb, oracle_v, oracle_tv),
        (pred, pred_emb, pred_v, pred_tv),
        (whole, whole_emb, whole_v, whole_tv),
    ) = (
        (pd.DataFrame(a), np.vstack(b), np.vstack(c), np.vstack(d))
        for a, b, c, d in (acc["oracle"], acc["pred"], acc["whole"])
    )
    keep = ~oracle["category"].isin(RARE_CATEGORIES).to_numpy()
    classes = sorted(set(oracle.loc[keep, "category"]))

    # 3. categories, out of fold (hierarchical model C9 of scripts/train_categories.py)
    oracle["pred"], pred["pred"], whole["pred"] = "", "", ""
    for k in sorted(set(folds.values())):
        train = oracle["file_id"].map(folds).ne(k).to_numpy() & keep
        model = HierarchicalCategoryModel(tape_embeddings=True).fit(
            oracle[train].reset_index(drop=True), oracle_emb[train], oracle_v[train], oracle_tv[train], classes
        )
        for frame, emb, vemb, tvemb in (
            (oracle, oracle_emb, oracle_v, oracle_tv),
            (pred, pred_emb, pred_v, pred_tv),
            (whole, whole_emb, whole_v, whole_tv),
        ):
            test = frame["file_id"].map(folds).eq(k).to_numpy()
            frame.loc[test, "pred"] = model.predict(
                frame[test].reset_index(drop=True), emb[test], vemb[test], tvemb[test]
            )

    # 4. temporal evaluation on indexed seconds, with a bootstrap over videos
    per_video = {}
    for f, v in videos.items():
        o = oracle[oracle["file_id"] == f].sort_values("start")
        p = pred[pred["file_id"] == f].sort_values("start")
        t_, a0, a1, a2 = [], [], [], []
        for seg in o.itertuples():
            if seg.category in RARE_CATEGORIES:
                continue
            grid = np.arange(np.ceil(seg.start), seg.end, 1.0)
            t_ += [seg.category] * len(grid)
            a1 += [seg.pred] * len(grid)
            a2 += list(per_second(p, p["pred"].to_numpy(), grid))
            a0 += [whole.loc[whole["file_id"] == f, "pred"].iloc[0]] * len(grid)
        if t_:
            per_video[f] = tuple(np.array(x, dtype=object) for x in (t_, a0, a1, a2))
    names = (
        "E0 one segment per video",
        "E1 oracle segments + predicted categories",
        "E2 predicted segments + predicted categories",
    )
    files = sorted(per_video)

    def scores(sample):
        truth = np.concatenate([per_video[f][0] for f in sample])
        out = []
        for j in range(3):
            pj = np.concatenate([per_video[f][j + 1] for f in sample])
            out.append(((pj == truth).mean(), f1_score(truth, pj, average="macro", labels=classes)))
        return np.array(out)

    point = scores(files)
    rng = np.random.default_rng(0)
    boot = np.array([scores([files[i] for i in rng.integers(0, len(files), len(files))]) for _ in range(500)])
    rows = []
    for j, name in enumerate(names):
        rows.append(
            {
                "pipeline": name,
                "time_accuracy": point[j, 0],
                "time_macro_F1": point[j, 1],
                "accuracy_CI95": f"[{np.quantile(boot[:, j, 0], 0.025):.3f}, {np.quantile(boot[:, j, 0], 0.975):.3f}]",
                "macro_F1_CI95": f"[{np.quantile(boot[:, j, 1], 0.025):.3f}, {np.quantile(boot[:, j, 1], 0.975):.3f}]",
            }
        )
    res = pd.DataFrame(rows)
    truth_len = sum(len(v[0]) for v in per_video.values())
    print(
        f"\nindexed hours evaluated: {truth_len / 3600:.1f}   predicted segments: {len(pred)} "
        f"(archivists: {len(oracle)})"
    )
    with pd.option_context("display.width", 250):
        print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(
        f"P(E2 > E0) over video resamples: accuracy {(boot[:, 2, 0] > boot[:, 0, 0]).mean():.3f}, "
        f"macro-F1 {(boot[:, 2, 1] > boot[:, 0, 1]).mean():.3f}"
    )
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    if args.evaluate_only:
        tag = args.kind + "".join(f"+{g}" for g in sorted(set(FINAL_DROP_GROUPS) - set(args.drop_groups)))
        res.to_csv(args.out / "results" / f"end_to_end_{tag}.csv", index=False)
        return
    res.to_csv(args.out / "results" / "end_to_end.csv", index=False)

    # 5. catalogue in the format of the index (out-of-fold predictions), and the
    #    predicted segments for the description step (scripts/describe_segments.py --segments pred)
    pred["key"] = [segment_key(f, k + 1) for f, k in zip(pred["file_id"], pred.groupby("file_id").cumcount())]
    pred["fold"] = pred["file_id"].map(folds)
    pred[["file_id", "key", "start", "end", "pred", "fold"]].to_pickle(args.out / "cache" / "pred_segments.pkl")
    np.save(args.out / "cache" / "pred_segment_emb.npy", pred_emb)
    catalogue = catalogue_table(pred, meta["fps"].to_dict())
    (args.out / "catalogue").mkdir(parents=True, exist_ok=True)
    catalogue.to_excel(args.out / "catalogue" / "catalogue_predicted.xlsx", index=False)
    print(f"catalogue: {len(catalogue)} rows written")

    # 6. final models trained on every video, saved for new tapes (no script of this repository loads them)
    fit = table["label"].to_numpy() >= 0
    boundary_model = make_model(args.kind).fit(table.loc[fit, final_cols], table.loc[fit, "label"])
    cat_model = HierarchicalCategoryModel(tape_embeddings=True).fit(
        oracle[keep].reset_index(drop=True), oracle_emb[keep], oracle_v[keep], oracle_tv[keep], classes
    )
    (args.out / "models").mkdir(parents=True, exist_ok=True)
    with open(args.out / "models" / "boundary_model.pkl", "wb") as fh:
        pickle.dump(
            {"model": boundary_model, "columns": final_cols, "operating_points": result["operating_points"]}, fh
        )
    with open(args.out / "models" / "category_model.pkl", "wb") as fh:
        pickle.dump({"model": cat_model, "classes": classes}, fh)
    print("final models saved")


if __name__ == "__main__":
    main()
