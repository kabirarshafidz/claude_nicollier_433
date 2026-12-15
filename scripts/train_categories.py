"""Category classification of the indexed segments, and text-to-segment
retrieval, using the archivists' segment boundaries (oracle segmentation).

Category classification (5-fold cross-validation over videos, split of ``--seed``;
the two rare categories with 2 segments each are excluded):
  C0  majority class
  C1  zero-shot SigLIP 2: most similar category prompt, no training
  C2  logistic regression on the mean SigLIP embedding of the segment
  C3  gradient boosting on hand-crafted features (duration, speech,
      languages, cut rate, darkness) + zero-shot similarities
  C4  logistic regression on embedding + hand-crafted features
  C5  C4 + video context (mean SigLIP embedding and tape-level features of the tape)
  C6  C5 + speech content (mean E5 embeddings of the transcript of the segment and of
      the tape) and speaker dynamics
  C7  C6 probabilities, then one content category per tape: the segments not predicted
      as cutaways all get the category of highest duration-weighted mean probability
  C8  hierarchical model (src/nicollier/category_model.py): cutaway or content per
      segment, then one content category per tape from tape-level features
  C9  C8 with the tape's mean SigLIP and E5 embeddings in the per-tape step (stronger
      regularization); the category model of scripts/pipeline_e2e.py
  C10 C9 + the zero-shot Qwen3-VL tape category probabilities (scripts/run_category_vlm.py)

Retrieval: each English (or French) description of the index is used as a
query against all segments (mean SigLIP image embedding); we report
Recall@k and the median rank of the described segment. A retrieved segment
with exactly the same description text counts as correct.

With ``--seed`` 0 (the default), writes <out>/results/categories.csv and retrieval.csv,
and <out>/cache/segments.pkl, segment_emb.npy and category_oof.pkl: the out-of-fold
predictions of the method with the highest macro-F1 among C0 to C10 (the first in the
order above in case of a tie; "unknown" for the rare categories), which
describe_segments.py and compose_descriptions.py read on the archivists' segments.
With another seed (repeated-CV check), writes <out>/results/categories_seed<seed>.csv only.

Prints and saves aggregate numbers only.

Usage:
    python scripts/train_categories.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nicollier.category_model import HierarchicalCategoryModel
from nicollier.dataset import load_dataset, make_folds
from nicollier.labels import read_label_table
from nicollier.prompts import RARE_CATEGORIES
from nicollier.segments import column_sets, segment_text_embeddings, video_segment_features


def segment_table(args, videos, texts) -> tuple[pd.DataFrame, np.ndarray]:
    rows, embs, vembs, tembs, tvembs = [], [], [], [], []
    for f, v in videos.items():
        spans = v.spans[["start", "end", "row", "category"]]
        r, e, vm = video_segment_features(args.out, f, spans, v.duration, texts)
        te, tvm = segment_text_embeddings(args.out, f, spans)
        rows += r
        embs.append(e)
        vembs += [vm] * len(r)
        tembs.append(te)
        tvembs += [tvm] * len(r)
    table = pd.DataFrame(rows)
    table.attrs["video_emb"] = np.vstack(vembs)
    table.attrs["text_emb"] = np.vstack(tembs)
    table.attrs["video_text_emb"] = np.vstack(tvembs)
    return table, np.vstack(embs)


def classification(table: pd.DataFrame, emb: np.ndarray, folds: dict[str, int]) -> pd.DataFrame:
    keep = ~table["category"].isin(RARE_CATEGORIES).to_numpy()
    t, e = table[keep].reset_index(drop=True), emb[keep]
    ve = table.attrs["video_emb"][keep]
    tx, tve = table.attrs["text_emb"][keep], table.attrs["video_text_emb"][keep]
    y = t["category"].to_numpy()
    classes = sorted(set(y))
    hand_cols, zs_cols, video_cols = column_sets(t, classes)
    # speaker dynamics only enter at C6, so that C3-C5 stay comparable with earlier runs
    speech_cols = [c for c in hand_cols + video_cols if "spk_" in c or "chunks_per_min" in c]
    hand_cols = [c for c in hand_cols if c not in speech_cols]
    video_cols = [c for c in video_cols if c not in speech_cols]
    fold = t["file_id"].map(folds).to_numpy()
    weights = np.expm1(t["duration_log"].to_numpy())

    def cv(fit_predict):
        pred = np.empty(len(t), dtype=object)
        for k in sorted(set(fold)):
            tr, te = fold != k, fold == k
            pred[te] = fit_predict(tr, te)
        return pred

    def majority(tr, te):
        return np.full(te.sum(), pd.Series(y[tr]).mode()[0], dtype=object)

    def zero_shot(tr, te):
        return np.array([c[3:] for c in t.loc[te, zs_cols].idxmax(axis=1)], dtype=object)

    def lr_emb(tr, te):
        model = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")
        return model.fit(e[tr], y[tr]).predict(e[te])

    def gb_hand(tr, te):
        cols = hand_cols + zs_cols
        model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0
        )
        return model.fit(t.loc[tr, cols], y[tr]).predict(t.loc[te, cols])

    def lr_all(tr, te):
        x = np.hstack([e, t[hand_cols + zs_cols].to_numpy()])
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
        return model.fit(x[tr], y[tr]).predict(x[te])

    def lr_context(tr, te):
        x = np.hstack([e, ve, t[hand_cols + zs_cols + video_cols].to_numpy()])
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
        return model.fit(x[tr], y[tr]).predict(x[te])

    def lr_speech(tr, te, proba=False):
        x = np.hstack([e, ve, tx, tve, t[hand_cols + zs_cols + video_cols + speech_cols].fillna(0).to_numpy()])
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
        model.fit(x[tr], y[tr])
        return model.predict_proba(x[te]) if proba else model.predict(x[te])

    def video_smoothing(tr, te):
        """C6 probabilities, then one content category per tape: the content
        segments (not predicted "Plan de coupe") of a video all get the
        category of highest duration-weighted mean probability (in 88 of the 93
        videos with content segments, the archivists used a single one)."""
        proba = lr_speech(tr, te, proba=True)
        pred = np.array(classes, dtype=object)[proba.argmax(axis=1)]
        content_cols = [i for i, c in enumerate(classes) if c != "Plan de coupe"]
        files, w = t.loc[te, "file_id"].to_numpy(), weights[te]
        for f in set(files):
            m = (files == f) & (pred != "Plan de coupe")
            if m.any():
                mean = (proba[m][:, content_cols] * w[m, None]).sum(axis=0)
                pred[m] = classes[content_cols[int(mean.argmax())]]
        return pred

    def hierarchical(tr, te, video_emb=False, vlm=False):
        model = HierarchicalCategoryModel(tape_embeddings=video_emb, vlm=vlm)
        model.fit(t[tr].reset_index(drop=True), e[tr], ve[tr], tve[tr], classes)
        return model.predict(t[te].reset_index(drop=True), e[te], ve[te], tve[te])

    results, best = [], None
    for name, fn in [
        ("C0 majority", majority),
        ("C1 zero-shot SigLIP", zero_shot),
        ("C2 LR on SigLIP embedding", lr_emb),
        ("C3 GB on hand-crafted + zero-shot", gb_hand),
        ("C4 LR on embedding + hand-crafted", lr_all),
        ("C5 C4 + video context", lr_context),
        ("C6 C5 + speech content and speaker dynamics", lr_speech),
        ("C7 C6 + one content category per tape", video_smoothing),
        ("C8 hierarchical: cutaway + tape category (20 video features)", hierarchical),
        ("C9 hierarchical, tape category with embeddings", lambda tr, te: hierarchical(tr, te, video_emb=True)),
        ("C10 C9 + zero-shot Qwen3-VL tape category", lambda tr, te: hierarchical(tr, te, video_emb=True, vlm=True)),
    ]:
        pred = cv(fn)
        res = {
            "method": name,
            "accuracy": accuracy_score(y, pred),
            "macro_F1": f1_score(y, pred, average="macro"),
            "balanced_acc": balanced_accuracy_score(y, pred),
            "duration_weighted_acc": float((weights * (pred == y)).sum() / weights.sum()),
        }
        results.append(res)
        if best is None or res["macro_F1"] > best[0]:
            best = (res["macro_F1"], name, pred)
    print(f"segments: {len(t)} (excluded rare: {(~keep).sum()})   classes: {classes}")
    print(pd.Series(y).value_counts().to_dict())
    res = pd.DataFrame(results)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nconfusion matrix of {best[1]} (rows = truth, columns = prediction, order {classes}):")
    print(confusion_matrix(y, best[2], labels=classes))
    print("per-class F1:", dict(zip(classes, np.round(f1_score(y, best[2], average=None, labels=classes), 3))))
    # Out-of-fold predictions of the best method (each video predicted by a
    # model that never saw it), used downstream by the description step.
    oof = pd.Series("unknown", index=table["row"].to_numpy(), dtype=object)
    oof.loc[t["row"].to_numpy()] = best[2]
    if "cache_dir" in table.attrs:
        oof.to_pickle(Path(table.attrs["cache_dir"]) / "category_oof.pkl")
    return res


def retrieval(table: pd.DataFrame, emb: np.ndarray, texts, labels_path: str) -> pd.DataFrame:
    index = read_label_table(labels_path).set_index("row")
    row_to_text = {int(r): i for i, r in enumerate(texts["desc_row"])}
    out = []
    for lang in ("en", "fr"):
        q_all = texts[f"desc_{lang}_emb"]
        q = q_all[[row_to_text[int(r)] for r in table["row"]]]
        desc = index.loc[table["row"], f"desc_{lang}"].to_numpy()
        scores = q @ emb.T
        ranks = []
        for i in range(len(table)):
            order = np.argsort(-scores[i])
            same = desc[order] == desc[i]
            ranks.append(int(np.argmax(same)) + 1)
        ranks = np.array(ranks)
        out.append(
            {
                "queries": f"descriptions ({lang})",
                "gallery": len(table),
                "R@1": float((ranks <= 1).mean()),
                "R@5": float((ranks <= 5).mean()),
                "R@10": float((ranks <= 10).mean()),
                "MRR": float((1 / ranks).mean()),
                "median_rank": float(np.median(ranks)),
            }
        )
    dup = pd.Series(index.loc[table["row"], "desc_en"].to_numpy()).value_counts()
    rand_r10 = float(np.mean([min(1.0, 10 * c / len(table)) for c in dup.repeat(dup).to_numpy()]))
    res = pd.DataFrame(out)
    print(f"\n== Retrieval (random baseline R@10 ~ {rand_r10:.3f}) ==")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed of the 5-fold split; other than 0: repeated-CV check, no cache written",
    )
    args = parser.parse_args()
    videos = load_dataset(args.labels, args.meta)
    needed = ("frames/{}_feats.npz", "siglip/{}.npz", "whisper/{}.json")
    videos = {f: v for f, v in videos.items() if all((args.out / p.format(f)).exists() for p in needed)}
    folds = make_folds(list(videos), seed=args.seed)
    texts = np.load(args.out / "text" / "siglip_texts.npz")
    print(f"videos: {len(videos)}   fold seed: {args.seed}")
    table, emb = segment_table(args, videos, texts)
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    if args.seed != 0:
        res_c = classification(table, emb, folds)
        res_c.to_csv(args.out / "results" / f"categories_seed{args.seed}.csv", index=False)
        return
    (args.out / "cache").mkdir(parents=True, exist_ok=True)
    table.to_pickle(args.out / "cache" / "segments.pkl")
    table.attrs["cache_dir"] = str(args.out / "cache")
    np.save(args.out / "cache" / "segment_emb.npy", emb)
    res_c = classification(table, emb, folds)
    res_r = retrieval(table, emb, texts, args.labels)
    res_c.to_csv(args.out / "results" / "categories.csv", index=False)
    res_r.to_csv(args.out / "results" / "retrieval.csv", index=False)


if __name__ == "__main__":
    main()
