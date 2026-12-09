"""Tape-level producer classifier, a field of the catalogue descriptions.

The archivists name the producer of the program ("prod. X") in 82 % of the
descriptions; it is constant within a tape in 82 of the 89 tapes that name
one, and a few producers cover most tapes. The VLM reads it on screen only
for some segments (and often in another spelling), so we learn it per tape:

  target    most frequent producer in the reference descriptions of the tape
            (producers of fewer than 2 training tapes are grouped in "other")
  features  character 2-4-gram TF-IDF of the on-screen text read on the
            tape (OCR pass of describe_segments.py), the share of speech in
            each language (Whisper) and the mean SigLIP embedding of the tape
  model     multinomial logistic regression, 5-fold CV over tapes (the same
            folds as everywhere else); "other" is never written

Baselines: most frequent producer of the training tapes; majority of the
producers read by the VLM on the tape.

Writes ``<out>/describe[_pred]/producer_oof.json`` ({file_id: producer}).
Prints accuracies only (never a producer name).

Usage:
    python scripts/predict_producer.py --labels data/Indexation_selection.csv \
        --meta outputs/video_meta.csv --out outputs [--segments pred]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from nicollier.dataset import load_dataset, make_folds
from nicollier.labels import read_label_table

PROD_RE = re.compile(r"prod\.\s*([^.]+)\.")
LANGS = ("fr", "de", "en", "it")
OTHER = "__other__"


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def tape_targets(labels_path: str) -> tuple[pd.Series, dict[str, str]]:
    """Normalized majority producer per tape, and a display spelling per normalized producer."""
    t = read_label_table(labels_path)
    found = t["desc_en"].astype(str).map(lambda x: PROD_RE.search(x))
    t["prod_raw"] = [m.group(1).strip() if m else "" for m in found]
    t = t[t["prod_raw"] != ""]
    t["prod"] = t["prod_raw"].map(norm)
    target = t.groupby("file_id")["prod"].agg(lambda s: Counter(s).most_common(1)[0][0])
    spelling = t.groupby("prod")["prod_raw"].agg(lambda s: Counter(s).most_common(1)[0][0]).to_dict()
    return target, spelling


def tape_features(out: Path, files: list[str], segments: str):
    dest = out / ("describe" if segments == "oracle" else "describe_pred")
    ocr: dict[str, str] = {}
    for p in sorted(dest.glob("ocr*.json")):
        ocr.update(json.loads(p.read_text()))
    if segments == "oracle":
        segs = pd.read_pickle(out / "cache" / "segments.pkl")[["file_id", "row"]]
        keys = {f: [str(r) for r in g["row"]] for f, g in segs.groupby("file_id")}
    else:
        segs = pd.read_pickle(out / "cache" / "pred_segments.pkl")[["file_id", "key"]]
        keys = {f: list(g["key"]) for f, g in segs.groupby("file_id")}
    texts, dense = [], []
    for f in files:
        texts.append(" \n ".join(ocr.get(k, "") for k in keys.get(f, [])))
        speech = json.loads((out / "whisper" / f"{f}.json").read_text())
        total = sum(r["end"] - r["start"] for r in speech) or 1.0
        lang = [sum(r["end"] - r["start"] for r in speech if r["lang"] == l) / total for l in LANGS]
        emb = np.load(out / "siglip" / f"{f}.npz")["emb"].astype(np.float32).mean(axis=0)
        dense.append(np.concatenate([lang, emb / max(np.linalg.norm(emb), 1e-8)]))
    return texts, np.vstack(dense)


def extracted_majority(out: Path, files: list[str], segments: str) -> dict[str, str]:
    """Majority of the producers read by the VLM (vlm_fields) on each tape, normalized."""
    dest = out / ("describe" if segments == "oracle" else "describe_pred")
    raw: dict[str, dict] = {}
    for p in sorted(dest.glob("vlm_fields_shard*.json")):
        raw.update(json.loads(p.read_text()))
    if segments == "oracle":
        segs = pd.read_pickle(out / "cache" / "segments.pkl")[["file_id", "row"]]
        key_of = dict(zip(segs["row"].astype(str), segs["file_id"]))
    else:
        segs = pd.read_pickle(out / "cache" / "pred_segments.pkl")[["file_id", "key"]]
        key_of = dict(zip(segs["key"], segs["file_id"]))
    votes: dict[str, Counter] = {f: Counter() for f in files}
    for k, r in raw.items():
        p = norm(r["fields"].get("producer", ""))
        if p and key_of.get(k) in votes:
            votes[key_of[k]][p] += 1
    return {f: (c.most_common(1)[0][0] if c else "") for f, c in votes.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--segments", choices=["oracle", "pred"], default="oracle")
    args = parser.parse_args()
    videos = load_dataset(args.labels, args.meta)
    files = sorted(videos, key=lambda x: (len(x), x))
    folds = make_folds(list(videos))
    target, spelling = tape_targets(args.labels)
    texts, dense = tape_features(args.out, files, args.segments)
    extracted = extracted_majority(args.out, files, args.segments)
    y = np.array([target.get(f, "") for f in files], dtype=object)
    fold = np.array([folds[f] for f in files])
    pred_model, pred_major = np.empty(len(files), dtype=object), np.empty(len(files), dtype=object)
    for k in sorted(set(fold)):
        tr = (fold != k) & (y != "")
        te = fold == k
        counts = Counter(y[tr])
        y_tr = np.array([p if counts[p] >= 2 else OTHER for p in y[tr]], dtype=object)
        pred_major[te] = Counter(y[tr]).most_common(1)[0][0]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        x_text_tr = vec.fit_transform([texts[i] for i in np.flatnonzero(tr)])
        x_text_te = vec.transform([texts[i] for i in np.flatnonzero(te)])
        scaler = StandardScaler().fit(dense[tr])
        x_tr = hstack([x_text_tr, csr_matrix(scaler.transform(dense[tr]) * 0.1)]).tocsr()
        x_te = hstack([x_text_te, csr_matrix(scaler.transform(dense[te]) * 0.1)]).tocsr()
        model = LogisticRegression(C=10.0, max_iter=5000, class_weight="balanced").fit(x_tr, y_tr)
        pred_model[te] = model.predict(x_te)
    has = y != ""
    acc = lambda p: float(np.mean([a == b for a, b in zip(p[has], y[has])]))  # noqa: E731
    ext = np.array([extracted[f] for f in files], dtype=object)
    print(f"tapes with a reference producer: {has.sum()} of {len(files)}")
    print(
        f"tape accuracy  majority baseline: {acc(pred_major):.3f}   VLM-read majority: {acc(ext):.3f}   "
        f"classifier: {acc(pred_model):.3f}   (classifier says other: {np.mean(pred_model == OTHER):.3f})"
    )
    result = {f: spelling.get(p, "") for f, p in zip(files, pred_model) if p != OTHER}
    dest = args.out / ("describe" if args.segments == "oracle" else "describe_pred")
    (dest / "producer_oof.json").write_text(json.dumps(result, ensure_ascii=False))
    print(f"producer written for {len(result)} tapes")


if __name__ == "__main__":
    main()
