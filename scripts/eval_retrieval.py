"""Hybrid text-to-segment search, evaluated with the archivists' descriptions
as queries (oracle segments, GPU for the query embeddings).

Rankers:
  visual     SigLIP 2 text embedding of the query . mean image embedding
  speech     multilingual-E5 query embedding . mean transcript embedding
  lexical    BM25 over the transcript and the on-screen text (OCR)
  fusion     reciprocal rank fusion of the three (k = 60, no tuning)
  weighted   z-scored BM25 + w * z-scored visual (+ w2 * speech), weights
             chosen by cross-validation over videos: for the queries of one
             fold, w maximizes the MRR of the queries of the other folds
  generated  the generated catalogue descriptions (D6 by default, out of fold, in
             English and French) added to the index: BM25 over transcript +
             OCR + generated text, E5 similarity to the generated text, and
             the weighted fusion with these (weights chosen the same way)

A retrieved segment with exactly the same description as the query counts
as correct. Prints aggregate numbers only.

References: Robertson and Zaragoza, "The probabilistic relevance framework:
BM25 and beyond", 2009; Cormack et al., "Reciprocal rank fusion outperforms
Condorcet and individual rank learning methods", 2009.

Usage:
    python scripts/eval_retrieval.py --labels data/Indexation_selection.csv --out outputs
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from nicollier.labels import group_by_file, load_segments, read_label_table, segments_to_seconds

TEXT_MODEL = "intfloat/multilingual-e5-base"
_TOKEN = re.compile(r"[^\W\d_]{3,}|\d{2,}", re.UNICODE)


def tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(d) for d in docs]
        self.lengths = np.array([len(d) for d in docs], dtype=float)
        self.avg = max(self.lengths.mean(), 1e-9)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, d in enumerate(self.docs):
                tf = d.get(t)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                    out[i] += idf * tf * (self.k1 + 1) / norm
        return out


@torch.inference_mode()
def e5(texts: list[str], prefix: str, tok, model, batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(
            [prefix + t for t in texts[i : i + batch]],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        enc = {k: v.to("cuda") for k, v in enc.items()}
        hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        out.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def ranks_of_truth(scores: np.ndarray, desc: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(scores), dtype=int)
    for i in range(len(scores)):
        order = np.argsort(-scores[i], kind="stable")
        ranks[i] = int(np.argmax(desc[order] == desc[i])) + 1
    return ranks


def summary(name: str, ranks: np.ndarray) -> dict:
    return {
        "ranker": name,
        "R@1": (ranks <= 1).mean(),
        "R@5": (ranks <= 5).mean(),
        "R@10": (ranks <= 10).mean(),
        "MRR": (1 / ranks).mean(),
        "median_rank": float(np.median(ranks)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--generated", default="vlm_hybrid", help="generated descriptions indexed (describe/<name>.json)"
    )
    args = parser.parse_args()
    segs = pd.read_pickle(args.out / "cache" / "segments.pkl")
    visual_emb = np.load(args.out / "cache" / "segment_emb.npy")
    texts = np.load(args.out / "text" / "siglip_texts.npz")
    index = read_label_table(args.labels).set_index("row")
    ocr = {}
    for p in sorted((args.out / "describe").glob("ocr*.json")):
        ocr.update(json.loads(p.read_text()))
    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    model = AutoModel.from_pretrained(TEXT_MODEL, dtype=torch.float16).to("cuda").eval()

    # segment documents: transcript + on-screen text, and mean transcript embedding
    whisper_cache: dict[str, list] = {}
    speech_cache: dict[str, dict] = {}
    docs, docs_speech, docs_ocr, speech_emb = [], [], [], []
    meta = pd.read_csv(args.out / "video_meta.csv", dtype={"file_id": str}).set_index("file_id")
    seconds = {}
    for f, sgs in group_by_file(load_segments(args.labels)[0]).items():
        if f in meta.index:
            tab = segments_to_seconds(sgs, float(meta.loc[f, "fps"]))
            seconds.update({int(r): (s, e) for r, s, e in zip(tab["row"], tab["start"], tab["end"])})
    for f, r in zip(segs["file_id"], segs["row"]):
        if f not in whisper_cache:
            whisper_cache[f] = json.loads((args.out / "whisper" / f"{f}.json").read_text())
            z = np.load(args.out / "speech_emb" / f"{f}.npz")
            speech_cache[f] = {"mid": (z["start"] + z["end"]) / 2, "txt": z["txt"].astype(np.float32)}
        a, b = seconds[int(r)]
        words = [w["text"] for w in whisper_cache[f] if min(b, w["end"]) - max(a, w["start"]) > 0]
        docs.append(tokens(" ".join(words) + " " + ocr.get(str(r), "")))
        docs_speech.append(tokens(" ".join(words)))
        docs_ocr.append(tokens(ocr.get(str(r), "")))
        inside = (speech_cache[f]["mid"] >= a) & (speech_cache[f]["mid"] < b)
        m = (
            speech_cache[f]["txt"][inside].mean(axis=0)
            if inside.any()
            else np.zeros(speech_cache[f]["txt"].shape[1], np.float32)
        )
        speech_emb.append(m / max(np.linalg.norm(m), 1e-8))
    speech_emb = np.vstack(speech_emb)
    gen_path = args.out / "describe" / f"{args.generated}.json"
    gen = json.loads(gen_path.read_text()) if gen_path.exists() else {}
    gen_text = [gen.get(str(r), {}).get("en", "") + " " + gen.get(str(r), {}).get("fr", "") for r in segs["row"]]
    bm25_all = BM25([d + tokens(g) for d, g in zip(docs, gen_text)])
    bm25_gen = BM25([tokens(g) for g in gen_text])
    gen_emb = e5(gen_text, "passage: ", tok, model)
    bm25 = BM25(docs)
    bm25_speech, bm25_ocr = BM25(docs_speech), BM25(docs_ocr)
    from nicollier.dataset import make_folds

    folds = make_folds(sorted(segs["file_id"].unique()))
    fold = segs["file_id"].map(folds).to_numpy()
    row_to_text = {int(r): i for i, r in enumerate(texts["desc_row"])}

    results = []
    for lang in ("en", "fr"):
        desc = index.loc[segs["row"], f"desc_{lang}"].to_numpy()
        q_vis = texts[f"desc_{lang}_emb"][[row_to_text[int(r)] for r in segs["row"]]]
        s_vis = q_vis @ visual_emb.T
        q_e5 = e5(list(desc), "query: ", tok, model)
        s_sp = q_e5 @ speech_emb.T
        s_lex = np.vstack([bm25.scores(tokens(d)) for d in desc])
        rank_lists = {}
        for name, s in (("visual (SigLIP)", s_vis), ("speech (E5)", s_sp), ("lexical (BM25 transcript+OCR)", s_lex)):
            rank_lists[name] = ranks_of_truth(s, desc)
            results.append({"lang": lang, **summary(name, rank_lists[name])})
        # reciprocal rank fusion
        fused = np.zeros_like(s_vis)
        for s in (s_vis, s_sp, s_lex):
            order = np.argsort(-s, axis=1, kind="stable")
            pos = np.empty_like(order)
            np.put_along_axis(pos, order, np.arange(s.shape[1])[None, :].repeat(len(s), 0), axis=1)
            fused += 1.0 / (60 + pos + 1)
        results.append({"lang": lang, **summary("fusion (RRF of the three)", ranks_of_truth(fused, desc))})
        for name, bm in (("lexical, transcript only", bm25_speech), ("lexical, on-screen text only", bm25_ocr)):
            results.append(
                {"lang": lang, **summary(name, ranks_of_truth(np.vstack([bm.scores(tokens(d)) for d in desc]), desc))}
            )

        def z(x):
            return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-9)

        zl, zv, zs = z(s_lex), z(s_vis), z(s_sp)
        grid = [(w1, w2) for w1 in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0) for w2 in (0.0, 0.1, 0.2, 0.3, 0.5)]
        mrr = {g: 1.0 / ranks_of_truth(zl + g[0] * zv + g[1] * zs, desc) for g in grid}
        final = np.empty(len(desc))
        chosen = []
        for k in sorted(set(fold)):
            best = max(grid, key=lambda g: mrr[g][fold != k].mean())
            chosen.append(best)
            final[fold == k] = 1.0 / mrr[best][fold == k]
        results.append({"lang": lang, **summary("weighted fusion (CV weights)", final.astype(int))})
        print(f"{lang}: weights (visual, speech) chosen per fold: {chosen}")

        # with the generated descriptions in the index
        s_all = np.vstack([bm25_all.scores(tokens(d)) for d in desc])
        s_gen = np.vstack([bm25_gen.scores(tokens(d)) for d in desc])
        s_sem = q_e5 @ gen_emb.T
        for name, sc in (
            ("lexical, generated descriptions only", s_gen),
            ("semantic (E5), generated descriptions", s_sem),
            ("lexical, transcript + OCR + generated", s_all),
        ):
            results.append({"lang": lang, **summary(name, ranks_of_truth(sc, desc))})
        za, zg = z(s_all), z(s_sem)
        grid3 = [
            (w1, w2, w3) for w1 in (0.0, 0.1, 0.2, 0.3, 0.5) for w2 in (0.0, 0.1, 0.3) for w3 in (0.0, 0.2, 0.5, 1.0)
        ]
        mrr3 = {g: 1.0 / ranks_of_truth(za + g[0] * zv + g[1] * zs + g[2] * zg, desc) for g in grid3}
        final3, chosen3 = np.empty(len(desc)), []
        for k in sorted(set(fold)):
            best = max(grid3, key=lambda g: mrr3[g][fold != k].mean())
            chosen3.append(best)
            final3[fold == k] = 1.0 / mrr3[best][fold == k]
        results.append({"lang": lang, **summary("weighted fusion with generated (CV weights)", final3.astype(int))})
        print(f"{lang}: weights (visual, speech, generated E5) chosen per fold: {chosen3}")
    table = pd.DataFrame(results)
    print(
        f"queries per language: {len(segs)}   segments with on-screen text: {sum(bool(ocr.get(str(r))) for r in segs['row'])}"
    )
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "results" / "retrieval_hybrid.csv", index=False)


if __name__ == "__main__":
    main()
