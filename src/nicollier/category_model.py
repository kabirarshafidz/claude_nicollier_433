"""Hierarchical category model (C8 to C10 in scripts/train_categories.py).

The archivists use one content category per tape in 88 of the 93 tapes that
have content segments, and the rare categories occur on only a handful of
tapes. A flat segment classifier on ~3000 dimensions over-fits the few tapes
of a rare category, so the decision is split in two:

1. per segment: cutaway ("Plan de coupe") or content, logistic regression on
   the segment and tape SigLIP embeddings and the tabular features (C5);
2. per tape: the content category, logistic regression with one row per
   training tape on 16 tape-level features, optionally with the tape's mean
   SigLIP and speech (E5) embeddings and a stronger regularization (C9),
   optionally with the 4 zero-shot Qwen3-VL tape category probabilities (C10).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nicollier.segments import column_sets

CUTAWAY = "Plan de coupe"


def split_columns(table: pd.DataFrame, classes: list[str], vlm: bool = False) -> dict[str, list[str]]:
    hand, zs, video = column_sets(table, classes, vlm=vlm)
    speech = [c for c in hand + video if "spk_" in c or "chunks_per_min" in c]
    hand = [c for c in hand if c not in speech]
    video = [c for c in video if c not in speech]
    tape = [c for c in video + speech if c.startswith("video_")]
    return {"hand": hand, "zs": zs, "video": video, "speech": speech, "tape": tape}


class HierarchicalCategoryModel:
    def __init__(self, tape_embeddings: bool = True, vlm: bool = False):
        self.tape_embeddings = tape_embeddings
        self.vlm = vlm

    def _segment_design(self, table, emb, vemb):
        c = self.cols
        return np.hstack([emb, vemb, table[c["hand"] + c["zs"] + c["video"]].fillna(0).to_numpy(dtype=float)])

    def _tape_design(self, table, vemb, tvemb):
        """One row per tape (first segment of each tape), in order of appearance."""
        first = pd.Series(np.arange(len(table))).groupby(table["file_id"].to_numpy()).first()
        x = table[self.cols["tape"]].fillna(0).to_numpy(dtype=float)[first.to_numpy()]
        if self.tape_embeddings:
            x = np.hstack([x, vemb[first.to_numpy()], tvemb[first.to_numpy()]])
        return first.index.to_numpy(), x

    def fit(self, table, emb, vemb, tvemb, classes):
        y = table["category"].to_numpy()
        self.cols = split_columns(table, classes, vlm=self.vlm)
        is_cut = y == CUTAWAY
        self.cutaway = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced")
        )
        self.cutaway.fit(self._segment_design(table, emb, vemb), is_cut)
        weights = np.expm1(table["duration_log"].to_numpy())
        content = (
            pd.DataFrame(
                {"file_id": table["file_id"].to_numpy()[~is_cut], "category": y[~is_cut], "w": weights[~is_cut]}
            )
            .groupby(["file_id", "category"])["w"]
            .sum()
        )
        tape_label = content.groupby(level=0).idxmax().map(lambda ix: ix[1])
        tapes, x = self._tape_design(table, vemb, tvemb)
        keep = np.isin(tapes, tape_label.index)
        self.tape = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.01 if self.tape_embeddings else 1.0, max_iter=5000, class_weight="balanced"),
        )
        self.tape.fit(x[keep], tape_label.loc[tapes[keep]].to_numpy())
        return self

    def predict(self, table, emb, vemb, tvemb) -> np.ndarray:
        cut = self.cutaway.predict(self._segment_design(table, emb, vemb)).astype(bool)
        tapes, x = self._tape_design(table, vemb, tvemb)
        tape_pred = dict(zip(tapes, self.tape.predict(x)))
        content = np.array([tape_pred[f] for f in table["file_id"]], dtype=object)
        return np.where(cut, CUTAWAY, content).astype(object)
