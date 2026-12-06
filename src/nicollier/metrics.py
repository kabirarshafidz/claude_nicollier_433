"""Evaluation metrics.

Boundary detection is scored like shot boundary detection benchmarks: a
predicted boundary is correct if it lies within ``tol`` seconds of a reference
boundary, with one-to-one matching. On top of that, predictions in
non-indexed parts of a video are discarded (see ``labels.Reference``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nicollier.labels import Reference


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def match_boundaries(pred: np.ndarray, ref: np.ndarray, tol: float) -> list[tuple[int, int]]:
    """Maximum one-to-one matching with ``|pred - ref| <= tol``.

    Returns (pred_index, ref_index) pairs, indices into the input arrays.
    Each reference takes the earliest unmatched prediction in its window,
    which is optimal for intervals on a line.
    """
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    p_order = np.argsort(pred, kind="stable")
    r_order = np.argsort(ref, kind="stable")
    pairs = []
    j = 0
    for r_idx in r_order:
        r = ref[r_idx]
        while j < len(p_order) and pred[p_order[j]] < r - tol:
            j += 1
        if j < len(p_order) and pred[p_order[j]] <= r + tol:
            pairs.append((int(p_order[j]), int(r_idx)))
            j += 1
    return pairs


def _inside_ignored(pred: np.ndarray, ignore: list[tuple[float, float]], tol: float) -> np.ndarray:
    """Predictions strictly inside an ignored interval, farther than ``tol`` from its edges."""
    mask = np.zeros(len(pred), dtype=bool)
    for start, end in ignore:
        mask |= (pred > start + tol) & (pred < end - tol)
    return mask


def evaluate_boundaries(
    pred: np.ndarray, reference: Reference, tol: float = 1.0, strict: bool = False
) -> Counts:
    """Score predicted boundaries (seconds) of one video.

    ``strict=True`` also requires the optional gap edges (sensitivity check).
    """
    pred = np.sort(np.asarray(pred, dtype=float))
    required = reference.required
    optional = reference.optional
    if strict:
        required = np.sort(np.concatenate([required, optional]))
        optional = np.array([])

    pred = pred[~_inside_ignored(pred, reference.ignore, tol)]
    pairs = match_boundaries(pred, required, tol)
    matched = np.zeros(len(pred), dtype=bool)
    matched[[p for p, _ in pairs]] = True
    unmatched = pred[~matched]
    if len(optional):
        near_optional = np.min(np.abs(unmatched[:, None] - optional[None, :]), axis=1) <= tol
        unmatched = unmatched[~near_optional]
    tp = len(pairs)
    return Counts(tp=tp, fp=len(unmatched), fn=len(required) - tp)
