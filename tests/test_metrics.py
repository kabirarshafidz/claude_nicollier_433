import numpy as np
import pytest

from nicollier.labels import Reference
from nicollier.metrics import Counts, evaluate_boundaries, match_boundaries


def test_matching_is_one_to_one_and_maximal():
    # Greedy-by-distance would match 1.9 to 2.0 and lose a pair.
    pairs = match_boundaries(np.array([1.9, 2.8]), np.array([1.0, 2.0]), tol=1.0)
    assert len(pairs) == 2
    assert len(match_boundaries(np.array([5.0, 5.1]), np.array([5.0]), tol=1.0)) == 1


def test_perfect_and_empty():
    ref = Reference(np.array([10.0, 20.0]), np.array([]), [])
    assert evaluate_boundaries(np.array([10.2, 19.5]), ref).f1 == 1.0
    empty = evaluate_boundaries(np.array([]), ref)
    assert (empty.tp, empty.fp, empty.fn, empty.f1) == (0, 0, 2, 0.0)


def test_ignored_gap_and_optional_edges():
    ref = Reference(np.array([10.0]), np.array([60.0, 180.0]), [(60.0, 180.0)])
    pred = np.array([10.3, 60.5, 100.0, 150.0, 179.8, 300.0])
    counts = evaluate_boundaries(pred, ref, tol=1.0)
    # 10.3 matches; 60.5 and 179.8 sit on optional edges; 100 and 150 are in the gap;
    # 300 is a real false positive.
    assert (counts.tp, counts.fp, counts.fn) == (1, 1, 0)
    strict = evaluate_boundaries(pred, ref, tol=1.0, strict=True)
    assert (strict.tp, strict.fp, strict.fn) == (3, 1, 0)


def test_counts_sum_is_micro_average():
    total = Counts(3, 1, 0) + Counts(1, 1, 2)
    assert total.as_dict()["precision"] == pytest.approx(4 / 6)
    assert total.recall == pytest.approx(4 / 6)
