import numpy as np

from nicollier.cuts import dark_run_boundaries, histogram_distance, peak_times, uniform_boundaries
from nicollier.dataset import make_folds


def test_histogram_distance_detects_a_cut():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    hist = np.stack([a, a, a, b, b])
    np.testing.assert_allclose(histogram_distance(hist), [0, 0, 0, 1, 0])


def test_peak_times_non_maximum_suppression():
    times = np.arange(10) * 0.1
    scores = np.array([0, 0.6, 0.9, 0.7, 0, 0, 0, 0.8, 0, 0])
    np.testing.assert_allclose(peak_times(times, scores, threshold=0.5, min_gap=0.3), [0.2, 0.7])


def test_uniform_and_dark_runs():
    np.testing.assert_allclose(uniform_boundaries(10.0, 3.0), [3, 6, 9])
    times = np.arange(20) * 0.1
    luma = np.full(20, 100.0)
    luma[5:9] = 5.0  # 0.4 s of black, new shot at t = 0.9
    luma[15:16] = 5.0  # too short
    np.testing.assert_allclose(dark_run_boundaries(times, luma, min_length=0.2), [0.9])


def test_folds_are_deterministic_and_balanced():
    ids = [str(i) for i in range(23)]
    folds = make_folds(ids, k=5, seed=0)
    assert folds == make_folds(list(reversed(ids)), k=5, seed=0)
    counts = np.bincount(list(folds.values()))
    assert counts.max() - counts.min() <= 1
