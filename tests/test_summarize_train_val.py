"""Acceptance tests for scripts/summarize_train_val.py (fabricated numbers only)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_train_val import SPLITS, load_results, summarize  # noqa: E402

COLUMNS = [
    "kind",
    "features",
    "n_seeds",
    "train_mean",
    "train_std",
    "validation_mean",
    "validation_std",
    "test_mean",
    "test_std",
    "gap_mean",
    "gap_std",
]


def _rows(kind, train, validation, test, features="base + judge"):
    """One row per (seed, split); the lists give F1@2s per seed."""
    rows = []
    for seed, values in enumerate(zip(train, validation, test)):
        for split, f1 in zip(SPLITS, values):
            rows.append({"kind": kind, "features": features, "seed": seed, "split": split, "F1@2s": f1, "P@2s": 0.5})
    return rows


def test_splits_order():
    assert SPLITS == ("train", "validation", "test")


def test_load_results_concatenates(tmp_path):
    a, b = tmp_path / "train_vs_validation_LR_seed0.csv", tmp_path / "train_vs_validation_LR_seed1.csv"
    pd.DataFrame(_rows("LR", [0.5], [0.4], [0.41])).to_csv(a, index=False)
    pd.DataFrame(_rows("LR", [0.6], [0.45], [0.43])).to_csv(b, index=False)
    out = load_results([a, b])
    assert len(out) == 6
    assert set(out["split"]) == set(SPLITS)


def test_load_results_empty():
    with pytest.raises(ValueError):
        load_results([])


def test_summarize_values_and_columns():
    results = pd.DataFrame(
        _rows("GB-bag", [0.9, 0.8, 0.7], [0.5, 0.4, 0.45], [0.46, 0.47, 0.45])
        + _rows("LR", [0.42, 0.44, 0.40], [0.40, 0.41, 0.39], [0.41, 0.40, 0.40])
    )
    out = summarize(results)
    assert list(out.columns) == COLUMNS
    assert list(out.index) == [0, 1]
    assert list(out["kind"]) == ["GB-bag", "LR"]  # best test F1 first
    gb = out.iloc[0]
    assert gb["n_seeds"] == 3
    assert gb["train_mean"] == pytest.approx(0.8)
    assert gb["train_std"] == pytest.approx(0.1)
    assert gb["validation_mean"] == pytest.approx(0.45)
    assert gb["test_mean"] == pytest.approx(0.46)
    gaps = np.array([0.9 - 0.46, 0.8 - 0.47, 0.7 - 0.45])
    assert gb["gap_mean"] == pytest.approx(gaps.mean())
    assert gb["gap_std"] == pytest.approx(gaps.std(ddof=1))


def test_gap_is_paired_by_seed():
    # Same train and test values per split, but paired differently across seeds:
    # the gap must use train and test of the same seed.
    results = pd.DataFrame(_rows("GB", [0.9, 0.5], [0.4, 0.4], [0.5, 0.1]))
    gb = summarize(results).iloc[0]
    assert gb["gap_mean"] == pytest.approx(((0.9 - 0.5) + (0.5 - 0.1)) / 2)
    assert gb["gap_std"] == pytest.approx(0.0)


def test_one_seed_gives_nan_std():
    out = summarize(pd.DataFrame(_rows("LR", [0.5], [0.4], [0.41])))
    assert out.loc[0, "n_seeds"] == 1
    assert np.isnan(out.loc[0, "train_std"])
    assert np.isnan(out.loc[0, "gap_std"])


def test_ties_sorted_by_kind():
    results = pd.DataFrame(_rows("GB", [0.6], [0.4], [0.4]) + _rows("GB-bag", [0.7], [0.4], [0.4]))
    assert list(summarize(results)["kind"]) == ["GB", "GB-bag"]


def test_duplicate_row_raises():
    rows = _rows("LR", [0.5], [0.4], [0.41])
    with pytest.raises(ValueError):
        summarize(pd.DataFrame(rows + rows[:1]))


def test_missing_split_raises():
    rows = [
        r
        for r in _rows("LR", [0.5, 0.6], [0.4, 0.4], [0.41, 0.42])
        if not (r["seed"] == 1 and r["split"] == "validation")
    ]
    with pytest.raises(ValueError):
        summarize(pd.DataFrame(rows))


def test_unknown_split_raises():
    rows = _rows("LR", [0.5], [0.4], [0.41])
    rows[0]["split"] = "dev"
    with pytest.raises(ValueError):
        summarize(pd.DataFrame(rows))
