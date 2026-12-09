"""Acceptance tests for scripts/summarize_nested.py (fabricated numbers only)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_nested import NESTED, load_results, summarize  # noqa: E402

COLUMNS = ["method", "n_seeds", "F1@2s_mean", "F1@2s_std", "F1@1s_mean", "F1@5s_mean", "times_chosen"]


def _seed(seed, f1, chosen):
    """Rows of one result file: one per candidate with a fixed choice, plus the nested selection."""
    rows = []
    for method, value in f1.items():
        rows.append(
            {
                "method": method,
                "seed": seed,
                "F1@1s": value - 0.1,
                "F1@2s": value,
                "F1@5s": value + 0.1,
                "P@2s": 0.5,
                "R@2s": 0.5,
                "times_chosen": np.nan if method == NESTED else chosen.count(method),
                "chosen": ",".join(chosen) if method == NESTED else "",
            }
        )
    return rows


def _results():
    return pd.DataFrame(
        _seed(0, {"LR": 0.40, "GB-bag": 0.45, NESTED: 0.44}, ["GB-bag"] * 4 + ["LR"])
        + _seed(1, {"LR": 0.42, "GB-bag": 0.47, NESTED: 0.47}, ["GB-bag"] * 5)
    )


def test_nested_name():
    assert NESTED == "nested selection"


def test_load_results(tmp_path):
    a, b = tmp_path / "nested_selection_seed0.csv", tmp_path / "nested_selection_seed1.csv"
    results = _results()
    results[results["seed"] == 0].to_csv(a, index=False)
    results[results["seed"] == 1].to_csv(b, index=False)
    out = load_results([a, b])
    assert len(out) == 6
    assert set(out["method"]) == {"LR", "GB-bag", NESTED}


def test_load_results_empty():
    with pytest.raises(ValueError):
        load_results([])


def test_summarize():
    out = summarize(_results())
    assert list(out.columns) == COLUMNS
    assert list(out["method"]) == ["GB-bag", NESTED, "LR"]  # best mean F1@2s first
    assert list(out.index) == [0, 1, 2]
    bag = out.iloc[0]
    assert bag["n_seeds"] == 2
    assert bag["F1@2s_mean"] == pytest.approx(0.46)
    assert bag["F1@2s_std"] == pytest.approx(np.std([0.45, 0.47], ddof=1))
    assert bag["F1@1s_mean"] == pytest.approx(0.36)
    assert bag["F1@5s_mean"] == pytest.approx(0.56)
    assert bag["times_chosen"] == 9  # outer folds won over both seeds
    assert out.iloc[2]["times_chosen"] == 1
    assert np.isnan(out.iloc[1]["times_chosen"])  # not a candidate


def test_one_seed_gives_nan_std():
    out = summarize(_results().query("seed == 0"))
    assert out["n_seeds"].tolist() == [1, 1, 1]
    assert out["F1@2s_std"].isna().all()


def test_ties_sorted_by_method():
    rows = _seed(0, {"GB": 0.45, "GB-bag": 0.45, NESTED: 0.40}, ["GB"] * 5)
    assert list(summarize(pd.DataFrame(rows))["method"]) == ["GB", "GB-bag", NESTED]


def test_duplicate_method_and_seed_raises():
    results = _results()
    with pytest.raises(ValueError):
        summarize(pd.concat([results, results.iloc[:1]], ignore_index=True))
