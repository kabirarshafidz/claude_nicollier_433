"""Acceptance tests for scripts/summarize_ablation.py (fabricated numbers only)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_ablation import ablation_table, load_results, removed_group  # noqa: E402


def _seed(seed, full, without):
    rows = [{"features": "base", "seed": seed, "F1@2s": full}]
    rows += [{"features": f"base without {g}", "seed": seed, "F1@2s": f} for g, f in without.items()]
    return rows


def test_removed_group():
    assert removed_group("base without cut") == "cut"
    assert removed_group("base without judge") == "judge"
    assert removed_group("base") is None


def test_deltas_are_paired_by_seed():
    table = pd.DataFrame(
        _seed(0, 0.45, {"sem": 0.40, "cut": 0.46, "judge": 0.44})
        + _seed(1, 0.47, {"sem": 0.41, "cut": 0.46, "judge": 0.47})
    )
    out = ablation_table(table)
    assert list(out["removed_group"]) == ["sem", "judge", "cut"]  # most useful group first
    assert list(out.index) == [0, 1, 2]
    sem = out.iloc[0]
    assert sem["n_seeds"] == 2
    assert sem["F1@2s_mean"] == pytest.approx(0.405)
    assert sem["delta_mean"] == pytest.approx(-0.055)
    assert sem["delta_std"] == pytest.approx(np.std([-0.05, -0.06], ddof=1))
    assert sem["n_seeds_worse"] == 2
    judge = out.iloc[1]
    assert judge["delta_mean"] == pytest.approx(-0.005)
    assert judge["n_seeds_worse"] == 1  # a delta of exactly 0 is not worse
    cut = out.iloc[2]
    assert cut["delta_mean"] == pytest.approx(0.0)
    assert cut["n_seeds_worse"] == 1


def test_columns():
    out = ablation_table(pd.DataFrame(_seed(0, 0.45, {"sem": 0.40})))
    assert list(out.columns) == ["removed_group", "n_seeds", "F1@2s_mean", "delta_mean", "delta_std", "n_seeds_worse"]
    assert np.isnan(out.loc[0, "delta_std"])  # one seed: spread undefined


def test_group_missing_for_one_seed():
    table = pd.DataFrame(_seed(0, 0.45, {"sem": 0.40, "cut": 0.44}) + _seed(1, 0.47, {"sem": 0.42}))
    out = ablation_table(table).set_index("removed_group")
    assert out.loc["sem", "n_seeds"] == 2
    assert out.loc["cut", "n_seeds"] == 1


def test_missing_full_model_raises():
    table = pd.DataFrame(_seed(0, 0.45, {"sem": 0.40}) + [{"features": "base without sem", "seed": 1, "F1@2s": 0.4}])
    with pytest.raises(ValueError):
        ablation_table(table)


def test_duplicate_row_raises():
    table = pd.DataFrame(_seed(0, 0.45, {"sem": 0.40}) + [{"features": "base without sem", "seed": 0, "F1@2s": 0.41}])
    with pytest.raises(ValueError):
        ablation_table(table)


def test_load_results(tmp_path):
    pd.DataFrame(_seed(0, 0.45, {"sem": 0.40})).to_csv(
        tmp_path / "feature_sets_drop_GB-bag+judge_seed0.csv", index=False
    )
    pd.DataFrame(_seed(1, 0.47, {"sem": 0.41})).to_csv(
        tmp_path / "feature_sets_drop_GB-bag+judge_seed1.csv", index=False
    )
    out = load_results(sorted(tmp_path.glob("*.csv")))
    assert len(out) == 4
    with pytest.raises(ValueError):
        load_results([])
