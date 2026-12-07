"""Acceptance tests for scripts/summarize_models.py (fabricated numbers only)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_models import METRICS, kind_from_filename, load_results, summarize  # noqa: E402


def _rows(kind, f1s, features="base + judge"):
    return [
        {
            "features": features,
            "kind": kind,
            "seed": s,
            "F1@1s": f - 0.1,
            "F1@2s": f,
            "F1@5s": f + 0.1,
            "P@2s": f + 0.05,
            "R@2s": f - 0.05,
        }
        for s, f in enumerate(f1s)
    ]


def test_metrics_are_the_ones_reported():
    assert METRICS == ("F1@1s", "F1@2s", "F1@5s", "P@2s", "R@2s")


@pytest.mark.parametrize(
    "name, kind",
    [
        ("feature_sets_base_GB-bag+judge_seed3.csv", "GB-bag"),
        ("feature_sets_base_LR+judge_seed0.csv", "LR"),
        ("feature_sets_base_GB-slow-mf_seed2.csv", "GB-slow-mf"),
        ("feature_sets_base_GB+judge_gaps1-3-10_seed4.csv", "GB"),
        ("/some/dir/feature_sets_base_GB-bag10+judge+judge2_seed1.csv", "GB-bag10"),
    ],
)
def test_kind_from_filename(name, kind):
    assert kind_from_filename(name) == kind


def test_kind_from_filename_rejects_other_files():
    with pytest.raises(ValueError):
        kind_from_filename("feature_sets_drop_GB-bag+judge_seed0.csv")


def test_summarize_means_stds_and_order():
    table = pd.DataFrame(_rows("LR", [0.30, 0.32, 0.34]) + _rows("GB-bag", [0.46, 0.47, 0.48]))
    out = summarize(table)
    assert list(out["kind"]) == ["GB-bag", "LR"]  # best F1@2s first
    assert list(out.index) == [0, 1]
    assert list(out["n_seeds"]) == [3, 3]
    assert list(out["features"]) == ["base + judge", "base + judge"]
    best = out.iloc[0]
    assert best["F1@2s_mean"] == pytest.approx(0.47)
    assert best["F1@2s_std"] == pytest.approx(np.std([0.46, 0.47, 0.48], ddof=1))
    assert best["F1@5s_mean"] == pytest.approx(0.57)
    for m in METRICS:
        assert f"{m}_mean" in out.columns and f"{m}_std" in out.columns


def test_summarize_keeps_feature_sets_apart():
    table = pd.DataFrame(_rows("GB-bag", [0.45, 0.47], "base") + _rows("GB-bag", [0.46, 0.48]))
    out = summarize(table)
    assert len(out) == 2
    assert set(out["features"]) == {"base", "base + judge"}


def test_single_seed_has_undefined_std():
    out = summarize(pd.DataFrame(_rows("GB", [0.40])))
    assert out.loc[0, "n_seeds"] == 1
    assert np.isnan(out.loc[0, "F1@2s_std"])


def test_duplicate_seed_raises():
    table = pd.DataFrame(_rows("LR", [0.30, 0.32]) + _rows("LR", [0.31]))
    with pytest.raises(ValueError):
        summarize(table)


def test_load_results_adds_kind_from_filename(tmp_path):
    pd.DataFrame(_rows("ignored", [0.40])).drop(columns="kind").to_csv(
        tmp_path / "feature_sets_base_GB-slow+judge_seed0.csv", index=False
    )
    pd.DataFrame(_rows("GB-bag", [0.45])).to_csv(tmp_path / "feature_sets_base_GB-bag+judge_seed0.csv", index=False)
    out = load_results(sorted(tmp_path.glob("*.csv")))
    assert sorted(out["kind"]) == ["GB-bag", "GB-slow"]
    assert len(out) == 2


def test_load_results_needs_files():
    with pytest.raises(ValueError):
        load_results([])
