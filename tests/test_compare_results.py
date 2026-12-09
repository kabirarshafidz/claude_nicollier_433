"""Acceptance tests for scripts/compare_results.py (fabricated numbers only)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_results import DEFAULT_FILES, SAME, compare_files, compare_frames, main  # noqa: E402


def table(**overrides):
    data = {"method": ["B4", "GB-bag"], "F1@2s": [0.259, 0.466], "CI95": ["[0.1, 0.3]", "[0.4, 0.5]"]}
    data.update(overrides)
    return pd.DataFrame(data)


def test_identical_tables_are_the_same():
    r = compare_frames(table(), table())
    assert r["status"] == SAME
    assert r["max_abs_diff"] == 0.0
    assert r["extra_columns"] == ""


def test_difference_within_tolerance_is_the_same():
    r = compare_frames(table(), table(**{"F1@2s": [0.2595, 0.466]}), tol=1e-3)
    assert r["status"] == SAME
    assert r["max_abs_diff"] == pytest.approx(0.0005)


def test_difference_above_tolerance_is_different():
    r = compare_frames(table(), table(**{"F1@2s": [0.259, 0.470]}), tol=1e-3)
    assert r["status"] == "different"
    assert r["max_abs_diff"] == pytest.approx(0.004)


def test_text_columns_must_match_exactly():
    r = compare_frames(table(), table(method=["B4", "GB-slow"]))
    assert r["status"] == "different"
    r = compare_frames(table(), table(CI95=["[0.1, 0.3]", "[0.4, 0.6]"]))
    assert r["status"] == "different"


def test_extra_columns_are_allowed_and_listed():
    new = table()
    new.insert(1, "kind", ["none", "GB-bag"])
    r = compare_frames(table(), new)
    assert r["status"] == SAME
    assert r["extra_columns"] == "kind"


def test_missing_column_is_reported():
    r = compare_frames(table(), table().drop(columns="CI95"))
    assert r["status"].startswith("missing columns")
    assert "CI95" in r["status"]


def test_different_number_of_rows_is_reported():
    r = compare_frames(table(), table().iloc[:1])
    assert r["status"].startswith("different rows")


def test_nan_equals_nan_but_not_a_number():
    ref = table(**{"F1@2s": [np.nan, 0.466]})
    assert compare_frames(ref, ref.copy())["status"] == SAME
    r = compare_frames(ref, table())
    assert r["status"] == "different"
    assert r["max_abs_diff"] == np.inf


def test_missing_text_on_both_sides_is_equal(tmp_path):
    ref = pd.DataFrame({"method": ["GB", "nested"], "chosen": [None, "GB,GB"]})
    ref.to_csv(tmp_path / "a.csv", index=False)
    a = pd.read_csv(tmp_path / "a.csv")
    assert compare_frames(a, pd.read_csv(tmp_path / "a.csv"))["status"] == SAME
    assert compare_frames(a, a.assign(chosen=["GB", "GB,GB"]))["status"] == "different"


def test_compare_files_reports_missing_files(tmp_path):
    ref, new = tmp_path / "ref", tmp_path / "new"
    ref.mkdir()
    new.mkdir()
    table().to_csv(ref / "a.csv", index=False)
    table().to_csv(new / "a.csv", index=False)
    table().to_csv(ref / "b.csv", index=False)
    table().to_csv(new / "c.csv", index=False)
    out = compare_files(ref, new, ["a.csv", "b.csv", "c.csv"])
    assert list(out.columns) == ["file", "status", "max_abs_diff", "extra_columns"]
    assert list(out["file"]) == ["a.csv", "b.csv", "c.csv"]
    assert list(out["status"]) == [SAME, "missing reproduced file", "missing reference file"]


def test_main_exit_code(tmp_path, capsys):
    ref, new = tmp_path / "ref", tmp_path / "new"
    ref.mkdir()
    new.mkdir()
    table().to_csv(ref / "a.csv", index=False)
    table().to_csv(new / "a.csv", index=False)
    assert main(["--reference", str(ref), "--reproduced", str(new), "--files", "a.csv"]) == 0
    assert "1 of 1 files reproduced" in capsys.readouterr().out
    table(**{"F1@2s": [0.3, 0.466]}).to_csv(new / "a.csv", index=False)
    assert main(["--reference", str(ref), "--reproduced", str(new), "--files", "a.csv"]) == 1


def test_default_files_cover_the_report_stages():
    assert len(DEFAULT_FILES) == 12
    for name in ("boundaries.csv", "baselines.csv", "categories.csv", "end_to_end.csv", "catalogue_descriptions.csv"):
        assert name in DEFAULT_FILES
    assert sum(f.startswith("feature_sets_base_GB-bag+judge_seed") for f in DEFAULT_FILES) == 5
