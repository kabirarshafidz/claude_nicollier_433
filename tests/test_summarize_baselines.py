"""Acceptance tests for scripts/summarize_baselines.py (fabricated numbers only)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_baselines import METRICS, frame_baselines, load_seed, summarize  # noqa: E402


def _frame_table(f1_at_2s):
    rows = []
    for method, base in (("B0 uniform", 0.01), ("B1 histogram cuts", f1_at_2s)):
        for tol, shift in ((1.0, -0.05), (2.0, 0.0), (5.0, 0.03)):
            rows.append(
                {"method": method, "tol": tol, "precision": base + 0.02, "recall": base - 0.01, "f1": base + shift}
            )
    return pd.DataFrame(rows)


def _candidate_table(seed, f1_at_2s):
    return pd.DataFrame(
        [
            {
                "method": m,
                "seed": seed,
                "F1@1s": f - 0.04,
                "F1@2s": f,
                "F1@5s": f + 0.02,
                "P@2s": f + 0.01,
                "R@2s": f - 0.02,
            }
            for m, f in (("B3 TransNetV2 peaks", 0.1), ("B4 SigLIP change 15 s (unsupervised)", f1_at_2s))
        ]
    )


def test_frame_baselines_takes_f1_at_each_tolerance_and_p_r_at_2s():
    out = frame_baselines(_frame_table(0.2)).set_index("method")
    assert list(out.index) == ["B0 uniform", "B1 histogram cuts"]
    assert out.loc["B1 histogram cuts", "F1@1s"] == pytest.approx(0.15)
    assert out.loc["B1 histogram cuts", "F1@2s"] == pytest.approx(0.2)
    assert out.loc["B1 histogram cuts", "F1@5s"] == pytest.approx(0.23)
    assert out.loc["B1 histogram cuts", "P@2s"] == pytest.approx(0.22)
    assert out.loc["B1 histogram cuts", "R@2s"] == pytest.approx(0.19)


def test_frame_baselines_rejects_a_missing_tolerance():
    table = _frame_table(0.2)
    with pytest.raises(ValueError, match="no row for tolerance"):
        frame_baselines(table[table["tol"] != 5.0])


def test_load_seed_and_summarize(tmp_path):
    for seed, f in enumerate((0.20, 0.22, 0.24)):
        _frame_table(f).to_csv(tmp_path / f"baselines_seed{seed}.csv", index=False)
        _candidate_table(seed, f + 0.05).to_csv(tmp_path / f"boundary_baselines_seed{seed}.csv", index=False)
    results = pd.concat([load_seed(tmp_path, s) for s in range(3)], ignore_index=True)
    assert len(results) == 12
    summary = summarize(results).set_index("method")
    assert list(summary.index) == [
        "B0 uniform",
        "B1 histogram cuts",
        "B3 TransNetV2 peaks",
        "B4 SigLIP change 15 s (unsupervised)",
    ]
    assert (summary["n_seeds"] == 3).all()
    assert summary.loc["B1 histogram cuts", "F1@2s_mean"] == pytest.approx(0.22)
    assert summary.loc["B1 histogram cuts", "F1@2s_std"] == pytest.approx(np.std([0.20, 0.22, 0.24], ddof=1))
    assert summary.loc["B4 SigLIP change 15 s (unsupervised)", "F1@2s_mean"] == pytest.approx(0.27)
    assert summary.loc["B0 uniform", "F1@2s_std"] == pytest.approx(0.0)
    for m in METRICS:
        assert f"{m}_mean" in summary.columns and f"{m}_std" in summary.columns


def test_summarize_rejects_duplicated_seeds():
    results = pd.DataFrame([{"method": "B1", "seed": 0, **{m: 0.1 for m in METRICS}}] * 2)
    with pytest.raises(ValueError, match="same"):
        summarize(results)
