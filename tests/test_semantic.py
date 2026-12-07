"""Tests of nicollier.semantic on fabricated texts and arrays (no model, no archive data)."""

import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from nicollier.semantic import (
    cosine_rows,
    cross_video_pairs,
    pair_similarities,
    rescaled,
    semantic_scores,
    summarize,
)


def fake_embed(texts):
    """Bag of words hashed into 64 dimensions: shared words give a higher cosine."""
    out = np.zeros((len(texts), 64))
    for i, text in enumerate(texts):
        for word in text.lower().split():
            out[i, zlib.crc32(word.encode()) % 64] += 1.0
    return out


def test_module_imports_without_torch():
    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['transformers'] = None; "
        "import nicollier.semantic as s; print(s.TEXT_MODEL)"
    )
    src = str(Path(__file__).resolve().parents[1] / "src")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": src})
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "intfloat/multilingual-e5-base"


def test_cosine_rows():
    a = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    b = np.array([[2.0, 0.0], [-1.0, 1.0], [1.0, 0.0]])
    assert np.allclose(cosine_rows(a, b), [1.0, 0.0, 0.0])


def test_cosine_rows_shape_mismatch():
    with pytest.raises(ValueError):
        cosine_rows(np.ones((2, 3)), np.ones((3, 3)))


def test_cross_video_pairs_never_within_a_video():
    groups = ["a"] * 7 + ["b"] * 2 + ["c"] * 3
    for seed in range(20):
        pairs = cross_video_pairs(groups, seed)
        assert pairs.shape == (len(groups),)
        assert all(groups[i] != groups[j] for i, j in enumerate(pairs))


def test_cross_video_pairs_deterministic():
    groups = np.repeat(np.arange(10), 5)
    assert np.array_equal(cross_video_pairs(groups, 3), cross_video_pairs(groups, 3))
    assert not np.array_equal(cross_video_pairs(groups, 3), cross_video_pairs(groups, 4))


def test_cross_video_pairs_reaches_every_other_video():
    groups = [1, 2, 2, 3, 3, 3]
    seen = {j for seed in range(200) for j in cross_video_pairs(groups, seed)[:1]}
    assert seen == {1, 2, 3, 4, 5}


def test_cross_video_pairs_single_video():
    with pytest.raises(ValueError):
        cross_video_pairs([7, 7, 7])
    with pytest.raises(ValueError):
        cross_video_pairs([])


def test_rescaled():
    assert rescaled(0.88, 0.80) == pytest.approx(0.40)
    assert rescaled(0.80, 0.80) == 0.0
    assert rescaled(1.0, 0.5) == 1.0
    assert rescaled(0.7, 0.8) < 0
    with pytest.raises(ValueError):
        rescaled(1.0, 1.0)


def test_summarize():
    s = summarize(np.array([0.9, 0.86]), np.array([0.8, 0.8]))
    assert s["sem"] == pytest.approx(0.88)
    assert s["sem_shuf"] == pytest.approx(0.80)
    assert s["sem_resc"] == pytest.approx(0.40)


def test_pair_similarities_length_check():
    with pytest.raises(ValueError):
        pair_similarities(np.ones((3, 2)), np.ones((3, 2)), [0, 1])


def test_identical_descriptions_score_one():
    texts = ["red rocket launch", "press conference room", "astronaut training pool", "title card countdown"]
    s = semantic_scores(texts, texts, groups=[0, 0, 1, 1], embed=fake_embed)
    assert s["sem"] == pytest.approx(1.0)
    assert s["sem_shuf"] < 1.0
    assert s["sem_resc"] == pytest.approx(1.0)


def test_matching_pairs_beat_shuffled_pairs():
    ref = [
        "launch of the shuttle from the pad",
        "interview of the astronaut in the studio",
        "training in the water tank with suits",
        "press conference after the mission",
        "color bars and test tone",
        "landing of the shuttle on the runway",
    ]
    hyp = [
        "shuttle launch from the pad",
        "astronaut interview in a studio",
        "suits training in the water tank",
        "press conference after a mission",
        "test tone with color bars",
        "shuttle landing on a runway",
    ]
    s = semantic_scores(hyp, ref, groups=[0, 1, 2, 3, 4, 5], embed=fake_embed)
    assert s["sem"] > s["sem_shuf"]
    assert 0 < s["sem_resc"] <= 1


def test_semantic_scores_input_checks():
    with pytest.raises(ValueError):
        semantic_scores(["a"], ["a", "b"], groups=[0, 1], embed=fake_embed)
    with pytest.raises(ValueError):
        semantic_scores([], [], groups=[], embed=fake_embed)
