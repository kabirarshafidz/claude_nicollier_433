import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from judge_boundaries import MAX_WORDS, frame_pair, speech_around  # noqa: E402


def test_frame_pair_brackets_the_candidate():
    times = np.arange(0.0, 10.0, 1.0)
    assert frame_pair(times, 4.5) == (4, 5)
    # a keyframe right at the candidate belongs to neither side
    assert frame_pair(times, 4.0) == (3, 5)
    assert frame_pair(times, 0.1) == (0, 1)
    assert frame_pair(times, 9.9) == (9, 9)


def test_speech_around_keeps_the_words_next_to_the_cut():
    rows = [
        {"start": 0.0, "end": 4.0, "text": "a b c"},
        {"start": 4.0, "end": 9.0, "text": "d e"},
        {"start": 11.0, "end": 14.0, "text": "f g"},
        {"start": 40.0, "end": 45.0, "text": "far"},
    ]
    before, after = speech_around(rows, 10.0)
    assert before == "a b c d e"
    assert after == "f g"
    long_rows = [{"start": 0.0, "end": 9.0, "text": " ".join(str(i) for i in range(100))}]
    before, after = speech_around(long_rows, 9.5)
    assert before.split() == [str(i) for i in range(100 - MAX_WORDS, 100)]
    assert after == "(no speech)"


def test_judge_features_match_and_margin():
    from nicollier.boundary_features import judge_features

    jt = np.array([1.0, 5.0, 30.0])
    lo = np.array([2.0, -1.0, 0.5], dtype=np.float32)
    f = judge_features(jt, lo, np.array([1.0, 5.0, 12.0, 30.0]))
    assert np.allclose(f["judge_logodds"][[0, 1, 3]], [2.0, -1.0, 0.5])
    assert np.isnan(f["judge_logodds"][2])
    # 1 s and 5 s are neighbours; 30 s has no scored neighbour within 10 s
    assert np.allclose(f["judge_margin_10s"][[0, 1]], [3.0, -3.0])
    assert np.isnan(f["judge_margin_10s"][3])
    empty = judge_features(np.array([]), np.array([], dtype=np.float32), np.array([1.0]))
    assert np.isnan(empty["judge_logodds"]).all()


def test_frames_around_stay_on_their_side():
    from judge_boundaries import frames_around

    times = np.arange(0.0, 20.0, 1.0)
    assert frames_around(times, 10.2) == [4, 8, 12, 16]
    # near the start, the frames before collapse onto the first one
    assert frames_around(times, 0.5) == [0, 0, 2, 6]
    assert frames_around(times, 19.5)[2:] == [19, 19]
