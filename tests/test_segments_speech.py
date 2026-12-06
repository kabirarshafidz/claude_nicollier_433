import numpy as np

from nicollier.segments import speaker_dynamics


def test_speaker_dynamics_many_voices_vs_one():
    one = np.tile(np.array([[1.0, 0.0, 0.0]]), (10, 1))
    many = np.eye(3)[np.arange(10) % 3]
    a, b = speaker_dynamics(one, 60.0), speaker_dynamics(many, 60.0)
    assert a["spk_spread"] < 1e-6 and a["spk_turn_change"] < 1e-6
    assert b["spk_spread"] > 0.5 and np.isclose(b["spk_turn_change"], 1.0)
    assert np.isclose(a["chunks_per_min"], 10.0)
    assert speaker_dynamics(one[:1], 60.0)["spk_spread"] == 0.0
