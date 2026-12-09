import numpy as np

from nicollier.boundary_features import novelty_features


def test_novelty_alternating_vs_new():
    # A B A B ... then C C C: a cut inside the alternation is not novel, the cut to C is
    a, b, c = np.eye(3)
    emb = np.array([a, b] * 10 + [c] * 10, dtype=np.float32)
    times = np.arange(len(emb), dtype=float)
    f = novelty_features(times, emb, np.array([10.0, 20.0]), after=5.0, contexts=(60.0,), prefix="nv")
    assert np.isclose(f["nv_60s_fwd"][0], 0.0)
    assert np.isclose(f["nv_60s_fwd"][1], 1.0)
    # the content before the cut to C does not continue after it
    assert np.isclose(f["nv_60s_back"][1], 1.0)


def test_novelty_missing_context_is_nan():
    emb = np.eye(2, dtype=np.float32)
    f = novelty_features(np.array([0.0, 1.0]), emb, np.array([0.0]), after=5.0, contexts=(60.0,), prefix="nv")
    assert np.isnan(f["nv_60s_fwd"][0])


def test_face_features_change_of_person():
    from nicollier.boundary_features import face_features

    a, b = np.eye(2, dtype=np.float32)
    ktimes = np.arange(40, dtype=float)
    face_times = np.arange(40, dtype=float)
    face_emb = np.array([a] * 20 + [b] * 20)
    f = face_features(ktimes, face_times, face_emb, np.array([20.0, 10.0]))
    assert np.isclose(f["face_present_before"][0], 1.0) and np.isclose(f["face_present_after"][0], 1.0)
    assert np.isclose(f["face_change_5s"][0], 1.0) and np.isclose(f["face_change_5s"][1], 0.0)
    assert np.isclose(f["face_novelty_300s_fwd"][0], 1.0) and np.isclose(f["face_novelty_300s_fwd"][1], 0.0)


def test_audio_event_features_music_start():
    from nicollier.boundary_features import audio_event_features

    labels = ["Speech", "Music", "Silence"]
    times = np.arange(1.0, 60.0, 2.0)
    probs = np.zeros((len(times), 3), np.float32)
    probs[times < 30, 0] = 0.9
    probs[times >= 30, 1] = 0.9
    f = audio_event_features(times, probs, labels, np.array([30.0, 10.0]))
    assert f["aevent_music_after"][0] > 0.8 and f["aevent_music_before"][0] < 0.1
    assert f["aevent_music_delta"][0] > 0.8 and abs(f["aevent_music_delta"][1]) < 1e-6
    assert f["aevent_change_6s"][0] > 0.9 and f["aevent_change_6s"][1] < 1e-6
    assert "aevent_jingle_after" not in f
