import colorsys

import numpy as np
import pytest

from nicollier.video import hsv_histograms, luma_stats, rgb_to_hsv


def test_rgb_to_hsv_matches_colorsys():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(200, 3), dtype=np.uint8)
    ours = rgb_to_hsv(rgb)
    ref = np.array([colorsys.rgb_to_hsv(*(c / 255.0)) for c in rgb])
    np.testing.assert_allclose(ours, ref, atol=1e-5)


def test_histograms_are_normalized_and_separate_colors():
    red = np.zeros((1, 10, 10, 3), dtype=np.uint8)
    red[..., 0] = 255
    blue = np.zeros_like(red)
    blue[..., 2] = 255
    hist = hsv_histograms(np.concatenate([red, blue, red]))
    assert hist.shape == (3, 128)
    np.testing.assert_allclose(hist.sum(axis=1), 1.0, rtol=1e-6)
    assert np.abs(hist[0] - hist[2]).sum() == pytest.approx(0.0)
    assert np.abs(hist[0] - hist[1]).sum() == pytest.approx(2.0)


def test_luma_of_black_and_white():
    frames = np.stack([np.zeros((4, 4, 3), np.uint8), np.full((4, 4, 3), 255, np.uint8)])
    mean, std = luma_stats(frames)
    np.testing.assert_allclose(mean, [0.0, 255.0], atol=1e-3)
    np.testing.assert_allclose(std, [0.0, 0.0], atol=1e-3)
