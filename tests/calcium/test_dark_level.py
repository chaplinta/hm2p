"""Tests for hm2p.calcium.dark_level (synthetic traces with a known offset)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.calcium.dark_level import (
    MIN_ROIS,
    effective_pixels,
    estimate_dark_level,
    level_from_noise,
)


def _recording(offset, n_rois=80, n_frames=1500, seed=0, extra_noise=0.0):
    """ROI traces with photon noise: variance per pixel = 3 x light."""
    rng = np.random.default_rng(seed)
    light = rng.uniform(5, 120, n_rois)
    stat = [{"lam": rng.uniform(0.5, 1.5, rng.integers(20, 90))} for _ in range(n_rois)]
    n = effective_pixels(stat)
    sd = np.sqrt((3.0 * light + extra_noise) / n)
    F = offset + light[:, None] + sd[:, None] * rng.standard_normal((n_rois, n_frames))
    return F.astype(np.float32), stat


class TestEffectivePixels:
    def test_equal_weights_count_every_pixel(self):
        np.testing.assert_allclose(effective_pixels([{"lam": np.full(12, 0.3)}]), [12.0])

    def test_uneven_weights_count_fewer(self):
        assert effective_pixels([{"lam": np.array([1.0, 0.0, 0.0])}])[0] == pytest.approx(1.0)

    def test_shared_pixels_are_left_out_unless_nothing_remains(self):
        lam = np.ones(10)
        shared = np.arange(10) < 4
        got = effective_pixels(
            [{"lam": lam, "overlap": shared}, {"lam": lam, "overlap": np.ones(10, bool)}]
        )
        np.testing.assert_allclose(got, [6.0, 10.0])


class TestLevelFromNoise:
    @settings(max_examples=15, deadline=None)
    @given(offset=st.floats(0, 80), seed=st.integers(0, 1000))
    def test_finds_a_known_offset(self, offset, seed):
        F, stat = _recording(offset, seed=seed)
        assert level_from_noise(F, effective_pixels(stat)) == pytest.approx(offset, abs=3.0)

    def test_transients_do_not_move_it(self):
        F, stat = _recording(40.0)
        for start in range(50, 1500, 200):
            F[::3, start : start + 15] *= 2.5
        assert level_from_noise(F, effective_pixels(stat)) == pytest.approx(40.0, abs=4.0)

    def test_bad_frames_are_left_out(self):
        F, stat = _recording(40.0)
        bad = np.arange(1500) >= 500
        F[:, bad] = np.random.default_rng(1).normal(5, 50, (80, 1000))
        assert level_from_noise(F, effective_pixels(stat), bad) == pytest.approx(40.0, abs=4.0)

    def test_noise_without_light_lowers_it(self):
        F, stat = _recording(40.0, extra_noise=30.0)
        assert level_from_noise(F, effective_pixels(stat)) < 36.0

    def test_not_available(self):
        F, stat = _recording(40.0)
        n = effective_pixels(stat)
        assert np.isnan(level_from_noise(F[: MIN_ROIS - 1], n[: MIN_ROIS - 1]))
        assert np.isnan(level_from_noise(F, n, np.ones(1500, bool)))
        assert np.isnan(level_from_noise(np.full((80, 100), 7.0), n))
        # Noise that falls with brightness is not photon noise.
        rng = np.random.default_rng(2)
        mean = np.linspace(50, 100, 80)
        F_odd = mean[:, None] + (110 - mean)[:, None] * rng.standard_normal((80, 500))
        assert np.isnan(level_from_noise(F_odd, np.ones(80)))


class TestEstimateDarkLevel:
    def test_limited_by_the_darkest_pixels(self):
        F, stat = _recording(40.0)
        image = np.full((50, 50), 90.0)
        assert estimate_dark_level(F, stat, image).value == pytest.approx(40.0, abs=3.0)
        image[:5] = 25.0
        got = estimate_dark_level(F, stat, image)
        assert got.value == got.darkest_pixels == pytest.approx(25.0)

    def test_never_negative(self):
        F, stat = _recording(0.0, extra_noise=60.0)
        assert estimate_dark_level(F, stat, None).value == 0.0

    def test_without_an_estimate_nothing_is_subtracted(self, caplog):
        F, stat = _recording(40.0)
        for s in (None, stat[:3]):
            got = estimate_dark_level(F, s, np.full((5, 5), 30.0))
            assert got.value == 0.0 and np.isnan(got.from_noise)
        assert "dark level not estimated" in caplog.text
