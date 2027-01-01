"""Tests of scripts/main_findings/hd_precision_stats.py on small synthetic arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import hd_precision_stats as hp  # noqa: E402


@pytest.mark.parametrize("sd", [5.0, 10.0, 30.0])
def test_mean_vector_recovers_wrapped_normal_attenuation(sd):
    err = np.random.default_rng(0).normal(0.0, sd, 200_000)
    r, direction = hp.mean_vector(err)
    assert r == pytest.approx(np.exp(-(np.radians(sd) ** 2) / 2), abs=2e-3)
    assert abs(direction) < 0.5
    assert hp.circ_sd_deg(err) == pytest.approx(sd, rel=0.02)


def test_mean_vector_with_reversed_frames_and_missing_values():
    # 10 % of the frames reversed: R = 0.9 - 0.1; the direction stays that of the rest
    a = np.r_[np.full(90, 20.0), np.full(10, 200.0), np.nan]
    r, direction = hp.mean_vector(a)
    assert r == pytest.approx(0.8)
    assert direction == pytest.approx(20.0)
    assert np.isnan(hp.mean_vector([np.nan])[0])


def test_mean_vector_across_the_wrap_and_weights():
    r, direction = hp.mean_vector([350.0, 10.0])
    assert direction == pytest.approx(0.0, abs=1e-9)
    assert r == pytest.approx(np.cos(np.radians(10.0)))
    assert hp.mean_vector([0.0, 90.0], weights=[1.0, 0.0])[1] == pytest.approx(0.0)


def test_run_lengths():
    starts, lengths = hp.run_lengths([0, 1, 1, 0, 1, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(starts, [1, 4, 7])
    np.testing.assert_array_equal(lengths, [2, 1, 3])
    assert hp.run_lengths(np.zeros(4, bool))[0].size == 0


def test_window_circ_sd_uses_only_whole_windows_of_ok_frames():
    rng = np.random.default_rng(1)
    a = np.r_[rng.normal(355.0, 4.0, 300) % 360.0, rng.normal(90.0, 12.0, 300)]
    ok = np.ones(600, bool)
    ok[300] = False  # splits the series; the second run starts at frame 301
    sd = hp.window_circ_sd(a, ok, 30)
    assert sd.size == 10 + 9  # 300 // 30 and 299 // 30
    assert np.median(sd[:10]) == pytest.approx(4.0, rel=0.25)  # across the 0/360 wrap
    assert np.median(sd[10:]) == pytest.approx(12.0, rel=0.25)


def test_window_circ_sd_constant_missing_and_empty():
    a = np.full(60, 123.0)
    a[:10] = np.nan  # first window has 20 of 30 finite frames: below 0.8
    np.testing.assert_allclose(hp.window_circ_sd(a, np.ones(60, bool), 30), [0.0], atol=1e-5)
    assert hp.window_circ_sd(a, np.zeros(60, bool), 30).size == 0
    assert hp.window_circ_sd(a, np.r_[np.ones(29, bool), np.zeros(31, bool)], 30).size == 0


def test_exceed_share_counts_gross_errors():
    d = np.r_[np.zeros(90), np.full(4, 50.0), np.full(3, -100.0), np.full(3, 179.0), np.nan]
    np.testing.assert_allclose(hp.exceed_share(d), [0.10, 0.06, 0.03])
    np.testing.assert_allclose(hp.exceed_share([350.0], (45.0,)), [0.0])  # 350 is -10
    assert np.isnan(hp.exceed_share([np.nan])).all()


def test_binned_offset():
    d = np.array([10.0, 20.0, 350.0, 10.0, np.nan, 5.0])
    codes = np.array([0, 0, 2, 2, 2, -1])
    n, mean, sd = hp.binned_offset(d, codes, 4)
    np.testing.assert_array_equal(n, [2, 0, 2, 0])
    np.testing.assert_allclose(mean[[0, 2]], [15.0, 0.0], atol=1e-9)
    assert np.isnan(mean[1]) and np.isnan(sd[3])
    assert sd[0] == pytest.approx(hp.circ_sd_deg([10.0, 20.0]))


def test_repeatable_sd_separates_bin_offset_from_sampling_error():
    rng = np.random.default_rng(2)
    true = rng.normal(0.0, 3.0, 400)  # offset that belongs to each bin, SD 3 deg
    a, b = true + rng.normal(0.0, 5.0, 400), true + rng.normal(0.0, 5.0, 400)
    n = np.full(400, 50)
    assert hp.repeatable_sd(a, b, n, n) == pytest.approx(3.0, rel=0.2)
    assert np.std(a) > 5.0  # the scatter of one half alone is far larger
    noise_only = hp.repeatable_sd(a - true, b - true, n, n)
    assert noise_only < 1.5
    assert np.isnan(hp.repeatable_sd(a, b, n, np.zeros(400)))  # no bin has enough frames


def test_follows_episode():
    h = np.full(40, 10.0)
    h[10:14] = 195.0  # heading reversed during the first episode
    h[25:27] = np.nan  # heading not reported during the third
    starts, lengths = np.array([10, 18, 25, 0]), np.array([4, 3, 2, 2])
    judged, away = hp.follows_episode(h, starts, lengths, look_back=5, horizon=3)
    np.testing.assert_array_equal(np.flatnonzero(judged), [10, 11, 12, 18, 19, 20])
    np.testing.assert_array_equal(np.flatnonzero(away), [10, 11, 12])  # frame 13: past horizon


def test_lag_attenuation_constant_rotation_and_symmetric_turning():
    fps, omega = 30.0, 90.0  # deg/s
    t = np.arange(600) / fps
    use = np.ones(600, bool)
    z, hist = hp.lag_attenuation(omega * t, use, [6], [1.0])  # one lag of 0.2 s: 18 deg
    assert abs(z) == pytest.approx(1.0)
    assert np.degrees(np.angle(z)) == pytest.approx(18.0)
    assert hp.histogram_quantile(hist, 0.5) == pytest.approx(18.5, abs=0.5)
    # half the frames turning left, half right: the shifts cancel and R = cos(18 deg)
    both = np.r_[omega * t, -omega * t + 1000.0]
    use2 = np.ones(1200, bool)
    use2[600:606] = False  # frames whose lagged partner lies in the other half
    z2, _ = hp.lag_attenuation(both, use2, [6], [1.0])
    assert abs(z2) == pytest.approx(np.cos(np.radians(18.0)), abs=1e-6)
    assert abs(np.degrees(np.angle(z2))) < 1e-6


def test_lag_attenuation_kernel_weights_and_missing_heading():
    t = np.arange(300) / 30.0
    h = 60.0 * t  # 2 deg per frame
    z, _ = hp.lag_attenuation(h, np.ones(300, bool), [0, 15], [3.0, 1.0])
    expect = (3.0 + np.exp(1j * np.radians(30.0))) / 4.0
    assert z == pytest.approx(expect)
    h[:] = np.nan
    assert np.isnan(hp.lag_attenuation(h, np.ones(300, bool), [0, 15], [3.0, 1.0])[0])


def test_histogram_quantile():
    hist = np.zeros(180)
    hist[[2, 10]] = [3.0, 1.0]
    assert hp.histogram_quantile(hist, 0.375) == pytest.approx(2.5)
    assert hp.histogram_quantile(hist, 0.875) == pytest.approx(10.5)
    assert np.isnan(hp.histogram_quantile(np.zeros(180), 0.5))


def test_angle_sd_from_point_error_matches_scattered_points():
    rng = np.random.default_rng(3)
    d, s = 28.0, 2.0  # points 28 px apart, 2 px error per axis (rms radial 2 * sqrt(2))
    a = np.array([0.0, 0.0]) + rng.normal(0.0, s, (100_000, 2))
    b = np.array([d, 0.0]) + rng.normal(0.0, s, (100_000, 2))
    measured = np.degrees(np.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0])).std()
    rms = s * np.sqrt(2.0)
    assert hp.angle_sd_from_point_error(rms, rms, d) == pytest.approx(measured, rel=0.02)
