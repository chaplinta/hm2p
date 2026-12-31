"""Tests of scripts/main_findings/turning_stats.py on small synthetic arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import turning_stats as ts  # noqa: E402


def test_turning_speed_constant_rotation_across_the_wrap():
    t = np.arange(50) / 10.0
    hd = (350.0 + 30.0 * t) % 360.0  # 30 deg/s, passes 360
    w = ts.turning_speed(hd, t, 2)
    assert np.isnan(w[:2]).all() and np.isnan(w[-2:]).all()
    np.testing.assert_allclose(w[2:-2], 30.0)


def test_turning_speed_sign_and_missing_values():
    t = np.arange(40) / 10.0
    hd = (100.0 - 20.0 * t) % 360.0
    hd[20] = np.nan
    w = ts.turning_speed(hd, t, 2)
    np.testing.assert_allclose(w[2:16], -20.0)
    assert np.isnan(w[18:23]).all()
    np.testing.assert_allclose(w[25:-2], -20.0)


def test_turning_speed_too_short():
    assert np.isnan(ts.turning_speed([1.0, 2.0, 3.0], [0.0, 0.1, 0.2], 2)).all()


def test_contrast_weights_single_stratum_is_difference_of_means():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 40))
    labels = rng.choice([-1, 0, 1], size=40)
    c, w = ts.contrast_weights(labels, np.zeros(40, int))
    want = x[:, labels == 1].mean(1) - x[:, labels == -1].mean(1)
    np.testing.assert_allclose(x @ c, want)
    n1, n2 = (labels == 1).sum(), (labels == -1).sum()
    assert w == pytest.approx(n1 * n2 / (n1 + n2))


def test_contrast_weights_removes_a_difference_between_strata():
    # activity depends on the stratum only; the labels are unbalanced between the strata
    strata = np.repeat([0, 1], 50)
    labels = np.r_[np.ones(40), -np.ones(10), np.ones(10), -np.ones(40)].astype(int)
    x = np.where(strata == 0, 5.0, 1.0)[None, :]
    plain, _ = ts.contrast_weights(labels, np.zeros(100, int))
    held, _ = ts.contrast_weights(labels, strata)
    assert abs((x @ plain)[0]) > 1.0
    assert (x @ held)[0] == pytest.approx(0.0, abs=1e-12)


def test_contrast_weights_stratified_value_and_unused_strata():
    labels = np.array([1, -1, 1, -1, 1, 1, 1, 0])
    strata = np.array([0, 0, 7, 7, 3, 3, -1, 0])  # stratum 3 has one kind only
    x = np.array([[2.0, 1.0, 10.0, 4.0, 99.0, 99.0, 99.0, 99.0]])
    c, w = ts.contrast_weights(labels, strata)
    assert w == pytest.approx(1.0)  # two strata of one frame of each kind: 0.5 + 0.5
    assert (x @ c)[0] == pytest.approx((1.0 + 6.0) / 2)
    assert c[4] == c[5] == c[6] == c[7] == 0.0


def test_contrast_weights_nothing_to_compare():
    c, w = ts.contrast_weights(np.array([1, 1, 0]), np.zeros(3, int))
    assert w == 0.0 and not c.any()
    c, w = ts.contrast_weights(np.zeros(3, int), np.zeros(3, int))
    assert w == 0.0 and not c.any()


def test_slope_weights_recover_a_slope_within_strata():
    rng = np.random.default_rng(1)
    strata = rng.integers(0, 4, size=200)
    v = rng.normal(size=200)
    x = (0.7 * v + 3.0 * strata)[None, :]  # offset per stratum must not enter the slope
    c, ss = ts.slope_weights(v, strata)
    assert ss > 0
    assert (x @ c)[0] == pytest.approx(0.7)


def test_slope_weights_skip_unused_frames_and_constant_values():
    v = np.array([1.0, 2.0, np.nan, 4.0])
    c, _ = ts.slope_weights(v, np.array([0, 0, 0, -1]))
    assert c[2] == 0.0 and c[3] == 0.0 and c[0] != 0.0
    c, ss = ts.slope_weights(np.ones(5), np.zeros(5, int))
    assert ss == 0.0 and not c.any()


def test_shift_null_observed_value_and_exact_p():
    rng = np.random.default_rng(2)
    n = 64
    x = rng.normal(size=(4, n))
    c = rng.normal(size=(n, 2))
    obs, p, sd = ts.shift_null(x, c, 5)
    np.testing.assert_allclose(obs, x @ c, atol=1e-10)
    # the same null by explicit shifts
    shifts = range(5, n - 5 + 1)
    for j in range(2):
        null = np.array([x @ np.roll(c[:, j], k) for k in shifts]).T
        want = (1 + (np.abs(null) >= np.abs(obs[:, j : j + 1]) - 1e-12).sum(1)) / (1 + len(shifts))
        np.testing.assert_allclose(p[:, j], want)
        np.testing.assert_allclose(sd[:, j], null.std(1), atol=1e-10)


def test_shift_null_detects_a_locked_signal_and_not_noise():
    rng = np.random.default_rng(3)
    n = 600
    lab = rng.choice([-1, 1], size=n)
    c, _ = ts.contrast_weights(lab, np.zeros(n, int))
    x = np.vstack([lab * 1.0 + rng.normal(size=n), rng.normal(size=(200, n))])
    obs, p, _ = ts.shift_null(x, c, 20)
    assert obs[0, 0] > 1.5 and p[0, 0] == pytest.approx(1 / (1 + (n - 40 + 1)))
    assert 0.01 < (p[1:, 0] < 0.05).mean() < 0.12


def test_shift_null_nan_rows_zero_weights_and_short_input():
    x = np.ones((2, 30))
    x[1, 3] = np.nan
    c = np.column_stack([np.r_[np.ones(15), -np.ones(15)], np.zeros(30)])
    obs, p, sd = ts.shift_null(x + np.arange(30)[None, :] * 0.0, c, 3)
    assert np.isfinite(obs[0, 0]) and np.isnan(obs[1, 0]) and np.isnan(p[1, 0])
    assert np.isnan(obs[0, 1]) and np.isnan(p[0, 1]) and np.isnan(sd[0, 1])
    obs, p, _ = ts.shift_null(np.ones((1, 6)), np.ones((6, 1)), 4)  # no shift allowed
    assert obs[0, 0] == pytest.approx(6.0) and np.isnan(p[0, 0])


def test_cross_validated_zero_without_effect_positive_with():
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=20000), rng.normal(size=20000)
    assert abs(ts.cross_validated(a, b).mean()) < 0.03
    true = rng.choice([-1.0, 1.0], size=20000) * 2.0
    m = ts.cross_validated(true + a * 0.5, true + b * 0.5)
    assert m.mean() == pytest.approx(2.0, abs=0.05)
    np.testing.assert_allclose(ts.cross_validated([2.0, -1.0], [3.0, 4.0]), [2.5, -2.5])


def test_rank_corr():
    a = np.arange(10.0)
    assert ts.rank_corr(a, a**3) == pytest.approx(1.0)
    assert ts.rank_corr(a, -a) == pytest.approx(-1.0)
    assert np.isnan(ts.rank_corr(a[:5], a[:5]))  # too few
    assert np.isnan(ts.rank_corr(a, np.ones(10)))  # constant
    b = a.copy()
    b[0] = np.nan
    assert ts.rank_corr(np.r_[a, 3.0], np.r_[b, 3.0]) == pytest.approx(1.0)
