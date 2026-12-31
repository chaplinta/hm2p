"""Tests of scripts/main_findings/decoding_stats.py on a simulated ring population."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import decoding_stats as d  # noqa: E402


def _walk(rng, n_frames: int, step_deg: float = 8.0) -> np.ndarray:
    """Head direction as a random walk on the circle."""
    return np.cumsum(rng.normal(0, step_deg, n_frames)) % 360.0


def _ring(rng, hd, pref, kappa: float = 2.0, peak: float = 1.5, base: float = 0.05) -> np.ndarray:
    """Poisson counts of ROIs with von Mises tuning to ``hd``: (frames, rois)."""
    rate = base + peak * np.exp(kappa * (np.cos(np.deg2rad(hd[:, None] - pref[None, :])) - 1))
    return rng.poisson(rate).astype(float)


def _folds(n: int, n_folds: int = 4, block: int = 300) -> np.ndarray:
    return (np.arange(n) // block) % n_folds


def _population(seed: int = 0, n_frames: int = 6000, n_rois: int = 40, **kw):
    rng = np.random.default_rng(seed)
    hd = _walk(rng, n_frames)
    pref = rng.uniform(0, 360, n_rois)
    return _ring(rng, hd, pref, **kw), hd, pref


# ---------------------------------------------------------------- angles and bins
def test_circ_diff_and_abs_error():
    assert d.circ_diff(350, 10) == -20 and d.circ_diff(10, 350) == 20
    assert d.circ_diff(180, 0) == -180 and d.circ_diff(0, 0) == 0
    np.testing.assert_allclose(d.abs_error([0, 90, 10], [190, 90, 350]), [170, 0, 20])
    assert np.isnan(d.abs_error([np.nan], [10])[0])


@given(st.floats(-1e4, 1e4), st.floats(-1e4, 1e4))
def test_circ_diff_is_in_range_and_antisymmetric(a, b):
    v = float(d.circ_diff(a, b))
    assert -180.0 <= v < 180.0
    if abs(v) < 179.999:  # -180 and 180 are the same direction
        assert float(d.circ_diff(b, a)) == pytest.approx(-v, abs=1e-6)


def test_circ_mean_deg():
    assert d.circ_mean_deg([350, 10]) == pytest.approx(0, abs=1e-9)
    assert d.circ_mean_deg([80, 100, np.nan]) == pytest.approx(90)
    np.testing.assert_allclose(d.circ_mean_deg([[10, 350], [80, 100]], axis=1), [0, 90], atol=1e-9)


def test_bin_hd_and_centres():
    np.testing.assert_array_equal(
        d.bin_hd([0, 9.99, 10, 359.9, 360, -10, np.nan], 36), [0, 0, 1, 35, 0, 35, -1]
    )
    np.testing.assert_allclose(d.bin_centres(4), [45, 135, 225, 315])


# ---------------------------------------------------------------- the Bayesian decoder
def test_tuning_curves_recover_the_preferred_direction():
    x, hd, pref = _population(0, n_frames=20000, n_rois=12, kappa=3.0, peak=3.0)
    curves = d.tuning_curves(x, d.bin_hd(hd, 36), 36)
    assert curves.shape == (12, 36) and (curves > 0).all()
    peak = d.bin_centres(36)[curves.argmax(axis=1)]
    assert (d.abs_error(peak, pref) <= 15).all()


def test_tuning_curves_fill_an_empty_bin_and_keep_a_floor():
    x, hd, _ = _population(1, n_frames=8000, n_rois=6)
    b = d.bin_hd(hd, 36)
    keep = b != 10  # no frame in one bin
    x = np.column_stack([x, np.zeros(x.shape[0])])  # and one ROI without activity
    curves = d.tuning_curves(x[keep], b[keep], 36, floor=0.05)
    assert np.isfinite(curves).all() and (curves > 0).all()
    mean = x[keep].mean(axis=0)
    assert (curves[:6] >= 0.05 * mean[:6, None] - 1e-12).all()
    # the empty bin lies between its neighbours
    assert (curves[:6, 10] <= np.maximum(curves[:6, 9], curves[:6, 11]) + 1e-9).all()
    np.testing.assert_array_equal(d.tuning_curves(x[keep], np.full(keep.sum(), -1), 36)[0], 1e-9)


def test_log_likelihood_is_the_sum_over_rois():
    rng = np.random.default_rng(2)
    x, curves = rng.poisson(2.0, (5, 3)).astype(float), rng.uniform(0.5, 3.0, (3, 4))
    direct = np.array(
        [
            [
                sum(x[t, i] * np.log(curves[i, b]) - curves[i, b] for i in range(3))
                for b in range(4)
            ]
            for t in range(5)
        ]
    )
    np.testing.assert_allclose(d.log_likelihood(x, curves), direct)


def test_posterior_and_its_prior():
    rng = np.random.default_rng(3)
    ll = rng.normal(size=(6, 8))
    p = d.posterior(ll)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_array_equal(p.argmax(axis=1), ll.argmax(axis=1))
    prior = rng.dirichlet(np.ones(8))
    np.testing.assert_allclose(
        d.posterior(np.zeros((6, 8)), np.log(prior)), np.tile(prior, (6, 1))
    )
    np.testing.assert_allclose(
        d.posterior(ll, np.log(prior)), d.posterior(ll, np.tile(np.log(prior), (6, 1)))
    )
    assert np.isfinite(d.posterior(ll * 1e4)).all()  # no overflow with a sharp likelihood


def test_read_posterior():
    post = np.zeros((3, 36))
    post[0, 4] = 1.0
    post[1] = 1 / 36
    post[2, [0, 35]] = 0.5  # split over the two bins either side of 0 degrees
    r = d.read_posterior(post)
    assert r["peak"][0] == 45.0 and r["mean"][0] == pytest.approx(45.0)
    assert r["concentration"][0] == pytest.approx(1.0) and r["concentration"][1] == pytest.approx(
        0.0, abs=1e-12
    )
    assert min(r["mean"][2], 360 - r["mean"][2]) == pytest.approx(0.0, abs=1e-6)
    assert 0.9 < r["concentration"][2] < 1.0


def test_label_log_prior():
    label = np.array([0, 0, 0, 1, 1, -1, 0])
    b = np.array([2, 2, 3, 0, -1, 1, 2])
    lp = d.label_log_prior(label, b, n_labels=3, n_bins=4, add=1.0)
    p = np.exp(lp)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(p[0], np.array([1, 1, 4, 2]) / 8)  # counts 0, 0, 3, 1 plus one each
    np.testing.assert_allclose(p[1], np.array([2, 1, 1, 1]) / 5)
    np.testing.assert_allclose(p[2], np.array([2, 1, 4, 2]) / 9)  # no frames: counts of all frames


# ---------------------------------------------------------------- ridge
def test_ridge_fit_recovers_weights_and_ignores_a_constant_roi():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(500, 4)) * np.array([1.0, 5.0, 0.2, 1.0]) + 3.0
    x[:, 3] = 7.0  # does not vary
    z = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), np.inf)
    w = np.array([[1.0, -2.0], [0.5, 0.0], [-1.0, 3.0], [9.0, 9.0]])
    y = z @ w + np.array([10.0, -4.0])
    fit = d.ridge_fit(x, y, alpha=1e-10)
    np.testing.assert_allclose(fit["weights"][:3], w[:3], atol=1e-6)
    np.testing.assert_allclose(fit["weights"][3], 0.0)
    np.testing.assert_allclose(d.ridge_predict(fit, x), y, atol=1e-6)
    strong = d.ridge_fit(x, y, alpha=100.0)
    assert np.abs(strong["weights"]).sum() < 0.1 * np.abs(fit["weights"]).sum()


def test_window_mean():
    np.testing.assert_array_equal(d.window_mean([1.0, 2.0, 3.0], 1), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(d.window_mean([0.0, 3.0, 6.0, 9.0], 3), [1.5, 3.0, 6.0, 7.5])
    np.testing.assert_allclose(d.window_mean([0.0, np.nan, 6.0, 9.0], 3), [0.0, 3.0, 7.5, 7.5])
    out = d.window_mean(np.array([[1.0, np.nan], [3.0, np.nan], [5.0, 4.0]]), 2)
    np.testing.assert_allclose(out[:, 0], [2.0, 4.0, 5.0])
    assert np.isnan(out[0, 1]) and out[1, 1] == 4.0 and out[2, 1] == 4.0
    assert d.window_mean(np.ones(5), 4).shape == (5,)


# ---------------------------------------------------------------- decoding a ring population
def test_bayes_decoder_is_accurate_and_improves_with_more_rois():
    x, hd, _ = _population(5)
    fold = _folds(hd.size)
    full = d.median_error(d.cv_decode(x, hd, fold)["decoded"], hd)
    few = d.median_error(d.cv_decode(x[:, :4], hd, fold)["decoded"], hd)
    assert full < 15.0 and few > 1.5 * full


def test_decoding_is_at_chance_when_head_direction_is_shifted_in_time():
    x, hd, _ = _population(6)
    fold = _folds(hd.size)
    real = d.median_error(d.cv_decode(x, hd, fold)["decoded"], hd)
    null = d.shift_errors(x, hd, fold, np.arange(600, 5401, 600))
    # a slowly changing head direction makes single shifts scatter widely around 90 degrees,
    # which is why the reference is taken from shifts and not set to 90
    assert null.shape == (9,) and 70 < null.mean() < 110
    assert (null > 45).all() and (null < 135).all() and null.min() > 3 * real
    assert d.shift_errors(x, hd, fold, [0])[0] == real


def test_linear_decoder_is_accurate_and_does_not_depend_on_scale():
    x, hd, _ = _population(7)
    fold = _folds(hd.size)
    a = d.cv_decode(x, hd, fold, method="linear", alpha=0.01)
    assert d.median_error(a["decoded"], hd) < 25.0
    scale = np.random.default_rng(0).uniform(0.1, 50.0, x.shape[1])
    b = d.cv_decode(x * scale, hd, fold, method="linear", alpha=0.01)
    np.testing.assert_allclose(d.circ_diff(a["decoded"], b["decoded"]), 0.0, atol=1e-6)
    assert (a["confidence"] >= 0).all()


def test_bayes_peak_does_not_depend_on_a_common_scale():
    x, hd, _ = _population(8)
    fold = _folds(hd.size)
    a = d.cv_decode(x, hd, fold)
    b = d.cv_decode(3.0 * x, hd, fold)
    np.testing.assert_array_equal(a["decoded"], b["decoded"])
    assert np.nanmean(b["confidence"]) > np.nanmean(a["confidence"])  # a sharper posterior


def test_a_rotation_of_the_tuning_between_conditions_shows_as_a_signed_error():
    rng = np.random.default_rng(9)
    n = 12000
    hd = _walk(rng, n)
    pref = rng.uniform(0, 360, 40)
    dark = (np.arange(n) // 600) % 2 == 1  # alternating stretches
    x = np.where(dark[:, None], _ring(rng, hd, pref + 60.0), _ring(rng, hd, pref))
    fold = _folds(n, block=1200)  # a block holds one stretch of each condition
    cross = d.cv_decode(x, hd, fold, train=~dark, test=dark)
    within = d.cv_decode(x, hd, fold, train=dark, test=dark)
    assert np.isnan(cross["decoded"][~dark]).all() and np.isfinite(cross["decoded"][dark]).all()
    # a ROI active at direction t in the dark was active at t - 60 in the light
    assert d.circ_mean_deg(d.circ_diff(cross["decoded"], hd)) == pytest.approx(-60.0, abs=8.0)
    assert abs(d.circ_mean_deg(d.circ_diff(within["decoded"], hd))) < 5.0
    assert d.median_error(within["decoded"], hd) < 15.0 < d.median_error(cross["decoded"], hd)


def test_prior_alone_decodes_when_the_label_fixes_head_direction():
    rng = np.random.default_rng(10)
    n = 6000
    label = (np.arange(n) // 50) % 4  # the mouse faces one of four ways for 50 frames at a time
    hd = (label * 90.0 + 45.0 + rng.normal(0, 10, n)) % 360.0
    fold = _folds(n)
    weak = _ring(rng, hd, rng.uniform(0, 360, 6), kappa=0.5, peak=0.3)
    by_label = d.median_error(
        d.cv_decode(weak, hd, fold, method="prior", label=label)["decoded"], hd
    )
    neural = d.median_error(d.cv_decode(weak, hd, fold)["decoded"], hd)
    both = d.median_error(d.cv_decode(weak, hd, fold, label=label)["decoded"], hd)
    assert by_label < 15.0 and both < 15.0 and neural > 2 * by_label
    useless = rng.integers(0, 4, n)
    assert (
        d.median_error(d.cv_decode(weak, hd, fold, method="prior", label=useless)["decoded"], hd)
        > 45.0
    )
    unknown = np.where(
        np.arange(n) % 2 == 0, label, -1
    )  # frames without a label fall back on all frames
    r = d.cv_decode(weak, hd, fold, method="prior", label=unknown)
    assert np.isfinite(r["decoded"]).all()


def test_cv_decode_leaves_out_what_it_should():
    x, hd, _ = _population(11, n_frames=3000)
    fold = _folds(3000)
    fold[100:120] = -1
    hd = hd.copy()
    hd[500:510] = np.nan
    x[900:905, 3] = np.nan
    test = np.zeros(3000, dtype=bool)
    test[:2000] = True
    r = d.cv_decode(x, hd, fold, test=test, keep_posterior=True)
    assert np.isnan(r["decoded"][100:120]).all() and np.isnan(r["decoded"][500:510]).all()
    assert np.isnan(r["decoded"][900:905]).all() and np.isnan(r["decoded"][2000:]).all()
    done = np.isfinite(r["decoded"])
    assert done.sum() == 2000 - 20 - 10 - 5
    np.testing.assert_allclose(r["posterior"][done].sum(axis=1), 1.0)
    assert np.isnan(r["posterior"][~done]).all()
    assert "posterior" not in d.cv_decode(x, hd, fold, method="linear", keep_posterior=True)
    with pytest.raises(ValueError, match="unknown method"):
        d.cv_decode(x, hd, fold, method="svm")
    with pytest.raises(ValueError, match="needs a label"):
        d.cv_decode(x, hd, fold, method="prior")
    none = d.cv_decode(x, hd, np.full(3000, -1))
    assert np.isnan(none["decoded"]).all()


def test_fewer_training_frames_decode_worse_and_the_draw_is_reproducible():
    x, hd, _ = _population(12, peak=0.6)
    fold = _folds(hd.size)
    full = d.median_error(d.cv_decode(x, hd, fold)["decoded"], hd)
    a = d.cv_decode(x, hd, fold, n_train=60, seed=1)
    b = d.cv_decode(x, hd, fold, n_train=60, seed=1)
    np.testing.assert_array_equal(a["decoded"], b["decoded"])
    assert d.median_error(a["decoded"], hd) > 1.2 * full
    same = d.cv_decode(x, hd, fold, n_train=10**9)  # more than there are: all are used
    np.testing.assert_array_equal(same["decoded"], d.cv_decode(x, hd, fold)["decoded"])


def test_confidence_is_higher_for_a_tuned_population():
    x, hd, _ = _population(13)
    fold = _folds(hd.size)
    flat = np.random.default_rng(13).poisson(0.5, x.shape).astype(float)
    assert np.nanmean(d.cv_decode(x, hd, fold)["confidence"]) > 3 * np.nanmean(
        d.cv_decode(flat, hd, fold)["confidence"]
    )


def test_median_error_with_a_mask():
    dec, act = np.array([0.0, 10.0, 100.0, np.nan]), np.array([5.0, 350.0, 100.0, 3.0])
    assert d.median_error(dec, act) == 5.0
    assert d.median_error(dec, act, mask=[False, True, False, True]) == 20.0
    assert np.isnan(d.median_error(dec, act, mask=[False, False, False, True]))


def test_choose_alpha_returns_one_of_the_candidates():
    x, hd, _ = _population(14, n_frames=3000, n_rois=15)
    fold = _folds(3000)
    alphas = [1e-3, 1.0, 1e3]
    best = d.choose_alpha(x, hd, fold, alphas)
    assert best in alphas and best != 1e3  # a very strong penalty removes the signal
    train = fold != 0
    assert d.choose_alpha(x, hd, fold, alphas, train=train) in alphas
