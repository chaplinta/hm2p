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


# ---------------------------------------------------------------- ridge with a chosen penalty
def test_nested_linear_decode():
    x, hd, _ = _population(15, n_frames=4000, n_rois=20)
    fold = _folds(4000)
    r = d.nested_linear_decode(x, hd, fold, [1e-3, 1e-1, 1e3])
    assert (
        r["alpha"].shape == (4,) and set(r["alpha"]) <= {1e-3, 1e-1, 1e3} and 1e3 not in r["alpha"]
    )
    assert np.isfinite(r["decoded"]).all() and d.median_error(r["decoded"], hd) < 30.0
    light = (np.arange(4000) // 150) % 2 == 0
    part = d.nested_linear_decode(x, hd, fold, [1e-3, 1e-1], train=light, test=~light)
    assert np.isnan(part["decoded"][light]).all() and np.isfinite(part["decoded"][~light]).all()


# ---------------------------------------------------------------- which ROIs carry the decoding
def test_roi_contribution_is_zero_for_a_flat_curve_and_positive_for_a_tuned_roi():
    rng = np.random.default_rng(16)
    hd = _walk(rng, 8000)
    x = np.column_stack(
        [_ring(rng, hd, np.array([90.0]), kappa=3.0, peak=3.0)[:, 0], rng.poisson(1.0, 8000)]
    )
    b = d.bin_hd(hd, 36)
    curves = d.tuning_curves(x, b, 36)
    c = d.roi_contribution(x, b, curves)
    assert c[0] > 0.2 and abs(c[1]) < 0.02
    flat = np.vstack([curves[0], np.full(36, 1.0)])
    assert d.roi_contribution(x, b, flat)[1] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_array_equal(d.roi_contribution(x, np.full(8000, -1), curves), [0.0, 0.0])


def test_top_share():
    assert d.top_share(np.ones(20), 0.1) == pytest.approx(0.1)
    assert d.top_share([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0], 0.1) == pytest.approx(
        1.0
    )
    assert np.isnan(d.top_share([-1.0, 0.0])) and np.isnan(d.top_share([]))


def test_dropping_the_few_tuned_rois_removes_the_decoding():
    rng = np.random.default_rng(17)
    hd = _walk(rng, 6000)
    tuned = _ring(rng, hd, np.array([0.0, 72.0, 144.0, 216.0, 288.0]), kappa=2.0, peak=4.0)
    x = np.column_stack([tuned, rng.poisson(1.0, (6000, 35)).astype(float)])
    r = d.cv_decode_dropping(x, hd, _folds(6000), [0.125, 0.5], repeats=10)
    assert r["error_all"] < 20.0
    assert r["error_top"][0.125] > 60.0  # the five tuned ROIs are the first to go
    assert r["error_random"][0.125] < 35.0  # five ROIs at random leave most of them in
    assert set(np.argsort(-r["contribution"])[:5]) == {0, 1, 2, 3, 4}
    assert d.top_share(r["contribution"], 0.125) > 0.9


def test_dropping_changes_little_when_all_rois_are_alike():
    x, hd, _ = _population(18, n_rois=60)
    r = d.cv_decode_dropping(x, hd, _folds(hd.size), [0.1], repeats=10)
    assert r["error_top"][0.1] < 1.5 * r["error_all"] + 2.0
    assert d.top_share(r["contribution"], 0.1) < 0.3


# ---------------------------------------------------------------- light cycles
def test_matched_n_train():
    fold = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, -1])
    light = np.array([1, 1, 0, 1, 0, 0, 1, 1, 0, 1], dtype=bool)
    # light frames outside fold 0: 3, fold 1: 4, fold 2: 3; dark: 3, 2, 3
    assert d.matched_n_train(fold, [light, ~light]) == 2
    assert d.matched_n_train(np.full(4, -1), [np.ones(4, dtype=bool)]) == 0


def test_since_switch():
    t = np.arange(8) * 0.5
    light = np.array([1, 1, 1, 0, 0, 1, 1, 1], dtype=bool)
    since, cycle = d.since_switch(t, light)
    np.testing.assert_array_equal(cycle, [0, 0, 0, 1, 1, 2, 2, 2])
    np.testing.assert_allclose(since, [0, 0.5, 1.0, 0, 0.5, 0, 0.5, 1.0])


def test_binned_median():
    out = d.binned_median(
        [1.0, 3.0, np.nan, 10.0, 20.0], [0.1, 0.2, 0.3, 1.5, 9.0], [0.0, 1.0, 2.0, 3.0]
    )
    assert out[0] == 2.0 and out[1] == 10.0 and np.isnan(out[2])


def _cycles(rng, n_cycles: int, offset_sd: float, noise_sd: float):
    """Signed errors of ``n_cycles`` cycles of 60 s at 10 Hz with one offset per cycle."""
    cycle = np.repeat(np.arange(n_cycles), 600)
    tc = np.tile(np.arange(600) / 10.0, n_cycles)
    e = np.repeat(rng.normal(0, offset_sd, n_cycles), 600) + rng.normal(0, noise_sd, cycle.size)
    return d.circ_diff(e, 0.0), cycle, tc


def test_drift_coherence_finds_an_offset_per_cycle():
    rng = np.random.default_rng(19)
    e, cycle, tc = _cycles(rng, 15, offset_sd=40.0, noise_sd=60.0)
    r = d.drift_coherence(e, cycle, tc)
    assert r["n_cycles"] == 15 and r["delta"] > 0.15 and r["abs_offset"] > 10.0
    e0, cycle, tc = _cycles(rng, 15, offset_sd=0.0, noise_sd=60.0)
    r0 = d.drift_coherence(e0, cycle, tc)
    assert abs(r0["delta"]) < 0.05 and r0["same"] > 0.9  # no offset: all cycles agree alike
    same_everywhere = d.drift_coherence(d.circ_diff(e0 + 50.0, 0.0), cycle, tc)
    assert abs(same_everywhere["delta"]) < 0.05  # one offset common to all cycles is not drift


def test_drift_coherence_with_too_few_cycles_or_frames():
    rng = np.random.default_rng(20)
    e, cycle, tc = _cycles(rng, 2, 30.0, 30.0)
    assert np.isnan(d.drift_coherence(e, cycle, tc)["delta"])
    e, cycle, tc = _cycles(rng, 6, 30.0, 30.0)
    e[cycle == 0] = np.nan  # a cycle without decoded frames is left out
    assert d.drift_coherence(e, cycle, tc)["n_cycles"] == 5


# ---------------------------------------------------------------- activity added to a prior
def _labelled(seed: int, n: int = 6000):
    rng = np.random.default_rng(seed)
    label = (np.arange(n) // 50) % 4
    hd = (
        label * 90.0 + 45.0 + rng.normal(0, 25, n)
    ) % 360.0  # the label fixes it to about 25 degrees
    return rng, label, hd


def test_gain_weights_the_likelihood_against_the_prior():
    rng, label, hd = _labelled(21)
    fold = _folds(hd.size)
    x = _ring(rng, hd, rng.uniform(0, 360, 30), kappa=3.0, peak=3.0)
    prior = d.cv_decode(x, hd, fold, method="prior", label=label)["decoded"]
    np.testing.assert_array_equal(
        d.cv_decode(x, hd, fold, label=label, gain=0.0)["decoded"], prior
    )
    flat = d.cv_decode(x, hd, fold)["decoded"]
    np.testing.assert_array_equal(
        d.cv_decode(x, hd, fold, gain=0.2)["decoded"], flat
    )  # flat prior


def test_nested_gain_adds_informative_activity_to_the_prior():
    rng, label, hd = _labelled(22)
    fold = _folds(hd.size)
    x = _ring(rng, hd, rng.uniform(0, 360, 30), kappa=3.0, peak=3.0)
    prior = d.median_error(d.cv_decode(x, hd, fold, method="prior", label=label)["decoded"], hd)
    r = d.nested_gain_decode(x, hd, fold, label, [0.0, 0.1, 1.0])
    assert r["gain"].shape == (4,) and (r["gain"] > 0).all()
    assert d.median_error(r["decoded"], hd) < 0.7 * prior


def test_nested_gain_falls_back_on_the_prior_when_the_activity_misleads():
    rng, label, hd = _labelled(23)
    fold = _folds(hd.size)
    # 30 copies of each of two weakly tuned ROIs: the likelihood counts the same evidence 30 times
    weak = _ring(rng, hd, np.array([10.0, 200.0]), kappa=0.3, peak=2.0)
    x = np.repeat(weak, 30, axis=1)
    prior = d.median_error(d.cv_decode(x, hd, fold, method="prior", label=label)["decoded"], hd)
    full = d.median_error(d.cv_decode(x, hd, fold, label=label)["decoded"], hd)
    r = d.nested_gain_decode(x, hd, fold, label, [0.0, 0.01, 0.1, 1.0])
    assert full > 1.2 * prior  # at full weight the activity makes the decoding worse
    assert (r["gain"] < 1.0).all() and d.median_error(r["decoded"], hd) < 1.1 * prior


def test_choices_without_any_decodable_training_frame_take_the_first_candidate():
    assert d._first_smallest([np.nan, np.nan]) == 0
    assert d._first_smallest([3.0, 1.0, 1.0000000001, np.nan]) == 1
    rng, label, hd = _labelled(24, n=1200)
    x = _ring(rng, hd, rng.uniform(0, 360, 5))
    fold = np.where(np.arange(1200) < 600, 0, -1)  # one fold only: nothing to choose from
    r = d.nested_gain_decode(x, hd, fold, label, [0.0, 1.0])
    assert r["gain"].tolist() == [0.0] and np.isnan(r["decoded"]).all()
    assert d.choose_alpha(x, hd, fold, [0.5, 2.0]) == 0.5
