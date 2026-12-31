"""Tests of scripts/main_findings/encoding_stats.py on small synthetic arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from sklearn.linear_model import PoissonRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import encoding_stats as es  # noqa: E402


def _data(seed: int = 0, n: int = 800, p: int = 5, n_roi: int = 4):
    """Poisson counts from known weights; the last ROI has no relation to x."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    w = rng.normal(scale=0.5, size=(p, n_roi))
    w[:, -1] = 0.0
    b = np.array([-0.5, 0.2, -1.0, 0.0])[:n_roi]
    y = rng.poisson(np.exp(b[None, :] + x @ w)).astype(float)
    return x, y, b, w


# ---------------------------------------------------------------- folds


def test_block_folds_assigns_blocks_in_turn_and_leaves_gaps():
    t = np.arange(800) / 10.0  # 80 s
    light = (t // 10).astype(int) % 2  # cycles of 10 s
    fold = es.block_folds(t, light, 2, 1.0)
    # blocks of two cycles = 20 s: folds 0, 1, 0, 1
    assert set(np.unique(fold)) == {-1, 0, 1}
    assert fold[50] == 0 and fold[250] == 1 and fold[450] == 0 and fold[650] == 1
    assert fold[199] == -1 and fold[200] == -1 and fold[209] == -1 and fold[189] == 0
    assert (fold == -1).sum() == 3 * 20  # one second either side of each of three boundaries
    for k in (0, 1):  # every fold holds both light conditions
        assert set(light[fold == k]) == {0, 1}


def test_block_folds_without_gap_or_boundaries():
    t = np.arange(100) / 10.0
    assert (es.block_folds(t, np.ones(100), 3, 2.0) == 0).all()
    light = (t // 2).astype(int) % 2
    fold = es.block_folds(t, light, 3, 0.0, cycles_per_block=1)
    assert (fold >= 0).all() and fold[0] == 0 and fold[20] == 1 and fold[40] == 2 and fold[60] == 0


# ---------------------------------------------------------------- likelihood


def test_poisson_loglik_matches_definition_and_peaks_at_the_truth():
    rng = np.random.default_rng(1)
    y = rng.poisson(3.0, size=(200, 2)).astype(float)
    eta = np.log(np.full((200, 2), 3.0))
    want = (y * eta - 3.0).sum(axis=0)
    np.testing.assert_allclose(es.poisson_loglik(y, eta), want)
    assert (es.poisson_loglik(y, eta) > es.poisson_loglik(y, eta + 0.5)).all()
    assert (es.poisson_loglik(y, eta) > es.poisson_loglik(y, eta - 0.5)).all()


def test_poisson_loglik_is_finite_for_extreme_predictions():
    y = np.array([[0.0], [2.0]])
    assert np.isfinite(es.poisson_loglik(y, np.array([[1e3], [-1e3]]))).all()


# ---------------------------------------------------------------- fit


@pytest.mark.parametrize("alpha", [0.0, 1e-3, 0.1])
def test_fit_matches_sklearn(alpha):
    x, y, _, _ = _data()
    b, w, ok = es.fit_poisson_ridge(x, y, alpha)
    assert ok.all()
    for j in range(y.shape[1]):
        ref = PoissonRegressor(alpha=alpha, max_iter=2000, tol=1e-10).fit(x, y[:, j])
        np.testing.assert_allclose(w[:, j], ref.coef_, atol=2e-4)
        assert b[j] == pytest.approx(ref.intercept_, abs=2e-4)


def test_fit_recovers_the_weights():
    x, y, b_true, w_true = _data(seed=3, n=6000)
    b, w, _ = es.fit_poisson_ridge(x, y, 1e-6)
    np.testing.assert_allclose(w, w_true, atol=0.08)
    np.testing.assert_allclose(b, b_true, atol=0.08)


def test_fit_handles_fractional_activity_and_a_silent_roi():
    x, y, _, _ = _data(seed=4)
    y = y * 0.37  # a rate, not counts
    y[:, 1] = 0.0
    b, w, ok = es.fit_poisson_ridge(x, y, 1e-3)
    assert ok.all() and np.isfinite(w).all()
    assert not w[:, 1].any() and b[1] == pytest.approx(np.log(es.RATE_FLOOR))
    ref = PoissonRegressor(alpha=1e-3, max_iter=2000, tol=1e-10).fit(x, y[:, 0])
    np.testing.assert_allclose(w[:, 0], ref.coef_, atol=2e-4)


def test_fit_on_a_sparse_matrix_matches_the_dense_fit():
    rng = np.random.default_rng(9)
    codes = rng.integers(0, 6, size=1500)
    x = np.zeros((1500, 6))
    x[np.arange(1500), codes] = 1.0  # one-hot
    x = np.column_stack([x, rng.normal(size=1500) * (rng.random(1500) < 0.3)])
    y = rng.poisson(np.exp(0.4 * (codes[:, None] == np.arange(3)[None, :]) - 0.5)).astype(float)
    dense = es.fit_poisson_ridge(x, y, 1e-3)
    sp = es.fit_poisson_ridge(sparse.csr_matrix(x), y, 1e-3)
    assert sp[2].all()
    np.testing.assert_allclose(sp[0], dense[0], atol=1e-8)
    np.testing.assert_allclose(sp[1], dense[1], atol=1e-8)
    fold = np.repeat(np.arange(3), 500)
    a, _ = es.cv_loglik(x, y, fold, 1e-3)
    b, _ = es.cv_loglik(sparse.csr_matrix(x), y, fold, 1e-3)
    np.testing.assert_allclose(a, b, rtol=1e-9)


def test_fit_from_a_start_gives_the_same_answer():
    x, y, _, _ = _data(seed=5)
    b, w, _ = es.fit_poisson_ridge(x, y, 1e-2)
    b2, w2, ok = es.fit_poisson_ridge(x, y, 1e-2, start=(b + 0.3, w * 0.5))
    assert ok.all()
    np.testing.assert_allclose(w2, w, atol=1e-5)
    np.testing.assert_allclose(b2, b, atol=1e-5)


def test_fit_with_collinear_columns_is_stable():
    x, y, _, _ = _data(seed=6)
    x = np.column_stack([x, x[:, 0], np.ones(len(x))])  # a copy and a constant
    b, w, ok = es.fit_poisson_ridge(x, y, 1e-3)
    assert ok.all() and np.isfinite(b).all() and np.isfinite(w).all()
    assert w[0, 0] == pytest.approx(w[5, 0], abs=1e-6)  # the ridge splits a copy evenly


# ---------------------------------------------------------------- held-out comparison


def test_cv_loglik_prefers_the_model_with_the_real_regressors():
    x, y, _, _ = _data(seed=7, n=3000)
    fold = np.repeat(np.arange(4), 750)
    fold[::50] = -1  # frames in no fold
    full, fits = es.cv_loglik(x, y, fold, 1e-3)
    none, _ = es.cv_loglik(x[:, :0], y, fold, 1e-3)
    gain = es.bits_per_unit(full, none, y[fold >= 0].sum(axis=0))
    assert (gain[:3] > 0.02).all()  # ROIs driven by x
    assert abs(gain[3]) < 0.01  # the ROI that is not
    assert len(fits) == 4 and fits[0][1].shape == (5, 4)
    again, _ = es.cv_loglik(x, y, fold, 1e-3, start=fits)
    np.testing.assert_allclose(again, full, rtol=1e-6)


def test_cv_loglik_does_not_score_the_frames_it_was_fitted_on():
    # a regressor that is pure noise must not gain on held-out frames
    rng = np.random.default_rng(8)
    y = rng.poisson(1.0, size=(2000, 30)).astype(float)
    x = rng.normal(size=(2000, 20))
    fold = np.repeat(np.arange(4), 500)
    full, _ = es.cv_loglik(x, y, fold, 1e-4)
    none, _ = es.cv_loglik(x[:, :0], y, fold, 1e-4)
    gain = es.bits_per_unit(full, none, y.sum(axis=0))
    assert gain.mean() < 0  # over-fitting costs on held-out data


def test_bits_per_unit():
    got = es.bits_per_unit(np.array([2.0, 1.0, 3.0]), np.array([1.0, 1.0, 0.0]), [10, 4, 0])
    assert got[0] == pytest.approx(1.0 / (np.log(2) * 10))
    assert got[1] == 0.0 and np.isnan(got[2])


# ---------------------------------------------------------------- held-out prediction


def test_cv_predict_gives_the_log_likelihood_of_cv_loglik():
    x, y, _, _ = _data(seed=10, n=1200)
    fold = np.repeat(np.arange(3), 400)
    fold[::40] = -1
    eta, fits = es.cv_predict(x, y, fold, 1e-3)
    assert eta.shape == y.shape and len(fits) == 3
    assert np.isnan(eta[fold < 0]).all() and np.isfinite(eta[fold >= 0]).all()
    ll, _ = es.cv_loglik(x, y, fold, 1e-3)
    np.testing.assert_allclose(es.poisson_loglik(y[fold >= 0], eta[fold >= 0]), ll, rtol=1e-9)
    # a frame is predicted by a fit that did not see its fold
    b, w, _ = es.fit_poisson_ridge(
        x[(fold >= 0) & (fold != 1)], y[(fold >= 0) & (fold != 1)], 1e-3
    )
    np.testing.assert_allclose(eta[fold == 1], b[None, :] + x[fold == 1] @ w, atol=1e-8)


# ---------------------------------------------------------------- how much is explained


def test_poisson_deviance():
    y = np.array([[0.0, 2.0], [3.0, 1.0], [1.0, 0.0]])
    assert es.poisson_deviance(y, np.log(np.maximum(y, 1e-300))) == pytest.approx(
        [0.0, 0.0], abs=1e-9
    )
    mu = np.full_like(y, 1.5)
    want = 2 * np.where(y > 0, y * np.log(np.maximum(y, 1e-300) / mu), 0.0).sum(0) - 2 * (
        y - mu
    ).sum(0)
    np.testing.assert_allclose(es.poisson_deviance(y, np.log(mu)), want)
    assert (es.poisson_deviance(y, np.log(mu)) > 0).all()


def test_explained_variance():
    rng = np.random.default_rng(14)
    rate = np.repeat(rng.gamma(2.0, 1.0, size=(200, 2)), 10, axis=0)  # steps of 10 frames
    y = rng.poisson(rate).astype(float)
    np.testing.assert_allclose(es.explained_variance(y, y, 1), 1.0)
    np.testing.assert_allclose(
        es.explained_variance(y, np.ones_like(y) * y.mean(0), 1), 0.0, atol=1e-12
    )
    assert (es.explained_variance(y, np.zeros_like(y), 1) < 0).all()
    fine, coarse = es.explained_variance(y, rate, 1), es.explained_variance(y, rate, 10)
    assert (coarse > fine).all() and (coarse > 0.8).all()  # averaging removes the counting noise
    assert np.isnan(es.explained_variance(np.ones((20, 1)), np.ones((20, 1)), 5)).all()
    assert np.isnan(es.explained_variance(y[:3], rate[:3], 5)).all()  # shorter than one bin


# ---------------------------------------------------------------- other cells, shared shapes


def test_peer_regressors_scale_and_order():
    rng = np.random.default_rng(15)
    a = rng.gamma(0.5, 2.0, size=(500, 4))
    a[:, 2] = 0.0  # a silent ROI
    a[:, 3] = 1.7  # a constant one
    p = es.peer_regressors(a, 0.3)
    np.testing.assert_allclose(p[:, :2].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(p[:, :2].std(axis=0), 0.3)
    assert not p[:, 2].any() and not p[:, 3].any() and np.isfinite(p).all()
    order = np.argsort(a[:, 0])
    assert (np.diff(p[order, 0]) >= -1e-12).all()  # more activity, larger regressor
    # a burst is compressed: ten times the activity is far less than ten times the regressor
    lo, hi = np.percentile(a[:, 0], [50, 99])
    assert (p[:, 0].max() - p[:, 0].min()) < 0.3 * 12 and hi > 5 * lo


def test_shared_shapes_recover_a_low_rank_structure():
    rng = np.random.default_rng(16)
    shapes = np.linalg.qr(rng.normal(size=(30, 2)))[0]  # two patterns over 30 features
    weights = rng.normal(size=(2, 50)) * np.array([[5.0], [1.0]])
    coef = shapes @ weights + 0.01 * rng.normal(size=(30, 50))
    u, s = es.shared_shapes(coef, 2)
    assert u.shape == (30, 2) and s.size == 30
    np.testing.assert_allclose(u.T @ u, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(u @ (u.T @ shapes), shapes, atol=0.02)  # same subspace
    assert abs(u[:, 0] @ shapes[:, 0]) > 0.99 and s[0] > 3 * s[1] > 30 * s[2]


def test_shared_shapes_skip_cells_without_a_fit_and_small_inputs():
    coef = np.array([[1.0, np.nan, 2.0], [0.0, 1.0, 0.0]])
    u, s = es.shared_shapes(coef, 5)
    assert u.shape == (2, 2) and s.size == 2
    np.testing.assert_allclose(np.abs(u[:, 0]), [1.0, 0.0], atol=1e-12)


# ---------------------------------------------------------------- the test over blocks of time


def test_light_blocks_group_cycles_and_block_folds_use_them():
    light = np.r_[np.zeros(5), np.ones(5), np.zeros(5), np.ones(5), np.zeros(3)].astype(bool)
    assert es.light_blocks(light).tolist() == [0] * 10 + [1] * 10 + [2] * 3
    assert es.light_blocks(light, 1).tolist() == [0] * 5 + [1] * 5 + [2] * 5 + [3] * 5 + [4] * 3
    t = np.arange(23.0)
    np.testing.assert_array_equal(es.block_folds(t, light, 2, 0.0), es.light_blocks(light) % 2)


def test_block_gains_sum_to_the_difference_of_log_likelihoods():
    rng = np.random.default_rng(21)
    y = rng.poisson(1.0, size=(120, 3)).astype(float)
    ea, eb = rng.normal(scale=0.3, size=(120, 3)), rng.normal(scale=0.3, size=(120, 3))
    block = np.repeat([4, 7, 9, 12], 30)
    g = es.block_gains(y, ea, eb, block)
    assert g.shape == (4, 3)
    np.testing.assert_allclose(g.sum(axis=0), es.poisson_loglik(y, ea) - es.poisson_loglik(y, eb))
    m = block == 9
    np.testing.assert_allclose(
        g[2], es.poisson_loglik(y[m], ea[m]) - es.poisson_loglik(y[m], eb[m])
    )
    np.testing.assert_allclose(es.block_gains(y, ea, ea, block), 0.0, atol=1e-12)


def test_signed_rank_p_matches_scipy_and_needs_enough_blocks():
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(22)
    g = rng.normal(size=(15, 4)) + np.array([0.0, 1.5, -1.5, 0.0])
    g[:, 3] = 0.0
    g[:4, 3] = [1.0, 2.0, -0.5, 3.0]  # only four blocks with a gain
    p = es.signed_rank_p(g)
    for j in range(3):
        assert p[j] == pytest.approx(wilcoxon(g[:, j], alternative="greater").pvalue)
    assert p[1] < 0.01 < 0.99 < p[2] and np.isnan(p[3])
    assert np.isfinite(es.signed_rank_p(g, min_blocks=4)[3])


def test_signed_rank_p_holds_its_level_when_variances_line_up():
    # activity and prediction are unrelated, but both vary more in the same blocks: a test
    # that shifts one against the other passes too often here, the test over blocks does not
    rng = np.random.default_rng(23)
    n_block, per, n_roi = 16, 60, 400
    block = np.repeat(np.arange(n_block), per)
    loud = np.repeat(np.where(np.arange(n_block) % 2 == 0, 3.0, 0.3), per)[:, None]
    y = rng.poisson(loud * np.ones((1, n_roi))).astype(float)
    eta_b = np.log(loud) * np.ones((1, n_roi))
    eta_a = eta_b + 0.2 * np.sqrt(loud) * rng.normal(size=(n_block * per, n_roi))
    p = es.signed_rank_p(es.block_gains(y, eta_a, eta_b, block))
    assert (p < 0.05).mean() <= 0.05  # a prediction with added noise costs, so fewer than 5 %


def test_signed_rank_p_finds_a_real_gain():
    rng = np.random.default_rng(24)
    n_block, per, n_roi = 15, 80, 50
    block = np.repeat(np.arange(n_block), per)
    drive = rng.normal(size=(n_block * per, n_roi))
    y = rng.poisson(np.exp(0.4 * drive)).astype(float)
    p = es.signed_rank_p(es.block_gains(y, 0.4 * drive, np.zeros_like(drive), block))
    assert (p < 0.05).mean() > 0.9
