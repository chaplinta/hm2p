"""Helpers for the encoding-model pilot (encoding/pilot.py).

A ridge-penalised Poisson regression with a log link is fitted to every ROI of a recording at
once, and models with and without a group of regressors are compared by their log-likelihood on
frames that were left out of the fit. The comparison is tested per ROI with a signed-rank
test over blocks of held-out time. The design follows the model comparison of

    Hardcastle et al. 2017. "A Multiplexed, Heterogeneous, and Adaptive Code for Navigation in
    Medial Entorhinal Cortex." Neuron 94:375-387. doi:10.1016/j.neuron.2017.03.025

with the folds taken as whole blocks of time. The basis functions of the regressors are those of
``hm2p.analysis.encoding``.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import wilcoxon

ETA_CLIP = 30.0
RATE_FLOOR = 1e-12


def light_blocks(light, cycles_per_block: int = 2) -> np.ndarray:
    """Block of every frame: light cycles counted from the first frame, ``cycles_per_block`` each.

    A light cycle is one stretch of lights on or lights off, so with two cycles a block holds
    one stretch of each (two minutes in these recordings).
    """
    light = np.asarray(light).astype(np.int8)
    cycle = np.cumsum(np.r_[0, np.abs(np.diff(light))])
    return (cycle // cycles_per_block).astype(np.int64)


def block_folds(t, light, n_folds: int, gap_s: float, cycles_per_block: int = 2) -> np.ndarray:
    """Fold of every frame from blocks of whole light cycles; -1 near a block boundary.

    The light cycles (one stretch of lights on or off) are grouped in blocks of
    ``cycles_per_block`` and the blocks are assigned to the folds in turn, so that every fold
    is spread over the recording and holds both light conditions. Frames within ``gap_s`` of
    a boundary between blocks get -1 and belong to no fold, which keeps the slow decay of a
    calcium transient from linking a training frame to a test frame.
    """
    t = np.asarray(t, dtype=float)
    block = light_blocks(light, cycles_per_block)
    fold = (block % n_folds).astype(np.int64)
    edge = np.flatnonzero(np.diff(block) != 0)
    if edge.size and gap_s > 0:
        boundary = (t[edge] + t[edge + 1]) / 2
        near = np.abs(t[:, None] - boundary[None, :]).min(axis=1) < gap_s
        fold[near] = -1
    return fold


def poisson_loglik(y: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Poisson log-likelihood of each column, without the term that depends on y alone.

    ``y`` and ``eta`` are (frames, rois); ``eta`` is the log of the predicted rate. Returns the
    sum over frames of ``y * eta - exp(eta)``.
    """
    eta = np.clip(eta, -ETA_CLIP, ETA_CLIP)
    return (y * eta - np.exp(eta)).sum(axis=0)


def fit_poisson_ridge(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    start: tuple[np.ndarray, np.ndarray] | None = None,
    max_iter: int = 60,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ridge-penalised Poisson regression with a log link, for every column of ``y``.

    For each column the objective is that of ``sklearn.linear_model.PoissonRegressor``:
    ``mean(exp(eta) - y * eta) + alpha / 2 * sum(w ** 2)`` with ``eta = b + x @ w``; the
    intercept ``b`` is not penalised. It is minimised by Newton's method with step halving.

    Parameters
    ----------
    x : (frames, features), dense or scipy sparse. A sparse matrix is worth it when most
        regressors are bumps or one-hot codes, of which few are non-zero in a frame.
    y : (frames, rois), not negative
    alpha : ridge strength (0 or more)
    start : optional (intercepts, coefficients) to start from, shaped as the result

    Returns
    -------
    intercepts (rois,), coefficients (features, rois), converged (rois,) bool. A column of
    ``y`` that is all zero gets the lowest rate allowed and zero coefficients.
    """
    y = np.asarray(y, dtype=float)
    n, p = x.shape
    n_roi = y.shape[1]
    if sparse.issparse(x):
        z = sparse.hstack([sparse.csr_matrix(np.ones((n, 1))), x], format="csr")
        zt = z.T.tocsr()
        row_of = np.repeat(np.arange(n), np.diff(z.indptr))  # frame of every stored value
    else:
        z = np.column_stack([np.ones(n), np.asarray(x, dtype=float)])
        zt, row_of = z.T, None
    pen = np.full(p + 1, float(alpha))
    pen[0] = 0.0
    mean = y.mean(axis=0)
    w = np.zeros((p + 1, n_roi))
    w[0] = np.log(np.maximum(mean, RATE_FLOOR))
    if start is not None:
        w[0], w[1:] = start[0], start[1]
    done = mean <= 0
    w[1:, done] = 0.0
    w[0, done] = np.log(RATE_FLOOR)

    def objective(wc, yc):
        eta = np.clip(z @ wc, -ETA_CLIP, ETA_CLIP)
        return (np.exp(eta) - yc * eta).mean(axis=0) + 0.5 * (pen[:, None] * wc**2).sum(axis=0)

    converged = done.copy()
    for _ in range(max_iter):
        todo = np.flatnonzero(~converged)
        if todo.size == 0:
            break
        wc, yc = w[:, todo], y[:, todo]
        mu = np.exp(np.clip(z @ wc, -ETA_CLIP, ETA_CLIP))
        grad = zt @ (mu - yc) / n + pen[:, None] * wc
        f0 = objective(wc, yc)
        step = np.empty_like(wc)
        for j in range(todo.size):
            if row_of is None:
                h = (z * mu[:, j : j + 1]).T @ z / n
            else:
                scaled = sparse.csr_matrix((z.data * mu[row_of, j], z.indices, z.indptr), z.shape)
                h = (zt @ scaled).toarray() / n
            h[np.diag_indices_from(h)] += pen + 1e-10
            step[:, j] = cho_solve(cho_factor(h, check_finite=False), grad[:, j])
        scale = np.ones(todo.size)
        new, f1 = wc - step, None
        for _ in range(30):
            new = wc - step * scale[None, :]
            f1 = objective(new, yc)
            worse = ~(f1 <= f0 + 1e-12)
            if not worse.any():
                break
            scale[worse] *= 0.5
        new[:, worse] = wc[:, worse]
        w[:, todo] = new
        small = np.abs(grad).max(axis=0) < tol
        converged[todo] = small | worse | (f0 - f1 < tol * (1.0 + np.abs(f0)))
    return w[0], w[1:], converged


def cv_loglik(
    x: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    alpha: float,
    start: list | None = None,
) -> tuple[np.ndarray, list]:
    """Held-out log-likelihood of a model for every ROI, summed over the folds.

    For each fold the model is fitted to the frames of the other folds and scored
    (:func:`poisson_loglik`) on the frames of that fold; frames with a negative fold are in
    neither. Returns the summed log-likelihood (rois,) and the fits of the folds, which can be
    passed as ``start`` to a later call on the same columns.
    """
    folds = [k for k in np.unique(fold) if k >= 0]
    total = np.zeros(y.shape[1])
    fits = []
    for i, k in enumerate(folds):
        train, test = (fold >= 0) & (fold != k), fold == k
        b, w, _ = fit_poisson_ridge(
            x[train], y[train], alpha, start=None if start is None else start[i]
        )
        total += poisson_loglik(y[test], b[None, :] + x[test] @ w)
        fits.append((b, w))
    return total, fits


def bits_per_unit(ll_a: np.ndarray, ll_b: np.ndarray, activity: np.ndarray) -> np.ndarray:
    """Gain of model a over model b in bits per unit of activity (spike or event frame).

    ``activity`` is the summed activity of each ROI over the frames that were scored. NaN for
    an ROI without activity there.
    """
    activity = np.asarray(activity, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(activity > 0, (ll_a - ll_b) / (np.log(2.0) * activity), np.nan)


def cv_predict(
    x, y: np.ndarray, fold: np.ndarray, alpha: float, start: list | None = None
) -> tuple[np.ndarray, list]:
    """Held-out log rate of every frame and ROI: each fold is predicted by the fit to the others.

    Returns ``eta`` (frames, rois), NaN in frames with a negative fold, and the fits of the
    folds (as :func:`cv_loglik`). ``poisson_loglik(y[fold >= 0], eta[fold >= 0])`` is the
    held-out log-likelihood of :func:`cv_loglik`.
    """
    folds = [k for k in np.unique(fold) if k >= 0]
    eta = np.full(y.shape, np.nan)
    fits = []
    for i, k in enumerate(folds):
        train, test = (fold >= 0) & (fold != k), fold == k
        b, w, _ = fit_poisson_ridge(
            x[train], y[train], alpha, start=None if start is None else start[i]
        )
        eta[test] = b[None, :] + x[test] @ w
        fits.append((b, w))
    return eta, fits


def poisson_deviance(y: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Poisson deviance of each column: ``2 * sum(y * log(y / mu) - (y - mu))``, mu = exp(eta)."""
    mu = np.exp(np.clip(eta, -ETA_CLIP, ETA_CLIP))
    with np.errstate(invalid="ignore", divide="ignore"):
        term = np.where(y > 0, y * (np.log(y) - np.log(mu)), 0.0)
    return 2.0 * (term - (y - mu)).sum(axis=0)


def explained_variance(y: np.ndarray, mu: np.ndarray, bin_frames: int) -> np.ndarray:
    """Share of the variance of the activity that a prediction accounts for, per column.

    Activity and prediction are averaged over consecutive stretches of ``bin_frames`` frames
    (a last, shorter stretch is dropped) and the result is ``1 - sum((y - mu) ** 2) /
    sum((y - mean(y)) ** 2)``: 1 for a perfect prediction, 0 for one no better than the mean
    of the activity, negative for a worse one. NaN where the binned activity does not vary.
    """
    n = (y.shape[0] // bin_frames) * bin_frames
    if n == 0:
        return np.full(y.shape[1], np.nan)
    yb = y[:n].reshape(-1, bin_frames, y.shape[1]).mean(axis=1)
    mb = mu[:n].reshape(-1, bin_frames, y.shape[1]).mean(axis=1)
    total = ((yb - yb.mean(axis=0)) ** 2).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, 1.0 - ((yb - mb) ** 2).sum(axis=0) / total, np.nan)


def peer_regressors(activity: np.ndarray, scale: float = 0.3) -> np.ndarray:
    """Activity of every ROI as a regressor for the activity of the others.

    Each column of ``activity`` (frames, rois) becomes ``log(1 + activity / its mean)``, centred
    and scaled to a standard deviation of ``scale``, which is about that of the bumps of the
    behavioural regressors, so that one ridge strength suits both. The logarithm keeps a burst
    from dominating. A column without activity or without variation is all zero.
    """
    a = np.asarray(activity, dtype=float)
    mean = a.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.log1p(a / np.where(mean > 0, mean, np.nan))
    v = v - v.mean(axis=0)
    sd = v.std(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = v * (scale / sd)
    out[:, ~(np.isfinite(sd) & (sd > 0))] = 0.0
    return out


def shared_shapes(coef: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``n`` coefficient patterns that the cells share most.

    ``coef`` is (features, cells), one column of model coefficients per cell. Returns the first
    ``n`` left singular vectors (features, n), orthonormal and ordered by how much of the
    coefficients of all cells they account for, and all singular values. The matrix is not
    centred, so the first pattern is close to the mean coefficients of the cells. Columns that
    are not finite are left out. With fewer cells or features than ``n`` fewer are returned.
    """
    c = np.asarray(coef, dtype=float)
    c = c[:, np.isfinite(c).all(axis=0)]
    u, s, _ = np.linalg.svd(c, full_matrices=False)
    return u[:, :n], s


def block_gains(
    y: np.ndarray, eta_a: np.ndarray, eta_b: np.ndarray, block: np.ndarray
) -> np.ndarray:
    """Held-out log-likelihood of model a minus that of model b, summed within each block.

    ``y`` is the activity and ``eta_a``, ``eta_b`` the held-out log rates of the two models
    (frames, rois), each frame predicted without its own fold (:func:`cv_predict`); ``block``
    gives the block of every frame. Returns (blocks, rois), the blocks in increasing order;
    the sum over blocks is the difference of :func:`poisson_loglik` of the two models.
    """
    ea = np.clip(eta_a, -ETA_CLIP, ETA_CLIP)
    eb = np.clip(eta_b, -ETA_CLIP, ETA_CLIP)
    gain = y * (ea - eb) - (np.exp(ea) - np.exp(eb))
    _, code = np.unique(block, return_inverse=True)
    ind = sparse.csr_matrix((np.ones(code.size), (code, np.arange(code.size))))
    return np.asarray(ind @ gain)


def signed_rank_p(gains: np.ndarray, min_blocks: int = 5) -> np.ndarray:
    """One-sided p value per ROI that the gain of a model is above zero, over blocks of time.

    ``gains`` is (blocks, rois) from :func:`block_gains`. The test is the Wilcoxon signed-rank
    test across the blocks, each block of held-out time being one observation, with the
    alternative that model a predicts better. It is the test of the nested-model comparison
    of Hardcastle et al. 2017 (reference in the module docstring), with blocks of two light
    cycles in place of folds so that a recording gives about fifteen observations.

    Unlike a test that shifts the activity against the behaviour, it does not assume that the
    activity and the prediction vary evenly over the recording: both are larger with the
    lights on and early in a session, and a shift breaks that alignment. When a variable
    carries nothing the gain on held-out blocks is slightly negative, so the test errs
    towards not passing. NaN for an ROI with fewer than ``min_blocks`` blocks whose gain is
    not zero.
    """
    gains = np.asarray(gains, dtype=float)
    p = np.full(gains.shape[1], np.nan)
    ok = ((gains != 0) & np.isfinite(gains)).sum(axis=0) >= min_blocks
    if ok.any():
        with np.errstate(all="ignore"):
            p[ok] = wilcoxon(gains[:, ok], axis=0, alternative="greater", nan_policy="omit").pvalue
    return p
