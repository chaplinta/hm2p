"""Helpers for the population structure of the cell bodies (scripts/main_findings/population/).

Activity is handled as (cells, bins) arrays of 1 s bins. The size of the signal is not
comparable between cells, so every measure is taken on ranks: ``rank_z`` turns each cell into
ranks with mean 0 and variance 1, and the mean product of two such rows is their Spearman
correlation.

Residual after the encoding model. Subtracting the predicted rate from the activity and
ranking the difference is not used: in a bin without activity the difference is minus the
prediction, so the ranks of those bins are those of the prediction, and two cells whose
predictions rise and fall together (both follow the lights) get a positive rank correlation
from the model alone. ``rank_residual`` instead regresses the ranks of the prediction out of
the ranks of the activity, cell by cell, which is the residual of a partial rank correlation.

Null. Circular shifts in time keep the course of each cell and break its relation to the
others. The lights have a period of two minutes, so a shift that keeps the phase of the lights
keeps what the cells share through them; ``allowed_shifts`` leaves such shifts out.

Dimensionality.
  participation ratio   (sum of eigenvalues)^2 / sum of squared eigenvalues of the covariance
                        matrix. This is the dimensionality d of Mazzucato et al. 2016 (their
                        equation 2, given there also as Tr(C)^2 / Tr(C^2); they do not use the
                        name participation ratio).
  against shifts        the number of leading eigenvalues above the eigenvalues of the same
                        order after every cell has been shifted on its own: the comparison of
                        the eigenvalues with those of data without correlations (Horn 1965),
                        with the shifted recording as the data without correlations, so that
                        the null keeps the course of each cell.
  held out              a factor model with k factors is fitted to part of the time, and in
                        the rest each cell is predicted from all the other cells through
                        the model. The number of dimensions is the k at which this prediction
                        stops improving. This is the leave-neuron-out prediction error of Yu
                        et al. 2009 (their Methods and equations A12 and A13), with blocks of
                        time in place of their trials. Because the predicted cell is left out
                        of what predicts it, added dimensions that fit private variance make
                        the prediction worse. Holding out cells and time together is, in
                        general form, the bi-cross-validation of Owen & Perry 2009.

Population events. A bin in which more cells are active than in copies of the recording with
every cell shifted on its own. Miller et al. 2014 define their high-activity frames in this
way, with a threshold exceeded in 5 % of 1,000 surrogates shuffled within each cell; here the
surrogates are circular shifts and the threshold is the 99th percentile.

References
Mazzucato, Fontanini & La Camera 2016. "Stimuli Reduce the Dimensionality of Cortical
    Activity." Front Syst Neurosci 10:11. doi:10.3389/fnsys.2016.00011
Horn 1965. "A rationale and test for the number of factors in factor analysis." Psychometrika
    30:179-185. doi:10.1007/BF02289447
Yu, Cunningham, Santhanam, Ryu, Shenoy & Sahani 2009. "Gaussian-process factor analysis for
    low-dimensional single-trial analysis of neural population activity." J Neurophysiol
    102(1):614-635. doi:10.1152/jn.90941.2008
Owen & Perry 2009. "Bi-cross-validation of the SVD and the nonnegative matrix factorization."
    Ann Appl Stat 3(2):564-594. doi:10.1214/08-AOAS227
Miller, Ayzenshtat, Carrillo-Reid & Yuste 2014. "Visual stimuli recruit intrinsically generated
    cortical ensembles." Proc Natl Acad Sci USA 111(38):E4053-E4061.
    doi:10.1073/pnas.1406077111
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import FactorAnalysis

from hm2p.analysis.coupling import correlation_vs_distance


def _unit(x: np.ndarray) -> np.ndarray:
    """Rows of ``x`` with mean 0 and variance 1; zeros for a row that does not vary."""
    x = x - x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    return np.divide(x, sd, out=np.zeros_like(x), where=sd > 0)


def rank_z(x: np.ndarray) -> np.ndarray:
    """Each row of ``x`` (cells, bins) as ranks with mean 0 and variance 1.

    ``rank_z(x) @ rank_z(x).T / bins`` is the matrix of Spearman correlations.
    """
    return _unit(rankdata(np.asarray(x, dtype=float), axis=1))


def rank_residual(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Ranks of the activity ``y`` with the ranks of its prediction ``mu`` regressed out.

    Both are (cells, bins); each cell is regressed on its own prediction. Rows have mean 0 and
    variance 1, so their mean product is a correlation (see the module docstring for why the
    ranks of ``y - mu`` are not used).
    """
    a, b = rank_z(y), rank_z(mu)
    return _unit(a - (a * b).mean(axis=1, keepdims=True) * b)


def roll_rows(z: np.ndarray, shifts) -> np.ndarray:
    """Each row of ``z`` shifted circularly by its own number of bins."""
    n = z.shape[1]
    idx = (np.arange(n)[None, :] - np.asarray(shifts, dtype=int)[:, None]) % n
    return np.take_along_axis(z, idx, axis=1)


def shift_corr(z: np.ndarray, shifts) -> np.ndarray:
    """Correlation of every row shifted in time with every row in place, for each shift.

    ``z`` is (cells, bins) with rows of mean 0 and variance 1. Returns (shifts, cells, cells):
    entry [k, i, j] is the correlation of row i shifted by ``shifts[k]`` bins with row j.
    """
    n = z.shape[1]
    return np.stack([np.roll(z, int(s), axis=1) @ z.T / n for s in shifts])


def allowed_shifts(phase, period: float, min_shift: int, tol: float) -> np.ndarray:
    """Which circular shifts of a series of bins may be used in a shift null: bool (bins,).

    ``phase`` is the position of every bin in the light cycle and ``period`` the length of the
    cycle, in the same unit. A shift by s bins pairs bin k with bin k + s. It is allowed when
    it is at least ``min_shift`` bins in either direction and does not keep the phase of the
    lights: the median over the bins of the distance in phase between the two bins of a pair
    must be more than ``tol``. The bins need not be contiguous in time.
    """
    phase = np.asarray(phase, dtype=float)
    n = phase.size
    ok = np.zeros(n, dtype=bool)
    for s in range(max(1, min_shift), n - max(1, min_shift) + 1):
        d = np.abs((np.roll(phase, -s) - phase + period / 2) % period - period / 2)
        ok[s] = np.median(d) > tol
    return ok


def independent_shifts(n_cells: int, ok: np.ndarray, rng, max_tries: int = 1000) -> np.ndarray:
    """One circular shift per cell such that the shift between any two cells is allowed.

    ``ok`` is the result of :func:`allowed_shifts`. The cells are placed one after the other,
    each at random among the shifts still allowed against all cells placed before; the draw
    starts again when none is left. Raises ValueError when no set is found.
    """
    n = ok.size
    for _ in range(max_tries):
        shifts = [int(rng.integers(n))]
        free = np.roll(ok, shifts[0])
        while len(shifts) < n_cells and free.any():
            shifts.append(int(rng.choice(np.flatnonzero(free))))
            free &= np.roll(ok, shifts[-1])
        if len(shifts) == n_cells:
            return np.array(shifts)
    raise ValueError(f"no set of {n_cells} shifts found among {n} bins")


def spaced_subsample(dist: np.ndarray, n: int, min_dist: float, rng, max_tries: int = 200):
    """``n`` cells drawn at random such that every two are at least ``min_dist`` apart.

    ``dist`` is the matrix of distances between the cells. Returns their sorted indices, or
    None when no such set is found.
    """
    for _ in range(max_tries):
        chosen: list[int] = []
        for i in rng.permutation(dist.shape[0]):
            if all(dist[i, j] >= min_dist for j in chosen):
                chosen.append(int(i))
                if len(chosen) == n:
                    return np.sort(chosen)
    return None


def distance_profile(corr: np.ndarray, dist: np.ndarray, edges, n_shuffle: int, rng) -> dict:
    """Correlation of pairs against their distance, with a null from exchanging the cells.

    ``corr`` and ``dist`` are (cells, cells); a pair whose distance is NaN is left out. The
    bins of distance and the rank correlation of correlation with distance over the pairs are
    those of ``hm2p.analysis.coupling.correlation_vs_distance``. For the null the identities
    of the cells are permuted in ``corr`` and the positions kept, which keeps the correlations
    and the distances and breaks their relation.

    Returns ``mean`` and ``n`` per bin, ``rho``, and ``null_mean`` (n_shuffle, bins) and
    ``null_rho`` (n_shuffle,).
    """
    obs = correlation_vs_distance(corr, dist, np.asarray(edges, dtype=float))
    null_mean = np.full((n_shuffle, len(edges) - 1), np.nan)
    null_rho = np.full(n_shuffle, np.nan)
    for k in range(n_shuffle):
        p = rng.permutation(corr.shape[0])
        r = correlation_vs_distance(corr[np.ix_(p, p)], dist, np.asarray(edges, dtype=float))
        null_mean[k], null_rho[k] = r["mean_corr"], r["spearman_rho"]
    return dict(
        mean=obs["mean_corr"],
        n=obs["n_pairs_per_bin"],
        rho=obs["spearman_rho"],
        null_mean=null_mean,
        null_rho=null_rho,
    )


def participation_ratio(eig) -> float:
    """(sum of the eigenvalues)^2 / sum of their squares (Mazzucato et al. 2016).

    The number of cells when all eigenvalues are equal, 1 when one carries all the variance.
    """
    eig = np.asarray(eig, dtype=float)
    return float(eig.sum() ** 2 / (eig**2).sum())


def n_above_null(eig, null, q: float = 95.0) -> int:
    """Number of leading eigenvalues above the null eigenvalues of the same order (Horn 1965).

    ``eig`` are the eigenvalues of the data and ``null`` (draws, eigenvalues) those of the
    shifted copies. An eigenvalue counts when it is above the ``q``-th percentile of the null
    eigenvalues of its order; counting stops at the first that is not.
    """
    eig = np.sort(np.asarray(eig, dtype=float))[::-1]
    limit = np.percentile(np.sort(np.asarray(null, dtype=float), axis=1)[:, ::-1], q, axis=0)
    above = eig > limit
    return int(above.size if above.all() else np.argmin(above))


def holdout_scores(z: np.ndarray, fold: np.ndarray, ranks) -> np.ndarray:
    """How well each cell is predicted from the other cells through k shared dimensions,
    in time left out of the fit (leave-neuron-out prediction of Yu et al. 2009).

    ``z`` is (cells, bins) and ``fold`` gives the fold of every bin (negative: in none). For
    each fold the cells are standardised by the bins of the other folds, a factor model with k
    factors is fitted to those bins, and in the bins of the fold every cell is predicted by
    its expected value given all other cells under the covariance of the model. Returns, for
    each k of ``ranks``, 1 minus the summed squared error over the summed squared activity of
    the held-out bins, over all cells and folds: 0 for a model without shared dimensions.
    """
    z = np.asarray(z, dtype=float)
    sse, sst = np.zeros(len(ranks)), 0.0
    for f in np.unique(fold[fold >= 0]):
        train, test = (fold >= 0) & (fold != f), fold == f
        m, sd = z[:, train].mean(axis=1, keepdims=True), z[:, train].std(axis=1, keepdims=True)
        sd = np.where(sd > 0, sd, 1.0)
        a, b = (z[:, train] - m) / sd, (z[:, test] - m) / sd
        sst += float((b**2).sum())
        for i, k in enumerate(ranks):
            model = FactorAnalysis(n_components=int(k), svd_method="lapack")
            prec = model.fit(a.T).get_precision()
            # x_i - E[x_i | the other cells] = (precision @ x)_i / precision_ii
            sse[i] += float(((prec @ b / np.diag(prec)[:, None]) ** 2).sum())
    return 1.0 - sse / sst


def first_peak(scores) -> int:
    """Number of dimensions at which a held-out score stops improving.

    ``scores[k - 1]`` is the score with k dimensions; no dimension scores 0.
    """
    best, k = 0.0, 0
    for s in scores:
        if not s > best:
            break
        best, k = float(s), k + 1
    return k


def population_events(active: np.ndarray, shifts: np.ndarray, q: float = 99.0) -> dict:
    """Bins in which more cells are active than when the cells are shifted against each other.

    ``active`` is (cells, bins) bool and ``shifts`` (draws, cells) holds one circular shift
    per cell for every draw of the null. The threshold is the ``q``-th percentile of the
    number of active cells per bin over all bins of all draws; a bin with more active cells
    than that is a population event.

    Returns ``count`` (active cells per bin), ``null_count`` (draws, bins), ``threshold``,
    ``event`` (bool per bin) and ``null_share`` (share of event bins in each draw).
    """
    active = np.asarray(active, dtype=bool)
    count = active.sum(axis=0)
    null = np.stack([roll_rows(active, s).sum(axis=0) for s in shifts])
    thr = float(np.percentile(null, q))
    return dict(
        count=count,
        null_count=null,
        threshold=thr,
        event=count > thr,
        null_share=(null > thr).mean(axis=1),
    )
