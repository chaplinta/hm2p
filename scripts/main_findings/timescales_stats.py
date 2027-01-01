"""Autocorrelation of a signal within stretches of frames, and its time constant.

For the analysis of timescales (timescales/compute.py). The autocorrelation is computed from
pairs of frames that lie in the same unbroken stretch, so that a gap in the recording (frames
marked bad, or frames of another condition) is never bridged. Its decay is described by an
exponential with an offset,

    r(lag) = A exp(-lag / tau) + B,

fitted from a first lag onwards. The offset takes up fluctuations much slower than the range
of lags. Form of the fit and the exclusion of the shortest lags after

    Murray et al. 2014. "A hierarchy of intrinsic timescales across primate cortex." Nature
    Neuroscience 17(12):1661-1663. doi:10.1038/nn.3862

who fitted A [exp(-lag / tau) + B] to the autocorrelation of spike counts averaged over the
neurons of an area (no public code). Here the shortest lags are left out because the spike rate
estimated by CASCADE is smoothed in time (Gaussian, standard deviation 0.2 s, for the model
``Global_EXC_10Hz_smoothing200ms``; README and model configuration of
https://github.com/HelmchenLabSoftware/Cascade), which sets the autocorrelation at lags below
about 1 s whatever the cell does.

Limits of the estimator, fixed by simulation in
tests/scripts/test_main_findings_timescales_stats.py before any recording was analysed (rate
that is the square of an Ornstein-Uhlenbeck process, Poisson events at 9.7 frames per second,
Gaussian smoothing of 0.2 s, added noise, 30 min):

``FIRST_LAG_S``  The fit starts at 1.5 s. With the documented smoothing the autocorrelation is
    free of it from 1.0 s; 1.5 s also holds if the smoothing in effect is 0.3 s. A fit from
    0.5 s gives less than a third of the true time constant.
shortest tau     1 s, and only for the autocorrelation averaged over some hundreds of cells.
events needed    One cell needs about 400 events for three fits in four to fall within a
    factor of 2 of the truth (``MIN_EVENTS_CELL``); with 50 events, the median of the cell
    bodies here, fewer than half do. The time constant is therefore taken from the
    autocorrelation averaged over cells (as in Murray et al. 2014). An average over cells
    with about 1,000 events between them (``MIN_EVENTS_POOLED``, one recording) gives it
    within a factor of 1.5 in about four cases of five for time constants of 10 to 20 s, and
    in about two of three at 3 s.
longest tau      30 s from whole recordings with lags to 60 s; 10 s from lags to 20 s, which
    is what stretches of 60 s within one light condition are fitted over.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import minimize_scalar

TAU_GRID = np.geomspace(0.1, 300.0, 161)  # s; the fit looks for tau within this range
FIRST_LAG_S = 1.5
MIN_EVENTS_CELL = 400
MIN_EVENTS_POOLED = 1000


def runs_of(mask, min_len: int = 2) -> np.ndarray:
    """Start and stop (exclusive) of every unbroken stretch of true values: (n, 2) int."""
    m = np.r_[False, np.asarray(mask, dtype=bool), False]
    edge = np.flatnonzero(m[1:] != m[:-1])
    runs = edge.reshape(-1, 2)
    return runs[(runs[:, 1] - runs[:, 0]) >= min_len]


def runs_of_indices(frames, min_len: int = 2) -> np.ndarray:
    """Stretches of consecutive frame numbers in ``frames``, as (start, stop) of its rows.

    For signals that are stored for a selection of the frames of a recording (rows in
    increasing order of frame): a stretch ends where the next row is not the next frame.
    """
    frames = np.asarray(frames)
    cut = np.flatnonzero(np.diff(frames) != 1) + 1
    runs = np.column_stack([np.r_[0, cut], np.r_[cut, frames.size]])
    return runs[(runs[:, 1] - runs[:, 0]) >= min_len]


def match_runs(a: np.ndarray, b: np.ndarray, min_len: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Stretches of two conditions cut to the same set of lengths.

    The stretches of each condition are ordered by length and paired by rank; the longer one
    of a pair keeps only its first frames, as many as the shorter one has, and stretches
    without a partner are dropped. Afterwards the two conditions have the same number of
    pairs of frames at every lag, so that the autocorrelation of one is not estimated from
    longer stretches than that of the other.
    """
    a, b = np.asarray(a).reshape(-1, 2), np.asarray(b).reshape(-1, 2)
    a = a[np.argsort(a[:, 0] - a[:, 1], kind="stable")]
    b = b[np.argsort(b[:, 0] - b[:, 1], kind="stable")]
    n = min(len(a), len(b))
    length = np.minimum(a[:n, 1] - a[:n, 0], b[:n, 1] - b[:n, 0])
    keep = length >= min_len
    a, b, length = a[:n][keep], b[:n][keep], length[keep]
    return np.column_stack([a[:, 0], a[:, 0] + length]), np.column_stack(
        [b[:, 0], b[:, 0] + length]
    )


def cycle_phase(t, light) -> np.ndarray:
    """Seconds since the last switch to lights on, for every frame.

    Frames before the first such switch get the phase they would have if the cycle had run
    before the recording with its median length. Needs two switches to lights on.
    """
    t = np.asarray(t, dtype=float)
    on = t[np.flatnonzero(np.diff(np.asarray(light).astype(np.int8)) == 1) + 1]
    if on.size < 2:
        raise ValueError("fewer than two switches to lights on")
    period = float(np.median(np.diff(on)))
    k = np.searchsorted(on, t, side="right") - 1
    return np.where(k >= 0, t - on[np.maximum(k, 0)], (t - on[0]) % period)


def subtract_cycle_mean(x, phase_s, good, bin_s: float = 1.0) -> np.ndarray:
    """Each row of ``x`` (rows, frames) minus its mean response over the light cycle.

    The mean response is the mean over the good frames in each ``bin_s`` of the phase of the
    cycle (:func:`cycle_phase`). A signal that follows the lights has a component with the
    period of the cycle, which makes its autocorrelation negative at half a period; this
    removes it. The values at frames that are not good have no meaning.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    good = np.asarray(good, dtype=bool)
    b = np.floor(np.asarray(phase_s, dtype=float) / bin_s).astype(int)
    b -= b.min()
    count = np.bincount(b[good], minlength=b.max() + 1)
    out = np.empty_like(x)
    for i, row in enumerate(x):
        total = np.bincount(b[good], weights=row[good], minlength=b.max() + 1)
        out[i] = row - (total / np.maximum(count, 1))[b]
    return out


def lagged_products(x, runs, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum of x[i] * x[i + lag] over the pairs of frames inside one stretch, per row and lag.

    ``x`` is (rows, frames), ``runs`` the stretches as (start, stop). Returns the sums,
    (rows, max_lag + 1), and the number of pairs at each lag, (max_lag + 1,).
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    sums = np.zeros((x.shape[0], max_lag + 1))
    pairs = np.zeros(max_lag + 1)
    for a, b in np.asarray(runs).reshape(-1, 2):
        m = int(b - a)
        k = min(max_lag, m - 1)
        n = next_fast_len(m + k, real=True)  # zero padding: no product wraps round
        f = rfft(x[:, a:b], n=n, axis=1)
        sums[:, : k + 1] += irfft(f * np.conj(f), n=n, axis=1)[:, : k + 1]
        pairs[: k + 1] += m - np.arange(k + 1)
    return sums, pairs


def autocorr(x, runs, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Autocorrelation of each row of ``x`` at lags 0 to ``max_lag`` frames, within stretches.

    The mean over all frames of the stretches is subtracted (one mean per row, not one per
    stretch: a mean per stretch pulls the autocorrelation of short stretches below zero at
    long lags). The lagged products of all stretches are summed and divided by the number of
    pairs, which weights every stretch by its number of pairs, and then by the value at lag
    0. Returns the autocorrelation (rows, max_lag + 1), NaN at lags without a pair and for a
    row that does not vary, and the number of pairs per lag.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    runs = np.asarray(runs).reshape(-1, 2)
    frames = np.concatenate([np.arange(a, b) for a, b in runs]) if len(runs) else np.empty(0, int)
    if frames.size == 0:
        return np.full((x.shape[0], max_lag + 1), np.nan), np.zeros(max_lag + 1)
    sums, pairs = lagged_products(x - x[:, frames].mean(axis=1, keepdims=True), runs, max_lag)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sums / np.where(pairs > 0, pairs, np.nan)
        return cov / np.where(cov[:, :1] > 0, cov[:, :1], np.nan), pairs


def circular_autocorr(theta_rad, runs, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean cosine of the change of an angle over each lag, within stretches: 1 at lag 0."""
    theta = np.asarray(theta_rad, dtype=float)
    sums, pairs = lagged_products(np.stack([np.cos(theta), np.sin(theta)]), runs, max_lag)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums.sum(axis=0) / np.where(pairs > 0, pairs, np.nan), pairs


def fit_exponential(lag_s, r, first_s: float, last_s: float) -> dict:
    """Least-squares fit of ``A exp(-lag / tau) + B`` to ``r`` at lags from first_s to last_s.

    For a given tau the best A and B follow by linear regression, so tau is found by a search
    over :data:`TAU_GRID` and refined between the neighbours of the best grid value. Returns
    ``tau`` (s), ``amp`` (A), ``offset`` (B) and ``r2`` (share of the variance of ``r`` over
    the fitted lags that the fit accounts for). All are NaN when fewer than four lags have a
    value, when ``r`` does not vary, when the best fit does not decay (A not above 0), or
    when the best tau is at either end of the grid, which means that the time constant lies
    outside the range and is not determined.
    """
    lag, r = np.asarray(lag_s, dtype=float), np.asarray(r, dtype=float)
    ok = (lag >= first_s) & (lag <= last_s) & np.isfinite(r)
    nan = dict(tau=float("nan"), amp=float("nan"), offset=float("nan"), r2=float("nan"))
    if ok.sum() < 4:
        return nan
    lag, r = lag[ok], r[ok]
    centred = r - r.mean()
    total = float(centred @ centred)
    if not total > 0:
        return nan

    def solve(tau):
        """Residual sum of squares and A for one tau or for an array of them."""
        e = np.exp(-lag / np.atleast_1d(tau)[:, None])
        e -= e.mean(axis=1, keepdims=True)
        ee = np.einsum("ij,ij->i", e, e)
        amp = (e @ centred) / np.where(ee > 0, ee, np.inf)
        return total - amp * amp * ee, amp

    i = int(np.argmin(solve(TAU_GRID)[0]))
    if i in (0, TAU_GRID.size - 1):
        return nan
    tau = float(
        minimize_scalar(
            lambda u: float(solve(u)[0][0]),
            bounds=(TAU_GRID[i - 1], TAU_GRID[i + 1]),
            method="bounded",
        ).x
    )
    rss, amp = (float(v[0]) for v in solve(tau))
    if not amp > 0:
        return nan
    offset = float(r.mean() - amp * np.exp(-lag / tau).mean())
    return dict(tau=tau, amp=amp, offset=offset, r2=1.0 - rss / total)


def mean_curve(curves) -> np.ndarray:
    """Mean over the rows of ``curves`` at each lag, over the rows that have a value there."""
    c = np.atleast_2d(np.asarray(curves, dtype=float))
    ok = np.isfinite(c)
    n = ok.sum(axis=0)
    return np.where(n > 0, np.where(ok, c, 0.0).sum(axis=0) / np.maximum(n, 1), np.nan)


def mean_curve_tau(curves, lag_s, first_s: float, last_s: float) -> float:
    """Time constant of the mean of the rows of ``curves`` (:func:`fit_exponential`)."""
    return fit_exponential(lag_s, mean_curve(curves), first_s, last_s)["tau"]


def group_curve_test(
    curves,
    animals,
    group,
    positive,
    statistic: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 42,
    max_shuffles: int = 2000,
) -> dict:
    """A statistic of the mean curve of the ``positive`` group minus that of the other group.

    For a comparison of two groups of mice (the two cell types) on a number that exists only
    for an average over cells, such as the time constant of the mean autocorrelation.
    ``curves`` has one row per cell; ``statistic`` maps a mean curve to a number.

    ``lo``, ``hi``, ``p``  from a bootstrap that draws the mice of each group and then the
        cells of each drawn mouse, as ``cell_level.group_difference_test`` does (two-sided
        p: twice the smaller share of resampled differences on either side of zero, one
        added to numerator and denominator). Resamples whose statistic is not finite are
        left out and counted in ``n_boot_valid``.
    ``p_shuffle``  the share of the ways of giving the group labels to the mice, the true
        one included and the group sizes kept, whose difference is at least as far from
        zero as that of the true labels: a permutation test in which the mice are
        exchanged. Labellings whose statistic is not finite are left out
        (``n_shuffles`` counts those used besides the true one).

    Returns also ``est``, ``value`` ([positive, other]), and ``n_cells`` and ``n_mice`` as
    [positive, other]. Rows with a value that is not finite are left out. Raises ValueError
    when a group has fewer than two mice.
    """
    from cell_level import _labellings  # the same labellings as cell_level.group_shuffle_check

    curves = np.atleast_2d(np.asarray(curves, dtype=float))
    animals, group = np.asarray(animals).astype(str), np.asarray(group)
    ok = np.isfinite(curves).all(axis=1)
    curves, animals, group = curves[ok], animals[ok], group[ok]
    pos = sorted(set(animals[group == positive].tolist()))
    neg = sorted(set(animals[group != positive].tolist()))
    if min(len(pos), len(neg)) < 2:
        raise ValueError("each group needs at least two mice")
    mice = [curves[animals == a] for a in (*pos, *neg)]  # the positive mice come first
    rng = np.random.default_rng(seed)

    def resampled(index: np.ndarray) -> float:
        total, count = 0.0, 0
        for j in index[rng.integers(0, index.size, index.size)]:
            c = mice[j]
            total = total + c[rng.integers(0, len(c), len(c))].sum(axis=0)
            count += len(c)
        return statistic(total / count)

    def observed(index) -> float:
        return statistic(np.concatenate([mice[j] for j in index]).mean(axis=0))

    everyone = np.arange(len(mice))
    a, b = everyone[: len(pos)], everyone[len(pos) :]
    value = [observed(a), observed(b)]
    est = value[0] - value[1]
    boot = np.array([resampled(a) - resampled(b) for _ in range(n_boot)])
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5]) if boot.size else (np.nan, np.nan)
    tail = min(int((boot <= 0).sum()), int((boot >= 0).sum()))
    shuffled = np.array(
        [
            observed(np.array(c)) - observed(np.setdiff1d(everyone, c))
            for c in _labellings(len(mice), len(pos), max_shuffles, rng)[1:]
        ]
    )
    shuffled = shuffled[np.isfinite(shuffled)]
    return {
        "est": float(est),
        "lo": float(lo),
        "hi": float(hi),
        "p": float(min(1.0, 2 * (1 + tail) / (boot.size + 1))),
        "p_shuffle": float(
            (1 + (np.abs(shuffled) >= abs(est) - 1e-12).sum()) / (1 + shuffled.size)
        )
        if np.isfinite(est)
        else float("nan"),
        "value": [float(v) for v in value],
        "n_cells": [int(sum(len(mice[j]) for j in idx)) for idx in (a, b)],
        "n_mice": [len(pos), len(neg)],
        "n_boot_valid": int(boot.size),
        "n_shuffles": int(shuffled.size),
    }


def dwell_times(state, good, t) -> tuple[np.ndarray, np.ndarray]:
    """Length of every complete stay in one state: (state of the stay, its duration in s).

    A stay is a run of frames with one value of ``state``. Its duration is the time from its
    first frame to the first frame of the next stay. Stays that touch a frame that is not
    good, or the start or the end of the recording, are left out because their length is not
    known.
    """
    state, good = np.asarray(state), np.asarray(good, dtype=bool)
    t = np.asarray(t, dtype=float)
    label = np.where(good, state.astype(int), -1)
    start = np.r_[0, np.flatnonzero(np.diff(label) != 0) + 1]
    stop = np.r_[start[1:], label.size]
    whole = (label[start] >= 0) & (start > 0) & (stop < label.size)
    whole &= label[np.maximum(start - 1, 0)] >= 0  # the frame before the stay is good
    whole &= label[np.minimum(stop, label.size - 1)] >= 0  # and so is the frame after it
    start, stop = start[whole], stop[whole]
    return label[start], t[stop] - t[start]
