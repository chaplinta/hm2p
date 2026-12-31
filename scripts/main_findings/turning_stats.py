"""Helpers for the tuning of ROIs to the signed turning speed of the head (turning/compute.py).

Every statistic of that analysis is a weighted sum of the activity of an ROI over frames, so
the weights are built once per recording and one matrix product gives the statistic of every
ROI. The functions here build the weights, test a weighted sum against circular time shifts,
and combine the two halves of a recording.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def turning_speed(hd_deg, t, k: int) -> np.ndarray:
    """Mean turning speed over the ``k`` frames either side of each frame, in deg/s.

    The change of head direction between frame ``i - k`` and frame ``i + k``, taken the short
    way round at every step, divided by the time between the two frames. Positive is
    counter-clockwise for a head direction that increases counter-clockwise. NaN within ``k``
    frames of either end and wherever a head direction in the window is unknown.
    """
    hd, t = np.asarray(hd_deg, dtype=float), np.asarray(t, dtype=float)
    n = hd.size
    out = np.full(n, np.nan)
    if n <= 2 * k or k < 1:
        return out
    step = np.degrees(np.angle(np.exp(1j * np.radians(np.diff(hd)))))
    out[k : n - k] = np.convolve(step, np.ones(2 * k), "valid") / (t[2 * k :] - t[: n - 2 * k])
    return out


def contrast_weights(labels, strata) -> tuple[np.ndarray, float]:
    """Frame weights ``c`` for a difference of means between two kinds of frame, within strata.

    ``labels`` is +1, -1 or 0 (frame not used) and ``strata`` a non-negative integer per frame
    (negative: frame not used). ``x @ c`` is the mean of ``x`` over the +1 frames minus that
    over the -1 frames, taken within each stratum and averaged over the strata with weights
    ``n_plus * n_minus / (n_plus + n_minus)``; strata with one kind of frame only do not count.
    With a single stratum it is the plain difference of the two means.

    Returns the weights and the sum of the stratum weights, which is a quarter of the number of
    frames when the two kinds are equally frequent in every stratum (0: no stratum holds both).
    """
    labels, strata = np.asarray(labels), np.asarray(strata)
    c = np.zeros(labels.size)
    use = (labels != 0) & (strata >= 0)
    if not use.any():
        return c, 0.0
    _, s = np.unique(strata[use], return_inverse=True)
    plus = labels[use] > 0
    n_s = int(s.max()) + 1
    n_plus = np.bincount(s[plus], minlength=n_s).astype(float)
    n_minus = np.bincount(s[~plus], minlength=n_s).astype(float)
    total = n_plus + n_minus
    weight = float((n_plus * n_minus / total).sum())
    if weight == 0:
        return c, 0.0
    c[use] = np.where(plus, n_minus[s], -n_plus[s]) / total[s] / weight
    return c, weight


def slope_weights(value, strata) -> tuple[np.ndarray, float]:
    """Frame weights ``c`` for the least-squares slope of activity on ``value`` within strata.

    ``x @ c`` is the slope of ``x`` on ``value`` after the mean of each stratum is taken out of
    ``value``. Frames with a negative stratum or a value that is not finite are not used.
    Returns the weights and the sum of squares of the centred value (0: no slope defined).
    """
    value, strata = np.asarray(value, dtype=float), np.asarray(strata)
    c = np.zeros(value.size)
    use = np.isfinite(value) & (strata >= 0)
    if not use.any():
        return c, 0.0
    _, s = np.unique(strata[use], return_inverse=True)
    v = value[use]
    centred = v - (np.bincount(s, weights=v) / np.bincount(s))[s]
    ss = float((centred**2).sum())
    if ss == 0:
        return c, 0.0
    c[use] = centred / ss
    return c, ss


def shift_null(x: np.ndarray, weights: np.ndarray, min_shift: int):
    """Weighted sums ``x @ weights`` and their p values against every circular time shift.

    ``x`` is (rois, frames) and ``weights`` (frames, statistics). The null distribution of a
    statistic is its value with the weights shifted against the activity by every whole number
    of frames from ``min_shift`` to ``frames - min_shift``, wrapping round the end; all shifts
    are obtained at once as a circular cross-correlation. The p value is two-sided,
    ``(1 + shifts at least as far from zero as the observed value) / (1 + shifts)``.

    Returns the observed values, the p values and the standard deviation of the null, each
    (rois, statistics). Rows of ``x`` that are not finite, and statistics whose weights are all
    zero, give NaN.
    """
    n = x.shape[1]
    weights = np.asarray(weights, dtype=float).reshape(n, -1)
    m = weights.shape[1]
    obs = np.full((x.shape[0], m), np.nan)
    p, sd = obs.copy(), obs.copy()
    hi = n - min_shift + 1
    if hi <= min_shift:
        return x @ weights, p, sd
    fx = np.fft.rfft(x, axis=1)
    finite = np.isfinite(x).all(axis=1)
    for j in range(m):
        if not weights[:, j].any():
            continue
        r = np.fft.irfft(fx * np.conj(np.fft.rfft(weights[:, j]))[None, :], n=n, axis=1)
        null = r[:, min_shift:hi]
        obs[:, j] = r[:, 0]
        p[:, j] = (1 + (np.abs(null) >= np.abs(r[:, :1]) - 1e-12).sum(axis=1)) / (
            1 + null.shape[1]
        )
        sd[:, j] = null.std(axis=1)
    obs[~finite], p[~finite], sd[~finite] = np.nan, np.nan, np.nan
    return obs, p, sd


def cross_validated(a, b) -> np.ndarray:
    """Value of each half signed by the sign of the other half, mean of the two directions.

    For two independent estimates ``a`` and ``b`` of a signed quantity its expectation is zero
    when the true value is zero, and close to the size of the true value when both halves
    agree on the sign.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return (np.sign(a) * b + np.sign(b) * a) / 2


def rank_corr(a, b, min_n: int = 8) -> float:
    """Spearman rank correlation over the entries finite in both; NaN if too few or constant."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n:
        return np.nan
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])
