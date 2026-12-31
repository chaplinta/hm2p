"""Helpers for the measurement error of head direction (hd_precision/compute.py).

Angles are in degrees. The spread of a set of angles is described by its mean vector
``z = mean(exp(i a))``: ``|z|`` is the mean vector length R and ``sqrt(-2 ln R)`` the circular
standard deviation, which equals the ordinary standard deviation for a narrow distribution
(descriptive statistics of directional data as in Berens 2009).

Why R is the quantity of interest. A tuning curve measured against a head direction that is off
by an error e, independent of the activity, is the true curve convolved with the distribution of
e. Its first Fourier coefficient, the mean vector of the curve, is multiplied by
``mean(exp(i e))``, so the mean vector length of every cell is multiplied by the R of the error
distribution (:func:`mean_vector`). For a wrapped normal error of standard deviation s radians
this is ``exp(-s**2 / 2)``. The same holds for the turn of the head during the time over which
an activity signal lags and smooths (:func:`lag_attenuation`).

Berens 2009. "CircStat: A MATLAB Toolbox for Circular Statistics." Journal of Statistical
Software 31(10):1-21. doi:10.18637/jss.v031.i10
"""

from __future__ import annotations

import numpy as np


def wrap_deg(a) -> np.ndarray:
    """Angles wrapped to [-180, 180)."""
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def mean_vector(angles_deg, weights=None) -> tuple[float, float]:
    """Mean vector length R and mean direction (degrees) of angles; NaN angles are left out.

    R is also the factor by which an angular error with this distribution multiplies the mean
    vector length of a tuning curve. (NaN, NaN) without a finite angle.
    """
    a = np.asarray(angles_deg, dtype=float).ravel()
    ok = np.isfinite(a)
    w = np.ones(a.size) if weights is None else np.asarray(weights, dtype=float).ravel()
    if not ok.any() or w[ok].sum() <= 0:
        return float("nan"), float("nan")
    z = (w[ok] * np.exp(1j * np.radians(a[ok]))).sum() / w[ok].sum()
    return float(min(abs(z), 1.0)), float(np.degrees(np.angle(z)))


def circ_sd_deg(angles_deg, weights=None) -> float:
    """Circular standard deviation ``sqrt(-2 ln R)`` in degrees."""
    r, _ = mean_vector(angles_deg, weights)
    with np.errstate(divide="ignore"):
        return float(np.degrees(np.sqrt(-2.0 * np.log(r))))


def run_lengths(flag) -> tuple[np.ndarray, np.ndarray]:
    """First frame and length of every run of consecutive true values."""
    f = np.asarray(flag, dtype=bool).ravel()
    edges = np.flatnonzero(np.diff(np.concatenate(([0], f.astype(np.int8), [0]))))
    return edges[::2], edges[1::2] - edges[::2]


def window_circ_sd(angle_deg, ok, win: int, min_finite: float = 0.8) -> np.ndarray:
    """Circular SD of an angle within consecutive windows of ``win`` frames, one value per window.

    Windows do not overlap and are laid end to end from the start of every run of frames in
    which ``ok`` is true, so every frame of a window is ``ok``. A window needs a finite angle
    in at least ``min_finite`` of its frames.
    """
    a = np.asarray(angle_deg, dtype=float).ravel()
    starts, lengths = run_lengths(ok)
    first = [np.arange(s, s + n - win + 1, win) for s, n in zip(starts, lengths, strict=True)]
    first = np.concatenate(first) if first else np.empty(0, dtype=int)
    if first.size == 0:
        return np.empty(0)
    z = np.exp(1j * np.radians(a[first[:, None] + np.arange(win)]))
    n = np.isfinite(z).sum(axis=1)
    keep = n >= min_finite * win
    r = np.minimum(np.abs(np.nansum(z[keep], axis=1)) / n[keep], 1.0)
    with np.errstate(divide="ignore"):
        return np.degrees(np.sqrt(-2.0 * np.log(r)))


def exceed_share(diff_deg, thresholds=(45.0, 90.0, 135.0)) -> np.ndarray:
    """Share of the finite differences whose size is above each threshold (NaN without any)."""
    d = np.abs(wrap_deg(diff_deg))
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.full(len(thresholds), np.nan)
    return np.array([(d > t).mean() for t in thresholds])


def binned_offset(diff_deg, codes, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Number of frames, circular mean and circular SD of an angular difference in every bin.

    ``codes`` is the bin of each frame (negative: not used). Bins without a frame are NaN.
    """
    d, c = np.asarray(diff_deg, dtype=float).ravel(), np.asarray(codes).ravel()
    ok = np.isfinite(d) & (c >= 0)
    z = np.exp(1j * np.radians(d[ok]))
    n = np.bincount(c[ok], minlength=n_bins).astype(float)
    re = np.bincount(c[ok], weights=z.real, minlength=n_bins)
    im = np.bincount(c[ok], weights=z.imag, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.minimum(np.hypot(re, im) / n, 1.0)
        mean = np.where(n > 0, np.degrees(np.arctan2(im, re)), np.nan)
        sd = np.degrees(np.sqrt(-2.0 * np.log(r)))
    return n, mean, sd


def repeatable_sd(mean_a, mean_b, n_a, n_b, min_n: int = 20) -> float:
    """Standard deviation over bins of the part of a binned offset that repeats between halves.

    ``mean_a`` and ``mean_b`` are the offsets per bin (degrees) from two independent halves of
    a recording and ``n_a``, ``n_b`` their numbers of frames. The scatter of one half's bins
    holds the offset that belongs to the bin and the sampling error of the half; the sampling
    errors of the two halves are independent, so the covariance of the two halves over bins,
    weighted by the frames of a bin, estimates the variance of the part that belongs to the bin.
    Bins with fewer than ``min_n`` frames in either half are left out. Returns 0 when the
    covariance is negative and NaN with fewer than three bins.
    """
    a, b = np.asarray(mean_a, dtype=float), np.asarray(mean_b, dtype=float)
    na, nb = np.asarray(n_a, dtype=float), np.asarray(n_b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b) & (na >= min_n) & (nb >= min_n)
    if ok.sum() < 3:
        return float("nan")
    w = (na + nb)[ok]
    a, b = a[ok], b[ok]
    cov = np.average((a - np.average(a, weights=w)) * (b - np.average(b, weights=w)), weights=w)
    return float(np.sqrt(max(cov, 0.0)))


def follows_episode(fused_deg, starts, lengths, look_back: int, horizon: int, jump_deg=90.0):
    """Whether a heading jumps away from its earlier value during episodes of gross disagreement.

    For every episode (first frame ``starts[i]``, ``lengths[i]`` frames) the reference is the
    heading in the last frame with a value among the ``look_back`` frames before the episode.
    Only the first ``horizon`` frames of an episode are judged, because over a longer time the
    head may really have turned. Returns two boolean arrays over frames: ``judged`` (frame in
    the judged part of an episode with a reference, heading has a value) and ``away`` (judged
    and more than ``jump_deg`` from the reference).
    """
    h = np.asarray(fused_deg, dtype=float).ravel()
    judged, away = np.zeros(h.size, dtype=bool), np.zeros(h.size, dtype=bool)
    for s, n in zip(starts, lengths, strict=True):
        before = h[max(s - look_back, 0) : s]
        before = before[np.isfinite(before)]
        if before.size == 0:
            continue
        seg = slice(s, s + min(n, horizon))
        d = np.abs(wrap_deg(h[seg] - before[-1]))
        judged[seg] = np.isfinite(d)
        away[seg] = d > jump_deg
    return judged, away


def lag_attenuation(heading_deg, use, lags, weights) -> tuple[complex, np.ndarray]:
    """Effect on a tuning curve of the turn of the head over the time course of an activity signal.

    An activity signal at frame t reflects firing at the frames ``t - lag`` with the weights of
    its kernel (``lags`` in frames, negative for a kernel that also reaches forward in time).
    Measured against the heading at t, firing at ``t - lag`` is displaced by
    ``heading[t] - heading[t - lag]``. The mean of ``exp(i displacement)`` over the frames in
    ``use`` and over the kernel is returned: its modulus is the factor on the mean vector
    length of a tuning curve, its angle a net shift of the preferred direction. The second
    value is the weighted histogram of the size of the displacement in bins of one degree
    (0 to 180), normalised to 1. Pairs with an unknown heading at either frame are left out.
    """
    h = np.asarray(heading_deg, dtype=float).ravel()
    t = np.flatnonzero(np.asarray(use, dtype=bool).ravel())
    z, total, hist = 0j, 0.0, np.zeros(180)
    for lag, w in zip(lags, weights, strict=True):
        src = t - int(lag)
        ok = (src >= 0) & (src < h.size)
        d = h[t[ok]] - h[src[ok]]
        d = d[np.isfinite(d)]
        if d.size == 0:
            continue
        z += w * np.exp(1j * np.radians(d)).mean()
        size = np.minimum(np.abs(wrap_deg(d)), 179.999)
        hist += w * np.bincount(size.astype(int), minlength=180) / d.size
        total += w
    if total == 0:
        return complex("nan"), np.full(180, np.nan)
    return z / total, hist / total


def histogram_quantile(hist, q: float) -> float:
    """Quantile ``q`` of a histogram over bins of width one starting at 0 (linear within a bin)."""
    c = np.cumsum(hist)
    if not np.isfinite(c[-1]) or c[-1] <= 0:
        return float("nan")
    c = c / c[-1]
    i = int(np.searchsorted(c, q))
    below = c[i - 1] if i > 0 else 0.0
    return float(i + (q - below) / (c[i] - below))


def angle_sd_from_point_error(rms_a: float, rms_b: float, distance: float) -> float:
    """Angular error (SD, degrees) of the direction between two points located with error.

    Derivation. Two points a distance d apart are located with errors that are independent of
    each other and equally likely in every direction, with root-mean-square radial errors
    ``rms_a`` and ``rms_b`` (per axis: rms / sqrt(2)). The direction of the line between them
    changes by the component of the difference of the two errors that is perpendicular to the
    line, divided by d. That component has variance ``rms_a**2 / 2 + rms_b**2 / 2``, so for
    errors small against d the angular SD is ``sqrt((rms_a**2 + rms_b**2) / 2) / d`` radians.
    An error common to both points (a shift of the whole head) does not turn the line and is
    counted here although it does no harm, so errors that are positively correlated between the
    two points make the true value smaller.
    """
    return float(np.degrees(np.sqrt((rms_a**2 + rms_b**2) / 2.0) / distance))
