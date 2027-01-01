"""Helpers for the comparison of behaviour with the room lights on and off (darkness/measures.py).

Every continuous measure of that analysis is the mean of a value per frame, so that a light
period with few frames gives a noisier value and not a biased one (a median or a resultant
length of few frames is biased, and the number of frames can differ between light and dark).
"""

from __future__ import annotations

import numpy as np

from hm2p.maze.route_measures import entropy_bits


def straight_axis(cells, adj) -> np.ndarray:
    """Axis of every maze square whose open sides lie on one line.

    ``cells`` is the list of (column, row) of the squares and ``adj`` gives the squares each one
    is connected to. Returns 0 for a square that is entered and left along x, 1 along y, and -1
    where the open sides are not on one line (junctions) or there is none. A corridor square
    has two opposite open sides, a dead end one; both get an axis.
    """
    out = np.full(len(cells), -1)
    for i, c in enumerate(cells):
        along = {int(n[1] != c[1]) for n in adj[c]}
        if len(along) == 1:
            out[i] = along.pop()
    return out


def midline_distance(px, py, square, cells, axis) -> np.ndarray:
    """Distance of the head from the midline of its square, across the axis of the square.

    In maze units: 0 on the midline, 0.5 at either wall. ``px``, ``py`` are the head position,
    ``square`` the index of its square (negative: none), ``cells`` the (column, row) of every
    square and ``axis`` the output of :func:`straight_axis`. NaN in squares without an axis and
    without a square.
    """
    sq = np.asarray(square)
    c = np.asarray(cells, dtype=float)[np.maximum(sq, 0)]
    ax = np.where(sq >= 0, np.asarray(axis)[np.maximum(sq, 0)], -1)
    across_x = np.abs(np.asarray(py, dtype=float) - (c[:, 1] + 0.5))
    across_y = np.abs(np.asarray(px, dtype=float) - (c[:, 0] + 0.5))
    return np.where(ax == 0, across_x, np.where(ax == 1, across_y, np.nan))


def switch_bins(t, switch_t, width: float, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Light period and time bin since the last switch of the lights, for frames or events.

    Returns ``(period, bin)``: the index of the last switch at or before each time (-1 before
    the first switch), and the whole number of ``width`` seconds since that switch (-1 before
    the first switch and from ``n_bins`` on).
    """
    t, s = np.asarray(t, dtype=float), np.asarray(switch_t, dtype=float)
    if s.size == 0:
        none = np.full(t.shape, -1)
        return none, none.copy()
    period = np.searchsorted(s, t, side="right") - 1
    b = np.floor((t - s[np.maximum(period, 0)]) / width).astype(int)
    b[(period < 0) | (b >= n_bins)] = -1
    return period, b


def group_mean(values, codes, n: int, min_count: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the finite values under each code 0 to n - 1, and how many there were.

    Values with a negative code are not used. NaN with fewer than ``min_count`` values.
    """
    v, c = np.asarray(values, dtype=float), np.asarray(codes)
    ok = np.isfinite(v) & (c >= 0)
    count = np.bincount(c[ok], minlength=n)
    total = np.bincount(c[ok], weights=v[ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count >= max(min_count, 1), total / count, np.nan), count


def flank_difference(values, light) -> tuple[float, int]:
    """Lights on minus off, each light period against the mean of the periods either side.

    ``values`` holds one value per consecutive light period (NaN: none) and ``light`` whether
    the lights were on in it. For every period whose two neighbours have the other light and
    a value, the difference is its value minus the mean of the two neighbours, with the sign
    turned for a period in the dark. A drift that is linear over the three periods cancels.

    Returns the mean of the differences and the number of periods used (NaN and 0 with none).
    """
    v, li = np.asarray(values, dtype=float), np.asarray(light, dtype=bool)
    if v.size < 3:
        return float("nan"), 0
    d = v[1:-1] - (v[:-2] + v[2:]) / 2.0
    ok = np.isfinite(d) & (li[:-2] != li[1:-1]) & (li[2:] != li[1:-1])
    d = np.where(li[1:-1], d, -d)[ok]
    return (float(d.mean()), int(d.size)) if d.size else (float("nan"), 0)


def with_other_floor(value, floor_own, floor_other):
    """A mean speed or turning speed as measured if only the error of the tracking changed.

    ``value`` is the mean of an absolute value (speed, absolute angular head velocity) under
    one light, ``floor_own`` the mean it has from the tracking error alone under that light and
    ``floor_other`` under the other light. An error that is independent of the movement adds to
    it in squares, so the value expected under the error of the other light is
    sqrt(value^2 - floor_own^2 + floor_other^2). The relation is exact for the root mean
    square, and for the mean when movement and error are both Gaussian. A floor above the
    value is taken as all of it.
    """
    value, own, other = (np.asarray(x, dtype=float) for x in (value, floor_own, floor_other))
    return np.sqrt(np.maximum(value**2 - own**2, 0.0) + other**2)


def with_other_jitter(variance, jitter_own, jitter_other):
    """A circular variance as it would be measured if only the jitter of the angle changed.

    An error of the angle that is independent of it and symmetric multiplies the mean cosine
    about any fixed direction, 1 - variance, by the mean cosine of the error, 1 - jitter. The
    value expected under the jitter of the other light is therefore
    1 - (1 - variance) * (1 - jitter_other) / (1 - jitter_own).
    """
    variance, own, other = (
        np.asarray(x, dtype=float) for x in (variance, jitter_own, jitter_other)
    )
    return 1.0 - (1.0 - variance) * (1.0 - other) / (1.0 - own)


def window_dispersion(angle_deg, use, win: int) -> tuple[float, int]:
    """Circular variance of an angle within short windows: median over windows, and their number.

    The frames are cut into consecutive windows of ``win`` frames; a window counts when all its
    frames are in ``use``. Within a window the variance is 1 - R, R the mean resultant length,
    times win / (win - 1), which removes the bias of a variance about the mean of the same
    frames (exact for small angles).
    """
    a = np.radians(np.asarray(angle_deg, dtype=float))
    n = (a.size // win) * win
    whole = np.asarray(use, dtype=bool)[:n].reshape(-1, win).all(axis=1)
    if n == 0 or not whole.any():
        return float("nan"), 0
    r = np.abs(np.exp(1j * a[:n].reshape(-1, win)[whole]).mean(axis=1))
    return float(np.median((1.0 - r) * win / (win - 1))), int(whole.sum())


def pooled_rate(v: np.ndarray) -> float:
    """Summed first column of ``v`` (events) divided by the summed second (minutes)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(v[:, 0].sum() / v[:, 1].sum())


def pooled_rate_difference(v: np.ndarray) -> float:
    """Rate of columns 0 and 1 of ``v`` minus the rate of columns 2 and 3 (:func:`pooled_rate`)."""
    return pooled_rate(v[:, :2]) - pooled_rate(v[:, 2:])


def choice_entropy_of_counts(counts, context, min_passes: int = 1) -> float:
    """Entropy of the arm taken at a junction given the junction and the arm of entry, in bits.

    ``counts`` holds the number of passes for every (junction, arm in, arm out) and ``context``
    the index of the (junction, arm in) each of them belongs to. As
    ``hm2p.maze.route_measures.choice_entropy_bits``: the entropy of the arm out with the
    Miller-Madow correction (``entropy_bits``; references in that module), averaged over the
    (junction, arm in) with the number of passes as weight. NaN with fewer than ``min_passes``.
    """
    counts, context = np.asarray(counts, dtype=float), np.asarray(context)
    n = counts.sum()
    if n < max(min_passes, 1):
        return float("nan")
    return float(
        sum(
            counts[context == c].sum() / n * entropy_bits(counts[context == c])
            for c in np.unique(context[counts > 0])
        )
    )
