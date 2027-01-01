"""Helpers for the joint sampling of the behavioural variables (sampling/measures.py).

Entropies and mutual information are plug-in estimates in bits from a table of frame counts.
A plug-in estimate of the dependence between two variables is biased upwards when the table
has many bins for the number of independent samples (Panzeri et al. 2007), and consecutive
imaging frames are not independent. The bias is therefore measured on the same frames with one
variable shifted in time against the other (:func:`shift_offsets`, :func:`null_values`) and
the observed value is reported beside that null. This is not one of the estimators that
Panzeri et al. compare; it is the time-shift null used elsewhere in this project
(``hm2p.analysis.significance``) applied to a measure of dependence.

    Panzeri et al. 2007. "Correcting for the sampling bias problem in spike train information
    measures." J Neurophysiol 98(3):1064-1072. doi:10.1152/jn.00559.2007
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def entropy(counts) -> float:
    """Plug-in entropy in bits of a table of counts (any shape); 0 for an empty table."""
    c = np.asarray(counts, dtype=float).ravel()
    c = c[c > 0]
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def joint_counts(a, b, n_a: int, n_b: int) -> np.ndarray:
    """Frames in every combination of two integer labels: (n_a, n_b).

    Frames in which either label is negative are left out.
    """
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    ok = (a >= 0) & (b >= 0)
    return np.bincount(a[ok] * n_b + b[ok], minlength=n_a * n_b).reshape(n_a, n_b).astype(float)


def conditional_entropy(joint) -> float:
    """H(column variable | row variable) in bits: H(joint) - H(rows)."""
    joint = np.asarray(joint, dtype=float)
    return entropy(joint) - entropy(joint.sum(axis=1))


def entropy_ratio(joint) -> float:
    """H(column variable | row variable) / H(column variable).

    1 when the rows say nothing about the columns, 0 when the row fixes the column. NaN when
    the column variable does not vary.
    """
    joint = np.asarray(joint, dtype=float)
    h = entropy(joint.sum(axis=0))
    return conditional_entropy(joint) / h if h > 0 else float("nan")


def mutual_information(joint) -> float:
    """Plug-in mutual information in bits between the row and the column variable."""
    joint = np.asarray(joint, dtype=float)
    return entropy(joint.sum(axis=0)) + entropy(joint.sum(axis=1)) - entropy(joint)


def shift_offsets(
    t,
    fps: float,
    n_shifts: int,
    rng: np.random.Generator,
    min_s: float = 60.0,
    period_s: float = 120.0,
    guard_s: float = 10.0,
) -> np.ndarray:
    """Circular shifts, in frames, for a time-shift null that does not keep the light cycle.

    ``t`` holds the times of the frames that enter the statistic, in order; they are shifted
    among themselves, joined end to end. A shift moves every frame by at least ``min_s`` of
    that joined series (``min_s * fps`` frames) in either direction. The lights have a period
    of ``period_s``, so a shift by a multiple of it pairs each frame with one at the same
    phase of the lights and keeps whatever the two variables share through the lights. A
    shift is therefore left out when the time between a frame and the frame it is paired
    with lies within ``guard_s`` of a multiple of ``period_s`` for half of the frames or
    more. The time is taken from ``t``, so the rule also holds for frames of one light
    condition joined end to end, where a shift by the frames of one stretch of light is a
    shift by one period.

    Returns up to ``n_shifts`` distinct shifts in random order (fewer if fewer are allowed).
    """
    t = np.asarray(t, dtype=float)
    m = t.size
    if m < 3:
        return np.zeros(0, dtype=np.int64)
    low = int(np.ceil(min_s * fps - 1e-6))
    out = []
    for k in rng.permutation(np.arange(low, m - low + 1)):
        lag = t - np.roll(t, k)
        from_multiple = np.abs((lag + period_s / 2) % period_s - period_s / 2)
        if np.median(from_multiple) >= guard_s:
            out.append(k)
            if len(out) == n_shifts:
                break
    return np.array(out, dtype=np.int64)


def null_values(
    a, b, n_a: int, n_b: int, offsets, statistic: Callable[[np.ndarray], float]
) -> np.ndarray:
    """``statistic`` of the joint counts with ``a`` shifted against ``b`` by every offset.

    For an offset k, frame i of ``b`` is paired with frame i - k of ``a`` (``np.roll(a, k)``).
    """
    a = np.asarray(a)
    return np.array([statistic(joint_counts(np.roll(a, k), b, n_a, n_b)) for k in offsets])


def quadrant(heading_deg) -> np.ndarray:
    """Quadrant of a heading: 0 within 45 deg of 0 deg, 1 of 90, 2 of 180, 3 of 270; -1 unknown."""
    h = np.asarray(heading_deg, dtype=float)
    q = np.full(h.shape, -1, dtype=np.int64)
    ok = np.isfinite(h)
    q[ok] = np.floor(((h[ok] + 45.0) % 360.0) / 90.0).astype(np.int64) % 4
    return q


def passes(square, t, join_s: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stays in a maze square: first frame, frame after the last, and square of each pass.

    A pass is a run of consecutive frames with the head in one square (a negative value: no
    position). When the head comes back to the square it last left less than ``join_s``
    before, the pass goes on, so that a head held at a doorway, or a few frames without
    position, do not make one stay into several. A pass that was joined in this way spans
    frames in another square; its own frames are those with its square.
    """
    sq, t = np.asarray(square), np.asarray(t, dtype=float)
    out: list[list[int]] = []
    latest: dict[int, int] = {}  # square -> its latest pass
    if sq.size:
        edge = np.flatnonzero(np.diff(sq) != 0) + 1
        for a, b in zip(np.r_[0, edge], np.r_[edge, sq.size], strict=True):
            k = int(sq[a])
            if k < 0:
                continue
            j = latest.get(k)
            if j is not None and t[a] - t[out[j][1] - 1] < join_s:
                out[j][1] = int(b)
            else:
                latest[k] = len(out)
                out.append([int(a), int(b), k])
    arr = np.array(out, dtype=np.int64).reshape(-1, 3)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def pass_quadrants(
    start, stop, pass_square, square, heading_deg, use, n_squares: int
) -> tuple[np.ndarray, np.ndarray]:
    """Passes per square and heading quadrant, counted in two ways: two (n_squares, 4) arrays.

    The frames of a pass are those in its square that are marked in ``use`` and have a
    heading; a pass without such a frame is not counted. In the first array a pass counts
    once, in the quadrant of the circular mean of its headings. In the second it counts in
    every quadrant in which it has a frame: a pass into a dead end and out again has both
    directions, and its mean heading is neither.
    """
    square = np.asarray(square)
    h = np.asarray(heading_deg, dtype=float)
    ok = np.asarray(use, dtype=bool) & np.isfinite(h)
    quad = quadrant(h)
    z = np.exp(1j * np.radians(np.where(ok, h, 0.0)))
    by_mean, by_frames = np.zeros((n_squares, 4)), np.zeros((n_squares, 4))
    for a, b, k in zip(start, stop, pass_square, strict=True):
        mine = ok[a:b] & (square[a:b] == k)
        if mine.any():
            mean = np.degrees(np.angle(z[a:b][mine].sum()))
            by_mean[k, int(quadrant(mean))] += 1
            by_frames[k, np.unique(quad[a:b][mine])] += 1
    return by_mean, by_frames
