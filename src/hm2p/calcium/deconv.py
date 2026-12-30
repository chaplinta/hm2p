"""Non-negative deconvolution of a calcium trace with a first-order decay model.

Suite2p's own deconvolution is switched off in this pipeline (its ``spks.npy``
is all zero), so no deconvolved trace is stored. This module provides the
equivalent: the trace is modelled as a calcium signal ``c`` that decays by a
fixed factor ``g`` per frame and is driven by non-negative events ``s``,

    c[t] = g * c[t - 1] + s[t],   s[t] >= 0,   c[0] >= 0,

and ``c`` is the least-squares fit to the trace under these constraints. There
is no sparsity penalty, as in Suite2p's use of the method. The fit is found
with the pool-adjacent-violators form of the OASIS algorithm, in one pass over
the trace.

Friedrich et al. 2017. "Fast online deconvolution of calcium imaging data."
PLoS Computational Biology 13(3): e1005423. doi:10.1371/journal.pcbi.1005423
Code: https://github.com/j-friedrich/OASIS
"""

from __future__ import annotations

import numpy as np


def decay_factor(tau_s: float, fps: float) -> float:
    """Decay per frame of an exponential with time constant ``tau_s``.

    Parameters
    ----------
    tau_s : float
        Decay time constant in seconds (must be positive).
    fps : float
        Imaging rate in frames per second (must be positive).

    Returns
    -------
    float
        ``exp(-1 / (tau_s * fps))``, between 0 and 1.
    """
    if tau_s <= 0 or fps <= 0:
        raise ValueError(f"tau_s and fps must be positive, got {tau_s} and {fps}")
    return float(np.exp(-1.0 / (tau_s * fps)))


def deconvolve_ar1(trace: np.ndarray, g: float) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares non-negative deconvolution of one trace.

    Parameters
    ----------
    trace : ndarray, shape (n_frames,)
        Fluorescence trace with its baseline at zero (for example dF/F0).
        Non-finite values are not allowed.
    g : float
        Decay per frame, ``0 <= g < 1`` (see :func:`decay_factor`).

    Returns
    -------
    calcium : ndarray, shape (n_frames,)
        Fitted calcium signal, non-negative.
    events : ndarray, shape (n_frames,)
        ``calcium[t] - g * calcium[t - 1]`` (``calcium[0]`` for the first
        frame), non-negative.

    Raises
    ------
    ValueError
        If the trace is not 1-D, holds non-finite values, or ``g`` is out of
        range.
    """
    y = np.asarray(trace, dtype=float)
    if y.ndim != 1:
        raise ValueError(f"trace must be 1-D, got {y.ndim}-D")
    if not 0.0 <= g < 1.0:
        raise ValueError(f"g must be in [0, 1), got {g}")
    if not np.isfinite(y).all():
        raise ValueError("trace holds non-finite values")
    n = y.size
    if n == 0:
        return np.zeros(0), np.zeros(0)

    # Pools of consecutive frames that decay together. A pool has a value v at
    # its first frame, a weight w (sum of g ** (2 k) over its frames), a start
    # and a length. A pool is merged into the one before it when that one,
    # decayed to the start of the new pool, lies above it (an event below zero).
    values, weights, starts, lengths = [0.0] * n, [0.0] * n, [0] * n, [0] * n
    power = [1.0]  # g ** k, extended as longer pools appear
    last = -1
    for t, yt in enumerate(y.tolist()):
        last += 1
        values[last], weights[last], starts[last], lengths[last] = yt, 1.0, t, 1
        while last > 0:
            length = lengths[last - 1]
            while len(power) <= length:
                power.append(power[-1] * g)
            decay = power[length]
            if values[last - 1] * decay <= values[last]:
                break
            w0, w1 = weights[last - 1], weights[last]
            values[last - 1] = (w0 * values[last - 1] + decay * w1 * values[last]) / (
                w0 + decay * decay * w1
            )
            weights[last - 1] = w0 + decay * decay * w1
            lengths[last - 1] = length + lengths[last]
            last -= 1

    calcium = np.zeros(n)
    longest = max(lengths[: last + 1])
    decay_curve = g ** np.arange(longest)
    for i in range(last + 1):
        if values[i] > 0:
            calcium[starts[i] : starts[i] + lengths[i]] = values[i] * decay_curve[: lengths[i]]
    events = calcium.copy()
    events[1:] -= g * calcium[:-1]
    np.maximum(events, 0.0, out=events)  # removes rounding below zero
    return calcium, events
