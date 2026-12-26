"""Significance of HD and place tuning by circular time shifts.

All functions are pure numpy — no I/O, no classes.

The signal is shifted **within the frames that enter the statistic** (for example
moving, lights on), joined end to end. Until 2026-12-26 it was shifted over the
whole recording while the statistic used the selected frames. Cells are more active
in moving frames with the lights on, so a shifted copy put fewer events into the
statistic than were observed (1.5 times fewer with the lights on), and tuning
measures rise as events fall. With the head direction of another animal, 1.3 % (all
moving frames), 1.5 % (lights on) and 6.7 % (lights off) of somata passed at 5 %
with the event signal.

The time shift of the whole signal along the path, its end wrapped to the start, is
that of:
    Zong et al. 2022. "Large-scale two-photon calcium imaging in freely moving
    mice." Cell 185(7):1240-1256. doi:10.1016/j.cell.2022.02.017
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.fft import irfft, rfft

from hm2p.analysis.tuning import (
    _circular_smooth_1d,
    _smooth_rate_map,
    compute_hd_tuning_curve,
    compute_place_rate_map,
    frames_with_hd,
    hd_bin_index,
    mean_vector_length,
    peak_to_trough_ratio,
    place_bin_index,
    spatial_information,
)

MIN_SHIFT_FRAMES = 200
"""Shortest shift, about 20 s: shorter ones keep part of the relation (Zong et al. 2022: 30 s)."""


def shift_offsets(
    n_frames: int, n_shuffles: int, rng: np.random.Generator
) -> npt.NDArray[np.int64]:
    """Distinct random shifts of at least :data:`MIN_SHIFT_FRAMES` either way.

    Parameters
    ----------
    n_frames : int
        Length of the shifted series.
    n_shuffles : int
        Number of shifts wanted. Every possible shift is returned if there are fewer.
    rng : numpy.random.Generator

    Returns
    -------
    (<= n_shuffles,) int64
        The shortest shift is a quarter of the series where that is less than
        :data:`MIN_SHIFT_FRAMES`, and empty for fewer than two frames.
    """
    low = min(MIN_SHIFT_FRAMES, n_frames // 4)
    high = n_frames - low
    if high <= low or low < 1:
        low, high = 1, n_frames
    possible = np.arange(low, high, dtype=np.int64)
    if possible.size <= n_shuffles:
        return possible
    return rng.choice(possible, size=n_shuffles, replace=False)


def shifted_bin_sums(
    signal: npt.NDArray[np.floating],
    bin_idx: npt.NDArray[np.integer],
    n_bins: int,
    offsets: npt.NDArray[np.integer],
) -> npt.NDArray[np.float64]:
    """Sum of the shifted signal in each bin, for many shifts at once.

    Row ``k`` equals ``np.bincount(bin_idx, weights=np.roll(signal, offsets[k]),
    minlength=n_bins)``. The sum over a bin as a function of the shift is the
    circular cross-correlation of the signal with the indicator of that bin, so
    one Fourier transform per bin gives every shift.

    Parameters
    ----------
    signal : (n_frames,) float
    bin_idx : (n_frames,) int
        Bin of each frame, 0 to n_bins - 1.
    n_bins : int
    offsets : (n_shifts,) int

    Returns
    -------
    (n_shifts, n_bins) float64
    """
    s = np.asarray(signal, dtype=np.float64)
    n = s.size
    out = np.zeros((len(offsets), n_bins), dtype=np.float64)
    occupied, column = np.unique(bin_idx, return_inverse=True)
    if n == 0 or len(offsets) == 0:
        return out
    indicator = np.zeros((occupied.size, n), dtype=np.float64)
    indicator[column, np.arange(n)] = 1.0
    spectrum = np.conj(rfft(s))[None, :] * rfft(indicator, axis=1)
    sums = irfft(spectrum, n=n, axis=1)[:, np.asarray(offsets) % n]
    # Rounding leaves about 1e-15 where a bin holds no signal.
    sums[np.abs(sums) < 1e-10 * np.abs(s).sum()] = 0.0
    out[:, occupied] = sums.T
    return out


def shuffle_p_value(observed: float, null: npt.NDArray[np.floating]) -> float:
    """``(number of shuffles at or above observed + 1) / (number of shuffles + 1)``.

    Values equal to *observed* up to rounding count as equal. NaN when *observed* is.
    """
    if not np.isfinite(observed):
        return float("nan")
    margin = 1e-9 * max(1.0, abs(observed))
    return float((np.sum(null >= observed - margin) + 1) / (len(null) + 1))


def circular_shift_significance(
    signal: npt.NDArray[np.floating],
    tuning_fn: Callable[[npt.NDArray[np.floating]], float],
    observed_metric: float,
    n_shuffles: int = 1000,
    rng: np.random.Generator | None = None,
    valid: npt.NDArray[np.bool_] | None = None,
) -> dict:
    """Generic significance test via circular time shift.

    For each shuffle the signal of the *valid* frames is rolled among those
    frames and *tuning_fn* is recomputed.

    Parameters
    ----------
    signal : (n_frames,) float
        Neural signal to shuffle.
    tuning_fn : callable
        Takes a (n_frames,) signal array, returns a float metric.
    observed_metric : float
        The actual observed metric value.
    n_shuffles : int
        Number of shuffles to perform (:func:`shift_offsets`).
    rng : numpy.random.Generator or None
        Random number generator for reproducibility.
    valid : (n_frames,) bool or None
        The frames *tuning_fn* uses; the others keep their values. None: all.

    Returns
    -------
    dict
        ``"observed"`` — the observed metric value.
        ``"p_value"`` — conservative p-value (:func:`shuffle_p_value`).
        ``"shuffle_distribution"`` — (n_shuffles,) array of shuffled metrics.
        ``"n_shuffles"`` — number of shuffles performed.
    """
    if rng is None:
        rng = np.random.default_rng()
    signal = np.asarray(signal)
    use = np.ones(signal.size, bool) if valid is None else np.asarray(valid, dtype=bool)
    selected = signal[use]
    offsets = shift_offsets(selected.size, n_shuffles, rng)
    null = np.empty(offsets.size, dtype=np.float64)
    shifted = signal.copy()
    for i, offset in enumerate(offsets):
        shifted[use] = np.roll(selected, offset)
        null[i] = tuning_fn(shifted)
    return {
        "observed": observed_metric,
        "p_value": shuffle_p_value(observed_metric, null),
        "shuffle_distribution": null,
        "n_shuffles": int(offsets.size),
    }


def _mean_vector_lengths(
    curves: npt.NDArray[np.floating], bin_centers_deg: npt.NDArray[np.floating]
) -> npt.NDArray[np.float64]:
    """:func:`hm2p.analysis.tuning.mean_vector_length` of every row."""
    rectified = np.clip(np.nan_to_num(curves, nan=0.0), 0.0, None)
    total = rectified.sum(axis=1)
    length = np.abs(rectified @ np.exp(1j * np.deg2rad(bin_centers_deg)))
    return np.asarray(np.divide(length, total, out=np.zeros_like(total), where=total > 0))


def _spatial_informations(
    maps: npt.NDArray[np.floating], occupancy: npt.NDArray[np.floating]
) -> npt.NDArray[np.float64]:
    """:func:`hm2p.analysis.tuning.spatial_information` of every map (first axis)."""
    r = maps.reshape(len(maps), occupancy.size)
    use = (occupancy.ravel() > 0) & np.isfinite(r).all(axis=0)
    if not use.any() or not len(maps):
        return np.zeros(len(maps))
    r, p = r[:, use], occupancy.ravel()[use] / occupancy.ravel()[use].sum()
    mean = r @ p
    out = np.zeros(len(maps))
    ok = mean > 0
    ratio = r[ok] / mean[ok, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = p * ratio * np.log2(ratio)
    out[ok] = np.where(np.isfinite(terms), terms, 0.0).sum(axis=1)
    return out


def hd_tuning_significance(
    signal: npt.NDArray[np.floating],
    hd_deg: npt.NDArray[np.floating],
    mask: npt.NDArray[np.bool_],
    n_shuffles: int = 1000,
    metric: str = "mvl",
    n_bins: int = 36,
    smoothing_sigma_deg: float = 6.0,
    rng: np.random.Generator | None = None,
) -> dict:
    """Significance test for HD tuning via circular shift.

    The null distribution is that of :func:`circular_shift_significance` with the
    frames of *mask* that have a head direction, computed for all shifts at once
    (:func:`shifted_bin_sums`).

    Parameters
    ----------
    signal : (n_frames,) float
        Neural signal (e.g. dF/F).
    hd_deg : (n_frames,) float
        Head direction in degrees.
    mask : (n_frames,) bool
        Valid frames.
    n_shuffles : int
        Number of shuffles.
    metric : ``"mvl"`` or ``"peak_to_trough"``
        Which metric to test.
    n_bins : int
        Number of angular bins.
    smoothing_sigma_deg : float
        Gaussian smoothing sigma in degrees.
    rng : numpy.random.Generator or None
        For reproducibility.

    Returns
    -------
    dict
        Same keys as :func:`circular_shift_significance` plus
        ``"tuning_curve"`` and ``"bin_centers"``.
    """
    if metric not in ("mvl", "peak_to_trough"):
        raise ValueError(f"metric must be 'mvl' or 'peak_to_trough', got {metric!r}")

    # Compute observed tuning curve and metric
    tuning_curve, bin_centers = compute_hd_tuning_curve(
        signal, hd_deg, mask, n_bins=n_bins, smoothing_sigma_deg=smoothing_sigma_deg
    )

    if metric == "mvl":
        observed = mean_vector_length(tuning_curve, bin_centers)
    else:
        observed = peak_to_trough_ratio(tuning_curve)

    if rng is None:
        rng = np.random.default_rng()
    use = frames_with_hd(np.asarray(hd_deg, dtype=np.float64), np.asarray(mask, dtype=bool))
    bins = hd_bin_index(np.asarray(hd_deg, dtype=np.float64)[use], n_bins)
    offsets = shift_offsets(int(use.sum()), n_shuffles, rng)
    frames = np.bincount(bins, minlength=n_bins).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        curves = shifted_bin_sums(np.asarray(signal)[use], bins, n_bins, offsets) / frames
    curves[:, frames == 0] = np.nan
    if smoothing_sigma_deg > 0 and len(curves):
        curves = _circular_smooth_1d(curves, smoothing_sigma_deg, bin_width_deg=360.0 / n_bins)
    if metric == "mvl":
        null = _mean_vector_lengths(curves, bin_centers)
    else:
        null = np.array([peak_to_trough_ratio(c) for c in curves])

    result = {
        "observed": observed,
        "p_value": shuffle_p_value(observed, null),
        "shuffle_distribution": null,
        "n_shuffles": int(offsets.size),
    }
    result["tuning_curve"] = tuning_curve
    result["bin_centers"] = bin_centers
    return result


def place_tuning_significance(
    signal: npt.NDArray[np.floating],
    x: npt.NDArray[np.floating],
    y: npt.NDArray[np.floating],
    mask: npt.NDArray[np.bool_],
    n_shuffles: int = 1000,
    metric: str = "spatial_info",
    bin_size: float = 2.5,
    smoothing_sigma: float = 1.2,
    min_occupancy_s: float = 0.5,
    fps: float = 9.8,
    rng: np.random.Generator | None = None,
    bin_edges: tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]] | None = None,
) -> dict:
    """Significance test for place tuning via circular shift.

    The null distribution is that of :func:`circular_shift_significance` with the
    frames of *mask* that have a position, computed for all shifts at once
    (:func:`shifted_bin_sums`).

    Parameters
    ----------
    signal : (n_frames,) float
        Neural signal.
    x, y : (n_frames,) float
        Position coordinates.
    mask : (n_frames,) bool
        Valid frames.
    n_shuffles : int
        Number of shuffles.
    metric : str
        Currently only ``"spatial_info"`` is supported.
    bin_size : float
        Spatial bin size.
    smoothing_sigma : float
        Gaussian smoothing sigma in bins.
    min_occupancy_s : float
        Minimum occupancy in seconds.
    fps : float
        Sampling rate.
    rng : numpy.random.Generator or None
        For reproducibility.
    bin_edges : tuple of arrays or None
        Grid of the map (:func:`hm2p.analysis.tuning.place_bin_edges`).

    Returns
    -------
    dict
        Same keys as :func:`circular_shift_significance` plus
        ``"rate_map"`` and ``"occupancy_map"``.
    """
    # Compute observed rate map
    rate_map, occupancy_map, edges_x, edges_y = compute_place_rate_map(
        signal,
        x,
        y,
        mask,
        bin_size=bin_size,
        smoothing_sigma=smoothing_sigma,
        min_occupancy_s=min_occupancy_s,
        fps=fps,
        bin_edges=bin_edges,
    )
    observed = spatial_information(rate_map, occupancy_map)

    if rng is None:
        rng = np.random.default_rng()
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    use = np.asarray(mask, dtype=bool) & np.isfinite(x) & np.isfinite(y)
    offsets = shift_offsets(int(use.sum()), n_shuffles, rng)
    bins = place_bin_index(x[use], y[use], (edges_x, edges_y))
    # Seconds in each bin times the frame rate gives back the frames.
    frames = occupancy_map.ravel() * fps
    with np.errstate(divide="ignore", invalid="ignore"):
        maps = (
            shifted_bin_sums(np.asarray(signal)[use], bins, occupancy_map.size, offsets) / frames
        )
    maps[:, occupancy_map.ravel() < min_occupancy_s] = np.nan
    maps = maps.reshape(len(offsets), *occupancy_map.shape)
    if smoothing_sigma > 0 and len(maps):
        maps = _smooth_rate_map(maps, smoothing_sigma)
    null = _spatial_informations(maps, occupancy_map)

    result = {
        "observed": observed,
        "p_value": shuffle_p_value(observed, null),
        "shuffle_distribution": null,
        "n_shuffles": int(offsets.size),
    }
    result["rate_map"] = rate_map
    result["occupancy_map"] = occupancy_map
    return result
