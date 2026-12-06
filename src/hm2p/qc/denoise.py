"""Measures for comparing a denoised two-photon movie with the movie it came from.

Used by the denoiser trial (``hm2p.extraction.denoise_trial``). There is
no clean reference movie, so each measure compares a denoised movie with
the registered movie it was computed from, in a way that does not depend
on the noise of single frames:

- the mean shape of a transient, averaged over many events, is nearly free
  of noise in the registered movie; a denoiser that blunts or widens
  transients changes it (:func:`event_triggered_average`,
  :func:`shape_change`);
- the mean image over time should be unchanged; stripes in the difference
  of the two mean images show a structured error (:func:`stripe_fraction`);
- what the denoiser removed should not follow the signal it kept
  (:func:`residual_signal_correlation`);
- correlations between ROIs at a coarse time scale, where single-frame
  noise is small, should be unchanged (:func:`binned_rank_correlation`,
  :func:`correlation_shift`);
- the noise level of the traces should fall (:func:`noise_level`).

All correlations are rank correlations (Spearman), used as descriptions and
not as tests.

References:
    Rupprecht et al. 2021. "A database and deep learning toolbox for
    noise-optimized, generalized spike inference from calcium imaging."
    Nature Neuroscience. doi:10.1038/s41593-021-00895-5
    https://github.com/HelmchenLabSoftware/Cascade
    (noise level: median absolute frame-to-frame difference of dF/F,
    divided by the square root of the frame rate)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata


def mask_traces(
    movie: np.ndarray,
    stat: Sequence[Mapping[str, Any]],
    y0: int = 0,
    x0: int = 0,
    chunk: int = 2000,
) -> np.ndarray:
    """Weighted mean of a movie inside each ROI mask.

    Args:
        movie: ``(frames, y, x)`` array.
        stat: Suite2p ROI records with ``ypix``, ``xpix`` and ``lam``
            (weights), in the coordinates of the full frame.
        y0: Row of the full frame at which the movie's first row lies (the
            movie may be a crop).
        x0: The same for columns.
        chunk: Frames read at a time.

    Returns:
        ``(n_rois, frames)`` float32. Pixels of a mask outside the movie
        are left out and the remaining weights renormalised; an ROI with no
        pixel inside the movie, or with weights that sum to zero, is NaN.
    """
    n_frames, ly, lx = movie.shape
    out = np.full((len(stat), n_frames), np.nan, dtype=np.float32)
    flat_index: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for roi in stat:
        yy = np.asarray(roi["ypix"], dtype=np.int64) - y0
        xx = np.asarray(roi["xpix"], dtype=np.int64) - x0
        lam = np.asarray(roi["lam"], dtype=np.float64)
        inside = (yy >= 0) & (yy < ly) & (xx >= 0) & (xx < lx)
        w = lam[inside]
        total = w.sum()
        flat_index.append(yy[inside] * lx + xx[inside])
        weights.append(w / total if w.size and total > 0 else np.empty(0))
    for start in range(0, n_frames, max(int(chunk), 1)):
        block = np.asarray(movie[start : start + chunk], dtype=np.float32)
        flat = block.reshape(block.shape[0], -1)
        for i, (idx, w) in enumerate(zip(flat_index, weights, strict=True)):
            if w.size:
                out[i, start : start + block.shape[0]] = flat[:, idx] @ w
    return out


def event_onsets(event_mask: np.ndarray) -> np.ndarray:
    """First frame of each run of True in a boolean trace."""
    m = np.asarray(event_mask, dtype=bool)
    if m.size == 0:
        return np.empty(0, dtype=np.int64)
    rising = np.flatnonzero(m[1:] & ~m[:-1]) + 1
    return np.concatenate(([0], rising)) if m[0] else rising


def event_triggered_average(
    trace: np.ndarray, onsets: np.ndarray, pre: int, post: int
) -> tuple[np.ndarray, int]:
    """Mean of a trace around event onsets.

    Onsets closer than ``pre`` frames to the start or ``post`` frames to
    the end are left out, as are windows that hold a NaN.

    Returns:
        The mean window of ``pre + post + 1`` frames (NaN if no onset was
        used) and the number of onsets used.
    """
    trace = np.asarray(trace, dtype=np.float64)
    width = pre + post + 1
    windows = [
        trace[t - pre : t + post + 1]
        for t in np.asarray(onsets, dtype=np.int64)
        if t - pre >= 0 and t + post + 1 <= trace.size
    ]
    windows = [w for w in windows if np.isfinite(w).all()]
    if not windows:
        return np.full(width, np.nan), 0
    return np.mean(windows, axis=0), len(windows)


def transient_shape(average: np.ndarray, pre: int) -> dict[str, float]:
    """Height, time to peak and width at half height of an average transient.

    The baseline is the mean of the frames before the onset (the first
    ``pre`` frames). The width is the number of frames at or above half
    the peak height in the run that holds the peak.

    Returns:
        ``peak`` (above baseline), ``time_to_peak`` (frames after onset)
        and ``half_width`` (frames); all NaN if the average holds a NaN,
        ``pre`` is not positive or the peak is not above the baseline.
    """
    nan = {"peak": float("nan"), "time_to_peak": float("nan"), "half_width": float("nan")}
    avg = np.asarray(average, dtype=np.float64)
    if pre <= 0 or avg.size <= pre or not np.isfinite(avg).all():
        return nan
    rel = avg - avg[:pre].mean()
    k = int(np.argmax(rel[pre:])) + pre
    peak = float(rel[k])
    if peak <= 0:
        return nan
    above = rel >= peak / 2.0
    left = k
    while left > 0 and above[left - 1]:
        left -= 1
    right = k
    while right < avg.size - 1 and above[right + 1]:
        right += 1
    return {"peak": peak, "time_to_peak": float(k - pre), "half_width": float(right - left + 1)}


def shape_change(reference: np.ndarray, denoised: np.ndarray, pre: int) -> dict[str, float]:
    """Change of the average transient from the registered to the denoised movie.

    Returns:
        ``peak_ratio`` (denoised height over reference height; below 1 if
        the transient is blunted), ``time_to_peak_change`` and
        ``half_width_change`` (frames, denoised minus reference; above 0 if
        the transient is delayed or widened).
    """
    ref, den = transient_shape(reference, pre), transient_shape(denoised, pre)
    return {
        "peak_ratio": den["peak"] / ref["peak"],
        "time_to_peak_change": den["time_to_peak"] - ref["time_to_peak"],
        "half_width_change": den["half_width"] - ref["half_width"],
    }


def noise_level(dff: np.ndarray, fps: float) -> np.ndarray:
    """Noise level of dF/F traces in percent per square root of hertz.

    ``median(|diff(dF/F)|) / sqrt(fps) * 100`` per ROI, as defined by
    Rupprecht et al. 2021 (doi:10.1038/s41593-021-00895-5). NaN frames are
    ignored; an ROI with fewer than two finite frames is NaN.

    Args:
        dff: ``(n_rois, frames)`` dF/F as a fraction (1.0 = 100 %).
        fps: Frame rate in Hz.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    d = np.abs(np.diff(np.atleast_2d(np.asarray(dff, dtype=np.float64)), axis=1))
    out = np.full(d.shape[0], np.nan)
    ok = np.isfinite(d).any(axis=1)
    if ok.any():
        out[ok] = np.nanmedian(d[ok], axis=1) / np.sqrt(fps) * 100.0
    return out


def _rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation of two vectors over the entries finite in both."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def residual_signal_correlation(reference: np.ndarray, denoised: np.ndarray) -> np.ndarray:
    """Rank correlation, per ROI, of what was removed with what was kept.

    The removed part is ``reference - denoised``. If the denoiser removes
    only noise, it does not follow the denoised trace and the correlation
    is near 0. A positive value means part of the signal was removed
    (transients are blunted); a negative value means the denoised trace
    overshoots.

    Args:
        reference: ``(n_rois, frames)`` traces from the registered movie.
        denoised: Traces of the same ROIs from the denoised movie.
    """
    ref = np.atleast_2d(np.asarray(reference, dtype=np.float64))
    den = np.atleast_2d(np.asarray(denoised, dtype=np.float64))
    if ref.shape != den.shape:
        raise ValueError(f"shapes differ: {ref.shape} and {den.shape}")
    return np.array([_rank_correlation(r - d, d) for r, d in zip(ref, den, strict=True)])


def bin_traces(traces: np.ndarray, bin_frames: int) -> np.ndarray:
    """Mean of consecutive groups of ``bin_frames`` frames (the remainder is dropped)."""
    if bin_frames <= 0:
        raise ValueError(f"bin_frames must be positive, got {bin_frames}")
    t = np.atleast_2d(np.asarray(traces, dtype=np.float64))
    n = t.shape[1] // bin_frames
    return t[:, : n * bin_frames].reshape(t.shape[0], n, bin_frames).mean(axis=2)


def binned_rank_correlation(traces: np.ndarray, bin_frames: int) -> np.ndarray:
    """Spearman correlation between every pair of ROIs after binning in time.

    Returns:
        ``(n_rois, n_rois)`` matrix; rows and columns of ROIs with a NaN or
        a constant binned trace are NaN.
    """
    binned = bin_traces(traces, bin_frames)
    n = binned.shape[0]
    out = np.full((n, n), np.nan)
    usable = np.isfinite(binned).all(axis=1) & (np.ptp(binned, axis=1) > 0)
    if binned.shape[1] >= 3 and usable.sum() >= 1:
        ranks = np.apply_along_axis(rankdata, 1, binned[usable])
        c = np.atleast_2d(np.corrcoef(ranks))
        idx = np.flatnonzero(usable)
        out[np.ix_(idx, idx)] = c
    return out


def correlation_shift(reference: np.ndarray, denoised: np.ndarray) -> dict[str, float]:
    """Change of pairwise correlations from the registered to the denoised movie.

    Args:
        reference: Correlation matrix from :func:`binned_rank_correlation`.
        denoised: The same for the denoised movie (same ROIs).

    Returns:
        ``median_change`` and ``mean_abs_change`` over the pairs (upper
        triangle) finite in both, and ``n_pairs``.
    """
    if reference.shape != denoised.shape:
        raise ValueError(f"shapes differ: {reference.shape} and {denoised.shape}")
    iu = np.triu_indices(reference.shape[0], k=1)
    a, b = reference[iu], denoised[iu]
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return {"median_change": float("nan"), "mean_abs_change": float("nan"), "n_pairs": 0}
    d = b[ok] - a[ok]
    return {
        "median_change": float(np.median(d)),
        "mean_abs_change": float(np.mean(np.abs(d))),
        "n_pairs": int(ok.sum()),
    }


def stripe_fraction(difference: np.ndarray) -> dict[str, float]:
    """Share of the variance of a difference image that lies in stripes.

    ``difference`` is the mean image of the denoised movie minus that of
    the registered movie. The share explained by the row means measures
    horizontal stripes, the share explained by the column means vertical
    ones. For an image without structure the expected shares are about
    ``1 / n_columns`` and ``1 / n_rows``.

    Returns:
        ``rows``, ``columns`` (shares between 0 and 1; NaN for a constant
        image) and ``rms`` (root mean square of the difference).
    """
    d = np.asarray(difference, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError(f"expected an image, got shape {d.shape}")
    centred = d - d.mean()
    total = float((centred**2).mean())
    rms = float(np.sqrt((d**2).mean()))
    if total == 0:
        return {"rows": float("nan"), "columns": float("nan"), "rms": rms}
    return {
        "rows": float((centred.mean(axis=1) ** 2).mean() / total),
        "columns": float((centred.mean(axis=0) ** 2).mean() / total),
        "rms": rms,
    }


def _mask_sets(
    stat: Sequence[Mapping[str, Any]], lx: int, y0: int, x0: int
) -> list[frozenset[int]]:
    return [
        frozenset(
            (
                (np.asarray(r["ypix"], dtype=np.int64) + y0) * lx
                + (np.asarray(r["xpix"], dtype=np.int64) + x0)
            ).tolist()
        )
        for r in stat
    ]


def match_rois(
    stat_a: Sequence[Mapping[str, Any]],
    stat_b: Sequence[Mapping[str, Any]],
    lx: int,
    offset_a: tuple[int, int] = (0, 0),
    offset_b: tuple[int, int] = (0, 0),
    min_overlap: float = 0.3,
) -> dict[str, Any]:
    """Pair the ROIs of two detections by the overlap of their masks.

    Overlap is intersection over union of the pixel sets. Pairs are chosen
    to maximise the summed overlap (one-to-one), and pairs below
    ``min_overlap`` are dropped.

    Args:
        stat_a: Suite2p ROI records of the first detection.
        stat_b: The same for the second detection.
        lx: Width of the common frame in pixels (at least the widest
            column index after the offsets).
        offset_a: ``(rows, columns)`` added to the pixels of ``stat_a`` to
            bring them into the common frame.
        offset_b: The same for ``stat_b``.
        min_overlap: Smallest overlap that counts as the same ROI.

    Returns:
        ``pairs`` (list of ``(index_a, index_b, overlap)``), ``only_a`` and
        ``only_b`` (indices without a partner).
    """
    sets_a = _mask_sets(stat_a, lx, *offset_a)
    sets_b = _mask_sets(stat_b, lx, *offset_b)
    iou = np.zeros((len(sets_a), len(sets_b)))
    for i, a in enumerate(sets_a):
        for j, b in enumerate(sets_b):
            inter = len(a & b)
            if inter:
                iou[i, j] = inter / (len(a) + len(b) - inter)
    pairs: list[tuple[int, int, float]] = []
    if iou.size:
        rows, cols = linear_sum_assignment(-iou)
        pairs = [
            (int(i), int(j), float(iou[i, j]))
            for i, j in zip(rows, cols, strict=True)
            if iou[i, j] >= min_overlap
        ]
    used_a = {p[0] for p in pairs}
    used_b = {p[1] for p in pairs}
    return {
        "pairs": pairs,
        "only_a": [i for i in range(len(sets_a)) if i not in used_a],
        "only_b": [j for j in range(len(sets_b)) if j not in used_b],
    }
