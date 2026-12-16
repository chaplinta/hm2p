"""Per-ROI feature extraction for soma/dendrite/artefact classification.

Builds a single :class:`pandas.DataFrame` with one row per ROI containing
both Suite2p shape statistics and activity features derived from the
neuropil-corrected fluorescence traces.  The resulting feature table is
consumed by :mod:`hm2p.extraction.soma_classifier`.

Feature set
-----------
**Shape features** (computed here from ``ypix``, ``xpix``, ``lam``, ``med``):

- ``radius`` — major radius of a 2D Gaussian fitted to the soma crop (px)
- ``compact`` — ratio of observed mean radial spread to expected spread
  for a disk of equal area.  1.0 = perfect disk; >1 = less compact.
- ``aspect_ratio`` — ``2 * major / (major + minor)`` of that fit: 1 for a
  disk, towards 2 for a line
- ``npix`` — number of pixels in the ROI footprint
- ``npix_norm`` — pixels in the soma crop, relative to the median of the
  first 100 ROIs of the run
- ``solidity`` — pixels in the soma crop / area of their convex hull

**Trace moments** (computed here from ``F - neucoeff * Fneu``):

- ``skew`` — skewness of the neuropil-corrected trace
- ``std`` — standard deviation of the neuropil-corrected trace

**Derived shape features**:

- ``soma_crop_fraction`` — pixels in the soma crop / ``npix``.
- ``npix_norm_ratio`` — ``npix_norm`` / the same measure without the crop.
- ``overlap_fraction`` — fraction of ROI pixels shared with other ROIs of
  the run.

These are recomputed instead of read from ``stat`` because Suite2p changed
them between versions, and the classifier is trained on runs of version
0.12 and applied to runs of version 1.1: ``solidity`` is not in the 1.1
``stat``; the ``overlap`` of 0.12 also counts ROIs that were removed before
the run ended; ``npix_norm`` is relative to the mean in 0.12 and to the
median in 1.1, in both cases before ROIs were removed; ``compact`` has a
lower limit of 1 in 1.1 only. The soma crop is the algorithm of both
versions (``suite2p/detection/stats.py``).

- ``eccentricity`` — from eigenvalues of the 2D pixel coordinate
  covariance matrix.  0 = circle, approaching 1 = elongated.
- ``lam_cv`` — coefficient of variation of pixel weights (``lam``).
  Uniform weighting (soma) vs concentrated (dendrite tips).
- ``n_connected_components`` — number of connected components in the
  2D pixel mask.  Branching dendrites may split into >1 component.
- ``n_branch_points`` — number of skeleton branch points (junctions
  where >2 skeleton pixels meet).  Branching dendrites have these;
  somas and thin fragments do not.
- ``boundary_roughness`` — perimeter / (2 * sqrt(pi * area)).  Spiny
  dendrites have rough boundaries (>1.0); smooth somas are closer to
  1.0.

**Activity features** (computed from neuropil-corrected traces):

- ``peak_to_noise_dff`` — 99th-percentile dF/F / robust noise (MAD).
- ``autocorr_halfwidth_s`` — lag where autocorrelation drops to 0.5.
- ``fneu_corr`` — Spearman correlation with per-ROI neuropil ring.
- ``kurtosis`` — excess kurtosis of the dF/F trace.
- ``signal_to_background`` — ``mean(F[i]) / mean(Fneu[i])``.  Bright
  somas have high S/B; artefact blobs are close to neuropil intensity.
- ``event_rate`` — threshold crossings per minute on dF/F (2*MAD).
- ``derivative_skew`` — skewness of ``diff(dff)``.  Fast-rise/slow-decay
  calcium transients produce positive derivative skewness.
- ``trace_sparsity`` — fraction of frames where dF/F > 2*MAD.
  Real neurons are active ~5-15% of frames; artefacts are not.
- ``power_slope`` — log-log slope of the power spectral density.
  Real neurons have flatter spectra (transient broadband); artefacts
  are dominated by slow drift (steep negative slope).
- ``max_pairwise_corr`` — highest Pearson correlation with any other
  ROI in the session.  Dendrites correlate with their parent soma.

References
----------
Pachitariu et al. 2017. "Suite2p: beyond 10,000 neurons with standard
two-photon microscopy." bioRxiv. doi:10.1101/061507.
https://github.com/MouseLand/suite2p

Jia H, Rochefort NL, Chen X, Konnerth A. 2011. "In vivo two-photon imaging
of sensory-evoked dendritic calcium signals in cortical neurons." Nature
Protocols 6:28-35. doi:10.1038/nprot.2010.169
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

log = logging.getLogger(__name__)


FEATURE_COLUMNS: tuple[str, ...] = (
    # Shape features (from Suite2p stat[i])
    "radius",
    "compact",
    "aspect_ratio",
    "npix",
    "npix_norm",
    "skew",
    "std",
    "solidity",
    # Derived shape features
    "soma_crop_fraction",
    "npix_norm_ratio",
    "overlap_fraction",
    "eccentricity",
    "lam_cv",
    # Mask topology features (from 2D pixel mask reconstruction)
    "n_connected_components",
    "n_branch_points",
    "boundary_roughness",
    # Activity features
    "peak_to_noise_dff",
    "autocorr_halfwidth_s",
    "fneu_corr",
    "kurtosis",
    "signal_to_background",
    "event_rate",
    "derivative_skew",
    "trace_sparsity",
    "power_slope",
    "max_pairwise_corr",
)


#: Suite2p normalises ROI sizes by its first 100 ROIs (those of largest variance).
_NORM_FIRST_N = 100
#: Length unit (px) of the Gaussian fit; only the 0.01 in ``aspect_ratio`` depends on it.
_FIT_UNIT_PX = 10.0


# ---------------------------------------------------------------------------
# Trace helpers
# ---------------------------------------------------------------------------


def _quick_dff(F_corr: np.ndarray) -> np.ndarray:
    """Return a quick per-ROI dF/F0 from neuropil-corrected fluorescence."""
    from hm2p.calcium.dff import DFF_F0_FLOOR

    F64 = F_corr.astype(np.float64)
    f0 = np.percentile(F64, 8.0, axis=1, keepdims=True)
    f0_safe = np.maximum(f0, DFF_F0_FLOOR)
    dff = (F64 - f0_safe) / f0_safe
    return dff.astype(np.float32)


def _robust_noise(trace: np.ndarray) -> float:
    """MAD-based noise estimate: 1.4826 * median(|x - median(x)|)."""
    if trace.size == 0:
        return float("nan")
    med = float(np.median(trace))
    mad = float(np.median(np.abs(trace - med)))
    return 1.4826 * mad


# ---------------------------------------------------------------------------
# Activity feature functions
# ---------------------------------------------------------------------------


def _peak_to_noise(dff_trace: np.ndarray) -> float:
    """99th-percentile dF/F divided by MAD-based noise."""
    if dff_trace.size == 0:
        return float("nan")
    sigma = _robust_noise(dff_trace)
    if sigma <= 0.0:
        return float("nan")
    med = float(np.median(dff_trace))
    peak99 = float(np.percentile(dff_trace, 99.0))
    return (peak99 - med) / sigma


def _autocorr_halfwidth_s(
    dff_trace: np.ndarray,
    fps: float,
    max_lag_s: float = 5.0,
) -> float:
    """Lag (seconds) where autocorrelation drops below 0.5.

    Uses FFT-based autocorrelation for speed (O(n log n) instead of
    O(n * n_lags) for the direct dot-product loop).
    """
    n = dff_trace.size
    if n < 4 or fps <= 0:
        return float("nan")
    x = dff_trace - np.mean(dff_trace)
    var = float(np.dot(x, x))
    if var <= 0.0:
        return float("nan")
    n_lag_max = min(int(round(max_lag_s * fps)), n - 1)
    if n_lag_max < 1:
        return float("nan")

    # FFT-based autocorrelation (zero-padded to avoid circular correlation)
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    xf = np.fft.rfft(x, n=nfft)
    ac_full = np.fft.irfft(xf * np.conj(xf), n=nfft)[: n_lag_max + 1]
    ac_full = ac_full / var  # normalize so lag-0 = 1

    # Find first lag where ac drops below 0.5
    for lag in range(1, n_lag_max + 1):
        if ac_full[lag] < 0.5:
            if lag == 1:
                return lag / fps
            ac_prev = ac_full[lag - 1]
            ac_curr = ac_full[lag]
            if ac_prev == ac_curr:
                return lag / fps
            frac = (ac_prev - 0.5) / (ac_prev - ac_curr)
            return ((lag - 1) + frac) / fps
    return float(max_lag_s)


def _fneu_corr_batch(dff: np.ndarray, Fneu: np.ndarray) -> np.ndarray:
    """Pearson correlation between each ROI's dF/F and its neuropil ring.

    Vectorized over all ROIs at once.  Uses Pearson instead of Spearman
    for speed — avoids per-ROI rank sorting (the bottleneck of Spearman
    on long traces).  Pearson is adequate here because we only need a
    relative contamination score, not a p-value.

    Parameters
    ----------
    dff : (n_rois, n_frames) float64
    Fneu : (n_rois, n_frames) float64

    Returns
    -------
    (n_rois,) float64 — Pearson r per ROI, NaN for constant traces.
    """
    n_rois, n_frames = dff.shape
    if n_frames < 10:
        return np.full(n_rois, np.nan)

    # Center both
    dff_c = dff - dff.mean(axis=1, keepdims=True)
    fneu_c = Fneu - Fneu.mean(axis=1, keepdims=True)

    # Norms
    dff_norm = np.sqrt(np.sum(dff_c**2, axis=1))
    fneu_norm = np.sqrt(np.sum(fneu_c**2, axis=1))

    # Avoid division by zero for constant traces
    valid = (dff_norm > 0) & (fneu_norm > 0)
    result = np.full(n_rois, np.nan)

    if valid.any():
        # Row-wise dot product
        numerator = np.sum(dff_c[valid] * fneu_c[valid], axis=1)
        result[valid] = numerator / (dff_norm[valid] * fneu_norm[valid])

    return result


def _max_pairwise_corr_batch(dff: np.ndarray) -> np.ndarray:
    """Max Pearson correlation with any other ROI, vectorized.

    Parameters
    ----------
    dff : (n_rois, n_frames) float64

    Returns
    -------
    (n_rois,) float64 — max correlation per ROI, NaN for constant traces.
    """
    n_rois, n_frames = dff.shape
    if n_rois < 2 or n_frames < 10:
        return np.full(n_rois, np.nan)

    # Center and normalize rows
    dff_c = dff - dff.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.sum(dff_c**2, axis=1))
    valid = norms > 0
    result = np.full(n_rois, np.nan)

    if valid.sum() < 2:
        return result

    # Work only with non-constant ROIs
    dff_normed = np.zeros_like(dff_c)
    dff_normed[valid] = dff_c[valid] / norms[valid, np.newaxis]

    # Full correlation matrix via matrix multiply
    corr = dff_normed[valid] @ dff_normed[valid].T
    np.fill_diagonal(corr, -np.inf)  # exclude self

    # Max per row
    max_corrs = np.max(corr, axis=1)

    # Map back to full ROI indices
    valid_idx = np.where(valid)[0]
    result[valid_idx] = max_corrs

    return result


def _kurtosis(dff_trace: np.ndarray) -> float:
    """Excess kurtosis (Fisher definition: normal = 0)."""
    if dff_trace.size < 4 or np.std(dff_trace) == 0.0:
        return float("nan")
    return float(sp_stats.kurtosis(dff_trace, fisher=True))


def _signal_to_background(F_roi: np.ndarray, Fneu_roi: np.ndarray) -> float:
    """mean(F) / mean(Fneu) for one ROI. Raw traces, not dF/F."""
    if F_roi.size == 0:
        return float("nan")
    mean_f = float(np.mean(F_roi))
    mean_fneu = float(np.mean(Fneu_roi))
    if mean_fneu <= 0.0:
        return float("nan")
    return mean_f / mean_fneu


def _event_rate(dff_trace: np.ndarray, fps: float) -> float:
    """Threshold crossings per minute. Threshold = 2 * MAD noise."""
    if dff_trace.size < 10 or fps <= 0:
        return float("nan")
    sigma = _robust_noise(dff_trace)
    if sigma <= 0.0:
        return float("nan")
    med = float(np.median(dff_trace))
    threshold = med + 2.0 * sigma
    above = dff_trace > threshold
    # Count rising edges (0->1 transitions)
    crossings = int(np.sum(np.diff(above.astype(np.int8)) == 1))
    duration_min = dff_trace.size / fps / 60.0
    if duration_min <= 0.0:
        return float("nan")
    return crossings / duration_min


def _derivative_skew(dff_trace: np.ndarray) -> float:
    """Skewness of diff(dF/F). Fast rise + slow decay -> positive skew."""
    if dff_trace.size < 10:
        return float("nan")
    d = np.diff(dff_trace)
    if np.std(d) == 0.0:
        return float("nan")
    return float(sp_stats.skew(d))


def _trace_sparsity(dff_trace: np.ndarray) -> float:
    """Fraction of frames where dF/F exceeds 2*MAD above median."""
    if dff_trace.size < 10:
        return float("nan")
    sigma = _robust_noise(dff_trace)
    if sigma <= 0.0:
        return float("nan")
    med = float(np.median(dff_trace))
    return float(np.mean(dff_trace > med + 2.0 * sigma))


def _power_slope(dff_trace: np.ndarray, fps: float) -> float:
    """Log-log slope of the power spectral density.

    Fit a line to log(PSD) vs log(freq) in the range [0.1 Hz, fps/2].
    Steep negative slope = slow drift (artefact); flatter = broadband
    transients (real neuron).
    """
    n = dff_trace.size
    if n < 32 or fps <= 0:
        return float("nan")
    if np.std(dff_trace) == 0.0:
        return float("nan")

    # Compute PSD via FFT
    fft_vals = np.fft.rfft(dff_trace - np.mean(dff_trace))
    psd = np.abs(fft_vals) ** 2 / n
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)

    # Select frequency range [0.1, nyquist]
    mask = freqs >= 0.1
    if mask.sum() < 5:
        return float("nan")
    log_f = np.log10(freqs[mask])
    log_p = np.log10(psd[mask] + 1e-30)  # avoid log(0)

    # Linear fit
    slope, _, _, _, _ = sp_stats.linregress(log_f, log_p)
    return float(slope) if np.isfinite(slope) else float("nan")


# ---------------------------------------------------------------------------
# Shape feature functions
# ---------------------------------------------------------------------------


def _eccentricity(stat_entry: dict) -> float:
    """Eccentricity from eigenvalues of pixel coordinate covariance."""
    xpix = stat_entry.get("xpix")
    ypix = stat_entry.get("ypix")
    if xpix is None or ypix is None:
        return float("nan")
    if len(xpix) < 3:
        return float("nan")
    coords = np.stack([xpix.astype(np.float64), ypix.astype(np.float64)], axis=0)
    cov = np.cov(coords)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.sort(eigvals)[::-1]  # descending
    if eigvals[0] <= 0:
        return 0.0
    return float(np.sqrt(1.0 - eigvals[1] / eigvals[0]))


def _mask_topology(stat_entry: dict) -> tuple[int, int, float]:
    """Compute topology features from the 2D pixel mask.

    Reconstructs the binary mask from xpix/ypix, then computes:
    1. Number of connected components (branching dendrites may split)
    2. Number of skeleton branch points (junctions in the thinned mask)
    3. Boundary roughness: perimeter / (2 * sqrt(pi * area)).
       Smooth soma ~1.0; spiny/rough dendrite > 1.0.

    Returns (n_components, n_branch_points, boundary_roughness).
    All returned as (0, 0, NaN) if xpix/ypix are missing.
    """
    from scipy import ndimage

    xpix = stat_entry.get("xpix")
    ypix = stat_entry.get("ypix")
    if xpix is None or ypix is None or len(xpix) < 3:
        return (0, 0, float("nan"))

    # Build minimal bounding-box mask (avoids allocating full FOV image)
    x = xpix.astype(np.int64)
    y = ypix.astype(np.int64)
    x0, y0 = x.min(), y.min()
    x -= x0
    y -= y0
    h, w = x.max() + 3, y.max() + 3  # +3 for 1px border (needed for perimeter)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[x, y] = 1

    # Connected components
    labeled, n_components = ndimage.label(mask)

    # Skeleton branch points
    # Skeletonize via hit-or-miss with 3x3 structuring elements.
    # A branch point has >2 neighbors in the skeleton.
    try:
        from skimage.morphology import skeletonize

        skel = skeletonize(mask > 0)
        # Count pixels with >2 neighbors (branch points)
        kernel = np.ones((3, 3), dtype=np.uint8)
        kernel[1, 1] = 0
        neighbor_count = ndimage.convolve(skel.astype(np.uint8), kernel, mode="constant")
        n_branch_points = int(np.sum((skel > 0) & (neighbor_count > 2)))
    except ImportError:
        # skimage not available — skip branch points
        n_branch_points = 0

    # Boundary roughness: perimeter / (2 * sqrt(pi * area))
    area = float(mask.sum())
    if area < 1:
        return (n_components, n_branch_points, float("nan"))
    # Perimeter via binary erosion: boundary = mask - eroded_mask
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3)))
    perimeter = float((mask.astype(np.int8) - eroded.astype(np.int8)).sum())
    expected_perimeter = 2.0 * np.sqrt(np.pi * area)
    if expected_perimeter <= 0:
        return (n_components, n_branch_points, float("nan"))
    roughness = perimeter / expected_perimeter

    return (n_components, n_branch_points, roughness)


def _lam_cv(stat_entry: dict) -> float:
    """Coefficient of variation of pixel intensity weights (lam)."""
    lam = stat_entry.get("lam")
    if lam is None or len(lam) < 2:
        return float("nan")
    mean_lam = float(np.mean(lam))
    if mean_lam <= 0:
        return float("nan")
    return float(np.std(lam) / mean_lam)


def _row_skew(traces: np.ndarray) -> np.ndarray:
    """Skewness of every row; 0 for a constant row."""
    centred = traces - traces.mean(axis=1, keepdims=True)
    sd = centred.std(axis=1)
    m3 = (centred**3).mean(axis=1)
    out = np.zeros(traces.shape[0])
    ok = sd > 1e-9 * np.maximum(1.0, np.abs(traces).max(axis=1))
    out[ok] = m3[ok] / sd[ok] ** 3
    return out


def _soma_crop(
    ypix: np.ndarray,
    xpix: np.ndarray,
    lam: np.ndarray,
    centre: tuple[float, float] | None = None,
) -> np.ndarray:
    """Pixels of an ROI inside the radius where its weight stops growing.

    The algorithm of ``suite2p/detection/stats.py`` (the same in versions
    0.12 and 1.1): the weight within a growing radius about *centre* is
    accumulated, and the crop ends where its growth falls below a third of
    the largest growth. ROIs of 10 pixels or fewer are not cropped. *centre*
    is Suite2p's ``med`` (the peak at which the ROI was detected); without it
    the pixel closest to the median position is used, as Suite2p does.
    """
    crop = np.ones(ypix.size, dtype=bool)
    if ypix.size <= 10:
        return crop
    if centre is None:
        k = int(np.hypot(xpix - np.median(xpix), ypix - np.median(ypix)).argmin())
        centre = (float(ypix[k]), float(xpix[k]))
    dists = np.hypot(ypix - centre[0], xpix - centre[1])
    radii = np.arange(0, dists.max(), 1)
    if radii.size < 2:
        return crop
    darea = np.diff([lam[dists < r].sum() for r in radii])
    threshold = darea.max() / 3
    radius = radii[-1]
    above = np.flatnonzero(darea > threshold)
    if above.size:
        below = np.flatnonzero(darea[above[0] :] < threshold)
        if below.size:
            radius = radii[below[0] + above[0]]
    inside = dists < radius
    return inside if inside.any() else crop


def _solidity(ypix: np.ndarray, xpix: np.ndarray) -> float:
    """Number of pixels / area of the convex hull of the pixel centres.

    Slightly above 1 for a filled disk, because the hull runs through the
    centres of the outer pixels. NaN for 10 pixels or fewer, or for pixels on
    a line.
    """
    from scipy.spatial import ConvexHull, QhullError

    if ypix.size <= 10:
        return float("nan")
    try:
        area = float(ConvexHull(np.column_stack([ypix, xpix])).volume)
    except QhullError:
        return float("nan")
    return float(ypix.size / area) if area > 0 else float("nan")


def _compactness(ypix: np.ndarray, xpix: np.ndarray) -> float:
    """Mean distance from the median pixel position / that of a disk of as many pixels."""
    n = ypix.size
    if n < 3:
        return float("nan")
    r = int(np.ceil(np.sqrt(n / np.pi))) + 2
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disk = float(np.sort(np.hypot(yy, xx).ravel())[:n].mean())
    spread = float(np.hypot(ypix - np.median(ypix), xpix - np.median(xpix)).mean())
    return max(1.0, spread / disk)


def _gaussian_radii(ypix: np.ndarray, xpix: np.ndarray, lam: np.ndarray) -> tuple[float, float]:
    """Major and minor radius (px, two standard deviations) of the weighted pixels."""
    ok = lam > 0
    if ok.sum() < 3:
        return float("nan"), float("nan")
    w = lam[ok] / lam[ok].sum()
    yx = np.stack([ypix[ok], xpix[ok]]).astype(np.float64)
    yx = yx - (w * yx).sum(axis=1, keepdims=True)
    minor, major = 2.0 * np.sqrt(np.maximum(0.0, np.linalg.eigvalsh((yx * w) @ yx.T)))
    return float(major), float(minor)


def mask_shape_features(stat: list[dict]) -> pd.DataFrame:  # type: ignore[type-arg]
    """Shape features of every ROI of a run, from ``ypix``, ``xpix``, ``lam`` and ``med``.

    The result does not depend on the Suite2p version that wrote ``stat``
    (see the module docstring). ROIs without pixels give NaN.

    Parameters
    ----------
    stat : list of dict
        Suite2p ``stat.npy`` contents of one run, in Suite2p's order.

    Returns
    -------
    pandas.DataFrame
        Columns ``radius``, ``compact``, ``aspect_ratio``, ``npix``,
        ``npix_norm``, ``solidity``, ``soma_crop_fraction``,
        ``npix_norm_ratio``, ``overlap_fraction``.

    References
    ----------
    Pachitariu et al. 2017. "Suite2p: beyond 10,000 neurons with standard
    two-photon microscopy." bioRxiv. doi:10.1101/061507.
    https://github.com/MouseLand/suite2p
    """
    n = len(stat)
    cols = ("radius", "compact", "aspect_ratio", "npix", "solidity", "overlap_fraction")
    out = {c: np.full(n, np.nan) for c in cols}
    n_soma = np.full(n, np.nan)
    pix: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i, s in enumerate(stat):
        y, x = s.get("ypix"), s.get("xpix")
        if y is not None and x is not None and len(y) > 0:
            pix[i] = (np.asarray(y, dtype=np.int64), np.asarray(x, dtype=np.int64))
    if pix:
        y0 = min(int(y.min()) for y, _ in pix.values())
        x0 = min(int(x.min()) for _, x in pix.values())
        y1 = max(int(y.max()) for y, _ in pix.values())
        x1 = max(int(x.max()) for _, x in pix.values())
        count = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.int64)
        for y, x in pix.values():
            count[y - y0, x - x0] += 1  # once per ROI, also if a pixel is listed twice
    for i, (y, x) in pix.items():
        lam_raw = stat[i].get("lam")
        lam = np.ones(y.size) if lam_raw is None else np.asarray(lam_raw, dtype=np.float64)
        med = stat[i].get("med")
        centre = None if med is None else (float(med[0]), float(med[1]))
        crop = _soma_crop(y, x, lam, centre)
        yc, xc = y[crop], x[crop]
        major, minor = _gaussian_radii(yc, xc, lam[crop])
        out["radius"][i] = major
        out["aspect_ratio"][i] = 2 * major / (0.01 * _FIT_UNIT_PX + major + minor)
        out["compact"][i] = _compactness(yc, xc)
        out["npix"][i] = y.size
        out["solidity"][i] = _solidity(yc, xc)
        out["overlap_fraction"][i] = float((count[y - y0, x - x0] > 1).mean())
        n_soma[i] = crop.sum()
    npix = out["npix"]
    norm_crop, norm_all = np.full(n, np.nan), np.full(n, np.nan)
    if np.isfinite(npix[:_NORM_FIRST_N]).any():
        norm_crop = n_soma / np.nanmedian(n_soma[:_NORM_FIRST_N])
        norm_all = npix / np.nanmedian(npix[:_NORM_FIRST_N])
    df = pd.DataFrame(out)
    df["npix_norm"] = norm_crop
    df["soma_crop_fraction"] = n_soma / npix
    df["npix_norm_ratio"] = norm_crop / norm_all
    return df


# ---------------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------------


def extract_soma_features(
    stat: list[dict],  # type: ignore[type-arg]
    F: np.ndarray,
    Fneu: np.ndarray,
    fps: float,
    neucoeff: float = 0.7,
) -> pd.DataFrame:
    """Build a per-ROI feature table for soma/dendrite/artefact classification.

    Parameters
    ----------
    stat : list of dict
        Suite2p ``stat.npy`` contents — one dict per ROI.
    F : np.ndarray
        ``(n_rois, n_frames)`` raw fluorescence traces.
    Fneu : np.ndarray
        ``(n_rois, n_frames)`` neuropil traces (per-ROI neuropil rings).
    fps : float
        Imaging frame rate (Hz).
    neucoeff : float
        Neuropil subtraction coefficient.  Default 0.7.

    Returns
    -------
    pandas.DataFrame
        ``(n_rois, len(FEATURE_COLUMNS))`` with one row per ROI.

    References
    ----------
    Pachitariu et al. 2017. "Suite2p: beyond 10,000 neurons with standard
    two-photon microscopy." bioRxiv. doi:10.1101/061507.
    """
    if F.shape != Fneu.shape:
        raise ValueError(f"F shape {F.shape} != Fneu shape {Fneu.shape}")
    n_rois, n_frames = F.shape
    if len(stat) != n_rois:
        raise ValueError(f"len(stat)={len(stat)} does not match F.shape[0]={n_rois}")

    if n_rois == 0:
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in FEATURE_COLUMNS})

    # Neuropil-correct then compute dF/F0 for the full population.
    F_f64 = F.astype(np.float64)
    Fneu_f64 = Fneu.astype(np.float64)
    F_corr = F_f64 - neucoeff * Fneu_f64
    dff = _quick_dff(F_corr.astype(np.float32))

    dff_f64 = dff.astype(np.float64)

    # Batch-compute vectorized correlation features (all ROIs at once).
    fneu_corr_all = _fneu_corr_batch(dff_f64, Fneu_f64)
    max_pw_corr_all = _max_pairwise_corr_batch(dff_f64)

    shapes = mask_shape_features(stat)
    std_all = F_corr.std(axis=1)
    skew_all = _row_skew(F_corr)

    rows: list[dict[str, float]] = []
    for i in range(n_rois):
        s = stat[i]
        row: dict[str, float] = {}

        # Shape features from the mask, and trace moments (not read from stat)
        row.update({str(k): float(v) for k, v in shapes.iloc[i].items()})
        row["skew"] = float(skew_all[i])
        row["std"] = float(std_all[i])

        row["eccentricity"] = _eccentricity(s)
        row["lam_cv"] = _lam_cv(s)

        n_comp, n_branch, roughness = _mask_topology(s)
        row["n_connected_components"] = float(n_comp)
        row["n_branch_points"] = float(n_branch)
        row["boundary_roughness"] = roughness

        # Activity features (per-ROI)
        trace = dff_f64[i]
        row["peak_to_noise_dff"] = _peak_to_noise(trace)
        row["autocorr_halfwidth_s"] = _autocorr_halfwidth_s(trace, fps)
        row["fneu_corr"] = float(fneu_corr_all[i])
        row["kurtosis"] = _kurtosis(trace)
        row["signal_to_background"] = _signal_to_background(F_f64[i], Fneu_f64[i])
        row["event_rate"] = _event_rate(trace, fps)
        row["derivative_skew"] = _derivative_skew(trace)
        row["trace_sparsity"] = _trace_sparsity(trace)
        row["power_slope"] = _power_slope(trace, fps)
        row["max_pairwise_corr"] = float(max_pw_corr_all[i])

        rows.append(row)

    df = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))
    log.info(
        "Extracted soma features for %d ROIs (n_frames=%d, fps=%.2f Hz, %d features)",
        n_rois,
        n_frames,
        fps,
        len(FEATURE_COLUMNS),
    )
    return df
