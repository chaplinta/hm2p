"""Brightness the detector reports without light.

The recorded pixel values sit on a constant offset (estimates: 29 to 52 counts in
2021, 8 to 18 in 2022). dF/F divides by the resting brightness, so an offset left in makes
dF/F too small, by a factor that differs between recordings and is largest for dim
cells. The legacy pipeline and this one up to 2026-12-25 did not remove it.

No recording with the laser off is available, so the offset is estimated from the
recording itself. The noise of a photon detector grows in proportion to the light
it receives (photon transfer; Janesick 2007. "Photon Transfer." SPIE Press.
doi:10.1117/3.725073). The variance of an ROI trace plotted against its mean is
therefore a line that meets zero variance at the offset. Any noise that does not
depend on the light moves that point down, so the estimate is a lower one. The
darkest pixels of the mean image, which still receive a little light, give an
upper one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import theilslopes

log = logging.getLogger(__name__)

MIN_ROIS = 20
"""Fewest ROIs for a line of noise against brightness."""

DARKEST_PERCENTILE = 0.5
"""Percentile of the mean image taken as its darkest pixels."""


@dataclass(frozen=True)
class DarkLevel:
    """Estimated detector offset in raw counts.

    Attributes:
        value: The level to subtract.
        from_noise: Brightness at which the ROI noise reaches zero; NaN if it could
            not be estimated.
        darkest_pixels: Level of the darkest pixels of the mean image; NaN without one.
    """

    value: float
    from_noise: float
    darkest_pixels: float


def effective_pixels(stat: Any) -> np.ndarray:
    """Number of equally weighted pixels with the same noise as each ROI.

    Suite2p's trace is the mean over the pixels weighted by ``lam``, whose variance
    is the pixel variance divided by ``sum(lam)^2 / sum(lam^2)``. Pixels shared with
    another ROI are left out, as in Suite2p's extraction, unless nothing remains.

    Args:
        stat: Suite2p ``stat.npy`` (one dict per ROI with ``lam`` and, optionally,
            ``overlap``).

    Returns:
        (n_rois,) float64.
    """
    out = np.empty(len(stat))
    for i, roi in enumerate(stat):
        lam = np.asarray(roi["lam"], dtype=np.float64)
        shared = np.asarray(roi.get("overlap", np.zeros(lam.size, bool)), dtype=bool)
        if shared.size == lam.size and not shared.all():
            lam = lam[~shared]
        out[i] = lam.sum() ** 2 / np.sum(lam**2)
    return out


def level_from_noise(
    F: np.ndarray, n_pixels: np.ndarray, bad_frames: np.ndarray | None = None
) -> float:
    """Brightness at which the frame-to-frame noise of the ROIs reaches zero.

    The noise variance of an ROI is half the variance of the difference between
    neighbouring frames (robust: from the median absolute deviation, so that
    transients do not count), times its number of effective pixels. The line of
    variance against median brightness is fitted by the Theil-Sen method (Sen 1968.
    "Estimates of the regression coefficient based on Kendall's tau." J Am Stat
    Assoc 63:1379-1389. doi:10.1080/01621459.1968.10480934).

    Args:
        F: (n_rois, n_frames) raw traces, neuropil not removed.
        n_pixels: (n_rois,) from :func:`effective_pixels`.
        bad_frames: (n_frames,) True where the image is unusable, or None.

    Returns:
        The level in counts, or NaN with fewer than :data:`MIN_ROIS` usable ROIs or
        no increase of noise with brightness.
    """
    good = np.ones(F.shape[1], dtype=bool) if bad_frames is None else ~np.asarray(bad_frames, bool)
    if good.sum() < 3:
        return float("nan")
    step = np.diff(F, axis=1)[:, good[1:] & good[:-1]].astype(np.float64)
    mad = np.median(np.abs(step - np.median(step, axis=1, keepdims=True)), axis=1)
    variance = (1.4826 * mad) ** 2 / 2.0 * n_pixels
    mean = np.median(F[:, good], axis=1).astype(np.float64)
    use = np.isfinite(variance) & (variance > 0) & np.isfinite(mean)
    # The brightest tenth holds the active and the saturated ROIs.
    if use.any():
        use &= mean <= np.percentile(mean[use], 90)
    if use.sum() < MIN_ROIS:
        return float("nan")
    slope = float(theilslopes(variance[use], mean[use])[0])
    if slope <= 0:
        return float("nan")
    return float(np.median(mean[use] - variance[use] / slope))


def estimate_dark_level(
    F: np.ndarray,
    stat: Any | None,
    mean_image: np.ndarray | None,
    bad_frames: np.ndarray | None = None,
) -> DarkLevel:
    """Detector offset of a recording.

    The level from the noise is used, limited to the range from zero to the darkest
    pixels. Without an estimate from the noise the level is 0 and nothing is
    subtracted: the darkest pixels alone are not dark enough in recordings where the
    whole field is bright.

    Args:
        F: (n_rois, n_frames) raw traces.
        stat: Suite2p ``stat.npy`` content, or None.
        mean_image: Mean of the registered movie, or None.
        bad_frames: (n_frames,) True where the image is unusable, or None.

    Returns:
        A :class:`DarkLevel`.
    """
    darkest = float("nan")
    if mean_image is not None and np.size(mean_image):
        darkest = float(np.percentile(mean_image, DARKEST_PERCENTILE))
    noise = float("nan")
    if stat is not None and len(stat) == F.shape[0]:
        noise = level_from_noise(F, effective_pixels(stat), bad_frames)
    if not np.isfinite(noise):
        log.warning("dark level not estimated: nothing is subtracted, dF/F will be too small")
        return DarkLevel(0.0, noise, darkest)
    value = max(0.0, noise if np.isnan(darkest) else min(noise, darkest))
    log.info("dark level %.1f counts (noise %.1f, darkest pixels %.1f)", value, noise, darkest)
    return DarkLevel(value, noise, darkest)
