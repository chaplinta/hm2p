"""Session-level checks of a Suite2p run (stage 1).

Complements :mod:`hm2p.qc.rois`, which scores the ROI classifier. These checks
describe the run itself: whether the files agree on the number of frames and
on the frame rate, how much the rigid registration had to move the frames,
how many frames correlate poorly with the reference image, and whether
accepted ROIs overlap each other.

All inputs are the arrays Suite2p writes (``ops.npy``, ``stat.npy``,
``F.npy``); nothing is recomputed from the movie.

Suite2p: Pachitariu M, Stringer C, Dipoppa M, et al. 2017. "Suite2p: beyond
10,000 neurons with standard two-photon microscopy." bioRxiv.
doi:10.1101/061507. https://github.com/MouseLand/suite2p
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from hm2p.qc.common import fnum

DRIFT_BLOCK_S = 60.0  # block length for the slow-drift and step measures
LARGE_SHIFT_PX = 10.0  # rigid shift (relative to the session median) counted as large
LOW_CORR_REL = 0.5  # corrXY below this fraction of the session median counts as low
OVERLAP_MIN = 0.5  # shared pixels / pixels of the smaller ROI above which two ROIs overlap
FPS_REL_TOL = 0.01  # relative difference between frame rates treated as equal


def registration_summary(
    xoff: npt.ArrayLike,
    yoff: npt.ArrayLike,
    corr_xy: npt.ArrayLike | None,
    fps: float,
    bad_frames: npt.ArrayLike | None = None,
) -> dict:
    """Summary of the rigid registration offsets of one session.

    Shifts are measured relative to the session median offset, because the
    absolute offset only reflects where the reference image sits.

    Parameters
    ----------
    xoff, yoff
        Rigid shift applied to each frame (px), ``ops["xoff"]`` / ``ops["yoff"]``.
    corr_xy
        Peak phase correlation of each frame with the reference, ``ops["corrXY"]``.
    fps
        Frame rate (Hz), used for the block length.
    bad_frames
        Boolean per frame, ``ops["badframes"]`` (frames Suite2p excluded from
        ROI detection).

    Returns
    -------
    dict
        ``shift_p50``, ``shift_p99``, ``shift_max`` (px); ``large_shift_frac``
        (frames with shift above ``LARGE_SHIFT_PX``); ``drift_px`` (largest
        distance between the median offsets of any two ``DRIFT_BLOCK_S``
        blocks); ``step_px`` (largest distance between consecutive blocks);
        ``corr_median``, ``low_corr_frac`` (frames with corrXY below
        ``LOW_CORR_REL`` of the median); ``bad_frame_frac``; ``n_frames``.
    """
    x = np.asarray(xoff, dtype=np.float64).ravel()
    y = np.asarray(yoff, dtype=np.float64).ravel()
    n = int(min(x.size, y.size))
    out: dict[str, Any] = {"n_frames": n}
    keys = ("shift_p50", "shift_p99", "shift_max", "large_shift_frac", "drift_px", "step_px")
    if n == 0:
        out.update(dict.fromkeys(keys))
        out.update(corr_median=None, low_corr_frac=None, bad_frame_frac=None)
        return out
    x, y = x[:n], y[:n]
    dx, dy = x - np.nanmedian(x), y - np.nanmedian(y)
    shift = np.hypot(dx, dy)
    out["shift_p50"] = fnum(np.nanmedian(shift), 2)
    out["shift_p99"] = fnum(np.nanquantile(shift, 0.99), 2)
    out["shift_max"] = fnum(np.nanmax(shift), 2)
    out["large_shift_frac"] = fnum(np.mean(shift > LARGE_SHIFT_PX))
    per = max(1, round(DRIFT_BLOCK_S * fps)) if fps and fps > 0 else n
    n_blocks = max(1, n // per)
    bx = np.array([np.nanmedian(x[i * per : (i + 1) * per]) for i in range(n_blocks)])
    by = np.array([np.nanmedian(y[i * per : (i + 1) * per]) for i in range(n_blocks)])
    if n_blocks > 1:
        d = np.hypot(bx[:, None] - bx[None, :], by[:, None] - by[None, :])
        out["drift_px"] = fnum(d.max(), 2)
        out["step_px"] = fnum(np.hypot(np.diff(bx), np.diff(by)).max(), 2)
    else:
        out["drift_px"], out["step_px"] = 0.0, 0.0
    c = None if corr_xy is None else np.asarray(corr_xy, dtype=np.float64).ravel()
    if c is not None and c.size and np.isfinite(c).any():
        med = float(np.nanmedian(c))
        out["corr_median"] = fnum(med, 4)
        out["low_corr_frac"] = fnum(np.mean(c < LOW_CORR_REL * med))
    else:
        out["corr_median"], out["low_corr_frac"] = None, None
    b = None if bad_frames is None else np.asarray(bad_frames).ravel().astype(bool)
    out["bad_frame_frac"] = fnum(b.mean()) if b is not None and b.size else None
    return out


def frame_checks(
    ops_nframes: int | None,
    f_nframes: int | None,
    ca_nframes: int | None = None,
    pipeline_fps: float | None = None,
    imaging_fps: float | None = None,
) -> dict:
    """Whether the files of one session agree on frame count and frame rate.

    Each comparison is True or False, or None when one side is missing.
    ``fps_match`` allows a relative difference of ``FPS_REL_TOL``.
    """

    def eq(a: int | None, b: int | None) -> bool | None:
        return None if a is None or b is None else int(a) == int(b)

    fps_match: bool | None = None
    if pipeline_fps and imaging_fps and np.isfinite(pipeline_fps) and np.isfinite(imaging_fps):
        fps_match = bool(abs(pipeline_fps - imaging_fps) <= FPS_REL_TOL * imaging_fps)
    return {
        "ops_nframes": None if ops_nframes is None else int(ops_nframes),
        "f_nframes": None if f_nframes is None else int(f_nframes),
        "ca_nframes": None if ca_nframes is None else int(ca_nframes),
        "f_matches_ops": eq(f_nframes, ops_nframes),
        "ca_matches_f": eq(ca_nframes, f_nframes),
        "pipeline_fps": fnum(pipeline_fps, 4),
        "imaging_fps": fnum(imaging_fps, 4),
        "fps_match": fps_match,
        "duration_min": (
            fnum(f_nframes / imaging_fps / 60.0, 2) if f_nframes and imaging_fps else None
        ),
    }


def overlapping_pairs(
    stat: list[dict], keep: npt.ArrayLike, lx: int, min_frac: float = OVERLAP_MIN
) -> list[dict]:
    """Pairs of kept ROIs that share more than *min_frac* of the smaller ROI's pixels.

    Parameters
    ----------
    stat
        Suite2p ``stat`` entries with ``ypix`` and ``xpix``.
    keep
        Boolean per ROI: the ROIs to compare (for example soma and dendrite).
    lx
        Image width (px), used to give each pixel one index.

    Returns
    -------
    list of dict
        ``{"a", "b", "frac"}`` with ROI indices ``a < b``, largest overlap first.
    """
    mask = np.asarray(keep, dtype=bool)
    idx = [i for i in range(min(len(stat), mask.size)) if mask[i]]
    pix = {
        i: np.unique(
            np.asarray(stat[i]["ypix"], dtype=np.int64) * int(lx)
            + np.asarray(stat[i]["xpix"], dtype=np.int64)
        )
        for i in idx
    }
    out = []
    for k, a in enumerate(idx):
        for b in idx[k + 1 :]:
            small = min(pix[a].size, pix[b].size)
            if small == 0:
                continue
            frac = np.intersect1d(pix[a], pix[b], assume_unique=True).size / small
            if frac > min_frac:
                out.append({"a": int(a), "b": int(b), "frac": fnum(frac, 3)})
    return sorted(out, key=lambda p: -p["frac"])


def raw_f_change(f: npt.ArrayLike, keep: npt.ArrayLike, edge_frac: float = 0.1) -> float | None:
    """Median over kept ROIs of the fractional change in raw F from start to end.

    For each ROI: median F in the last *edge_frac* of the session divided by
    the median in the first *edge_frac*, minus 1. Negative values mean the
    raw fluorescence fell (bleaching, or the plane drifting out of focus).
    """
    arr = np.asarray(f, dtype=np.float64)
    mask = np.asarray(keep, dtype=bool)
    if arr.ndim != 2 or arr.shape[1] < 2 or not mask[: arr.shape[0]].any():
        return None
    kept = arr[: mask.size][mask[: arr.shape[0]]]
    k = max(1, round(kept.shape[1] * edge_frac))
    first, last = np.nanmedian(kept[:, :k], axis=1), np.nanmedian(kept[:, -k:], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        change = last / first - 1.0
    change = change[np.isfinite(change)]
    return fnum(np.median(change)) if change.size else None


def suite2p_checks(
    ops: dict,
    stat: list[dict],
    labels: npt.ArrayLike,
    f: npt.ArrayLike | None,
    ca_nframes: int | None = None,
    imaging_fps: float | None = None,
) -> dict:
    """JSON-ready session-level checks of one Suite2p run.

    Parameters
    ----------
    ops
        Suite2p ``ops`` dict.
    stat
        Suite2p ``stat`` list.
    labels
        ROI class per ROI (0 artefact, 1 soma, 2 dendrite; :data:`hm2p.qc.rois.LABELS`).
    f
        Raw fluorescence ``(n_rois, n_frames)`` or None.
    ca_nframes
        Number of frames in the session's ``ca.h5``.
    imaging_fps
        Imaging frame rate from ``ca.h5`` (Hz).
    """
    labels = np.asarray(labels).ravel()
    cell = labels > 0
    pipeline_fps = float(ops["fs"]) if ops.get("fs") is not None else None
    fps = imaging_fps or pipeline_fps or 0.0
    f_arr = None if f is None else np.asarray(f)
    bad = ops.get("badframes")
    reg = (
        registration_summary(ops["xoff"], ops["yoff"], ops.get("corrXY"), fps, bad)
        if ops.get("xoff") is not None and ops.get("yoff") is not None
        else None
    )
    pairs = overlapping_pairs(stat, cell, int(ops.get("Lx", 0) or 0)) if ops.get("Lx") else None
    return {
        "frames": frame_checks(
            ops.get("nframes"),
            None if f_arr is None else int(f_arr.shape[1]),
            ca_nframes,
            pipeline_fps,
            imaging_fps,
        ),
        "registration": reg,
        "image_size": [int(ops["Ly"]), int(ops["Lx"])]
        if ops.get("Ly") and ops.get("Lx")
        else None,
        "n_cells": int(cell.sum()),
        "overlap_pairs": pairs,
        "n_overlap_pairs": None if pairs is None else len(pairs),
        "raw_f_change": None if f_arr is None else raw_f_change(f_arr, cell),
    }
