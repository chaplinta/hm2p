"""Flags on the ROIs and frames of a Suite2p run (end of stage 1).

The ROI classifier gives every ROI one of three labels. These flags mark,
without changing a label or removing an ROI, the cases a reading of the
Suite2p QC page found (``docs/qc-reports.md``, re-run of stage 1):

- ``low_prob``: soma whose probability is below :data:`SOMA_MIN_PROB`. Most
  such ROIs looked at were not cell bodies.
- ``low_skew``: soma whose trace has a skewness below :data:`SOMA_MIN_SKEW`
  (Suite2p's ``skew``). Bright, filled cells without transients are of this
  kind.
- ``part_of``: the soma an ROI is a piece of. A dendrite ROI, or a smaller
  soma ROI, that lies mostly within :data:`PIECE_DILATE_PX` pixels of a soma
  mask and whose trace follows that soma's is a ring, a crescent or a second
  detection of the same cell body. An ROI that shares at least
  :data:`PIECE_MIN_SHARED` of its own pixels with a soma is a piece of it
  whatever the traces do: Suite2p leaves shared pixels out of both traces, so
  the traces of two heavily overlapping ROIs need not agree.
- ``unit``: ROIs whose traces rise and fall together (correlation of
  one-second means of at least :data:`UNIT_MIN_CORR`), or that are joined by
  ``part_of``, share a unit number. They are probably one neuron and are not
  independent samples. ``unit_primary`` marks one ROI per unit.
- ``keep``: soma or dendrite ROIs that are not ``low_prob``, ``low_skew`` or a
  piece of a soma. Units do not enter ``keep``: nearby cells can share a
  unit through a common contaminating signal, so whether to count one ROI
  per unit is left to the analysis.

The frame mask marks frames to leave out of later stages: frames Suite2p
marked bad (which include the ``bad_2p_frames`` list given to stage 1) and
frames whose correlation with the reference image is below
:data:`LOW_CORR_REL` of the session median (the image is lost or degraded).

The correlation between traces is the product-moment coefficient, used as a
description of how alike two traces are and not as a statistical test.

Suite2p: Pachitariu M, Stringer C, Dipoppa M, et al. 2017. "Suite2p: beyond
10,000 neurons with standard two-photon microscopy." bioRxiv.
doi:10.1101/061507. https://github.com/MouseLand/suite2p
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

SOMA_MIN_PROB = 0.8
SOMA_MIN_SKEW = 1.0
PIECE_DILATE_PX = 2
PIECE_MIN_INSIDE = 0.5
PIECE_MIN_CORR = 0.5
PIECE_MIN_SHARED = 0.5
UNIT_MIN_CORR = 0.7
LOW_CORR_REL = 0.5
LOW_CORR_SMOOTH_S = 2.0

FLAGS_FILE = "hm2p_roi_flags.npz"
FRAME_MASK_FILE = "hm2p_frame_mask.npy"
FRAME_BAD_SUITE2P = 1  # marked bad by Suite2p, or listed in bad_2p_frames
FRAME_LOW_CORR = 2  # correlation with the reference image below LOW_CORR_REL of the median

ARTEFACT, SOMA, DEND = 0, 1, 2


def one_second_means(traces: npt.ArrayLike, fps: float) -> np.ndarray:
    """Means of consecutive one-second bins of each row (a trailing partial bin is dropped)."""
    arr = np.asarray(traces, dtype=np.float64)
    k = max(1, round(fps)) if fps and fps > 0 else 1
    n = (arr.shape[1] // k) * k
    return arr[:, :n].reshape(arr.shape[0], n // k, k).mean(axis=2) if n else arr[:, :0]


def trace_correlation(traces: npt.ArrayLike, fps: float) -> np.ndarray:
    """Correlation between the one-second means of every pair of rows.

    Rows that are constant or not finite give NaN.
    """
    binned = one_second_means(traces, fps)
    n = binned.shape[0]
    out = np.full((n, n), np.nan)
    if binned.shape[1] < 3:
        return out
    usable = np.isfinite(binned).all(axis=1) & (np.ptp(binned, axis=1) > 0)
    if usable.sum() >= 2:
        idx = np.flatnonzero(usable)
        out[np.ix_(idx, idx)] = np.corrcoef(binned[usable])
    return out


def soma_flags(
    labels: npt.ArrayLike,
    probs: npt.ArrayLike,
    skew: npt.ArrayLike,
    min_prob: float = SOMA_MIN_PROB,
    min_skew: float = SOMA_MIN_SKEW,
) -> tuple[np.ndarray, np.ndarray]:
    """``(low_prob, low_skew)`` per ROI; both False for ROIs that are not soma."""
    lab = np.asarray(labels).astype(np.int64).ravel()
    p_soma = np.asarray(probs, dtype=np.float64).reshape(-1, 3)[:, SOMA]
    sk = np.asarray(skew, dtype=np.float64).ravel()
    soma = lab == SOMA
    return soma & (p_soma < min_prob), soma & np.isfinite(sk) & (sk < min_skew)


def _dilated(mask: np.ndarray, px: int) -> np.ndarray:
    from scipy.ndimage import binary_dilation

    return binary_dilation(mask, iterations=px) if px > 0 else mask


def pieces_of_soma(
    stat: list[dict[str, Any]],
    labels: npt.ArrayLike,
    corr: np.ndarray,
    shape: tuple[int, int],
    dilate_px: int = PIECE_DILATE_PX,
    min_inside: float = PIECE_MIN_INSIDE,
    min_corr: float = PIECE_MIN_CORR,
    min_shared: float = PIECE_MIN_SHARED,
) -> np.ndarray:
    """For every ROI, the index of the soma it is a piece of, or -1.

    A dendrite ROI is a piece of a soma when at least *min_inside* of its
    pixels lie within *dilate_px* of that soma's mask and either the two
    traces correlate at *min_corr* or more, or at least *min_shared* of its
    pixels are pixels of the soma. A soma ROI is a piece of a larger soma
    under the same rule. The soma with the largest share of the pixels wins.
    """
    lab = np.asarray(labels).astype(np.int64).ravel()
    n = len(stat)
    out = np.full(n, -1, dtype=np.int64)
    soma = np.flatnonzero(lab == SOMA)
    if soma.size == 0:
        return out
    ly, lx = shape
    soma_ids = [int(v) for v in soma]
    grown: dict[int, np.ndarray] = {}
    own: dict[int, np.ndarray] = {}
    npix: dict[int, int] = {}
    for i in soma_ids:
        m = np.zeros((ly, lx), dtype=bool)
        y, x = np.asarray(stat[i]["ypix"]), np.asarray(stat[i]["xpix"])
        m[np.clip(y, 0, ly - 1), np.clip(x, 0, lx - 1)] = True
        own[i], grown[i], npix[i] = m, _dilated(m, dilate_px), int(y.size)
    for j in np.flatnonzero((lab == SOMA) | (lab == DEND)):
        y = np.clip(np.asarray(stat[j]["ypix"]), 0, ly - 1)
        x = np.clip(np.asarray(stat[j]["xpix"]), 0, lx - 1)
        if y.size == 0:
            continue
        best_frac, best = 0.0, -1
        for i in soma_ids:
            if i == j or (lab[j] == SOMA and npix[i] < y.size):
                continue  # a soma can only be a piece of a soma at least as large
            if lab[j] == SOMA and npix[i] == y.size and i > j:
                continue  # equal size: the lower index is the whole
            frac = float(grown[i][y, x].mean())
            c = corr[j, i]
            follows = np.isfinite(c) and c >= min_corr
            shared = float(own[i][y, x].mean()) >= min_shared
            if frac >= min_inside and (follows or shared) and frac > best_frac:
                best_frac, best = frac, i
        out[j] = best
    # a piece of a piece belongs to the top soma
    for k in range(n):
        seen: set[int] = {k}
        while out[k] >= 0 and out[out[k]] >= 0 and int(out[out[k]]) not in seen:
            seen.add(int(out[k]))
            out[k] = out[out[k]]
    return out


def units(
    labels: npt.ArrayLike,
    corr: np.ndarray,
    part_of: npt.ArrayLike,
    probs: npt.ArrayLike,
    min_corr: float = UNIT_MIN_CORR,
) -> tuple[np.ndarray, np.ndarray]:
    """Unit number per ROI (-1 for artefacts) and whether the ROI is its unit's primary.

    Soma and dendrite ROIs are joined when their traces correlate at
    *min_corr* or more, or when one is a piece of the other. Units are
    numbered from 0 in order of their lowest ROI index. The primary ROI of a
    unit is its soma with the highest soma probability, or without a soma its
    dendrite with the highest dendrite probability.
    """
    lab = np.asarray(labels).astype(np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64).reshape(-1, 3)
    part = np.asarray(part_of, dtype=np.int64).ravel()
    n = lab.size
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    cells = np.flatnonzero((lab == SOMA) | (lab == DEND))
    for a_pos, a in enumerate(cells):
        if part[a] >= 0:
            parent[find(int(a))] = find(int(part[a]))
        for b in cells[a_pos + 1 :]:
            c = corr[a, b]
            if np.isfinite(c) and c >= min_corr:
                parent[find(int(a))] = find(int(b))
    unit = np.full(n, -1, dtype=np.int64)
    primary = np.zeros(n, dtype=bool)
    roots: dict[int, list[int]] = {}
    for a in cells:
        roots.setdefault(find(int(a)), []).append(int(a))
    for number, members in enumerate(sorted(roots.values(), key=min)):
        unit[members] = number
        somata = [m for m in members if lab[m] == SOMA and part[m] < 0]
        pool = somata or [m for m in members if lab[m] == SOMA] or members
        key = SOMA if lab[pool[0]] == SOMA else DEND
        primary[max(pool, key=lambda m: (p[m, key], -m))] = True
    return unit, primary


def frame_mask(
    badframes: npt.ArrayLike | None,
    corr_xy: npt.ArrayLike | None,
    n_frames: int,
    fps: float,
    low_corr_rel: float = LOW_CORR_REL,
    smooth_s: float = LOW_CORR_SMOOTH_S,
) -> np.ndarray:
    """Reason code per frame (uint8, 0 = keep; see ``FRAME_*``; codes add up).

    The correlation with the reference image is smoothed with a running
    median of *smooth_s* seconds before it is compared with *low_corr_rel*
    times its median over the frames Suite2p did not mark bad, so that single
    frames of fast movement are not masked and a lost image is.
    """
    out = np.zeros(int(n_frames), dtype=np.uint8)
    bad = np.zeros(int(n_frames), dtype=bool)
    if badframes is not None:
        b = np.asarray(badframes).astype(bool).ravel()[:n_frames]
        bad[: b.size] = b
    out[bad] |= FRAME_BAD_SUITE2P
    if corr_xy is not None and np.size(corr_xy) and (~bad).any():
        from scipy.ndimage import median_filter

        c = np.asarray(corr_xy, dtype=np.float64).ravel()[:n_frames]
        k = max(1, round(smooth_s * fps)) if fps and fps > 0 else 1
        smooth = median_filter(c, size=k, mode="nearest") if k > 1 else c
        ref = np.nanmedian(c[~bad[: c.size]])
        if np.isfinite(ref) and ref > 0:
            low = np.zeros(int(n_frames), dtype=bool)
            low[: c.size] = smooth < low_corr_rel * ref
            out[low] |= FRAME_LOW_CORR
    return out


def compute_roi_flags(
    stat: list[dict[str, Any]],
    labels: npt.ArrayLike,
    probs: npt.ArrayLike,
    traces: npt.ArrayLike,
    fps: float,
    shape: tuple[int, int],
) -> dict[str, np.ndarray]:
    """All ROI flags of one session (see the module docstring).

    Parameters
    ----------
    stat
        Suite2p ``stat`` entries (``ypix``, ``xpix``, ``skew``).
    labels, probs
        ``roi_class.npy`` and ``roi_class_prob.npy``.
    traces
        ``(n_rois, n_frames)`` dF/F (or neuropil-corrected fluorescence).
    fps
        Imaging frame rate (Hz).
    shape
        ``(Ly, Lx)`` of the frame.
    """
    lab = np.asarray(labels).astype(np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64).reshape(-1, 3)
    skew = np.array([s.get("skew", np.nan) for s in stat], dtype=np.float64)
    low_prob, low_skew = soma_flags(lab, p, skew)
    corr = trace_correlation(traces, fps) if len(stat) else np.zeros((0, 0))
    part = pieces_of_soma(stat, lab, corr, shape)
    unit, primary = units(lab, corr, part, p)
    cell = (lab == SOMA) | (lab == DEND)
    keep = cell & ~low_prob & ~low_skew & (part < 0)
    return {
        "low_prob": low_prob,
        "low_skew": low_skew,
        "part_of": part,
        "unit": unit,
        "unit_primary": primary,
        "keep": keep,
    }


def write_flags(plane_dir: Path, flags: dict[str, np.ndarray], mask: np.ndarray) -> None:
    """Write :data:`FLAGS_FILE` and :data:`FRAME_MASK_FILE` beside the Suite2p outputs."""
    np.savez(Path(plane_dir) / FLAGS_FILE, **flags)  # type: ignore[arg-type]
    np.save(Path(plane_dir) / FRAME_MASK_FILE, np.asarray(mask, dtype=np.uint8))


def read_frame_mask(plane_dir: Path) -> np.ndarray | None:
    """The frame mask written by :func:`write_flags`, or None if there is none."""
    path = Path(plane_dir) / FRAME_MASK_FILE
    return np.load(path) if path.exists() else None


def flag_session(plane_dir: Path, fps: float, neucoeff: float = 0.7) -> dict[str, Any]:
    """Compute and write the ROI flags and the frame mask of one Suite2p folder.

    Uses the preview dF/F of :func:`hm2p.qc.suite2p.preview_traces` (``F -
    neucoeff * Fneu`` against the rolling baseline of stage 4).

    Returns
    -------
    dict
        Counts: ``n_keep_soma``, ``n_keep_dend``, ``n_low_prob``,
        ``n_low_skew``, ``n_pieces``, ``n_units``, ``masked_frac``.
    """
    from hm2p.qc.suite2p import preview_traces

    plane_dir = Path(plane_dir)
    stat = list(np.load(plane_dir / "stat.npy", allow_pickle=True))
    labels = np.load(plane_dir / "roi_class.npy")
    probs = np.load(plane_dir / "roi_class_prob.npy")
    f = np.load(plane_dir / "F.npy")
    fneu = np.load(plane_dir / "Fneu.npy")
    ops = np.load(plane_dir / "ops.npy", allow_pickle=True).item()
    dff = preview_traces(f, fneu, fps, neucoeff)["dff"]
    flags = compute_roi_flags(stat, labels, probs, dff, fps, (int(ops["Ly"]), int(ops["Lx"])))
    mask = frame_mask(ops.get("badframes"), ops.get("corrXY"), f.shape[1], fps)
    write_flags(plane_dir, flags, mask)
    lab = np.asarray(labels).astype(np.int64)
    return {
        "n_keep_soma": int((flags["keep"] & (lab == SOMA)).sum()),
        "n_keep_dend": int((flags["keep"] & (lab == DEND)).sum()),
        "n_low_prob": int(flags["low_prob"].sum()),
        "n_low_skew": int(flags["low_skew"].sum()),
        "n_pieces": int((flags["part_of"] >= 0).sum()),
        "n_units": int(flags["unit"].max() + 1) if (flags["unit"] >= 0).any() else 0,
        "masked_frac": float((mask > 0).mean()) if mask.size else 0.0,
    }
