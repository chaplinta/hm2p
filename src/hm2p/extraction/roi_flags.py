"""Flags on the ROIs and frames of a Suite2p run (end of stage 1).

The ROI classifier gives every ROI one of three labels. These flags mark,
without changing a label or removing an ROI, the cases a reading of the
Suite2p QC page found (``docs/qc-reports.md``, re-run of stage 1):

- ``low_prob``: soma whose probability is below :data:`SOMA_MIN_PROB`. Most
  such ROIs looked at were not cell bodies.
- ``low_skew``: soma whose trace has a skewness below :data:`SOMA_MIN_SKEW`
  over the frames that are not masked. Bright, filled cells without transients are of this
  kind.
- ``part_of``: the soma an ROI is a piece of: a second detection, a rim or a
  fragment of the same cell body (:func:`pieces_of_soma`). Of two somas that
  are one cell, the one with the higher soma probability is kept, whatever
  their sizes. Processes that leave or cross a soma are not pieces of it.
- ``unit``: ROIs whose traces rise and fall together (correlation of
  one-second means of at least :data:`UNIT_MIN_CORR`), or that are joined by
  ``part_of``, share a unit number. They are probably one neuron and are not
  independent samples. ``unit_primary`` marks one ROI per unit.
- ``keep``: soma or dendrite ROIs that are not ``low_prob`` and not a piece of
  a soma (:func:`keep_rois`): the ROIs that count as cells in the analysis.
  ``low_skew`` does not enter (decided 2026-12-17): a cell without transients
  is a cell, and leaving it out would raise the fraction of tuned cells.
  Units do not enter either: nearby cells can share a unit through a common
  contaminating signal, so whether to count one ROI per unit is undecided.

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
PIECE_MIN_OVERLAP = 0.15
PIECE_MIN_CORR = 0.5
PIECE_MIN_SHARED = 0.5
PIECE_MIN_INSIDE = 0.7
PIECE_MIN_ROUND = 0.8
PIECE_MIN_NEAR = 0.4
PIECE_EDGE_NEAR = 0.5
PIECE_EDGE_CORR = 0.7
PROCESS_MIN_PROB = 0.9
UNIT_MIN_CORR = 0.7
LOW_CORR_REL = 0.5
LOW_CORR_SMOOTH_S = 2.0
MIN_FRAMES = 100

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


def _hull(mask: np.ndarray) -> np.ndarray:
    """The convex hull of a mask as a mask; the mask itself if it has no area."""
    from skimage.morphology import convex_hull_image

    y, x = np.nonzero(mask)
    if y.size < 3 or np.ptp(y) == 0 or np.ptp(x) == 0:
        return mask
    box = (slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1))
    out = np.zeros_like(mask)
    out[box] = convex_hull_image(mask[box])
    return out | mask


def _is_piece(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray], r: float, a_dend: bool, p_dend: float
) -> bool:
    """Whether ROI *a* is a piece of soma *b* (masks ``own``, ``grown``, ``hull``)."""
    na, nb = int(a["own"].sum()), int(b["own"].sum())
    if na == 0 or nb == 0:
        return False
    both = int((a["own"] & b["own"]).sum()) / min(na, nb)
    r = r if np.isfinite(r) else -1.0
    if r < PIECE_MIN_CORR and both < PIECE_MIN_SHARED:
        return False  # neither the traces nor the pixels say it is one cell
    near_a = int((a["own"] & b["grown"]).sum()) / na
    a_in_b = int((a["own"] & b["hull"]).sum()) / na
    b_in_a = int((b["own"] & a["hull"]).sum()) / nb
    if a_dend:
        if near_a < PIECE_MIN_NEAR:
            return False  # most of it lies away from the soma: a process
        if b_in_a >= PIECE_MIN_ROUND:
            return True  # a rim round the soma
        if p_dend >= PROCESS_MIN_PROB or both < PIECE_MIN_OVERLAP:
            return False
        return a_in_b >= PIECE_MIN_INSIDE or (near_a >= PIECE_EDGE_NEAR and r >= PIECE_EDGE_CORR)
    if both < PIECE_MIN_OVERLAP:
        return False
    near = max(near_a, int((b["own"] & a["grown"]).sum()) / nb)
    return max(a_in_b, b_in_a) >= PIECE_MIN_INSIDE or (
        near >= PIECE_EDGE_NEAR and r >= PIECE_EDGE_CORR
    )


def pieces_of_soma(
    stat: list[dict[str, Any]],
    labels: npt.ArrayLike,
    probs: npt.ArrayLike,
    corr: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """For every ROI, the index of the soma it is a piece of, or -1.

    Two ROIs are taken for one cell body only if their traces correlate at
    :data:`PIECE_MIN_CORR` or more, or the smaller shares at least
    :data:`PIECE_MIN_SHARED` of its pixels with the other: Suite2p leaves
    shared pixels out of both traces, so the traces of two heavily
    overlapping ROIs need not agree. In addition:

    - Two somas: the masks overlap (at least :data:`PIECE_MIN_OVERLAP` of the
      smaller), and one lies within the convex hull of the other
      (:data:`PIECE_MIN_INSIDE` of its pixels) or within
      :data:`PIECE_DILATE_PX` px of it (:data:`PIECE_EDGE_NEAR`) with traces
      that correlate at :data:`PIECE_EDGE_CORR` or more. The one with the
      lower soma probability is the piece.
    - A dendrite and a soma: at least :data:`PIECE_MIN_NEAR` of the dendrite
      lies on or within :data:`PIECE_DILATE_PX` px of the soma, and either
      its hull contains the soma (:data:`PIECE_MIN_ROUND`; a rim), or it is a
      fragment or an edge by the measures used for somas. A dendrite with a
      dendrite probability of :data:`PROCESS_MIN_PROB` or more is only
      counted as a piece if it is a rim.

    Of several somas, the one whose trace agrees best is chosen. The limits
    were set by looking at the 156 overlapping pairs of the 26 sessions
    (2026-12-16).
    """
    lab = np.asarray(labels).astype(np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64).reshape(-1, 3)
    out = np.full(len(stat), -1, dtype=np.int64)
    masks: dict[int, dict[str, np.ndarray]] = {}
    for k in np.flatnonzero((lab == SOMA) | (lab == DEND)):
        m = np.zeros(shape, dtype=bool)
        y = np.clip(np.asarray(stat[k]["ypix"], dtype=np.int64), 0, shape[0] - 1)
        x = np.clip(np.asarray(stat[k]["xpix"], dtype=np.int64), 0, shape[1] - 1)
        m[y, x] = True
        masks[int(k)] = {"own": m, "grown": _dilated(m, PIECE_DILATE_PX), "hull": _hull(m)}
    for j, mine in masks.items():
        best_r, best = -np.inf, -1
        for i, soma in masks.items():
            if i == j or lab[i] != SOMA:
                continue
            # of two somas the better one is the whole; equal: the lower index
            if lab[j] == SOMA and (p[j, SOMA], -j) > (p[i, SOMA], -i):
                continue
            r = float(corr[j, i]) if np.isfinite(corr[j, i]) else -1.0
            is_dend = bool(lab[j] == DEND)
            if r > best_r and _is_piece(mine, soma, r, is_dend, float(p[j, DEND])):
                best_r, best = r, i
        out[j] = best
    # a piece of a piece belongs to the top soma; probabilities only rise, so this ends
    for n in range(len(stat)):
        while out[n] >= 0 and out[out[n]] >= 0:
            out[n] = out[out[n]]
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


def frames_to_use(
    ops: dict[str, Any] | None, n_frames: int, fps: float, min_frames: int = MIN_FRAMES
) -> np.ndarray:
    """Boolean mask of the frames from which trace statistics are computed.

    The frames :func:`frame_mask` leaves out (marked bad by Suite2p, or the
    image is lost) can hold jumps hundreds of times larger than any
    transient, and one of them decides the skewness or kurtosis of a whole
    trace. All frames are used when fewer than *min_frames* would remain.
    """
    ops = ops or {}
    good = frame_mask(ops.get("badframes"), ops.get("corrXY"), n_frames, fps) == 0
    return good if good.sum() >= min_frames else np.ones(int(n_frames), dtype=bool)


def keep_rois(
    labels: npt.ArrayLike, low_prob: npt.ArrayLike, part_of: npt.ArrayLike
) -> np.ndarray:
    """ROIs that count as cells: soma or dendrite, not doubtful, not a piece of a soma.

    *labels* are the codes of ``roi_class.npy`` (0 artefact, 1 soma, 2 dendrite).
    """
    lab = np.asarray(labels).astype(np.int64).ravel()
    low = np.asarray(low_prob).astype(bool).ravel()
    part = np.asarray(part_of).astype(np.int64).ravel()
    if not lab.size == low.size == part.size:
        raise ValueError(f"lengths differ: {lab.size}, {low.size}, {part.size}")
    return ((lab == SOMA) | (lab == DEND)) & ~low & (part < 0)


def read_keep(plane_dir: Path) -> np.ndarray | None:
    """:func:`keep_rois` of a Suite2p folder, or None without :data:`FLAGS_FILE`.

    Worked out from the single flags, not read from the stored ``keep``, so
    that files written under an earlier rule give the present one.
    """
    path = Path(plane_dir) / FLAGS_FILE
    if not path.exists():
        return None
    with np.load(path) as f:
        return keep_rois(np.load(Path(plane_dir) / "roi_class.npy"), f["low_prob"], f["part_of"])


def compute_roi_flags(
    stat: list[dict[str, Any]],
    labels: npt.ArrayLike,
    probs: npt.ArrayLike,
    traces: npt.ArrayLike,
    fps: float,
    shape: tuple[int, int],
    skew: npt.ArrayLike | None = None,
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
    skew
        Skewness of each corrected trace; without it the value in ``stat``,
        which includes the masked frames, is used.
    """
    lab = np.asarray(labels).astype(np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64).reshape(-1, 3)
    if skew is None:
        skew = [s.get("skew", np.nan) for s in stat]
    low_prob, low_skew = soma_flags(lab, p, skew)
    corr = trace_correlation(traces, fps) if len(stat) else np.zeros((0, 0))
    part = pieces_of_soma(stat, lab, p, corr, shape)
    unit, primary = units(lab, corr, part, p)
    keep = keep_rois(lab, low_prob, part)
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
    from hm2p.extraction.soma_features import row_skew
    from hm2p.qc.suite2p import preview_traces

    plane_dir = Path(plane_dir)
    stat = list(np.load(plane_dir / "stat.npy", allow_pickle=True))
    labels = np.load(plane_dir / "roi_class.npy")
    probs = np.load(plane_dir / "roi_class_prob.npy")
    f = np.load(plane_dir / "F.npy")
    fneu = np.load(plane_dir / "Fneu.npy")
    ops = np.load(plane_dir / "ops.npy", allow_pickle=True).item()
    dff = preview_traces(f, fneu, fps, neucoeff)["dff"]
    good = frames_to_use(ops, f.shape[1], fps)
    skew = row_skew((f - neucoeff * fneu)[:, good].astype(np.float64))
    flags = compute_roi_flags(
        stat, labels, probs, dff[:, good], fps, (int(ops["Ly"]), int(ops["Lx"])), skew=skew
    )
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
