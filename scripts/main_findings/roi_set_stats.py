"""One ROI per cell: which ROIs of a recording may be the same cell, and which one stays.

A cell can be outlined several times in one image: its soma twice, its soma and a dendrite, two
stretches of one dendrite, or a process that the classifier rejected although it has calcium
events like those of a cell. Counted separately these are not independent samples. Rule of
2 January 2027: of all ROIs that may be one cell exactly one stays, a soma before a dendrite and
a dendrite before a rejected ROI with cell-like events.

Two ROIs may be one cell (:func:`may_be_one_cell`) when either of these holds:

- **timing**: of the calcium transients of the ROI that has fewer, a share of MIN_SHARE or more
  starts together with one of the other (``somadend_stats.match_events``, WINDOW_S), in
  MIN_JOINT transients or more, and no surrogate with the onsets redrawn inside windows of 5 s
  has as many coincidences (interval jitter, Amarasingham et al. 2012);
- **outline**: the smaller ROI shares MIN_OVERLAP or more of its pixels with the other.

The correlation of their dF/F0 (one-second means, TRACE_CORR or more) is not a criterion
(decision of 2 January 2027). Pairs linked by it alone had few transients in common, and were
correlated as strongly outside their transients: a slow signal that ROIs of several cells share.
``roi_set/compute.py`` gives the size of the set with it, for comparison.

The share is taken of the ROI with fewer transients, whichever it is, because a part of the
somatic transients does not reach the dendrite and small transients are missed in the dimmer
ROI. The pairing of ``somadend/`` asks for more (10 transients in each ROI, and the share of the
dendrite alone), because there a pair has to be right; here an ROI is left out when in doubt.

Two somata have to share SOMA_OVERLAP or more of the pixels of the smaller one as well: two
outlines of one cell body lie on each other, and signal that leaks between neighbouring cell
bodies makes their transients coincide too. The limit was set on 2 January 2027 from the pieces
of somata that stage 1 leaves out (``part_of`` of ``hm2p.extraction.roi_flags``), which share
0.27 or more, and by looking at all pairs of somata with centres within 15 um. Pairs of somata
further apart than FAR_UM cannot be one cell and show how often the criteria are met by two
different cells (:func:`matched_share`).

The coefficient between traces is the product-moment correlation, used as a description of how
alike two traces are and not as a test.

Amarasingham A, Harrison MT, Hatsopoulos NG, Geman S. 2012. "Conditional modeling and the
jitter method of spike resampling." Journal of Neurophysiology 107(2):517-531.
doi:10.1152/jn.00633.2011
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

KINDS = ("soma", "dendrite", "rejected_cell_like")  # in the order in which they stay
MIN_SHARE = 0.5
MIN_JOINT = 3
ALPHA = 0.001
TRACE_CORR = 0.7  # not a criterion; for comparison only
MIN_OVERLAP = 0.5
SOMA_OVERLAP = 0.25
NEAR_UM = 15.0  # pairs of somata that are listed and drawn, whether linked or not
FAR_UM = 30.0


def rank_rois(kind: npt.ArrayLike, p_soma: npt.ArrayLike, snr: npt.ArrayLike) -> np.ndarray:
    """Rank of every ROI, 0 first: the order in which the ROIs of one cell would stay.

    Somata come first, then dendrites, then rejected ROIs with cell-like events. Of two somata
    the one with the higher soma probability comes first, as in stage 1; of two other ROIs the
    one with the higher signal-to-noise of its calcium events. A value that is not finite comes
    last in its kind; equal values keep the order of the ROIs.
    """
    kind = np.asarray(kind).astype(str)
    unknown = set(kind.tolist()) - set(KINDS)
    if unknown:
        raise ValueError(f"not a kind of ROI: {sorted(unknown)}")
    order = np.array([KINDS.index(k) for k in kind], dtype=int)
    quality = np.where(kind == "soma", np.asarray(p_soma, float), np.asarray(snr, float))
    quality = np.where(np.isfinite(quality), quality, -np.inf)
    rank = np.empty(kind.size, dtype=int)
    rank[np.lexsort((np.arange(kind.size), -quality, order))] = np.arange(kind.size)
    return rank


def pixel_overlap(pixels: list[np.ndarray]) -> np.ndarray:
    """Shared pixels of every pair of ROIs as a share of the smaller one.

    ``pixels`` holds the flat pixel indices of each ROI. An ROI without pixels overlaps none.
    """
    n = len(pixels)
    sets = [np.unique(np.asarray(p, dtype=np.int64)) for p in pixels]
    out = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            small = min(sets[a].size, sets[b].size)
            if small:
                shared = np.intersect1d(sets[a], sets[b], assume_unique=True).size
                out[a, b] = out[b, a] = shared / small
    return out


def may_be_one_cell(
    share: npt.ArrayLike,
    n_joint: npt.ArrayLike,
    p: npt.ArrayLike,
    corr: npt.ArrayLike,
    overlap: npt.ArrayLike,
    min_share: float = MIN_SHARE,
    min_corr: float = np.inf,
) -> np.ndarray:
    """Whether each pair of ROIs meets one of the criteria (see the module docstring).

    With ``min_corr`` a correlation of the traces of that size is enough as well. What two somata
    need in addition is not looked at here (:func:`links`). A value that is not
    finite fails its criterion.
    """
    share, p, corr, overlap = (np.asarray(v, dtype=float) for v in (share, p, corr, overlap))
    with np.errstate(invalid="ignore"):
        timing = (share >= min_share) & (np.asarray(n_joint) >= MIN_JOINT) & (p <= ALPHA)
        return timing | (corr >= min_corr) | (overlap >= MIN_OVERLAP)


def links(alike: npt.ArrayLike, both_somata: npt.ArrayLike, overlap: npt.ArrayLike) -> np.ndarray:
    """Which pairs count as one cell: alike, and two somata only with SOMA_OVERLAP as well."""
    one_body = np.asarray(overlap, dtype=float) >= SOMA_OVERLAP
    return np.asarray(alike, dtype=bool) & (~np.asarray(both_somata, dtype=bool) | one_body)


def one_per_cell(rank: npt.ArrayLike, a: npt.ArrayLike, b: npt.ArrayLike) -> np.ndarray:
    """For every ROI the ROI that stays for its cell: itself when it stays.

    ``a`` and ``b`` are the indices of the linked pairs. An ROI stays when it is linked to no ROI
    of higher rank. Otherwise it goes, also when that other ROI goes too: a rejected ROI linked
    to a dendrite that belongs to an imaged soma is part of that cell as well. Following the
    best-ranked link from ROI to ROI ends at the one that stays. No two ROIs that stay are
    linked, and every ROI that goes leads to one that stays.
    """
    rank = np.asarray(rank, dtype=int)
    best = np.arange(rank.size)
    for x, y in zip(np.asarray(a, dtype=int), np.asarray(b, dtype=int), strict=True):
        low, high = (x, y) if rank[x] > rank[y] else (y, x)
        if rank[high] < rank[best[low]]:
            best[low] = high
    for r in np.argsort(rank):  # the one it points to has been followed to its end already
        best[r] = best[best[r]]
    return best


def matched_share(rois: npt.ArrayLike, a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Share of ``rois`` (labels) that are in at least one of the pairs ``a``, ``b``."""
    rois = np.unique(np.asarray(rois))
    if rois.size == 0:
        return float("nan")
    return float(np.isin(rois, np.concatenate([np.asarray(a), np.asarray(b)])).mean())
