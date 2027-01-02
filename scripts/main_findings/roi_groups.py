"""Groups of ROIs for the main-findings scripts: cells, the control, and what is left out.

The classifier rejects ROIs that look like neither a cell body nor a dendrite. Many of them have
calcium events like those of cells and are probably cells or their processes, so they do not
belong in a control. Rejected ROIs are therefore split by their own activity:

``rejected_cell_like``  event signal-to-noise of MIN_SNR or more, decay time constant within
                        TAU_RANGE_S, and MIN_EVENTS or more events in the recording. Left out.
``rejected_no_event``   no calcium event detected in the recording. Left out: measures that
                        count events cannot be made in them.
``control``             the other rejected ROIs: some events, but too few or with a decay
                        outside the range of cells. Not to be used as a control in any new
                        analysis (rule of 1 January 2027, docs/stats-strategy.md, section
                        "Controls"); the name stays because stored tables and the older
                        scripts that are still to be changed use it.

Counted cell bodies and dendrites keep the labels ``soma`` and ``dendrite``; ROIs of those types
that are not counted (a second outline, a piece of a soma, a doubtful soma) get an empty label.

``same_cell``           a counted cell body or dendrite, or a rejected ROI with cell-like events,
                        that may be the same cell as an ROI that stays in the analysis (rule of
                        2 January 2027: one ROI per cell, soma before dendrite before rejected
                        ROI; ``roi_set_stats.py``). Left out.

:func:`read_groups` takes the last group from the table that ``roi_set/compute.py`` writes and
stops without it, so that no analysis counts a cell twice unnoticed.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

MIN_SNR = 3.0
TAU_RANGE_S = (0.2, 4.0)
MIN_EVENTS = 5
CELLS = ("soma", "dendrite", "rejected_cell_like")
GROUPS = (*CELLS, "control", "rejected_no_event")
SAME_CELL = "same_cell"  # may be the same cell as an ROI that stays; in no analysis


def rejected_group(snr, tau_s, n_events) -> np.ndarray:
    """Group of each rejected ROI from its event signal-to-noise, decay and number of events.

    A value that is not finite counts as not meeting its criterion.
    """
    snr, tau = np.asarray(snr, dtype=float), np.asarray(tau_s, dtype=float)
    n = np.asarray(n_events)
    with np.errstate(invalid="ignore"):
        cell_like = (
            (snr >= MIN_SNR)
            & (tau >= TAU_RANGE_S[0])
            & (tau <= TAU_RANGE_S[1])
            & (n >= MIN_EVENTS)
        )
    return np.where(
        cell_like, "rejected_cell_like", np.where(n <= 0, "rejected_no_event", "control")
    )


def roi_groups(roi_types, roi_keep, snr, tau_s, n_events) -> np.ndarray:
    """Group of every ROI; an empty string for ROIs that are in no group."""
    types, keep = np.asarray(roi_types), np.asarray(roi_keep).astype(bool)
    rejected = rejected_group(snr, tau_s, n_events)
    return np.where(
        (types == 0) & keep,
        "soma",
        np.where((types == 1) & keep, "dendrite", np.where(types == 2, rejected, "")),
    )


def roi_set_path(sync_path: str | Path) -> Path:
    """The table of the ROIs that stay, from the path of a ``sync.h5`` of the analysis."""
    return Path(sync_path).parents[3] / "roi-set" / "rois.csv"


def leave_one_per_cell(groups: np.ndarray, table: pd.DataFrame) -> np.ndarray:
    """``groups`` with the label ``same_cell`` for the ROIs that do not stay.

    ``table`` has the columns ``roi``, ``kind`` and ``stays`` for one recording. Raises
    ValueError when its ROIs or their kinds are not those of ``groups``: it was then made from
    other files and has to be computed again.
    """
    rois = np.flatnonzero(np.isin(groups, CELLS))
    table = table.sort_values("roi")
    if not (
        np.array_equal(table.roi, rois)
        and np.array_equal(table.kind.to_numpy().astype(str), groups[rois].astype(str))
    ):
        raise ValueError("roi-set/rois.csv is not of this sync.h5: run roi_set/compute.py again")
    out = groups.astype("<U20")
    out[rois[~table.stays.to_numpy().astype(bool)]] = SAME_CELL
    return out


def read_groups(h: h5py.File, one_per_cell: bool = True) -> np.ndarray:
    """Group of every ROI of an open sync.h5.

    ``one_per_cell=False`` gives the groups before the ROIs of one cell are reduced to one, for
    the analyses of which ROIs belong to one cell (``roi_set/``, ``somadend/``).
    """
    groups = roi_groups(
        h["roi_types"][:],
        h["roi_keep"][:],
        h["roi_qc/snr_event"][:],
        h["roi_qc/decay_tau_s"][:],
        h["transients_roi/count"][:],
    )
    if not one_per_cell:
        return groups
    path = roi_set_path(h.filename)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run roi_set/compute.py first")
    table = pd.read_csv(path)
    rel = "/".join(Path(h.filename).parts[-3:-1])
    return leave_one_per_cell(groups, table[table.rel == rel])
