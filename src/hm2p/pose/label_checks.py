"""Checks on the hand-placed training labels of the pose model.

Reads the ``CollectedData_*.h5`` files that DeepLabCut's labelling window
writes (one per recording) and lists the frames whose labels look wrong:
missing keypoints, exchanged ears, unusual ear distance or body length, head
midpoint outside the triangle of nose and ears, neck inside it, keypoints out
of order along the body, ears at very different distances from the midline.

The checks themselves are in :mod:`hm2p.pose.quality`; this module applies them
to every recording and puts the result in one table. A flagged frame is a frame
to look at, not an error: a curled or rearing mouse can fail several checks.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from hm2p.pose.quality import (
    body_length_consistency,
    detect_anterior_posterior_violations,
    detect_ear_asymmetry,
    detect_ear_distance_outliers,
    detect_ear_swaps,
    detect_head_midpoint_outside_triangle,
    detect_neck_inside_triangle,
)

KEYPOINTS: tuple[str, ...] = (
    "nose_tip",
    "left_ear",
    "right_ear",
    "head_midpoint",
    "neck",
    "mid_back",
    "mouse_center",
    "tail_base",
)

# Pairs of midline keypoints (front, back) that give the body axis, best first.
BODY_AXIS_PAIRS: tuple[tuple[str, str], ...] = (
    ("nose_tip", "head_midpoint"),
    ("nose_tip", "neck"),
    ("nose_tip", "mid_back"),
    ("nose_tip", "mouse_center"),
    ("head_midpoint", "mid_back"),
    ("head_midpoint", "mouse_center"),
    ("head_midpoint", "tail_base"),
    ("neck", "mid_back"),
    ("neck", "mouse_center"),
    ("neck", "tail_base"),
    ("mid_back", "mouse_center"),
    ("mid_back", "tail_base"),
)

# Column of the issues table -> what it means.
CHECKS: dict[str, str] = {
    "ear_swap": "left and right ear exchanged",
    "ear_distance": "ear distance unusual for the recording",
    "body_length": "nose to tail base unusual for the recording",
    "head_outside": "head midpoint outside the triangle of nose and ears",
    "neck_inside": "neck inside the triangle of nose and ears",
    "ear_asymmetry": "one ear more than three times further from the midline",
    "body_order": "keypoints out of order from nose to tail base",
}

# Ear distance and body length are flagged beyond this many median absolute
# deviations from the recording's median. Ordinary variation passes 5 in about
# 0.4 % of frames, and 3 (the default of the two functions) in about 6 %.
OUTLIER_MADS = 5.0

XY = tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]


def read_label_file(path: Path) -> pd.DataFrame:
    """Labels of one recording.

    Parameters
    ----------
    path : Path
        ``CollectedData_<scorer>.h5`` written by DeepLabCut.

    Returns
    -------
    DataFrame
        One row per frame with at least one label, indexed by image name;
        columns ``(keypoint, "x" | "y")`` in pixels.
    """
    raw = pd.read_hdf(path)
    labels = pd.DataFrame(raw.to_numpy(dtype=float), columns=raw.columns.droplevel(0))
    names = raw.index.get_level_values(-1)
    labels.index = pd.Index([str(n).rsplit("/", 1)[-1] for n in names], name="frame")
    return labels[labels.notna().any(axis=1)]


def read_label_folder(labeled_data: Path) -> dict[str, pd.DataFrame]:
    """Labels of every recording under a DeepLabCut ``labeled-data`` folder.

    Folders without a label file, or without a labelled frame, are left out.
    """
    out: dict[str, pd.DataFrame] = {}
    for path in sorted(labeled_data.glob("*/CollectedData_*.h5")):
        labels = read_label_file(path)
        if len(labels):
            out[path.parent.name] = labels
    return out


def keypoint_xy(labels: pd.DataFrame, keypoint: str) -> XY:
    """Position of one keypoint; NaN where it is not labelled or not in the file."""
    if (keypoint, "x") not in labels.columns:
        empty = np.full(len(labels), np.nan)
        return empty, empty.copy()
    return (
        labels[(keypoint, "x")].to_numpy(dtype=float),
        labels[(keypoint, "y")].to_numpy(dtype=float),
    )


def body_axis(labels: pd.DataFrame) -> tuple[XY, XY]:
    """Front and back point of the body axis per frame.

    The first pair of :data:`BODY_AXIS_PAIRS` with both keypoints labelled is
    used, frame by frame; NaN where there is none.
    """
    n = len(labels)
    front, back = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    for a, b in BODY_AXIS_PAIRS:
        pa = np.column_stack(keypoint_xy(labels, a))
        pb = np.column_stack(keypoint_xy(labels, b))
        use = np.isnan(front[:, 0]) & np.isfinite(pa).all(axis=1) & np.isfinite(pb).all(axis=1)
        front[use], back[use] = pa[use], pb[use]
    return (front[:, 0], front[:, 1]), (back[:, 0], back[:, 1])


def check_labels(labels: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Run every check on every labelled frame.

    Ear distance and body length are compared within a recording (at least 10
    frames needed). The side of the ears is compared over all recordings
    together, so that a recording with few frames is still checked.

    Parameters
    ----------
    labels : mapping
        Recording name -> labels, as from :func:`read_label_folder`.

    Returns
    -------
    DataFrame
        One row per labelled frame: ``recording``, ``frame``, ``missing``
        (keypoints without a label, comma-separated), one boolean column per
        check of :data:`CHECKS`, and ``n_failed`` (failed checks; missing
        keypoints are not counted, since leaving an ambiguous keypoint out is
        allowed).
    """
    parts = []
    for name, lab in labels.items():
        ears = (*keypoint_xy(lab, "left_ear"), *keypoint_xy(lab, "right_ear"))
        nose, tail = keypoint_xy(lab, "nose_tip"), keypoint_xy(lab, "tail_base")
        front, back = body_axis(lab)
        distance = detect_ear_distance_outliers(*ears, z_threshold=OUTLIER_MADS)
        length = body_length_consistency(*nose, *tail, z_threshold=OUTLIER_MADS)
        head = keypoint_xy(lab, "head_midpoint")
        order: dict[str, XY] = {
            k: keypoint_xy(lab, k)
            for k in KEYPOINTS
            if k not in ("left_ear", "right_ear") and (k, "x") in lab.columns
        }
        in_order = (
            detect_anterior_posterior_violations(order, order=list(order))["is_violated"]
            if len(order) >= 2
            else np.zeros(len(lab), dtype=bool)
        )
        gaps = np.column_stack([np.isnan(keypoint_xy(lab, k)[0]) for k in KEYPOINTS])
        part = pd.DataFrame(
            {
                "recording": name,
                "frame": lab.index.to_numpy(),
                "missing": [
                    ", ".join(k for k, gap in zip(KEYPOINTS, row, strict=True) if gap)
                    for row in gaps
                ],
                "ear_swap": False,
                # the two functions also flag frames without a value: those are "missing"
                "ear_distance": distance["is_outlier"] & np.isfinite(distance["distance"]),
                "body_length": length["is_outlier"] & np.isfinite(length["length"]),
                "head_outside": detect_head_midpoint_outside_triangle(*nose, *ears, *head)[
                    "is_outside"
                ],
                "neck_inside": detect_neck_inside_triangle(
                    *nose, *ears, *keypoint_xy(lab, "neck")
                )["is_inside"],
                "ear_asymmetry": detect_ear_asymmetry(*ears, *front, *back)["is_asymmetric"],
                "body_order": in_order,
            }
        )
        parts.append((part, ears, front, back))
    if not parts:
        return pd.DataFrame(columns=["recording", "frame", "missing", *CHECKS, "n_failed"])
    pooled = [
        np.concatenate([(*ears, *front, *back)[i] for _, ears, front, back in parts])
        for i in range(8)
    ]
    table = pd.concat([part for part, *_ in parts], ignore_index=True)
    table["ear_swap"] = detect_ear_swaps(*pooled)["is_swapped"]
    table["n_failed"] = table[list(CHECKS)].sum(axis=1).astype(int)
    return table


def summarise(table: pd.DataFrame) -> str:
    """Plain-text summary of the table of :func:`check_labels`."""
    n = len(table)
    if n == 0:
        return "No labelled frames found."
    lines = [f"{n} labelled frames in {table['recording'].nunique()} recordings"]
    for name, text in CHECKS.items():
        k = int(table[name].sum())
        lines.append(f"  {k:5d} ({100 * k / n:4.1f} %)  {name:14s} {text}")
    lines.append(f"  {int((table['missing'] != '').sum()):5d} frames with a keypoint not labelled")
    lines.append(f"  {int((table['n_failed'] >= 2).sum()):5d} frames that fail two or more checks")
    return "\n".join(lines)
