"""Maze outline and camera centre in the frame of the tracked video.

Stage 3 computes head direction, position and maze coordinates from keypoints
in the pixel frame of the video the tracker ran on. The maze outline and the
camera centre come from the session ``meta.txt`` written by the legacy video
pre-processing (``old-pipeline/utils/behave.py``, ``scripts/mov/mov_crop.py``).
This module puts them into the same frame as the keypoints.

What the legacy pre-processing did, and what the files hold (all 26 sessions
checked on 2026-12-04, see docs/qc-reports.md, "Maze frame"):

- The camera image was cropped (``[crop] x, y, width, height``, sensor
  pixels). Where the crop is taller than wide (the seven sessions with
  ``orientation = 90`` in ``experiments.csv``), the cropped video was then
  turned by 90 degrees counter-clockwise (ffmpeg ``transpose=2``), so the
  tracked video is ``height`` wide and ``width`` high and the maze lies along
  its long side, as in every other session.
- ``[roi] x1_raw .. y4_raw`` are the maze corners in sensor pixels. Minus the
  crop offset they are the corners in the frame of the crop, before any turn.
- ``[roi] x1 .. y4`` were meant to be the corners in the frame of the video,
  but are not consistent: four of the seven turned sessions hold the corners
  with x and y exchanged (a reflection, which is not where the turned video
  shows the maze), three hold them unturned, and two of the three sessions
  with ``orientation = 180`` hold them with y reflected although the video is
  not reflected.

The rule used here: take the corners of the crop frame (the ``_raw`` fields
minus the crop offset), turn them with the video where the crop is taller
than wide, and order them by position. With this outline 94.8 to 100 % of
confident body-centre positions lie inside the maze polygon in every session
(99.9 to 100 % in the seven turned sessions; 31 to 44 % there with the
unturned corners).

The ``orientation`` column of ``experiments.csv`` is therefore not applied to
the keypoints: the video the tracker ran on is already upright.
"""

from __future__ import annotations

import configparser
from typing import TYPE_CHECKING, Any

import numpy as np

from hm2p.kinematics.perspective import compute_maze_rotation, estimate_camera_center

if TYPE_CHECKING:
    from pathlib import Path

# A maze outline with a side shorter than this (px) is not a maze outline
# (one session holds a 4 x 4 px placeholder in the ``_raw`` fields).
MIN_ROI_SIDE_PX: float = 100.0

ROI_FROM_RAW = "raw"  # ``_raw`` fields minus the crop offset
ROI_FROM_STORED = "stored"  # ``x1 .. y4`` as stored
ROI_FROM_STORED_UNSWAPPED = "stored_unswapped"  # ``x1 .. y4`` with x and y exchanged back


def order_corners(corners: np.ndarray) -> np.ndarray:
    """Order four corners as [top-left, top-right, bottom-right, bottom-left] by position.

    "Top" is small y (image coordinates). The corners are told apart by
    ``x + y`` (smallest: top-left; largest: bottom-right) and ``x - y``
    (largest: top-right; smallest: bottom-left), which is unambiguous for a
    rectangle tilted by less than 45 degrees.

    Args:
        corners: (4, 2) corner coordinates in any order.

    Returns:
        (4, 2) float64 array in the order above.

    Raises:
        ValueError: If the shape is not (4, 2) or the four roles do not fall
            on four different corners.
    """
    c = np.asarray(corners, dtype=np.float64)
    if c.shape != (4, 2):
        raise ValueError(f"corners must have shape (4, 2), got {c.shape}")
    s = c[:, 0] + c[:, 1]
    d = c[:, 0] - c[:, 1]
    idx = [int(np.argmin(s)), int(np.argmax(d)), int(np.argmax(s)), int(np.argmin(d))]
    if len(set(idx)) != 4:
        raise ValueError(f"corners do not form a rectangle that can be ordered: {c.tolist()}")
    return c[idx]


def roi_sides(corners: np.ndarray) -> tuple[float, float]:
    """Width and height (px) of the bounding box of the corners."""
    c = np.asarray(corners, dtype=np.float64)
    return float(np.ptp(c[:, 0])), float(np.ptp(c[:, 1]))


def roi_is_usable(corners: np.ndarray | None, min_side_px: float = MIN_ROI_SIDE_PX) -> bool:
    """True if the corners are finite and span at least *min_side_px* in x and in y."""
    if corners is None:
        return False
    c = np.asarray(corners, dtype=np.float64)
    if c.shape != (4, 2) or not np.isfinite(c).all():
        return False
    w, h = roi_sides(c)
    return w >= min_side_px and h >= min_side_px


def turn_ccw(points: np.ndarray, crop_width: float) -> np.ndarray:
    """Points of the crop frame in the frame of the crop turned 90 degrees counter-clockwise.

    ffmpeg ``transpose=2`` maps the pixel ``(x, y)`` of a crop that is
    *crop_width* wide to ``(y, crop_width - x)``.

    Args:
        points: (N, 2) x, y in the crop frame.
        crop_width: Width of the crop before the turn (px).

    Returns:
        (N, 2) float64 x, y in the turned frame.
    """
    p = np.asarray(points, dtype=np.float64)
    return np.column_stack([p[:, 1], float(crop_width) - p[:, 0]])


def parse_behav_meta(meta_path: Path) -> dict[str, Any]:
    """Read the fields of a session ``meta.txt`` that stage 3 uses.

    Args:
        meta_path: Path to ``meta.txt`` (INI format, sections ``crop``,
            ``scale``, ``roi``).

    Returns:
        Dict with keys

        - ``scale_mm_per_px``: float
        - ``crop``: (x, y, width, height) of the crop in sensor pixels;
          width and height are None when absent
        - ``roi_stored``: (4, 2) float64, ``x1 .. y4``
        - ``roi_raw_crop``: (4, 2) float64, ``x1_raw .. y4_raw`` minus the
          crop offset, or None when a ``_raw`` field is absent

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If a required section or key is absent.
    """
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.txt not found: {meta_path}")
    cfg = configparser.ConfigParser()
    cfg.read(str(meta_path))

    crop_x = int(cfg["crop"]["x"])
    crop_y = int(cfg["crop"]["y"])
    width = cfg["crop"].get("width")
    height = cfg["crop"].get("height")
    scale = float(cfg["scale"]["mm_per_pix"])
    roi = cfg["roi"]
    stored = np.array([[float(roi[f"x{k}"]), float(roi[f"y{k}"])] for k in "1234"])
    raw_crop: np.ndarray | None = None
    if all(f"{axis}{k}_raw" in roi for axis in "xy" for k in "1234"):
        raw = np.array([[float(roi[f"x{k}_raw"]), float(roi[f"y{k}_raw"])] for k in "1234"])
        raw_crop = raw - np.array([crop_x, crop_y], dtype=np.float64)
    return {
        "scale_mm_per_px": scale,
        "crop": (
            crop_x,
            crop_y,
            int(float(width)) if width is not None else None,
            int(float(height)) if height is not None else None,
        ),
        "roi_stored": stored,
        "roi_raw_crop": raw_crop,
    }


def maze_frame_from_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Maze outline and camera centre in the frame of the tracked video.

    Args:
        meta: Output of :func:`parse_behav_meta`.

    Returns:
        Dict with keys

        - ``maze_corners_px``: (4, 2) float64, ordered [top-left, top-right,
          bottom-right, bottom-left] in the video frame
        - ``camera_center_px``: (cx, cy) optical centre in the video frame
        - ``maze_rotation_deg``: tilt of the outline against the image axes
          (:func:`hm2p.kinematics.perspective.compute_maze_rotation`)
        - ``video_turned``: True if the crop is taller than wide, i.e. the
          video is the crop turned 90 degrees counter-clockwise
        - ``roi_source``: which fields the outline was taken from
          (``ROI_FROM_*``)

    Raises:
        ValueError: If neither set of corner fields is a usable outline.
    """
    crop_x, crop_y, crop_w, crop_h = meta["crop"]
    turned = crop_w is not None and crop_h is not None and crop_h > crop_w

    stored = np.asarray(meta["roi_stored"], dtype=np.float64)
    raw_crop = meta.get("roi_raw_crop")
    if roi_is_usable(raw_crop):
        corners = np.asarray(raw_crop, dtype=np.float64)
        source = ROI_FROM_RAW
    elif roi_is_usable(stored):
        w, h = roi_sides(stored)
        if turned and w > h:
            # the legacy code exchanged x and y of the crop-frame corners
            corners = stored[:, ::-1]
            source = ROI_FROM_STORED_UNSWAPPED
        else:
            corners = stored
            source = ROI_FROM_STORED
    else:
        raise ValueError(
            "meta.txt holds no usable maze outline "
            f"(stored: {stored.tolist()}, raw minus crop: "
            f"{None if raw_crop is None else np.asarray(raw_crop).tolist()})"
        )

    centre = np.array([estimate_camera_center(crop_x, crop_y)], dtype=np.float64)
    if turned:
        corners = turn_ccw(corners, crop_w)
        centre = turn_ccw(centre, crop_w)
    corners = order_corners(corners)
    return {
        "maze_corners_px": corners,
        "camera_center_px": (float(centre[0, 0]), float(centre[0, 1])),
        "maze_rotation_deg": float(compute_maze_rotation(corners)),
        "video_turned": bool(turned),
        "roi_source": source,
    }
