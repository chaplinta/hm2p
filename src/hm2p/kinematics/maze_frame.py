"""Maze outline and camera centre in the frame of the tracked video.

Stage 3 computes head direction, position and maze coordinates from keypoints
in the pixel frame of the video the tracker ran on. The maze outline and the
camera centre come from the session ``meta.txt`` written by the legacy video
pre-processing (``utils/behave.py`` and ``scripts/mov/mov_crop.py`` in ``hm2p-analysis``).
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
than wide, and order them by position.

The ``orientation`` column of ``experiments.csv`` gives the turn of a session
against the standard orientation of the maze in the image (wide inner block
at the top, two small blocks at the bottom). Only the part of it that the
legacy video processing has not applied is left for stage 3:

- ``orientation = 90``: the video was turned by the legacy processing and
  shows the maze in the standard orientation. Nothing is left to apply.
- ``orientation = 180``: the video was not turned and shows the maze turned
  by 180 degrees. Stage 3 turns the keypoints by 180 degrees, and the corners
  are listed in the order of the maze (the top-left corner of the maze is at
  the bottom right of the video).

The maze is symmetric left to right but not top to bottom, so the fraction
of body positions inside the maze polygon tells the two orientations apart:
in the three sessions with ``orientation = 180`` it is 95.4 to 99.1 % as the
video shows the maze and 99.8 to 99.9 % turned by 180 degrees; in the seven
sessions with ``orientation = 90`` it is 99.9 to 100 % as the video shows the
maze (8 to 44 % with the corners of the crop frame left unturned).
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

MAZE_SIZE_MM: tuple[float, float] = (500.0, 350.0)
"""Footprint of the maze in mm, long side first.

The laser-cut drawing (docs/camera-specs.md) gives 500 x 347 mm; the outline in the
26 videos times the hand-measured pixel size gives a median of 499 x 353 mm.

``mm_per_pix`` of ``meta.txt`` was measured by hand in each recording from holes
25 mm apart, over 29 to 32 whole pixels. It ranges from 0.781 to 0.862 mm per
pixel although the maze has the same size in the image: the outline differs by
0.9 % (SD) between recordings, the hand measurement by 3 %. The scale is therefore
taken from the outline and the drawing. The hand measurements agree with it on
average: together they give a maze square of 70.9 mm (median over 26 recordings,
bootstrap 95 % interval 70.0 to 72.2); 500 x 350 mm gives 70.7 mm.
"""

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

        - ``scale_mm_per_px``: float, as measured by hand (not used for
          positions, see :data:`MAZE_SIZE_MM`)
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


def remaining_turn_deg(sheet_orientation_deg: float, video_turned: bool) -> float:
    """Part of the sheet orientation that the legacy video processing has not applied.

    Args:
        sheet_orientation_deg: ``orientation`` of ``experiments.csv`` (0, 90 or 180).
        video_turned: True if the tracked video is the crop turned by 90 degrees.

    Returns:
        0.0 or 180.0: the turn stage 3 still has to apply to the keypoints.

    Raises:
        ValueError: For a combination that does not occur in the data and for
            which the frame of the video is therefore not known (for example
            ``orientation = 90`` with a video that was not turned).
    """
    left = (float(sheet_orientation_deg) - (90.0 if video_turned else 0.0)) % 360.0
    if left not in (0.0, 180.0):
        raise ValueError(
            f"orientation {sheet_orientation_deg} with video_turned={video_turned} "
            "leaves a turn that is neither 0 nor 180 degrees"
        )
    return left


def scale_from_outline(corners: np.ndarray, size_mm: tuple[float, float] = MAZE_SIZE_MM) -> float:
    """Millimetres per pixel from the maze outline and the size of the maze.

    Args:
        corners: (4, 2) maze corners in pixels, in the order [top-left,
            top-right, bottom-right, bottom-left].
        size_mm: Long and short side of the maze in mm.

    Returns:
        mm per pixel, from the area of the maze over the area of the outline
        (mean width times mean height).
    """
    c = np.asarray(corners, dtype=np.float64)
    if c.shape != (4, 2):
        raise ValueError(f"corners must have shape (4, 2), got {c.shape}")
    width = (np.hypot(*(c[1] - c[0])) + np.hypot(*(c[2] - c[3]))) / 2
    height = (np.hypot(*(c[3] - c[0])) + np.hypot(*(c[2] - c[1]))) / 2
    if not width * height > 0:
        raise ValueError("the maze outline has no area")
    return float(np.sqrt(size_mm[0] * size_mm[1] / (width * height)))


def maze_frame_from_meta(
    meta: dict[str, Any], sheet_orientation_deg: float = 0.0
) -> dict[str, Any]:
    """Maze outline and camera centre in the frame of the tracked video.

    Args:
        meta: Output of :func:`parse_behav_meta`.
        sheet_orientation_deg: ``orientation`` of ``experiments.csv``.

    Returns:
        Dict with keys

        - ``maze_corners_px``: (4, 2) float64 corner positions in the video
          frame, in the order of the maze: [top-left, top-right,
          bottom-right, bottom-left] of the maze in its standard
          orientation. For a session that is turned by 180 degrees in the
          video the first corner is therefore at the bottom right of the
          video.
        - ``camera_center_px``: (cx, cy) optical centre in the video frame
        - ``maze_rotation_deg``: tilt of the outline against the image axes
          (:func:`hm2p.kinematics.perspective.compute_maze_rotation`)
        - ``remaining_turn_deg``: 0.0 or 180.0 (:func:`remaining_turn_deg`)
        - ``rotation_deg``: ``remaining_turn_deg + maze_rotation_deg``, the
          rotation stage 3 applies to keypoints, corners and camera centre
        - ``video_turned``: True if the crop is taller than wide, i.e. the
          video is the crop turned 90 degrees counter-clockwise
        - ``scale_mm_per_px``: mm per pixel from the outline
          (:func:`scale_from_outline`)
        - ``roi_source``: which fields the outline was taken from
          (``ROI_FROM_*``)

    Raises:
        ValueError: If neither set of corner fields is a usable outline, or
            the orientation cannot be combined with the video
            (:func:`remaining_turn_deg`).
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
    tilt = float(compute_maze_rotation(corners))
    left = remaining_turn_deg(sheet_orientation_deg, bool(turned))
    if left == 180.0:
        # the maze is turned by 180 degrees in the video: its top-left corner
        # is the bottom-right corner of the outline as the video shows it
        corners = corners[[2, 3, 0, 1]]
    return {
        "maze_corners_px": corners,
        "camera_center_px": (float(centre[0, 0]), float(centre[0, 1])),
        "maze_rotation_deg": tilt,
        "remaining_turn_deg": left,
        "rotation_deg": left + tilt,
        "video_turned": bool(turned),
        "scale_mm_per_px": scale_from_outline(corners),
        "roi_source": source,
    }
