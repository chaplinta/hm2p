"""Perspective correction for overhead camera keypoints.

Projects keypoint pixel positions from their true 3D height above the maze
floor down to the ground plane, removing parallax displacement caused by the
off-axis camera geometry.

The overhead Basler acA1300-200um camera is mounted above the maze (about 0.5 m
with the 4 mm lens, 0.9 m with the 6 mm lens) but is not centred over it.
Keypoints at height *h* above the floor appear displaced radially outward from
the camera axis by a factor of ``H / (H - h)``. This module corrects that
displacement per bodypart using their heights (walking mouse with 2P miniscope).

References
----------
Standard pinhole camera geometry / collinearity equations. No specific paper
— this is textbook perspective projection (Hartley & Zisserman, *Multiple
View Geometry*, 2nd ed., Cambridge University Press, 2003).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import xarray as xr

# ── Camera constants ─────────────────────────────────────────────────────
DEFAULT_CAMERA_HEIGHT_MM: float = 700.0
"""Camera height used when none is given (mm). Stage 3 passes the height of the
recording, :func:`camera_height_from_scale`."""

UNCROPPED_WIDTH: int = 1280
"""Full sensor width (pixels) for the Basler acA1300-200um."""

UNCROPPED_HEIGHT: int = 1024
"""Full sensor height (pixels)."""

EFFECTIVE_FOCAL_PX: dict[str, float] = {"f4mm": 634.0, "f6mm": 1099.0}
"""Focal length of each lens in pixels of the tracked video.

Nominal focal length over the 4.8 um pixel of the sensor, times the factor by
which the legacy removal of the lens distortion shrank the image
(``hm2p-analysis/scripts/mov/mov_undistort.py``: OpenCV
``getOptimalNewCameraMatrix`` with ``alpha = 1``, which gives 650 of 854 px for
the 4 mm lens and 875 of 996 px for the 6 mm lens from the files in
``sourcedata/calibration/``). The nominal focal lengths are used because the
boards of the 6 mm calibration all lie at one distance, which leaves its focal
length poorly determined.
"""

# ── Keypoint heights (mm above maze floor) ───────────────────────────────
BODYPART_HEIGHTS_IMPLANT: dict[str, float] = {
    "nose_tip": 19.0,
    "head_midpoint": 19.0,
    "left_ear": 17.5,
    "right_ear": 17.5,
    "neck": 19.0,
    "mid_back": 18.0,
    "mouse_center": 15.0,
    "tail_base": 10.0,
}
"""Heights of the eight keypoints of the pipeline, for mice with the miniscope.

The differences between keypoints are measured. A keypoint that is higher than
another is displaced against it, outward from the camera centre, in proportion to
the distance from that centre. This was fitted in all 26 recordings on 2026-12-25
(frames with every keypoint above likelihood 0.8; offsets in the frame of the
body fitted at the same time), with the camera heights of
:func:`camera_height_from_scale`. Height relative to the head midpoint, median and
interquartile range over recordings, in mm: nose tip -0.3 (1.8), left ear -1.3
(2.2), right ear -1.5 (2.2), neck -0.2 (1.9), mid back -0.9 (1.9), body centre
-3.9 (3.6), tail base -8.8 (2.9). The two lenses agree (tail base -8.6 and -9.9,
body centre -3.9 and -3.9).

The common level is not measured: the tail base is taken to be 10 mm above the
floor. An error of 5 mm in it moves all keypoints together by 1 % of their
distance from the camera centre, at most about 4 mm at the far end of the maze.
"""


# ── Core functions ───────────────────────────────────────────────────────


def camera_height_from_scale(scale_mm_per_px: float, lens: str) -> float:
    """Height of the camera above the maze floor, in mm.

    A pinhole camera at height ``H`` with focal length ``f`` (pixels) shows the
    floor at ``H / f`` mm per pixel. The two lenses show the maze at the same size,
    so the camera hung higher with the longer one: about 514 mm with the 4 mm and
    907 mm with the 6 mm lens.

    Args:
        scale_mm_per_px: Millimetres per pixel at the floor
            (:func:`hm2p.kinematics.maze_frame.scale_from_outline`).
        lens: ``lens`` column of experiments.csv, a key of
            :data:`EFFECTIVE_FOCAL_PX`.

    Raises:
        ValueError: For an unknown lens.
    """
    if lens not in EFFECTIVE_FOCAL_PX:
        raise ValueError(f"unknown lens {lens!r}, expected one of {sorted(EFFECTIVE_FOCAL_PX)}")
    return float(scale_mm_per_px) * EFFECTIVE_FOCAL_PX[lens]


def correct_perspective(
    x_px: np.ndarray,
    y_px: np.ndarray,
    camera_center_px: tuple[float, float],
    camera_height_mm: float = DEFAULT_CAMERA_HEIGHT_MM,
    bodypart_height_mm: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project keypoint positions from height *h* to the ground plane.

    For each pixel position ``(px, py)``, computes the true floor position
    by removing the radial displacement caused by the bodypart being at
    height ``h`` above the floor while the camera is at height ``H``.

    .. math::

        \\text{scale} = H / (H - h)
        px_{\\text{corrected}} = cx + (px - cx) / \\text{scale}
        py_{\\text{corrected}} = cy + (py - cy) / \\text{scale}

    Args:
        x_px: (...) x pixel coordinates (any shape, NaN-safe).
        y_px: (...) y pixel coordinates (same shape as *x_px*).
        camera_center_px: ``(cx, cy)`` optical centre in cropped-frame pixels.
        camera_height_mm: Camera-to-floor distance in mm (default 700).
        bodypart_height_mm: Bodypart height above the floor in mm.

    Returns:
        Tuple of ``(x_corrected, y_corrected)`` with the same shape and
        dtype as the inputs. Points at the camera centre are unchanged.

    Raises:
        ValueError: If *bodypart_height_mm* ≥ *camera_height_mm* (would
            place the bodypart at or above the camera).
    """
    if bodypart_height_mm >= camera_height_mm:
        raise ValueError(
            f"bodypart_height_mm ({bodypart_height_mm}) must be < "
            f"camera_height_mm ({camera_height_mm})"
        )
    if bodypart_height_mm == 0.0:
        return x_px.copy(), y_px.copy()

    cx, cy = camera_center_px
    scale = camera_height_mm / (camera_height_mm - bodypart_height_mm)

    x_corrected = cx + (x_px - cx) / scale
    y_corrected = cy + (y_px - cy) / scale
    return x_corrected, y_corrected


def undo_perspective(
    x_px: np.ndarray,
    y_px: np.ndarray,
    camera_center_px: tuple[float, float],
    camera_height_mm: float,
    bodypart_height_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Where the video shows a point that is *bodypart_height_mm* above a floor position.

    The inverse of :func:`correct_perspective`, for drawing stage 3 positions on
    the video.
    """
    if bodypart_height_mm >= camera_height_mm:
        raise ValueError(
            f"bodypart_height_mm ({bodypart_height_mm}) must be < "
            f"camera_height_mm ({camera_height_mm})"
        )
    cx, cy = camera_center_px
    scale = camera_height_mm / (camera_height_mm - bodypart_height_mm)
    return cx + (np.asarray(x_px) - cx) * scale, cy + (np.asarray(y_px) - cy) * scale


def correct_dataset_perspective(
    ds: xr.Dataset,
    camera_center_px: tuple[float, float],
    camera_height_mm: float = DEFAULT_CAMERA_HEIGHT_MM,
    bodypart_heights: dict[str, float] | None = None,
) -> xr.Dataset:
    """Apply per-bodypart perspective correction to a movement Dataset.

    Iterates over each keypoint in the Dataset's ``position`` DataArray,
    looks up its estimated height, and applies :func:`correct_perspective`.
    Keypoints not listed in *bodypart_heights* are left unchanged; the eight
    keypoints of the pipeline are all listed in the default.

    Args:
        ds: movement xarray.Dataset with ``position`` DataArray having
            dimensions ``(time, space, keypoints, individuals)``.
        camera_center_px: ``(cx, cy)`` optical centre in cropped pixels.
        camera_height_mm: Camera-to-floor distance in mm.
        bodypart_heights: Mapping of keypoint name → height (mm). Defaults
            to :data:`BODYPART_HEIGHTS_IMPLANT` (all mice have 2P implant).

    Returns:
        A copy of *ds* with perspective-corrected positions.
    """
    if bodypart_heights is None:
        bodypart_heights = BODYPART_HEIGHTS_IMPLANT

    pos = ds.position.copy()
    keypoint_names = list(pos.coords["keypoints"].values)

    for kp in keypoint_names:
        h = bodypart_heights.get(kp, 0.0)
        if h == 0.0:
            continue

        kp_pos = pos.sel(keypoints=kp)  # (time, space, individuals)
        x = kp_pos.sel(space="x").values  # (time, individuals) or (time,)
        y = kp_pos.sel(space="y").values

        x_corr, y_corr = correct_perspective(x, y, camera_center_px, camera_height_mm, h)

        # Write back into the position array
        pos.loc[dict(keypoints=kp, space="x")] = x_corr
        pos.loc[dict(keypoints=kp, space="y")] = y_corr

    return ds.assign(position=pos)


def estimate_camera_center(
    crop_x: int,
    crop_y: int,
    uncrop_w: int = UNCROPPED_WIDTH,
    uncrop_h: int = UNCROPPED_HEIGHT,
) -> tuple[float, float]:
    """Compute the camera optical centre in cropped-frame coordinates.

    The optical centre of the full (uncropped) sensor is at
    ``(uncrop_w / 2, uncrop_h / 2)``. After cropping with top-left offset
    ``(crop_x, crop_y)``, the centre moves to::

        cx = uncrop_w / 2 - crop_x
        cy = uncrop_h / 2 - crop_y

    Args:
        crop_x: Top-left x offset of the crop window.
        crop_y: Top-left y offset of the crop window.
        uncrop_w: Full sensor width (default 1280).
        uncrop_h: Full sensor height (default 1024).

    Returns:
        ``(cx, cy)`` — optical centre in cropped-frame pixel coordinates.
    """
    return (uncrop_w / 2.0 - crop_x, uncrop_h / 2.0 - crop_y)


def compute_maze_rotation(
    corners: np.ndarray,
) -> float:
    """Compute the rotation angle of the maze from its corner coordinates.

    Uses the top and left edges to estimate the angle between the maze
    axes and the image axes. Returns the mean of both edge angles for
    robustness.

    Args:
        corners: (4, 2) array of maze corner pixel coordinates, ordered
            [top-left, top-right, bottom-right, bottom-left].

    Returns:
        Rotation angle in degrees. Positive = maze is rotated clockwise
        relative to the image axes.
    """
    # Top edge: corner 0 → corner 1
    dx_top = corners[1, 0] - corners[0, 0]
    dy_top = corners[1, 1] - corners[0, 1]
    top_angle = np.degrees(np.arctan2(dy_top, dx_top))

    # Left edge: corner 0 → corner 3
    dx_left = corners[3, 0] - corners[0, 0]
    dy_left = corners[3, 1] - corners[0, 1]
    left_angle = np.degrees(np.arctan2(dy_left, dx_left)) - 90.0

    # Handle portrait vs landscape (90° difference)
    if abs(top_angle) > 45:
        # Portrait orientation — corners are in rotated order
        # The "top edge" is actually the side edge
        return 0.0  # Let the orientation column handle the 90° rotation

    # Mean of both edge estimates for robustness
    return float((top_angle + left_angle) / 2.0)


def load_camera_params(meta_txt_path) -> dict:
    """Parse meta.txt and return camera parameters for perspective correction.

    Reads the meta.txt produced by the legacy video preprocessing pipeline
    (``mov_crop.py``). Extracts the crop offset to compute the camera optical
    centre, plus the pixel scale and maze corner coordinates.

    Args:
        meta_txt_path: Path to the session ``meta.txt`` file (typically in
            ``rawdata/.../behav/meta/meta.txt``).

    Returns:
        Dict with keys:

        - ``camera_center_px`` — ``(cx, cy)`` in cropped-frame pixels
        - ``crop_offset`` — ``(crop_x, crop_y)`` int tuple
        - ``scale_mm_per_px`` — float
        - ``maze_corners`` — ``(4, 2)`` float64 ndarray
    """
    from hm2p.pose.preprocess import load_meta

    meta = load_meta(meta_txt_path)
    crop_x, crop_y = meta["roi"][0], meta["roi"][1]
    cx, cy = estimate_camera_center(crop_x, crop_y)

    corners = meta["maze_corners"]
    maze_rotation_deg = compute_maze_rotation(corners)

    return {
        "camera_center_px": (cx, cy),
        "crop_offset": (crop_x, crop_y),
        "scale_mm_per_px": meta["scale_mm_per_px"],
        "maze_corners": corners,
        "maze_rotation_deg": maze_rotation_deg,
    }
