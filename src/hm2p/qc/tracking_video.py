"""Building blocks of the annotated tracking videos (stage 2b QC).

One video per session shows, on every frame, what the tracker returned and
what stage 3 made of it, so that errors can be seen in context:

- the eight keypoints the pipeline uses, drawn filled when stage 3 keeps them
  (likelihood at or above the cut-off) and as a ring when it drops them;
- keypoints that stage 3 keeps although they lie off the mouse
  (:func:`hm2p.qc.tracking.confident_off_animal`), drawn in red;
- keypoints that pass the likelihood cut-off but are removed by the stage 3
  filter for keypoints off the animal
  (:func:`hm2p.kinematics.compute.reject_off_animal_keypoints`), drawn as a
  cross;
- the stage 3 head position and head direction;
- a strip along the bottom with the whole session: where the off-mouse frames
  and the frames with a removed keypoint are, the dark epochs and the
  ``bad_behav`` intervals.

This module holds the parts that do not need a video library (states, the
timeline strip, the status text). ``scripts/reports/render_tracking_qc_videos.py``
draws them with OpenCV and encodes with ffmpeg.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import xarray as xr

# BGR, as OpenCV draws
KEYPOINT_BGR: dict[str, tuple[int, int, int]] = {
    "nose_tip": (90, 90, 255),
    "left_ear": (132, 220, 61),
    "right_ear": (240, 108, 211),
    "head_midpoint": (63, 210, 255),
    "neck": (28, 159, 255),
    "mid_back": (211, 193, 62),
    "mouse_center": (255, 168, 106),
    "tail_base": (235, 235, 235),
}
SHORT_NAME: dict[str, str] = {
    "nose_tip": "nose",
    "left_ear": "L ear",
    "right_ear": "R ear",
    "head_midpoint": "head mid",
    "neck": "neck",
    "mid_back": "mid back",
    "mouse_center": "centre",
    "tail_base": "tail base",
}
SKELETON: tuple[tuple[str, str], ...] = (
    ("nose_tip", "head_midpoint"),
    ("head_midpoint", "neck"),
    ("neck", "mid_back"),
    ("mid_back", "mouse_center"),
    ("mouse_center", "tail_base"),
    ("left_ear", "head_midpoint"),
    ("right_ear", "head_midpoint"),
)
OFF_BGR = (60, 60, 255)
REMOVED_BGR = (0, 190, 255)
NOT_REPORTED_BGR = (205, 205, 205)
# Text for the reasons of hm2p.kinematics.plausibility (REASON_* codes).
REASON_TEXT: dict[int, str] = {
    1: "too few keypoints",
    2: "estimates disagree",
    3: "jump and back",
    4: "too fast",
}
STRIP_NOT_REPORTED_FRAC = 0.2  # share of a column's frames for its top rows to be marked
BAD_BEHAV_BGR = (0, 150, 220)

STATE_MISSING = 0  # no coordinates
STATE_DROPPED = 1  # likelihood below the cut-off: stage 3 discards it
STATE_KEPT = 2  # likelihood at or above the cut-off
STATE_OFF = 3  # kept, but more than the allowed distance from the body centre
STATE_REMOVED = 4  # passes the cut-off, removed by the stage 3 off-animal filter

STRIP_HEIGHT = 22
STRIP_FULL_SCALE = 0.3  # fraction of off-mouse frames in a column drawn at full height


def keypoint_states(
    kp: dict[str, dict[str, npt.NDArray[np.floating]]],
    parts: list[str],
    off_masks: dict[str, np.ndarray],
    cutoff: float,
    removed_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """State of each keypoint in each frame (``STATE_*`` codes, int8).

    Parameters
    ----------
    kp
        ``{bodypart: {"x", "y", "likelihood"}}`` raw tracker arrays.
    parts
        Keypoints to classify.
    off_masks
        Per-keypoint boolean masks from
        :func:`hm2p.qc.tracking.confident_off_animal`; a keypoint without a
        mask (the reference keypoint) is never ``STATE_OFF``.
    cutoff
        Stage 3 likelihood cut-off.
    removed_masks
        Per-keypoint boolean masks from :func:`stage3_removed_masks`: frames in
        which stage 3 removed the keypoint as off the animal. Such a keypoint
        is ``STATE_REMOVED`` and not ``STATE_OFF``, because stage 3 no longer
        keeps it.
    """
    out: dict[str, np.ndarray] = {}
    for b in parts:
        x = np.asarray(kp[b]["x"], dtype=np.float64)
        y = np.asarray(kp[b]["y"], dtype=np.float64)
        lik = np.nan_to_num(np.asarray(kp[b]["likelihood"], dtype=np.float64), nan=-1.0)
        s = np.where(lik >= cutoff, STATE_KEPT, STATE_DROPPED).astype(np.int8)
        if b in off_masks:
            s[np.asarray(off_masks[b], dtype=bool)[: s.size]] = STATE_OFF
        if removed_masks is not None and b in removed_masks:
            s[np.asarray(removed_masks[b], dtype=bool)[: s.size]] = STATE_REMOVED
        s[~(np.isfinite(x) & np.isfinite(y))] = STATE_MISSING
        out[b] = s
    return out


def stage3_removed_masks(
    ds: xr.Dataset, parts: list[str], cutoff: float, max_dist_px: float
) -> dict[str, np.ndarray]:
    """Frames in which the stage 3 off-animal filter removes each keypoint.

    Repeats the first two filter steps of stage 3 on the tracker output: the
    likelihood cut-off, then
    :func:`hm2p.kinematics.compute.reject_off_animal_keypoints`. A keypoint is
    marked where it passes the first and is set to NaN by the second. The
    distance between keypoints does not depend on the rotation stage 3
    applies beforehand, so the unrotated tracker output gives the same masks.

    Parameters
    ----------
    ds
        movement Dataset of the tracker output (``position``, ``confidence``;
        project keypoint names).
    parts
        Keypoints to return masks for; names absent from *ds* are left out.
    cutoff
        Stage 3 likelihood cut-off.
    max_dist_px
        Limit of the filter in pixels of the tracker output.
    """
    from hm2p.kinematics.compute import reject_off_animal_keypoints

    kept = ds.assign(position=ds.position.where(ds.confidence >= cutoff))
    filtered, _ = reject_off_animal_keypoints(kept, max_dist_px)
    removed = kept.position.notnull().all(dim="space") & filtered.position.isnull().any(
        dim="space"
    )
    names = set(removed.coords["keypoints"].values.tolist())
    return {
        b: np.asarray(removed.sel(keypoints=b).isel(individuals=0).values, dtype=bool)
        for b in parts
        if b in names
    }


def frame_column(n_frames: int, width: int) -> np.ndarray:
    """Column of the timeline strip that each frame falls in (int64, ``0 .. width - 1``)."""
    if n_frames <= 0 or width <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.minimum((np.arange(n_frames, dtype=np.int64) * width) // n_frames, width - 1)


def timeline_strip(
    any_off: npt.ArrayLike,
    light_on: npt.ArrayLike,
    bad_behav: npt.ArrayLike,
    width: int,
    height: int = STRIP_HEIGHT,
    removed: npt.ArrayLike | None = None,
    not_reported: npt.ArrayLike | None = None,
) -> np.ndarray:
    """Picture of the whole session, ``(height, width, 3)`` uint8 BGR.

    Each column is an equal slice of the session. A column that is mostly
    dark (lights off) has a darker background. Red bars from the middle
    upwards give the fraction of frames in the column with a kept keypoint off
    the mouse (full height at ``STRIP_FULL_SCALE``). The bottom rows are
    coloured where most of the column is ``bad_behav``. With *removed* (frames
    in which stage 3 removed a keypoint as off the animal), bars of the same
    scale in ``REMOVED_BGR`` are drawn first, so that the red bars stay
    visible on top of them. With *not_reported* (frames in which stage 3 does
    not report head direction), the top four rows of a column are light grey
    where more than ``STRIP_NOT_REPORTED_FRAC`` of its frames are such frames.
    """
    off = np.asarray(any_off, dtype=bool).ravel()
    n = off.size
    strip = np.full((height, width, 3), 46, dtype=np.uint8)
    if n == 0 or width <= 0:
        return strip
    light = np.asarray(light_on, dtype=bool).ravel()[:n]
    bad = np.asarray(bad_behav, dtype=bool).ravel()[:n]
    cols = frame_column(n, width)
    count = np.maximum(np.bincount(cols, minlength=width), 1)

    def frac(mask: np.ndarray) -> np.ndarray:
        m = np.zeros(n, dtype=float)
        m[: mask.size] = mask
        return np.bincount(cols, weights=m, minlength=width) / count

    base = height - 6  # rows below this are the bad_behav band
    strip[:, frac(~light) > 0.5] = (28, 28, 28)
    strip[base:, frac(bad) > 0.5] = BAD_BEHAV_BGR
    bars = [(frac(off), OFF_BGR)]
    if removed is not None:
        bars.insert(0, (frac(np.asarray(removed, dtype=bool).ravel()[:n]), REMOVED_BGR))
    for f_bar, colour in bars:
        for c in np.flatnonzero(f_bar > 0):
            h = int(round(2 + (base - 2) * min(1.0, f_bar[c] / STRIP_FULL_SCALE)))
            strip[base - h : base, c] = colour
    if not_reported is not None:
        f_nr = frac(np.asarray(not_reported, dtype=bool).ravel()[:n])
        strip[:4, f_nr > STRIP_NOT_REPORTED_FRAC] = NOT_REPORTED_BGR
    return strip


def hud_text(exp_id: str, frame: int, fps: float, light_on: bool, bad_behav: bool) -> str:
    """Status line of one frame: session, time as mm:ss.s, frame number, light state."""
    t = frame / fps if fps > 0 else 0.0
    text = (
        f"{exp_id}   {int(t // 60):02d}:{t % 60:04.1f}   frame {frame:,}   "
        f"lights {'ON ' if light_on else 'OFF'}"
    )
    return text + "   bad_behav" if bad_behav else text


def off_banner(states_at_frame: dict[str, int]) -> str | None:
    """Banner naming the keypoints that are ``STATE_OFF`` in one frame, or None."""
    names = [SHORT_NAME.get(b, b) for b, s in states_at_frame.items() if s == STATE_OFF]
    return "KEPT BY STAGE 3 BUT OFF THE MOUSE: " + ", ".join(names) if names else None


def removed_banner(states_at_frame: dict[str, int]) -> str | None:
    """Banner naming the keypoints that are ``STATE_REMOVED`` in one frame, or None."""
    names = [SHORT_NAME.get(b, b) for b, s in states_at_frame.items() if s == STATE_REMOVED]
    return "REMOVED BY STAGE 3, OFF THE MOUSE: " + ", ".join(names) if names else None


def not_reported_banner(hd_reason: int, head_reason: int, body_reason: int) -> str | None:
    """Banner for a frame in which stage 3 does not report a value, or None.

    The arguments are the reason codes of the frame for head direction, head
    position and body position (0: reported).
    """
    parts = [
        f"{name} ({REASON_TEXT.get(int(code), str(int(code)))})"
        for name, code in (
            ("head direction", hd_reason),
            ("head position", head_reason),
            ("body position", body_reason),
        )
        if int(code) != 0
    ]
    return "NOT REPORTED BY STAGE 3: " + ", ".join(parts) if parts else None
