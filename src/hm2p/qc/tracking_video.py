"""Building blocks of the annotated tracking videos (stage 2b QC).

One video per session shows, on every frame, what the tracker returned and
what stage 3 made of it, so that errors can be seen in context:

- the eight keypoints the pipeline uses, drawn filled when stage 3 keeps them
  (likelihood at or above the cut-off) and as a ring when it drops them;
- keypoints that stage 3 keeps although they lie off the mouse
  (:func:`hm2p.qc.tracking.confident_off_animal`), drawn in red;
- the stage 3 head position and head direction;
- a strip along the bottom with the whole session: where the off-mouse frames
  are, the dark epochs and the ``bad_behav`` intervals.

This module holds the parts that do not need a video library (states, the
timeline strip, the status text). ``scripts/render_tracking_qc_videos.py``
draws them with OpenCV and encodes with ffmpeg.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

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
BAD_BEHAV_BGR = (0, 150, 220)

STATE_MISSING = 0  # no coordinates
STATE_DROPPED = 1  # likelihood below the cut-off: stage 3 discards it
STATE_KEPT = 2  # likelihood at or above the cut-off
STATE_OFF = 3  # kept, but more than the allowed distance from the body centre

STRIP_HEIGHT = 22
STRIP_FULL_SCALE = 0.3  # fraction of off-mouse frames in a column drawn at full height


def keypoint_states(
    kp: dict[str, dict[str, npt.NDArray[np.floating]]],
    parts: list[str],
    off_masks: dict[str, np.ndarray],
    cutoff: float,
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
    """
    out: dict[str, np.ndarray] = {}
    for b in parts:
        x = np.asarray(kp[b]["x"], dtype=np.float64)
        y = np.asarray(kp[b]["y"], dtype=np.float64)
        lik = np.nan_to_num(np.asarray(kp[b]["likelihood"], dtype=np.float64), nan=-1.0)
        s = np.where(lik >= cutoff, STATE_KEPT, STATE_DROPPED).astype(np.int8)
        if b in off_masks:
            s[np.asarray(off_masks[b], dtype=bool)[: s.size]] = STATE_OFF
        s[~(np.isfinite(x) & np.isfinite(y))] = STATE_MISSING
        out[b] = s
    return out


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
) -> np.ndarray:
    """Picture of the whole session, ``(height, width, 3)`` uint8 BGR.

    Each column is an equal slice of the session. A column that is mostly
    dark (lights off) has a darker background. Red bars from the middle
    upwards give the fraction of frames in the column with a kept keypoint off
    the mouse (full height at ``STRIP_FULL_SCALE``). The bottom rows are
    coloured where most of the column is ``bad_behav``.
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
    f_off = frac(off)
    for c in np.flatnonzero(f_off > 0):
        h = int(round(2 + (base - 2) * min(1.0, f_off[c] / STRIP_FULL_SCALE)))
        strip[base - h : base, c] = OFF_BGR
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
