"""Which camera frame each frame of the tracked video shows.

DeepLabCut ran on 30 fps copies of the 100 fps camera videos, made with
``ffmpeg -i <video> -r 30`` (``scripts/pipeline/run_dlc_retrain.py``). ffmpeg does not
spread the kept frames evenly over the recording. It passes the first frames on
until the output is more than 1.1 output frames ahead of the input, and then keeps
only the input frames needed to stay there. From 100 to 30 fps the output frames
0, 1, 2, 3, 4, 5 show the input frames 0, 1, 2, 6, 9, 12; later on output frame n
shows input frame ``ceil((n - 1.4) / 0.3)``, about four camera frames (40 ms)
earlier than an even spread gives.

Checked on 2026-12-25 with ffmpeg 9.1 on the first 60 s of the two camera videos
at hand, by frame checksums: all 1,802 output frames of each are the input frame
this rule names. The rule also gives the length of the stored pose file to within
one frame in all 26 recordings.
"""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt

_log = logging.getLogger(__name__)

POSE_VIDEO_FPS = 30
"""Frame rate of the videos the tracker ran on."""

LENGTH_TOLERANCE = 2
"""Largest difference (frames) between the length of the pose file and the length
the rule gives for which the rule is used."""


def source_frames(n_out: int, source_fps: int, out_fps: int = POSE_VIDEO_FPS) -> np.ndarray:
    """Input frame shown by each of the first *n_out* frames of ``ffmpeg -r out_fps``.

    Args:
        n_out: Number of output frames.
        source_fps: Frame rate of the input video, frames per second.
        out_fps: Frame rate of the output video, not above *source_fps*.

    Returns:
        (n_out,) int64, strictly increasing.
    """
    if n_out < 0:
        raise ValueError(f"n_out must not be negative, got {n_out}")
    if not 0 < out_fps <= source_fps:
        raise ValueError(f"need 0 < out_fps <= source_fps, got {out_fps} and {source_fps}")
    n = np.arange(n_out, dtype=np.int64)
    if out_fps == source_fps:
        return n
    # ceil((n - 1.1) * source_fps / out_fps - 1) in whole numbers
    num = (10 * n - 11) * source_fps - 10 * out_fps
    kept = -(-num // (10 * out_fps))
    return np.maximum(n, kept)


def pose_frame_times(
    camera_times: npt.ArrayLike, n_pose: int, pose_fps: int = POSE_VIDEO_FPS
) -> tuple[np.ndarray, str]:
    """Camera time of every pose frame.

    Args:
        camera_times: (C,) time of every camera frame, seconds.
        n_pose: Number of frames in the pose file.
        pose_fps: Frame rate of the video the tracker ran on.

    Returns:
        ``(times, source)``: (n_pose,) float64, strictly increasing, and how they
        were found: ``"camera"`` (the tracker ran on every camera frame),
        ``"ffmpeg"`` (:func:`source_frames`) or ``"even"`` (the length of the pose
        file does not fit the rule; pose frames spread evenly over the recording,
        with a warning).

    Raises:
        ValueError: If there are more pose frames than camera frames.
    """
    t = np.asarray(camera_times, dtype=np.float64)
    n_cam = len(t)
    if n_pose == n_cam:
        return t.copy(), "camera"
    if n_pose > n_cam:
        raise ValueError(f"{n_pose} pose frames but only {n_cam} camera frames")
    step = float(np.median(np.diff(t)))
    camera_fps = int(round(1.0 / step))
    if pose_fps < camera_fps:
        frames = source_frames(n_pose + LENGTH_TOLERANCE + 1, camera_fps, pose_fps)
        if abs(int(np.count_nonzero(frames < n_cam)) - n_pose) <= LENGTH_TOLERANCE:
            frames = frames[:n_pose]
            # an output frame past the last pulse keeps its place in time
            over = np.maximum(frames - (n_cam - 1), 0)
            return t[np.minimum(frames, n_cam - 1)] + over * step, "ffmpeg"
    _log.warning(
        "%d pose frames for %d camera frames at %d fps do not fit a %d fps copy: "
        "pose frames are spread evenly over the recording",
        n_pose,
        n_cam,
        camera_fps,
        pose_fps,
    )
    return t[np.round(np.linspace(0, n_cam - 1, n_pose)).astype(int)], "even"
