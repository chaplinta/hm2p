"""Video frames for the tracking report's frame viewer.

Chooses a small set of frames per session to check by eye (lowest-confidence
stretches, ear swaps, jumps, plus random reference frames), and packs each
frame with the DeepLabCut keypoints and the stage 3 head / body position
and head direction mapped back into video pixels. The page draws the overlay
itself, so it can be switched off to see the unannotated frame.

Coordinate conventions follow :mod:`hm2p.kinematics.compute`: stage 3
rotates every keypoint clockwise by ``orientation_deg`` about the mean of all
keypoint positions (:func:`~hm2p.kinematics.compute.apply_orientation_rotation`)
before computing positions (``*_mm = px * scale_mm_per_px``) and head
direction (0° = towards -x of the rotated image, 90° = +y, image y down), and
projects the keypoints from their height to the floor
(:mod:`hm2p.kinematics.perspective`).
"""

from __future__ import annotations

import base64
import shutil
import subprocess
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from hm2p.kinematics.maze_frame import maze_frame_from_meta, parse_behav_meta
from hm2p.kinematics.perspective import BODYPART_HEIGHTS_IMPLANT, undo_perspective
from hm2p.pose.quality import detect_ear_swaps
from hm2p.pose.video_frames import POSE_VIDEO_FPS
from hm2p.qc.common import fnum, mask_intervals

SKELETON = (
    ("nose_tip", "head_midpoint"),
    ("head_midpoint", "neck"),
    ("neck", "mid_back"),
    ("mid_back", "mouse_center"),
    ("mouse_center", "tail_base"),
    ("left_ear", "head_midpoint"),
    ("right_ear", "head_midpoint"),
)
N_WORST = 8
N_SWAP = 2
N_JUMP = 2
N_RANDOM = 3
JPEG_QUALITY = 70
SWAP_AXES = (("nose_tip", "neck"), ("nose_tip", "head_midpoint"), ("head_midpoint", "neck"))

KeypointData = dict[str, dict[str, npt.NDArray[np.floating]]]


def ffmpeg_exe() -> str:
    """Path of ffmpeg: the one on the PATH, else the one that comes with imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return str(imageio_ffmpeg.get_ffmpeg_exe())


def video_size(video: Path) -> tuple[int, int]:
    """(width, height) of a video in pixels, from its header."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w <= 0 or h <= 0:
        raise ValueError(f"cannot read the frame size of {video}")
    return w, h


def resampled_frames(
    video: Path,
    fps: int = POSE_VIDEO_FPS,
    size: tuple[int, int] | None = None,
    colour: bool = False,
) -> Iterator[np.ndarray]:
    """Frames of *video* at a constant *fps*, resampled the way DeepLabCut's input was.

    Runs ``ffmpeg -i video -r fps`` (constant frame rate), so frame ``i`` here
    is frame ``i`` of the pose file (which input frame that is:
    :func:`hm2p.pose.video_frames.source_frames`). *size* is an output ``(width, height)``;
    by default the frames keep their size. Yields ``(height, width)`` grey or
    ``(height, width, 3)`` BGR arrays of type uint8.
    """
    w, h = size or video_size(video)
    cmd = [ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i", str(video), "-r", str(fps),
           "-fps_mode", "cfr", "-an"]  # fmt: skip
    if size is not None:
        cmd += ["-vf", f"scale={w}:{h}:flags=bicubic"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24" if colour else "gray", "pipe:1"]
    shape = (h, w, 3) if colour else (h, w)
    n_bytes = int(np.prod(shape))
    p = subprocess.Popen(  # noqa: S603 - fixed ffmpeg command
        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    assert p.stdout is not None
    try:
        while len(buf := p.stdout.read(n_bytes)) == n_bytes:
            yield np.frombuffer(buf, dtype=np.uint8).reshape(shape).copy()
    finally:
        # a caller that stops early leaves ffmpeg writing into a closed pipe
        p.stdout.close()
        p.kill()
        p.wait()


def fit_inside(src: tuple[int, int], out: tuple[int, int]) -> tuple[float, int, int, int, int]:
    """Largest copy of a *src* frame inside an *out* frame, without stretching it.

    Returns ``(scale, x0, y0, width, height)``: the factor from source to
    output pixels, the top-left corner of the copy, and its size.
    """
    scale = min(out[0] / src[0], out[1] / src[1])
    w, h = int(round(src[0] * scale)), int(round(src[1] * scale))
    return scale, (out[0] - w) // 2, (out[1] - h) // 2, w, h


def likelihood_rank(kp: KeypointData, parts: list[str]) -> np.ndarray:
    """Mean over *parts* of each keypoint's within-session likelihood percentile (0 = worst).

    Converting to ranks lets keypoints with different likelihood scales count
    equally. NaN likelihoods rank lowest.
    """
    n = len(np.asarray(kp[parts[0]]["likelihood"]))
    rank = np.zeros(n, dtype=np.float64)
    for b in parts:
        lik = np.nan_to_num(np.asarray(kp[b]["likelihood"], dtype=np.float64), nan=-1.0)
        rank += np.argsort(np.argsort(lik, kind="stable"), kind="stable") / max(n - 1, 1)
    return rank / len(parts)


def max_displacement(kp: KeypointData, parts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per frame, the largest frame-to-frame keypoint displacement and which keypoint moved.

    Returns ``(disp, which)``: ``disp[i]`` is the largest ``|p[i] - p[i-1]|``
    over *parts* (px, NaN where no keypoint is finite in both frames; frame 0
    is NaN) and ``which[i]`` its index into *parts* (-1 where undefined).
    """
    d = np.stack(
        [
            np.hypot(
                np.diff(np.asarray(kp[b]["x"], dtype=np.float64), prepend=np.nan),
                np.diff(np.asarray(kp[b]["y"], dtype=np.float64), prepend=np.nan),
            )
            for b in parts
        ]
    )
    ok = np.isfinite(d).any(axis=0)
    which = np.full(d.shape[1], -1, dtype=np.int64)
    which[ok] = np.nanargmax(np.where(np.isfinite(d[:, ok]), d[:, ok], -np.inf), axis=0)
    disp = np.full(d.shape[1], np.nan)
    disp[ok] = d[which[ok], np.flatnonzero(ok)]
    return disp, which


def ear_swap_mask(kp: KeypointData) -> np.ndarray | None:
    """Frames flagged by :func:`hm2p.pose.quality.detect_ear_swaps` (axis as in the report)."""
    if "left_ear" not in kp or "right_ear" not in kp:
        return None
    for a, p in SWAP_AXES:
        if a in kp and p in kp:
            xs = [
                np.asarray(kp[b][c], dtype=np.float64)
                for b in ("left_ear", "right_ear", a, p)
                for c in ("x", "y")
            ]
            return np.asarray(detect_ear_swaps(*xs)["is_swapped"], dtype=bool)
    return None


def _far_from(f: int, taken: list[int], sep: int) -> bool:
    return all(abs(f - t) >= sep for t in taken)


def select_review_frames(
    kp: KeypointData,
    parts: list[str],
    fps: float,
    jump_px: float,
    worst_bin_starts_min: list[float],
    bin_s: float,
    n_random: int = N_RANDOM,
    seed: int = 0,
) -> list[dict]:
    """Frames worth checking by eye, sorted by frame index.

    One frame per low-confidence 10 s bin (the frame with the lowest mean
    likelihood rank inside the bin), the middle frame of the ``N_SWAP``
    longest ear-swap runs, the ``N_JUMP`` largest jumps above *jump_px*, and
    *n_random* reference frames drawn (with a fixed *seed*) from frames not in
    any of those categories. Frames are kept at least 1 s apart.

    Returns a list of ``{"frame", "reason", "detail"}``; ``reason`` is one of
    ``"low likelihood"`` (these also carry ``bin_t_min``, the bin start),
    ``"ear swap"``, ``"jump"``, ``"reference"``.
    """
    n = len(np.asarray(kp[parts[0]]["x"]))
    if n == 0:
        return []
    sep = max(1, round(fps))
    per_bin = max(1, round(bin_s * fps))
    taken: list[int] = []
    out: list[dict] = []

    def add(f: int, reason: str, detail: str, **extra: object) -> None:
        taken.append(f)
        out.append({"frame": int(f), "reason": reason, "detail": detail, **extra})

    rank = likelihood_rank(kp, parts)
    for t_min in worst_bin_starts_min:
        a = int(round(t_min * 60.0 * fps))
        if not 0 <= a < n:
            continue
        seg = rank[a : a + per_bin]
        f = a + int(np.argmin(seg))
        if _far_from(f, taken, sep):
            add(
                f,
                "low likelihood",
                f"lowest mean likelihood rank in the bin ({rank[f]:.3f})",
                bin_t_min=t_min,
            )

    swaps = ear_swap_mask(kp)
    if swaps is not None:
        runs = sorted(mask_intervals(swaps), key=lambda r: r[0] - r[1])  # longest first
        k = 0
        for s, e in runs:
            f = (s + e - 1) // 2
            if k < N_SWAP and _far_from(f, taken, sep):
                add(f, "ear swap", f"ears on the minority side for {e - s} frame(s)")
                k += 1

    disp, which = max_displacement(kp, parts)
    order = np.argsort(np.nan_to_num(-disp, nan=np.inf), kind="stable")
    per_kp: dict[str, np.ndarray] = {}
    k = 0
    for f in order:
        if k >= N_JUMP or not np.isfinite(disp[f]) or disp[f] <= jump_px:
            break
        b = parts[which[f]]
        # disp[f] is the move from f-1 to f. If the keypoint also jumped into f-1,
        # f is the return of an out-and-back error and f-1 is the misplaced frame.
        if b not in per_kp:
            per_kp[b] = max_displacement(kp, [b])[0]
        show = int(f) - 1 if f >= 1 and np.nan_to_num(per_kp[b][f - 1]) > jump_px else int(f)
        if _far_from(show, taken, sep):
            add(show, "jump", f"{b} moves {disp[f]:.0f} px between frames {f - 1} and {f}")
            k += 1

    rng = np.random.default_rng(seed)
    flagged = np.zeros(n, dtype=bool)
    if swaps is not None:
        flagged |= swaps
    flagged |= np.nan_to_num(disp, nan=0.0) > jump_px
    pool = np.flatnonzero(~flagged)
    k = 0
    for f in rng.permutation(pool)[: max(50, 10 * n_random)]:
        if k >= n_random:
            break
        if _far_from(int(f), taken, sep):
            add(int(f), "reference", "random frame (no jump or ear swap)")
            k += 1
    return sorted(out, key=lambda r: r["frame"])


def frame_keypoints(kp: KeypointData, parts: list[str], frame: int) -> dict[str, list]:
    """``{keypoint: [x, y, likelihood]}`` at one frame (pixels; None for NaN)."""
    return {
        b: [
            fnum(kp[b]["x"][frame], 2),
            fnum(kp[b]["y"][frame], 2),
            fnum(kp[b]["likelihood"][frame], 3),
        ]
        for b in parts
    }


def _inverse_rotate(
    x: np.ndarray, y: np.ndarray, angle_deg: float, cx: float, cy: float
) -> tuple[np.ndarray, np.ndarray]:
    """Undo :func:`hm2p.kinematics.compute._rotate_xy` (clockwise by *angle_deg* about cx, cy)."""
    rad = np.deg2rad(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    dx, dy = x - cx, y - cy
    return cx + c * dx - s * dy, cy + s * dx + c * dy


# Height above the floor of the stage 3 head and body positions: the mean over the
# keypoints they are made from.
HEAD_HEIGHT_MM = float(
    np.mean(
        [
            BODYPART_HEIGHTS_IMPLANT[k]
            for k in ("nose_tip", "left_ear", "right_ear", "head_midpoint", "neck")
        ]
    )
)
BODY_HEIGHT_MM = float(
    np.mean([BODYPART_HEIGHTS_IMPLANT[k] for k in ("mid_back", "mouse_center", "tail_base")])
)


def camera_view(meta_txt: Path, attrs: Mapping[str, Any]) -> dict | None:
    """Camera centre (video pixels) and height (mm) for :func:`mm_to_video_px`.

    The centre comes from the ``meta.txt`` of the video, as in stage 3; the
    height is an attribute of ``kinematics.h5``. ``None`` if stage 3 made no
    perspective correction.
    """
    height = float(attrs.get("camera_height_mm", np.nan))
    if not np.isfinite(height):
        return None
    frame = maze_frame_from_meta(
        parse_behav_meta(meta_txt), float(attrs.get("sheet_orientation_deg", 0.0))
    )
    return {"center_px": frame["camera_center_px"], "height_mm": height}


def mm_to_video_px(
    x_mm: npt.ArrayLike,
    y_mm: npt.ArrayLike,
    scale_mm_per_px: float,
    orientation_deg: float,
    centre_px: tuple[float, float],
    camera: Mapping[str, Any] | None = None,
    height_mm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Stage 3 position (mm, rotated frame) back to video pixel coordinates.

    *centre_px* is the rotation centre stage 3 used: the mean of all keypoint
    positions of the unrotated pose file. Stage 3 positions are on the floor;
    with *camera* (:func:`camera_view`) the result is where the video shows the
    point *height_mm* above that position.
    """
    x = np.asarray(x_mm, dtype=np.float64) / scale_mm_per_px
    y = np.asarray(y_mm, dtype=np.float64) / scale_mm_per_px
    x, y = _inverse_rotate(x, y, orientation_deg, centre_px[0], centre_px[1])
    if camera is None:
        return x, y
    return undo_perspective(x, y, camera["center_px"], camera["height_mm"], height_mm)


def hd_to_video_vector(
    hd_deg: npt.ArrayLike, orientation_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Unit vector in video pixels (image y down) pointing along the stage 3 head direction."""
    th = np.deg2rad(np.asarray(hd_deg, dtype=np.float64))
    vx, vy = -np.cos(th), np.sin(th)  # convention of compute._vector_angle_deg
    return _inverse_rotate(vx, vy, orientation_deg, 0.0, 0.0)


def encode_jpeg(img: np.ndarray, quality: int = JPEG_QUALITY) -> str:
    """Base64 JPEG of a grey (H, W) or BGR (H, W, 3) uint8 image."""
    import cv2

    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")
