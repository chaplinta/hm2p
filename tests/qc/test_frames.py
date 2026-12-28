"""Tests for hm2p.qc.frames (synthetic keypoints and images only)."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.kinematics.compute import _rotate_xy, _vector_angle_deg
from hm2p.kinematics.perspective import correct_perspective
from hm2p.pose.video_frames import source_frames
from hm2p.qc import frames as fr
from hm2p.qc.frames import (
    SKELETON,
    camera_view,
    ear_swap_mask,
    encode_jpeg,
    fit_inside,
    frame_keypoints,
    hd_to_video_vector,
    likelihood_rank,
    max_displacement,
    mm_to_video_px,
    resampled_frames,
    select_review_frames,
    video_size,
)
from tests.qc.test_tracking import _mouse

PARTS = [
    "nose_tip",
    "left_ear",
    "right_ear",
    "head_midpoint",
    "neck",
    "mid_back",
    "mouse_center",
    "tail_base",
]


def test_skeleton_uses_pipeline_keypoints():
    assert {b for e in SKELETON for b in e} == set(PARTS)


def test_likelihood_rank_orders_frames_and_equalises_scales():
    kp = {
        "a": {"likelihood": np.array([0.1, 0.2, 0.3, 0.4])},
        "b": {"likelihood": np.array([10.0, 20.0, 30.0, 40.0])},  # other scale, same order
    }
    r = likelihood_rank(kp, ["a", "b"])
    np.testing.assert_allclose(r, [0, 1 / 3, 2 / 3, 1])


def test_likelihood_rank_nan_is_worst():
    kp = {"a": {"likelihood": np.array([0.5, np.nan, 0.1])}}
    assert np.argmin(likelihood_rank(kp, ["a"])) == 1


def test_max_displacement_picks_largest_keypoint():
    kp = {
        "a": {"x": np.array([0.0, 1.0, 2.0]), "y": np.zeros(3)},
        "b": {"x": np.array([0.0, 0.0, 10.0]), "y": np.zeros(3)},
    }
    d, which = max_displacement(kp, ["a", "b"])
    assert np.isnan(d[0]) and which[0] == -1
    assert d[1] == 1.0 and which[1] == 0
    assert d[2] == 10.0 and which[2] == 1


def test_max_displacement_all_nan_frame():
    kp = {"a": {"x": np.array([0.0, np.nan, 1.0]), "y": np.zeros(3)}}
    d, which = max_displacement(kp, ["a"])
    assert np.isnan(d[1]) and np.isnan(d[2]) and (which[1:] == -1).all()


def test_ear_swap_mask_finds_swapped_frames():
    kp = _mouse(n=300)
    for f in range(100, 110):  # swap the ears for 10 frames
        for c in ("x", "y"):
            kp["left_ear"][c][f], kp["right_ear"][c][f] = (
                kp["right_ear"][c][f],
                kp["left_ear"][c][f],
            )
    m = ear_swap_mask(kp)
    assert m is not None and m[100:110].all() and m.sum() == 10


def test_ear_swap_mask_needs_ears():
    kp = _mouse(n=50)
    del kp["left_ear"]
    assert ear_swap_mask(kp) is None


def test_select_review_frames_categories_and_spacing():
    kp = _mouse(n=3000)
    for f in range(1000, 1012):
        for c in ("x", "y"):
            kp["left_ear"][c][f], kp["right_ear"][c][f] = (
                kp["right_ear"][c][f],
                kp["left_ear"][c][f],
            )
    kp["tail_base"]["x"][2000] += 200.0  # a single-frame jump (off the ear-swap axis)
    kp["tail_base"]["likelihood"][500:800] = 0.0
    picks = select_review_frames(kp, PARTS, fps=30.0, jump_px=50.0, worst_bin_starts_min=[
        500 / 30 / 60], bin_s=10.0, n_random=3, seed=1)  # fmt: skip
    reasons = [p["reason"] for p in picks]
    assert reasons.count("low likelihood") == 1
    assert reasons.count("ear swap") == 1
    assert reasons.count("reference") == 3
    jumps = [p for p in picks if p["reason"] == "jump"]
    assert jumps and jumps[0]["frame"] in (2000, 2001) and "tail_base" in jumps[0]["detail"]
    low = next(p for p in picks if p["reason"] == "low likelihood")
    assert 500 <= low["frame"] < 800 and low["bin_t_min"] == pytest.approx(500 / 1800)
    swap = next(p for p in picks if p["reason"] == "ear swap")
    assert 1000 <= swap["frame"] < 1012
    frames = [p["frame"] for p in picks]
    assert frames == sorted(frames)
    assert min(np.diff(frames)) >= 30  # at least 1 s apart
    # reference frames avoid flagged frames
    for p in picks:
        if p["reason"] == "reference":
            assert not 1000 <= p["frame"] < 1012 and p["frame"] not in (2000, 2001)


def test_select_review_frames_shows_the_misplaced_frame_of_an_out_and_back_jump():
    kp = _mouse(n=900)
    kp["tail_base"]["x"][400] += 300.0  # wrong on frame 400 only: jumps 399->400 and 400->401
    picks = select_review_frames(kp, PARTS, 30.0, 50.0, [], 10.0, n_random=0)
    jumps = [p for p in picks if p["reason"] == "jump"]
    assert [p["frame"] for p in jumps] == [400]


def test_select_review_frames_is_reproducible_and_skips_out_of_range_bins():
    kp = _mouse(n=600)
    a = select_review_frames(kp, PARTS, 30.0, 50.0, [99.0], 10.0, seed=3)
    b = select_review_frames(kp, PARTS, 30.0, 50.0, [99.0], 10.0, seed=3)
    assert a == b
    assert not any(p["reason"] == "low likelihood" for p in a)


def test_select_review_frames_empty_session():
    kp = {b: {"x": np.array([]), "y": np.array([]), "likelihood": np.array([])} for b in PARTS}
    assert select_review_frames(kp, PARTS, 30.0, 50.0, [], 10.0) == []


def test_frame_keypoints_rounds_and_maps_nan_to_none():
    kp = {"a": {"x": np.array([1.23456]), "y": np.array([np.nan]), "likelihood": np.array([0.5])}}
    assert frame_keypoints(kp, ["a"], 0) == {"a": [1.23, None, 0.5]}


@settings(max_examples=60, deadline=None)
@given(
    angle=st.floats(-360, 360),
    x=st.floats(0, 800),
    y=st.floats(0, 600),
    scale=st.floats(0.2, 2.0),
)
def test_mm_to_video_px_inverts_stage3_rotation(angle, x, y, scale):
    cx, cy = 400.0, 300.0
    xr, yr = _rotate_xy(np.array([x]), np.array([y]), angle, cx, cy)
    bx, by = mm_to_video_px(xr * scale, yr * scale, scale, angle, (cx, cy))
    np.testing.assert_allclose([bx[0], by[0]], [x, y], atol=1e-6)


def test_mm_to_video_px_undoes_the_perspective_correction():
    # stage 3 turns the keypoint and the camera centre, then projects to the floor
    x, y, angle, centre, cam = 700.0, 120.0, 183.0, (400.0, 300.0), (577.0, 263.0)
    xr, yr = _rotate_xy(np.array([x]), np.array([y]), angle, *centre)
    cx, cy = _rotate_xy(np.array([cam[0]]), np.array([cam[1]]), angle, *centre)
    fx, fy = correct_perspective(xr, yr, (float(cx[0]), float(cy[0])), 514.0, 19.0)
    camera = {"center_px": cam, "height_mm": 514.0}
    bx, by = mm_to_video_px(fx * 0.8, fy * 0.8, 0.8, angle, centre, camera, 19.0)
    np.testing.assert_allclose([bx[0], by[0]], [x, y], atol=1e-6)
    flat, _ = mm_to_video_px(fx * 0.8, fy * 0.8, 0.8, angle, centre)
    assert abs(flat[0] - x) > 3  # without the camera the ring is off the head


def test_camera_view(tmp_path):
    meta = tmp_path / "meta.txt"
    corners = ((80, 40), (700, 40), (700, 480), (80, 480))
    lines = ["[crop]", "x = 63", "y = 249", "width = 832", "height = 608"]
    lines += ["[scale]", "mm_per_pix = 0.8", "[roi]"]
    for i, (x, y) in enumerate(corners, start=1):
        lines += [f"x{i} = {x}", f"y{i} = {y}"]
    meta.write_text("\n".join(lines) + "\n")
    got = camera_view(meta, {"camera_height_mm": 514.0, "sheet_orientation_deg": 0.0})
    assert got == {"center_px": (1280 / 2 - 63, 1024 / 2 - 249), "height_mm": 514.0}
    assert (
        camera_view(meta, {}) is None and camera_view(meta, {"camera_height_mm": np.nan}) is None
    )


@settings(max_examples=60, deadline=None)
@given(angle=st.floats(-360, 360), heading=st.floats(0, 2 * np.pi))
def test_hd_to_video_vector_points_from_neck_to_nose(angle, heading):
    # neck and nose in video pixels; stage 3 rotates them, then measures neck -> nose
    neck = np.array([300.0, 200.0])
    nose = neck + 20.0 * np.array([np.cos(heading), np.sin(heading)])
    pts_x, pts_y = _rotate_xy(np.array([neck[0], nose[0]]), np.array([neck[1], nose[1]]), angle,
                              350.0, 250.0)  # fmt: skip
    hd = _vector_angle_deg(pts_x[:1], pts_y[:1], pts_x[1:], pts_y[1:])
    vx, vy = hd_to_video_vector(hd, angle)
    np.testing.assert_allclose([vx[0], vy[0]], [np.cos(heading), np.sin(heading)], atol=1e-6)


def test_encode_jpeg_grey_and_colour_roundtrip():
    import cv2

    grey = np.tile(np.arange(64, dtype=np.uint8) * 4, (48, 1))
    b = base64.b64decode(encode_jpeg(grey, quality=90))
    back = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    assert back.shape == (48, 64) and np.abs(back.astype(int) - grey).max() < 12
    colour = np.zeros((10, 12, 3), np.uint8)
    assert base64.b64decode(encode_jpeg(colour))[:2] == b"\xff\xd8"


def _video(path: Path, n: int, fps: float, size: tuple[int, int] = (64, 48)) -> Path:
    """Synthetic grey video: frame i has brightness 2 * i."""
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), 2 * i, np.uint8))
    w.release()
    return path


def test_resampled_frames_are_the_frames_of_the_pose_file(tmp_path):
    video = _video(tmp_path / "v.mp4", n=100, fps=100.0)  # 1 s
    out = list(resampled_frames(video, fps=30))
    assert 30 <= len(out) <= 32  # ffmpeg may pad the duration of the last frame
    assert out[0].shape == (48, 64) and out[0].dtype == np.uint8
    level = [float(f.mean()) for f in out[:30]]
    np.testing.assert_allclose(level, 2 * source_frames(30, 100), atol=3)


def test_resampled_frames_size_colour_and_early_stop(tmp_path):
    video = _video(tmp_path / "v.mp4", n=30, fps=30.0)
    frames = resampled_frames(video, fps=30, size=(32, 24), colour=True)
    assert next(frames).shape == (24, 32, 3)
    frames.close()  # stopping early ends ffmpeg without an error


def test_video_size(tmp_path):
    assert video_size(_video(tmp_path / "v.mp4", n=3, fps=30.0)) == (64, 48)
    with pytest.raises(ValueError, match="frame size"):
        video_size(tmp_path / "missing.mp4")


def test_ffmpeg_exe_falls_back_to_imageio(monkeypatch):
    monkeypatch.setattr(fr.shutil, "which", lambda name: "/bin/ffmpeg")
    assert fr.ffmpeg_exe() == "/bin/ffmpeg"
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    monkeypatch.setattr(fr.shutil, "which", lambda name: None)
    assert fr.ffmpeg_exe() == imageio_ffmpeg.get_ffmpeg_exe()


@given(
    st.tuples(st.integers(50, 2000), st.integers(50, 2000)),
    st.tuples(st.integers(50, 2000), st.integers(50, 2000)),
)
def test_fit_inside_keeps_the_shape_and_stays_inside(src, out):
    scale, x0, y0, w, h = fit_inside(src, out)
    assert x0 >= 0 and y0 >= 0 and x0 + w <= out[0] and y0 + h <= out[1]
    assert w == out[0] or h == out[1]
    assert abs(w - src[0] * scale) <= 0.5 and abs(h - src[1] * scale) <= 0.5
