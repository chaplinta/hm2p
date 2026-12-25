"""Tests for hm2p.kinematics.maze_frame (synthetic meta.txt files only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.kinematics.maze_frame import (
    MAZE_SIZE_MM,
    MIN_ROI_SIDE_PX,
    ROI_FROM_RAW,
    ROI_FROM_STORED,
    ROI_FROM_STORED_UNSWAPPED,
    maze_frame_from_meta,
    order_corners,
    parse_behav_meta,
    remaining_turn_deg,
    roi_is_usable,
    roi_sides,
    scale_from_outline,
    turn_ccw,
)


class TestScaleFromOutline:
    def test_square_size_over_square_side(self) -> None:
        corners = np.array([[0, 0], [700, 0], [700, 500], [0, 500]], dtype=float)
        assert scale_from_outline(corners, size_mm=(350.0, 250.0)) == pytest.approx(0.5)
        area = MAZE_SIZE_MM[0] * MAZE_SIZE_MM[1]
        assert scale_from_outline(corners) == pytest.approx(np.sqrt(area / (700 * 500)))

    @given(angle=st.floats(-180, 180), size=st.floats(20, 200))
    @settings(max_examples=40, deadline=None)
    def test_does_not_depend_on_the_turn_of_the_maze(self, angle: float, size: float) -> None:
        a = np.deg2rad(angle)
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        corners = np.array([[0, 0], [7, 0], [7, 5], [0, 5]], dtype=float) * size @ turn
        expected = np.sqrt(MAZE_SIZE_MM[0] * MAZE_SIZE_MM[1] / 35) / size
        assert scale_from_outline(corners) == pytest.approx(expected)
        assert scale_from_outline(corners[[2, 3, 0, 1]]) == pytest.approx(expected)

    def test_bad_outlines_raise(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            scale_from_outline(np.zeros((3, 2)))
        with pytest.raises(ValueError, match="no area"):
            scale_from_outline(np.zeros((4, 2)))


# A landscape outline in the crop frame, [top-left, top-right, bottom-right, bottom-left].
LANDSCAPE = [(171.0, 100.0), (788.0, 98.0), (790.0, 523.0), (173.0, 526.0)]
# A portrait outline in the crop frame of a camera turned by 90 degrees.
PORTRAIT = [(124.0, 120.0), (554.0, 120.0), (554.0, 709.0), (124.0, 709.0)]


def _write_meta(
    path: Path,
    stored: list[tuple[float, float]],
    raw_crop: list[tuple[float, float]] | None,
    crop: tuple[int, int, int | None, int | None] = (63, 249, 896, 640),
    scale: float = 0.8329,
) -> Path:
    x, y, w, h = crop
    lines = ["[crop]", f"x = {x}", f"y = {y}"]
    if w is not None:
        lines += [f"width = {w}", f"height = {h}"]
    lines += ["", "[scale]", f"mm_per_pix = {scale}", "", "[roi]"]
    if raw_crop is not None:
        for k, (rx, ry) in enumerate(raw_crop, start=1):
            lines += [f"x{k}_raw = {int(rx + x)}", f"y{k}_raw = {int(ry + y)}"]
    for k, (sx, sy) in enumerate(stored, start=1):
        lines += [f"x{k} = {sx}", f"y{k} = {sy}"]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_order_corners_from_any_order():
    want = np.array(LANDSCAPE)
    for perm in ([0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2], [2, 0, 3, 1]):
        np.testing.assert_array_equal(order_corners(want[perm]), want)
    # corners listed top-left, bottom-left, bottom-right, top-right (x and y exchanged)
    swapped = [(124, 120), (124, 547), (711, 547), (711, 120)]
    np.testing.assert_array_equal(
        order_corners(np.array(swapped)), [(124, 120), (711, 120), (711, 547), (124, 547)]
    )
    assert order_corners(np.array(LANDSCAPE, dtype=np.float32)).dtype == np.float64


def test_order_corners_rejects_bad_input():
    with pytest.raises(ValueError, match="shape"):
        order_corners(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="can be ordered"):
        order_corners(np.array([(10, 20), (30, 40), (50, 60), (70, 80)]))  # collinear


def test_roi_sides_and_usable():
    assert roi_sides(np.array(LANDSCAPE)) == (619.0, 428.0)
    assert roi_is_usable(np.array(LANDSCAPE))
    assert not roi_is_usable(None)
    assert not roi_is_usable(np.array([(509, 147), (513, 147), (513, 151), (509, 151)]))
    assert not roi_is_usable(np.zeros((3, 2)))
    nan = np.array(LANDSCAPE)
    nan[0, 0] = np.nan
    assert not roi_is_usable(nan)
    assert roi_is_usable(np.array([(0, 0), (99, 0), (99, 99), (0, 99)]), min_side_px=99)
    assert MIN_ROI_SIDE_PX == 100.0


def test_turn_ccw_maps_crop_pixels_to_the_turned_video():
    # top-left of the crop goes to the bottom-left of the turned video, and so on
    pts = np.array([(0.0, 0.0), (672.0, 0.0), (672.0, 832.0), (0.0, 832.0)])
    np.testing.assert_array_equal(turn_ccw(pts, 672), [(0, 672), (0, 0), (832, 0), (832, 672)])
    # four turns bring a point back (alternating crop widths of a w x h crop)
    p = np.array([(100.0, 250.0)])
    w, h = 672.0, 832.0
    np.testing.assert_array_equal(turn_ccw(turn_ccw(turn_ccw(turn_ccw(p, w), h), w), h), p)


def test_parse_behav_meta_fields(tmp_path):
    p = _write_meta(tmp_path / "meta.txt", LANDSCAPE, LANDSCAPE)
    meta = parse_behav_meta(p)
    assert meta["scale_mm_per_px"] == pytest.approx(0.8329)
    assert meta["crop"] == (63, 249, 896, 640)
    np.testing.assert_array_equal(meta["roi_stored"], LANDSCAPE)
    np.testing.assert_array_equal(meta["roi_raw_crop"], LANDSCAPE)
    # without the _raw fields and without the crop size
    p = _write_meta(tmp_path / "old.txt", LANDSCAPE, None, crop=(10, 20, None, None))
    meta = parse_behav_meta(p)
    assert meta["roi_raw_crop"] is None and meta["crop"] == (10, 20, None, None)


def test_parse_behav_meta_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_behav_meta(tmp_path / "absent.txt")
    p = tmp_path / "meta.txt"
    p.write_text("[crop]\nx = 0\ny = 0\n[roi]\nx1 = 1\n")
    with pytest.raises(KeyError):
        parse_behav_meta(p)


def test_upright_session_uses_the_raw_outline_as_it_is(tmp_path):
    meta = parse_behav_meta(_write_meta(tmp_path / "m.txt", LANDSCAPE, LANDSCAPE))
    frame = maze_frame_from_meta(meta)
    np.testing.assert_array_equal(frame["maze_corners_px"], LANDSCAPE)
    assert frame["roi_source"] == ROI_FROM_RAW and frame["video_turned"] is False
    assert frame["camera_center_px"] == (1280 / 2 - 63, 1024 / 2 - 249)
    assert abs(frame["maze_rotation_deg"]) < 1.0
    assert frame["remaining_turn_deg"] == 0.0
    assert frame["rotation_deg"] == frame["maze_rotation_deg"]


def test_remaining_turn():
    assert remaining_turn_deg(0, False) == 0.0
    assert remaining_turn_deg(90.0, True) == 0.0  # the legacy crop turned the video
    assert remaining_turn_deg(180, False) == 180.0
    assert remaining_turn_deg(270, True) == 180.0
    for sheet, turned in ((90, False), (0, True), (180, True), (45, False)):
        with pytest.raises(ValueError, match="neither 0 nor 180"):
            remaining_turn_deg(sheet, turned)


def test_session_turned_by_180_lists_the_corners_in_maze_order(tmp_path):
    meta = parse_behav_meta(_write_meta(tmp_path / "m.txt", LANDSCAPE, LANDSCAPE))
    upright = maze_frame_from_meta(meta)
    frame = maze_frame_from_meta(meta, sheet_orientation_deg=180.0)
    # the top-left corner of the maze is the bottom-right corner in the video
    np.testing.assert_array_equal(frame["maze_corners_px"], np.array(LANDSCAPE)[[2, 3, 0, 1]])
    assert frame["remaining_turn_deg"] == 180.0
    # the tilt is that of the outline as the video shows it
    assert frame["maze_rotation_deg"] == upright["maze_rotation_deg"]
    assert frame["rotation_deg"] == pytest.approx(180.0 + upright["maze_rotation_deg"])
    assert frame["camera_center_px"] == upright["camera_center_px"]
    # the outline turned by 180 degrees about any point is upright again
    turned = 2 * np.array([480.0, 310.0]) - frame["maze_corners_px"]
    np.testing.assert_array_equal(order_corners(turned), turned)
    with pytest.raises(ValueError, match="neither 0 nor 180"):
        maze_frame_from_meta(meta, sheet_orientation_deg=90.0)


def test_reflected_stored_outline_is_ignored_when_the_raw_outline_is_usable(tmp_path):
    # as in two sessions with orientation 180: stored corners with y reflected
    raw = [(172.0, 86.0), (776.0, 86.0), (776.0, 526.0), (172.0, 526.0)]
    stored = [(172.0, 554.0), (776.0, 554.0), (776.0, 114.0), (172.0, 114.0)]
    meta = parse_behav_meta(_write_meta(tmp_path / "m.txt", stored, raw, crop=(64, 272, 864, 640)))
    frame = maze_frame_from_meta(meta, sheet_orientation_deg=180.0)
    np.testing.assert_array_equal(frame["maze_corners_px"], np.array(raw)[[2, 3, 0, 1]])
    assert frame["roi_source"] == ROI_FROM_RAW and frame["video_turned"] is False
    assert frame["maze_rotation_deg"] == pytest.approx(0.0)
    assert frame["rotation_deg"] == pytest.approx(180.0)


@pytest.mark.parametrize(
    "stored",
    [
        PORTRAIT,  # stored unturned, as in three sessions
        [(120.0, 124.0), (120.0, 554.0), (709.0, 554.0), (709.0, 124.0)],  # x and y exchanged
    ],
)
def test_turned_session_turns_the_raw_outline_and_the_camera_centre(tmp_path, stored):
    crop = (269, 98, 672, 832)  # taller than wide: the video is 832 x 672
    meta = parse_behav_meta(_write_meta(tmp_path / "m.txt", stored, PORTRAIT, crop=crop))
    frame = maze_frame_from_meta(meta, sheet_orientation_deg=90.0)
    assert frame["video_turned"] is True and frame["roi_source"] == ROI_FROM_RAW
    assert frame["remaining_turn_deg"] == 0.0 and frame["rotation_deg"] == pytest.approx(0.0)
    # (x, y) -> (y, 672 - x): x 124..554 -> y 118..548; y 120..709 -> x 120..709
    np.testing.assert_array_equal(
        frame["maze_corners_px"], [(120, 118), (709, 118), (709, 548), (120, 548)]
    )
    cx, cy = 1280 / 2 - 269, 1024 / 2 - 98
    assert frame["camera_center_px"] == (cy, 672 - cx)
    # the outline lies inside the turned video and along its long side
    w, h = roi_sides(frame["maze_corners_px"])
    assert w > h and frame["maze_corners_px"][:, 1].max() < 672
    assert frame["maze_rotation_deg"] == pytest.approx(0.0)


def test_turned_session_with_placeholder_raw_outline_falls_back_to_the_stored_one(tmp_path):
    # as in one session: _raw holds a 4 x 4 px box, the stored corners have x and y exchanged
    placeholder = [(509.0, 147.0), (513.0, 147.0), (513.0, 151.0), (509.0, 151.0)]
    stored = [(124.0, 120.0), (124.0, 547.0), (711.0, 547.0), (711.0, 120.0)]
    crop = (270, 99, 640, 832)
    meta = parse_behav_meta(_write_meta(tmp_path / "m.txt", stored, placeholder, crop=crop))
    frame = maze_frame_from_meta(meta, 90.0)
    assert frame["roi_source"] == ROI_FROM_STORED_UNSWAPPED and frame["video_turned"] is True
    # exchanged back: x 120..547, y 124..711; turned: x 124..711, y 93..520
    np.testing.assert_array_equal(
        frame["maze_corners_px"], [(124, 93), (711, 93), (711, 520), (124, 520)]
    )
    # stored corners that are not exchanged are turned as they are
    meta = parse_behav_meta(_write_meta(tmp_path / "n.txt", PORTRAIT, placeholder, crop=crop))
    frame = maze_frame_from_meta(meta, 90.0)
    assert frame["roi_source"] == ROI_FROM_STORED
    np.testing.assert_array_equal(
        frame["maze_corners_px"], [(120, 86), (709, 86), (709, 516), (120, 516)]
    )


def test_missing_raw_fields_or_crop_size_use_the_stored_outline(tmp_path):
    meta = parse_behav_meta(_write_meta(tmp_path / "m.txt", LANDSCAPE, None))
    frame = maze_frame_from_meta(meta)
    assert frame["roi_source"] == ROI_FROM_STORED
    np.testing.assert_array_equal(frame["maze_corners_px"], LANDSCAPE)
    meta = parse_behav_meta(
        _write_meta(tmp_path / "n.txt", LANDSCAPE[::-1], None, crop=(63, 249, None, None))
    )
    frame = maze_frame_from_meta(meta)
    assert frame["video_turned"] is False
    np.testing.assert_array_equal(frame["maze_corners_px"], LANDSCAPE)


def test_no_usable_outline_raises(tmp_path):
    tiny = [(1.0, 1.0), (5.0, 1.0), (5.0, 5.0), (1.0, 5.0)]
    meta = parse_behav_meta(_write_meta(tmp_path / "m.txt", tiny, tiny))
    with pytest.raises(ValueError, match="no usable maze outline"):
        maze_frame_from_meta(meta)


@given(
    x0=st.floats(0, 300),
    y0=st.floats(0, 300),
    w=st.floats(150, 900),
    h=st.floats(150, 900),
    tilt=st.floats(-20, 20),
    start=st.integers(0, 3),
    reverse=st.booleans(),
)
@settings(max_examples=80, deadline=None)
def test_order_corners_properties(x0, y0, w, h, tilt, start, reverse):
    rad = np.deg2rad(tilt)
    rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
    rect = np.array([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]) @ rot.T + (x0, y0)
    shuffled = np.roll(rect, start, axis=0)
    if reverse:
        shuffled = shuffled[::-1]
    out = order_corners(shuffled)
    # the same four corners, in the order top-left, top-right, bottom-right, bottom-left
    np.testing.assert_allclose(out, rect, atol=1e-9)
    # the top edge points right and the left edge points down
    assert out[1, 0] > out[0, 0] and out[3, 1] > out[0, 1]
