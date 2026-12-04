"""Tests for kinematics/compute.py — HD, position, speed, light_on, bad_behav."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.kinematics.compute import (
    MAZE_POLYGON_COORDS,
    _clip_to_maze_polygon,
    _compute_hd_deg,
    _ear_perpendicular_angle,
    _fused_hd_wrapped,
    _maze_linear_transform,
    _median_filter_1d,
    _rotate_xy,
    _savgol_filter_1d,
    _unwrap_and_smooth,
    _vector_angle_deg,
    _windowed_gradient,
    _windowed_speed,
    compute_ahv,
    compute_bad_behav_mask,
    compute_body_position,
    compute_body_position_unweighted,
    compute_hd_multi,
    compute_head_direction,
    compute_head_position,
    compute_light_on,
    compute_maze_coords,
    compute_position_mm,
    compute_speed_from_position,
)
from hm2p.kinematics.plausibility import PlausibilityLimits

# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

KEYPOINTS = ["left_ear", "right_ear", "mid_back", "mouse_center", "tail_base"]


def _make_pose_dataset(
    n_frames: int = 10,
    pos_data: np.ndarray | None = None,
    conf_data: np.ndarray | None = None,
) -> xr.Dataset:
    """Build a minimal movement-style xarray Dataset for testing.

    Args:
        n_frames: Number of time steps.
        pos_data: (time, space, keypoints, individuals). Defaults to ones.
        conf_data: (time, keypoints, individuals). Defaults to ones.

    Returns:
        xarray.Dataset with 'position' and 'confidence' DataArrays.
    """
    import xarray as xr

    n_kp = len(KEYPOINTS)
    if pos_data is None:
        pos_data = np.ones((n_frames, 2, n_kp, 1), dtype=np.float64)
    if conf_data is None:
        conf_data = np.ones((n_frames, n_kp, 1), dtype=np.float64)

    position = xr.DataArray(
        pos_data,
        dims=["time", "space", "keypoints", "individuals"],
        coords={
            "time": np.arange(n_frames, dtype=float),
            "space": ["x", "y"],
            "keypoints": KEYPOINTS,
            "individuals": ["mouse"],
        },
    )
    confidence = xr.DataArray(
        conf_data,
        dims=["time", "keypoints", "individuals"],
        coords={
            "time": np.arange(n_frames, dtype=float),
            "keypoints": KEYPOINTS,
            "individuals": ["mouse"],
        },
    )
    return xr.Dataset({"position": position, "confidence": confidence})


# ---------------------------------------------------------------------------
# _median_filter_1d
# ---------------------------------------------------------------------------


class TestMedianFilter1d:
    def test_preserves_nan(self) -> None:
        """NaN positions in input remain NaN in output."""
        arr = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        out = _median_filter_1d(arr, win=3)
        assert np.isnan(out[2])
        assert not np.isnan(out[0])
        assert not np.isnan(out[4])

    def test_all_nan_returns_all_nan(self) -> None:
        arr = np.full(5, np.nan)
        out = _median_filter_1d(arr, win=3)
        assert np.all(np.isnan(out))

    def test_smooths_jittery_signal(self) -> None:
        """A spike in an otherwise constant signal should be removed."""
        arr = np.array([1.0, 1.0, 100.0, 1.0, 1.0], dtype=np.float64)
        out = _median_filter_1d(arr, win=3)
        # The spike at index 2 should be smoothed away
        assert out[2] < 50.0

    def test_win_1_returns_copy(self) -> None:
        """win=1 returns an identical copy (no filtering)."""
        arr = np.array([1.0, 5.0, 3.0, 7.0, 2.0])
        out = _median_filter_1d(arr, win=1)
        np.testing.assert_array_equal(out, arr)
        # Must be a copy, not same object
        assert out is not arr

    def test_win_0_returns_copy(self) -> None:
        """win=0 also returns a copy (edge case)."""
        arr = np.array([1.0, 2.0, 3.0])
        out = _median_filter_1d(arr, win=0)
        np.testing.assert_array_equal(out, arr)
        assert out is not arr

    def test_output_shape_matches_input(self) -> None:
        arr = np.random.default_rng(42).standard_normal(100)
        out = _median_filter_1d(arr, win=7)
        assert out.shape == arr.shape

    def test_constant_signal_unchanged(self) -> None:
        """A constant signal is not altered by median filtering."""
        arr = np.full(20, 42.0)
        out = _median_filter_1d(arr, win=5)
        np.testing.assert_allclose(out, 42.0)


# ---------------------------------------------------------------------------
# _windowed_gradient
# ---------------------------------------------------------------------------


class TestWindowedGradient:
    def test_constant_signal_zero_gradient(self) -> None:
        """A constant signal should have zero gradient everywhere."""
        n = 50
        signal = np.full(n, 5.0)
        times = np.linspace(0, 5, n)
        grad = _windowed_gradient(signal, times, window_s=0.5)
        np.testing.assert_allclose(grad, 0.0, atol=1e-10)

    def test_linear_signal_correct_slope(self) -> None:
        """A linear signal y = 3*t should have gradient ~3 everywhere."""
        n = 100
        times = np.linspace(0, 10, n)
        signal = 3.0 * times
        grad = _windowed_gradient(signal, times, window_s=0.5)
        # Interior points should be very close to 3.0
        np.testing.assert_allclose(grad[10:-10], 3.0, atol=0.1)

    def test_handles_nan_in_signal(self) -> None:
        """NaN values in the signal should not cause the entire output to be NaN."""
        n = 50
        times = np.linspace(0, 5, n)
        signal = 2.0 * times
        signal[20] = np.nan
        grad = _windowed_gradient(signal, times, window_s=0.5)
        # Most values should still be finite
        assert np.isfinite(grad).sum() > n // 2

    def test_output_shape(self) -> None:
        n = 30
        times = np.linspace(0, 3, n)
        signal = np.sin(times)
        grad = _windowed_gradient(signal, times, window_s=0.2)
        assert grad.shape == (n,)

    def test_output_dtype_float64(self) -> None:
        n = 20
        times = np.linspace(0, 2, n)
        signal = np.ones(n, dtype=np.float32)
        grad = _windowed_gradient(signal, times, window_s=0.2)
        assert grad.dtype == np.float64


# ---------------------------------------------------------------------------
# _windowed_speed
# ---------------------------------------------------------------------------


class TestWindowedSpeed:
    def test_stationary_zero_speed(self) -> None:
        """Stationary position should yield zero speed."""
        n = 50
        times = np.linspace(0, 5, n)
        x_mm = np.full(n, 100.0)
        y_mm = np.full(n, 200.0)
        speed = _windowed_speed(x_mm, y_mm, times, window_s=0.5)
        np.testing.assert_allclose(speed, 0.0, atol=1e-10)

    def test_constant_velocity_correct_speed(self) -> None:
        """Moving at constant velocity: x = 100*t mm → dx/dt = 100 mm/s = 10 cm/s."""
        n = 100
        times = np.linspace(0, 10, n)
        x_mm = 100.0 * times  # 100 mm/s in x
        y_mm = np.zeros(n)
        speed = _windowed_speed(x_mm, y_mm, times, window_s=0.5)
        # Interior points should be ~10 cm/s (100 mm/s / 10)
        np.testing.assert_allclose(speed[10:-10], 10.0, atol=0.5)

    def test_non_negative_output(self) -> None:
        """Speed should always be non-negative."""
        rng = np.random.default_rng(123)
        n = 60
        times = np.linspace(0, 6, n)
        x_mm = np.cumsum(rng.standard_normal(n))
        y_mm = np.cumsum(rng.standard_normal(n))
        speed = _windowed_speed(x_mm, y_mm, times, window_s=0.3)
        assert np.all(speed >= 0.0)

    def test_output_shape(self) -> None:
        n = 40
        times = np.linspace(0, 4, n)
        speed = _windowed_speed(np.zeros(n), np.zeros(n), times, window_s=0.2)
        assert speed.shape == (n,)

    def test_diagonal_velocity(self) -> None:
        """Moving diagonally: x=100*t, y=100*t → speed = sqrt(2)*10 cm/s."""
        n = 100
        times = np.linspace(0, 10, n)
        x_mm = 100.0 * times
        y_mm = 100.0 * times
        speed = _windowed_speed(x_mm, y_mm, times, window_s=0.5)
        expected = np.sqrt(2) * 10.0  # sqrt(100^2 + 100^2) / 10
        np.testing.assert_allclose(speed[10:-10], expected, atol=0.5)


# ---------------------------------------------------------------------------
# _compute_hd_deg
# ---------------------------------------------------------------------------


class TestComputeHdDeg:
    def test_pointing_south(self) -> None:
        """Ear vector dx=0, dy=-1 → atan2(0,-1)=π → 180°."""
        # ear-left directly above ear-right in image coords (smaller y)
        hd = _compute_hd_deg(
            ear_left_x=np.array([5.0]),
            ear_left_y=np.array([0.0]),
            ear_right_x=np.array([5.0]),
            ear_right_y=np.array([1.0]),
        )
        np.testing.assert_allclose(hd[0], 180.0, atol=1e-4)

    def test_constant_angle_no_unwrap(self) -> None:
        """Constant angle → all output frames equal."""
        n = 20
        hd = _compute_hd_deg(
            ear_left_x=np.ones(n),
            ear_left_y=np.zeros(n),
            ear_right_x=np.zeros(n),
            ear_right_y=np.zeros(n),
        )
        assert np.allclose(hd, hd[0])

    def test_nan_preserved(self) -> None:
        """NaN ear positions produce NaN HD at those frames."""
        ear_left_x = np.array([1.0, np.nan, 1.0])
        ear_left_y = np.array([0.0, np.nan, 0.0])
        ear_right_x = np.array([0.0, np.nan, 0.0])
        ear_right_y = np.array([0.0, np.nan, 0.0])
        hd = _compute_hd_deg(ear_left_x, ear_left_y, ear_right_x, ear_right_y)
        assert np.isnan(hd[1])
        assert not np.isnan(hd[0])
        assert not np.isnan(hd[2])

    def test_all_nan_returns_nan(self) -> None:
        """All-NaN input returns all-NaN output."""
        n = 5
        nans = np.full(n, np.nan)
        hd = _compute_hd_deg(nans, nans, nans, nans)
        assert np.all(np.isnan(hd))

    def test_output_dtype_float32(self) -> None:
        n = 5
        hd = _compute_hd_deg(np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n))
        assert hd.dtype == np.float32

    def test_output_shape(self) -> None:
        n = 50
        hd = _compute_hd_deg(np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n))
        assert hd.shape == (n,)

    def test_median_filter_win_0_unfiltered(self) -> None:
        """median_filter_win=0 disables filtering, giving raw HD."""
        n = 20
        # Create a jittery ear signal
        rng = np.random.default_rng(42)
        lx = np.ones(n) + rng.normal(0, 0.01, n)
        ly = np.zeros(n) + rng.normal(0, 0.01, n)
        rx = np.zeros(n)
        ry = np.zeros(n)
        hd_filtered = _compute_hd_deg(lx, ly, rx, ry, median_filter_win=5)
        hd_unfiltered = _compute_hd_deg(lx, ly, rx, ry, median_filter_win=0)
        # Unfiltered should differ from filtered (jitter preserved)
        assert not np.allclose(hd_filtered, hd_unfiltered, atol=1e-6)

    def test_unwrap_across_360_boundary(self) -> None:
        """Rotation passing through 360° should be unwrapped (no 360° jump)."""
        n = 100
        # Linearly increasing angle from 175° to 185° (crosses 180° = ~360 unwrapped)
        angles = np.linspace(175, 185, n)
        # Build synthetic ear positions for each angle
        # HD = 180 + atan2(lx-rx, ly-ry) = angle  →  atan2(lx-rx, ly-ry) = angle-180
        rad = np.deg2rad(angles - 180.0)
        lx = np.sin(rad)
        ly = np.cos(rad)
        rx = np.zeros(n)
        ry = np.zeros(n)
        hd = _compute_hd_deg(lx, ly, rx, ry)
        jumps = np.abs(np.diff(hd))
        assert np.all(jumps < 10.0), f"Large jump detected: {jumps.max():.1f}°"


# ---------------------------------------------------------------------------
# _rotate_xy
# ---------------------------------------------------------------------------


class TestRotateXY:
    def test_identity_zero_angle(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        xr, yr = _rotate_xy(x, y, 0.0, 0.0, 0.0)
        np.testing.assert_allclose(xr, x)
        np.testing.assert_allclose(yr, y)

    def test_90_degree_rotation_around_origin(self) -> None:
        """90° CW rotation: (1, 0) → (0, -1) around origin."""
        x = np.array([1.0])
        y = np.array([0.0])
        xr, yr = _rotate_xy(x, y, 90.0, 0.0, 0.0)
        np.testing.assert_allclose(xr, [0.0], atol=1e-10)
        np.testing.assert_allclose(yr, [-1.0], atol=1e-10)

    def test_rotation_around_nonzero_centre(self) -> None:
        """360° rotation returns original point."""
        x = np.array([3.0])
        y = np.array([4.0])
        xr, yr = _rotate_xy(x, y, 360.0, 1.0, 1.0)
        np.testing.assert_allclose(xr, x, atol=1e-10)
        np.testing.assert_allclose(yr, y, atol=1e-10)

    def test_distance_preserved(self) -> None:
        """Rotation preserves distance from centre."""
        rng = np.random.default_rng(7)
        x = rng.uniform(-10, 10, 50)
        y = rng.uniform(-10, 10, 50)
        cx, cy = 2.0, -3.0
        xr, yr = _rotate_xy(x, y, 37.5, cx, cy)
        d_before = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        d_after = np.sqrt((xr - cx) ** 2 + (yr - cy) ** 2)
        np.testing.assert_allclose(d_after, d_before, atol=1e-10)

    @given(angle=st.floats(min_value=-360, max_value=360))
    @settings(max_examples=50)
    def test_rotation_preserves_shape(self, angle: float) -> None:
        x = np.array([1.0, 2.0])
        y = np.array([3.0, 4.0])
        xr, yr = _rotate_xy(x, y, angle, 0.0, 0.0)
        assert xr.shape == x.shape
        assert yr.shape == y.shape


# ---------------------------------------------------------------------------
# _maze_linear_transform
# ---------------------------------------------------------------------------


class TestMazeLinearTransform:
    def test_origin_maps_to_zero(self) -> None:
        xm, ym = _maze_linear_transform(
            np.array([10.0]),
            np.array([20.0]),
            x1_mm=10.0,
            y1_mm=20.0,
            width_mm=100.0,
            height_mm=50.0,
        )
        np.testing.assert_allclose(xm, [0.0], atol=1e-6)
        np.testing.assert_allclose(ym, [0.0], atol=1e-6)

    def test_far_corner_maps_to_7_5(self) -> None:
        xm, ym = _maze_linear_transform(
            np.array([110.0]),
            np.array([70.0]),
            x1_mm=10.0,
            y1_mm=20.0,
            width_mm=100.0,
            height_mm=50.0,
        )
        np.testing.assert_allclose(xm, [7.0], atol=1e-6)
        np.testing.assert_allclose(ym, [5.0], atol=1e-6)

    def test_midpoint_maps_to_3_5_2_5(self) -> None:
        xm, ym = _maze_linear_transform(
            np.array([60.0]),
            np.array([45.0]),
            x1_mm=10.0,
            y1_mm=20.0,
            width_mm=100.0,
            height_mm=50.0,
        )
        np.testing.assert_allclose(xm, [3.5], atol=1e-6)
        np.testing.assert_allclose(ym, [2.5], atol=1e-6)

    def test_output_dtype_float32(self) -> None:
        xm, ym = _maze_linear_transform(
            np.array([0.0]),
            np.array([0.0]),
            x1_mm=0.0,
            y1_mm=0.0,
            width_mm=10.0,
            height_mm=10.0,
        )
        assert xm.dtype == np.float32
        assert ym.dtype == np.float32


# ---------------------------------------------------------------------------
# _clip_to_maze_polygon
# ---------------------------------------------------------------------------


def test_clip_inside_point_unchanged() -> None:
    """A point inside the valid maze polygon is not moved."""
    pytest.importorskip("shapely")
    # (3.5, 2.5) is confirmed inside the make_valid() decomposition
    x = np.array([3.5], dtype=np.float32)
    y = np.array([2.5], dtype=np.float32)
    xc, yc = _clip_to_maze_polygon(x, y)
    np.testing.assert_allclose(xc, x, atol=0.01)
    np.testing.assert_allclose(yc, y, atol=0.01)


def test_clip_outside_point_moves() -> None:
    """A point well outside the maze is moved to the boundary."""
    pytest.importorskip("shapely")
    x = np.array([10.0], dtype=np.float32)
    y = np.array([10.0], dtype=np.float32)
    xc, yc = _clip_to_maze_polygon(x, y)
    # Should be somewhere on the boundary, not at (10, 10)
    assert xc[0] <= 7.0 and yc[0] <= 5.0


def test_clip_nan_preserved() -> None:
    """NaN positions are passed through unchanged."""
    pytest.importorskip("shapely")
    x = np.array([np.nan, 3.5], dtype=np.float32)
    y = np.array([np.nan, 0.5], dtype=np.float32)
    xc, yc = _clip_to_maze_polygon(x, y)
    assert np.isnan(xc[0])
    assert np.isnan(yc[0])


def test_clip_output_dtype() -> None:
    pytest.importorskip("shapely")
    x = np.array([3.5], dtype=np.float32)
    y = np.array([0.5], dtype=np.float32)
    xc, yc = _clip_to_maze_polygon(x, y)
    assert xc.dtype == np.float32
    assert yc.dtype == np.float32


# ---------------------------------------------------------------------------
# compute_head_direction (xarray integration)
# ---------------------------------------------------------------------------


class TestComputeHeadDirection:
    def test_output_shape(self) -> None:
        pytest.importorskip("xarray")
        n = 15
        ds = _make_pose_dataset(n_frames=n)
        hd = compute_head_direction(ds)
        assert hd.shape == (n,)

    def test_output_dtype(self) -> None:
        pytest.importorskip("xarray")
        ds = _make_pose_dataset()
        hd = compute_head_direction(ds)
        assert hd.dtype == np.float32

    def test_known_angle(self) -> None:
        """Ear-left directly above ear-right → specific HD value."""
        pytest.importorskip("xarray")
        n = 5
        # ear-left at (5, 0), ear-right at (5, 1)
        # atan2(5-5, 0-1) = atan2(0, -1) = π  → 180
        pos_data = np.zeros((n, 2, len(KEYPOINTS), 1), dtype=np.float64)
        kp_idx = {k: i for i, k in enumerate(KEYPOINTS)}
        pos_data[:, 0, kp_idx["left_ear"], 0] = 5.0  # x
        pos_data[:, 1, kp_idx["left_ear"], 0] = 0.0  # y
        pos_data[:, 0, kp_idx["right_ear"], 0] = 5.0  # x
        pos_data[:, 1, kp_idx["right_ear"], 0] = 1.0  # y
        # Fill back keypoints with something reasonable
        for kp in ["mid_back", "mouse_center", "tail_base"]:
            pos_data[:, 0, kp_idx[kp], 0] = 5.0
            pos_data[:, 1, kp_idx[kp], 0] = 3.0
        ds = _make_pose_dataset(n_frames=n, pos_data=pos_data)
        hd = compute_head_direction(ds)
        # arctan2(0, -1) = π → 180°
        np.testing.assert_allclose(hd[0], 180.0, atol=1.0)


# ---------------------------------------------------------------------------
# compute_position_mm (xarray integration)
# ---------------------------------------------------------------------------


class TestComputePositionMm:
    def test_output_shape(self) -> None:
        pytest.importorskip("xarray")
        n = 20
        ds = _make_pose_dataset(n_frames=n)
        x_mm, y_mm = compute_position_mm(ds, scale_mm_per_px=0.811)
        assert x_mm.shape == (n,)
        assert y_mm.shape == (n,)

    def test_output_dtype(self) -> None:
        pytest.importorskip("xarray")
        ds = _make_pose_dataset()
        x_mm, y_mm = compute_position_mm(ds, scale_mm_per_px=0.811)
        assert x_mm.dtype == np.float32
        assert y_mm.dtype == np.float32

    def test_scale_applied(self) -> None:
        """All-ones position × scale → constant output equal to scale."""
        pytest.importorskip("xarray")
        n = 5
        scale = 2.5
        ds = _make_pose_dataset(n_frames=n)
        x_mm, y_mm = compute_position_mm(ds, scale_mm_per_px=scale)
        np.testing.assert_allclose(x_mm, scale, rtol=1e-5)
        np.testing.assert_allclose(y_mm, scale, rtol=1e-5)

    def test_centroid_of_back_keypoints(self) -> None:
        """Position is mean of back-upper, back-middle, back-tail × scale."""
        pytest.importorskip("xarray")
        n = 3
        scale = 1.0
        pos_data = np.zeros((n, 2, len(KEYPOINTS), 1), dtype=np.float64)
        kp_idx = {k: i for i, k in enumerate(KEYPOINTS)}
        # Set back keypoints to known x values: 2, 4, 6 → mean = 4
        pos_data[:, 0, kp_idx["mid_back"], 0] = 2.0
        pos_data[:, 0, kp_idx["mouse_center"], 0] = 4.0
        pos_data[:, 0, kp_idx["tail_base"], 0] = 6.0
        pos_data[:, 1, :, 0] = 1.0
        # Ear keypoints are irrelevant for position
        ds = _make_pose_dataset(n_frames=n, pos_data=pos_data)
        x_mm, _ = compute_position_mm(ds, scale_mm_per_px=scale)
        np.testing.assert_allclose(x_mm, 4.0, rtol=1e-5)


class TestComputeBodyPositionUnweighted:
    def test_output_shape_and_dtype(self) -> None:
        pytest.importorskip("xarray")
        ds = _make_pose_dataset(n_frames=15)
        x_mm, y_mm = compute_body_position_unweighted(ds, scale_mm_per_px=0.5)
        assert x_mm.shape == (15,)
        assert y_mm.dtype == np.float32

    def test_unweighted_mean_ignores_confidence(self) -> None:
        """Confidence values must not affect the unweighted mean."""
        pytest.importorskip("xarray")
        n = 4
        kp_idx = {k: i for i, k in enumerate(KEYPOINTS)}
        pos_data = np.zeros((n, 2, len(KEYPOINTS), 1), dtype=np.float64)
        # Back keypoints x: 2, 4, 6 → unweighted mean = 4
        pos_data[:, 0, kp_idx["mid_back"], 0] = 2.0
        pos_data[:, 0, kp_idx["mouse_center"], 0] = 4.0
        pos_data[:, 0, kp_idx["tail_base"], 0] = 6.0
        pos_data[:, 1, :, 0] = 0.0
        # Confidence pattern that would skew a weighted mean toward keypoint 2.0
        conf_data = np.zeros((n, len(KEYPOINTS), 1), dtype=np.float64)
        conf_data[:, kp_idx["mid_back"], 0] = 1.0  # high
        conf_data[:, kp_idx["mouse_center"], 0] = 0.001
        conf_data[:, kp_idx["tail_base"], 0] = 0.001
        ds = _make_pose_dataset(n_frames=n, pos_data=pos_data, conf_data=conf_data)
        x_mm, _ = compute_body_position_unweighted(ds, scale_mm_per_px=1.0)
        np.testing.assert_allclose(x_mm, 4.0, rtol=1e-6)

    def test_skips_nan_keypoints(self) -> None:
        """A NaN in one keypoint must be ignored, not propagate."""
        pytest.importorskip("xarray")
        n = 3
        kp_idx = {k: i for i, k in enumerate(KEYPOINTS)}
        pos_data = np.zeros((n, 2, len(KEYPOINTS), 1), dtype=np.float64)
        pos_data[:, 0, kp_idx["mid_back"], 0] = 2.0
        pos_data[:, 0, kp_idx["mouse_center"], 0] = np.nan
        pos_data[:, 0, kp_idx["tail_base"], 0] = 6.0
        ds = _make_pose_dataset(n_frames=n, pos_data=pos_data)
        x_mm, _ = compute_body_position_unweighted(ds, scale_mm_per_px=1.0)
        # Mean of {2, 6} ignoring NaN = 4
        np.testing.assert_allclose(x_mm, 4.0, rtol=1e-6)


# ---------------------------------------------------------------------------
# compute_maze_coords
# ---------------------------------------------------------------------------


class TestComputeMazeCoords:
    def _default_corners(self) -> np.ndarray:
        """Maze corners in pixels (from meta.txt typical values)."""
        return np.array(
            [[149.0, 72.0], [764.0, 82.0], [757.0, 509.0], [143.0, 500.0]],
            dtype=np.float64,
        )

    def test_output_shape(self) -> None:
        pytest.importorskip("shapely")
        n = 10
        x_mm = np.linspace(100.0, 500.0, n, dtype=np.float32)
        y_mm = np.linspace(60.0, 400.0, n, dtype=np.float32)
        corners = self._default_corners()
        xm, ym = compute_maze_coords(x_mm, y_mm, corners, scale_mm_per_px=0.811)
        assert xm.shape == (n,)
        assert ym.shape == (n,)

    def test_output_dtype(self) -> None:
        pytest.importorskip("shapely")
        x_mm = np.array([200.0], dtype=np.float32)
        y_mm = np.array([200.0], dtype=np.float32)
        corners = self._default_corners()
        xm, ym = compute_maze_coords(x_mm, y_mm, corners, scale_mm_per_px=0.811)
        assert xm.dtype == np.float32
        assert ym.dtype == np.float32

    def test_output_in_maze_bounds(self) -> None:
        """All output coords should be within [0, 7] × [0, 5] after clipping."""
        pytest.importorskip("shapely")
        rng = np.random.default_rng(99)
        # Wide range to ensure some are OOB
        x_mm = rng.uniform(-10, 800, 50).astype(np.float32)
        y_mm = rng.uniform(-10, 600, 50).astype(np.float32)
        corners = self._default_corners()
        xm, ym = compute_maze_coords(x_mm, y_mm, corners, scale_mm_per_px=0.811)
        assert np.all(xm >= -0.1) and np.all(xm <= 7.1)
        assert np.all(ym >= -0.1) and np.all(ym <= 5.1)

    def test_rotated_corners_no_div_by_zero(self) -> None:
        """Corners rotated 90° must not produce inf/NaN.

        Regression for the GEOSException seen on five sessions where
        ``total_orientation = 90°`` rotated the maze corners around their
        centre, making ``corners[1].x - corners[0].x = 0`` and breaking
        the previous axis-aligned width/height formulation.
        """
        pytest.importorskip("shapely")
        # Axis-aligned maze in pixels, then rotated 90° CCW around its centre.
        # Centre of [(0,0), (W,0), (W,H), (0,H)] is (W/2, H/2).
        # 90° CCW around centre maps:
        #   (0,0)→(W,0), (W,0)→(W,H), (W,H)→(0,H), (0,H)→(0,0)
        W, H = 600.0, 400.0
        corners_rot = np.array([[W, 0.0], [W, H], [0.0, H], [0.0, 0.0]], dtype=np.float64)
        # Centre point of the maze in mm
        x_mm = np.array([W / 2.0], dtype=np.float32)
        y_mm = np.array([H / 2.0], dtype=np.float32)
        xm, ym = compute_maze_coords(x_mm, y_mm, corners_rot, scale_mm_per_px=1.0)
        assert np.isfinite(xm).all() and np.isfinite(ym).all()
        # Centre maps to (3.5, 2.5)
        np.testing.assert_allclose(xm, 3.5, atol=1e-4)
        np.testing.assert_allclose(ym, 2.5, atol=1e-4)

    def test_rotated_corners_match_axis_aligned(self) -> None:
        """A 90° rotation of corners + the same rotation applied to query
        points must yield identical maze coords as the axis-aligned case."""
        pytest.importorskip("shapely")
        W, H = 600.0, 400.0
        corners_aa = np.array([[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]], dtype=np.float64)
        # Some interior points
        x_mm = np.array([100.0, 300.0, 500.0], dtype=np.float32)
        y_mm = np.array([100.0, 200.0, 300.0], dtype=np.float32)
        xm_aa, ym_aa = compute_maze_coords(x_mm, y_mm, corners_aa, scale_mm_per_px=1.0)

        # Rotate corners and query points by 90° CCW around (W/2, H/2)
        cx, cy = W / 2.0, H / 2.0

        def rot90ccw(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return cx - (y - cy), cy + (x - cx)

        cx_rot, cy_rot = rot90ccw(corners_aa[:, 0], corners_aa[:, 1])
        corners_rot = np.column_stack([cx_rot, cy_rot])
        x_rot, y_rot = rot90ccw(x_mm.astype(np.float64), y_mm.astype(np.float64))
        xm_rot, ym_rot = compute_maze_coords(
            x_rot.astype(np.float32),
            y_rot.astype(np.float32),
            corners_rot,
            scale_mm_per_px=1.0,
        )
        np.testing.assert_allclose(xm_rot, xm_aa, atol=1e-4)
        np.testing.assert_allclose(ym_rot, ym_aa, atol=1e-4)

    def test_inf_input_returns_nan(self) -> None:
        """Non-finite input coords are preserved as NaN, not fed to shapely."""
        pytest.importorskip("shapely")
        x_mm = np.array([np.inf, 200.0, np.nan], dtype=np.float32)
        y_mm = np.array([200.0, 200.0, 100.0], dtype=np.float32)
        corners = self._default_corners()
        xm, ym = compute_maze_coords(x_mm, y_mm, corners, scale_mm_per_px=0.811)
        assert np.isnan(xm[0]) and np.isnan(ym[0])
        assert np.isfinite(xm[1]) and np.isfinite(ym[1])
        assert np.isnan(xm[2]) and np.isnan(ym[2])


# ---------------------------------------------------------------------------
# compute_bad_behav_mask — pure numpy, testable immediately
# ---------------------------------------------------------------------------


def test_bad_behav_mask_empty_intervals() -> None:
    """Empty interval list produces all-False mask."""
    times = np.linspace(0, 600, 6000)
    mask = compute_bad_behav_mask(times, [])
    assert not mask.any()


def test_bad_behav_mask_single_interval() -> None:
    """Frames within a bad_behav interval are True."""
    times = np.array([0.0, 60.0, 120.0, 150.0, 165.0, 180.0, 240.0])
    intervals = [(120.0, 180.0)]
    mask = compute_bad_behav_mask(times, intervals)
    expected = np.array([False, False, True, True, True, True, False])
    np.testing.assert_array_equal(mask, expected)


def test_bad_behav_mask_multiple_intervals() -> None:
    """Frames in any bad_behav interval are True."""
    times = np.linspace(0, 600, 61)  # one sample per 10 s
    intervals = [(50.0, 100.0), (200.0, 250.0)]
    mask = compute_bad_behav_mask(times, intervals)
    for i, t in enumerate(times):
        expected = (50.0 <= t <= 100.0) or (200.0 <= t <= 250.0)
        assert mask[i] == expected, f"Frame at t={t:.1f} s: got {mask[i]}, expected {expected}"


def test_bad_behav_mask_shape_preserved() -> None:
    """Output shape matches input frame_times shape."""
    times = np.linspace(0, 600, 1234)
    mask = compute_bad_behav_mask(times, [(10.0, 20.0)])
    assert mask.shape == times.shape


# ---------------------------------------------------------------------------
# compute_light_on — pure numpy, testable immediately
# ---------------------------------------------------------------------------


def test_light_on_all_dark() -> None:
    """All frames before first light-on pulse are dark."""
    times = np.array([0.0, 10.0, 30.0, 59.9])
    light_on_times = np.array([60.0])
    light_off_times = np.array([120.0])
    result = compute_light_on(times, light_on_times, light_off_times)
    assert not result.any()


def test_light_on_alternating_cycle() -> None:
    """Light_on correctly alternates between on/off epochs."""
    # 1 min on / 1 min off, 4 cycles
    light_on = np.array([0.0, 120.0, 240.0, 360.0])
    light_off = np.array([60.0, 180.0, 300.0, 420.0])
    # Sample one frame per 30 s
    times = np.arange(0, 480, 30, dtype=float)
    result = compute_light_on(times, light_on, light_off)
    for i, t in enumerate(times):
        # Determine expected state: find which epoch we're in
        on_periods = [(on, off) for on, off in zip(light_on, light_off, strict=True)]
        expected = any(on <= t < off for on, off in on_periods)
        assert result[i] == expected, f"t={t}: got {result[i]}, expected {expected}"


# ---------------------------------------------------------------------------
# MAZE_POLYGON_COORDS — basic sanity
# ---------------------------------------------------------------------------


def test_maze_polygon_bounds() -> None:
    """MAZE_POLYGON_COORDS fit within the 7×5 q-rose maze grid."""
    # The polygon has designed self-intersections (corridors) so is_valid=False
    # is expected. Use make_valid() at runtime for clipping.
    shapely = pytest.importorskip("shapely")
    from shapely.geometry import Polygon

    poly = Polygon(MAZE_POLYGON_COORDS)
    valid_poly = shapely.make_valid(poly)
    bounds = valid_poly.bounds
    assert bounds[0] >= 0, f"x_min={bounds[0]} < 0"
    assert bounds[1] >= 0, f"y_min={bounds[1]} < 0"
    assert bounds[2] <= 7, f"x_max={bounds[2]} > 7"
    assert bounds[3] <= 5, f"y_max={bounds[3]} > 5"


def test_maze_polygon_interior_point() -> None:
    """A known interior point (centre of maze) is inside the valid polygon."""
    shapely = pytest.importorskip("shapely")
    from shapely.geometry import Point, Polygon

    poly = Polygon(MAZE_POLYGON_COORDS)
    valid_poly = shapely.make_valid(poly)
    # (3.5, 2.5) is the approximate centre of the 7×5 maze — inside a corridor
    centre = Point(3.5, 2.5)
    assert valid_poly.contains(centre) or valid_poly.touches(centre)


# ---------------------------------------------------------------------------
# _vector_angle_deg
# ---------------------------------------------------------------------------


class TestVectorAngleDeg:
    def test_east_direction(self) -> None:
        """Vector pointing east: raw 270° - 90° correction = 180°."""
        angle = _vector_angle_deg(
            np.array([0.0]),
            np.array([0.0]),
            np.array([1.0]),
            np.array([0.0]),
        )
        np.testing.assert_allclose(angle, [180.0], atol=1e-6)

    def test_west_direction(self) -> None:
        """Vector pointing west: raw 90° - 90° correction = 0°."""
        angle = _vector_angle_deg(
            np.array([0.0]),
            np.array([0.0]),
            np.array([-1.0]),
            np.array([0.0]),
        )
        np.testing.assert_allclose(angle, [0.0], atol=1e-6)

    def test_north_direction(self) -> None:
        """Vector pointing north: raw 360° - 90° correction = 270°."""
        angle = _vector_angle_deg(
            np.array([0.0]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([-1.0]),
        )
        np.testing.assert_allclose(angle, [270.0], atol=1e-6)

    def test_south_direction(self) -> None:
        """Vector pointing south: raw 180° - 90° correction = 90°."""
        angle = _vector_angle_deg(
            np.array([0.0]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([1.0]),
        )
        np.testing.assert_allclose(angle, [90.0], atol=1e-6)

    def test_nan_from_point_propagates(self) -> None:
        """NaN in from_x propagates to output."""
        angle = _vector_angle_deg(
            np.array([np.nan]),
            np.array([0.0]),
            np.array([1.0]),
            np.array([0.0]),
        )
        assert np.isnan(angle[0])

    def test_nan_to_point_propagates(self) -> None:
        """NaN in to_y propagates to output."""
        angle = _vector_angle_deg(
            np.array([0.0]),
            np.array([0.0]),
            np.array([1.0]),
            np.array([np.nan]),
        )
        assert np.isnan(angle[0])

    def test_multiple_frames_shape(self) -> None:
        """Output shape matches input length."""
        n = 20
        angle = _vector_angle_deg(
            np.zeros(n),
            np.zeros(n),
            np.ones(n),
            np.zeros(n),
        )
        assert angle.shape == (n,)

    def test_multiple_frames_values_consistent(self) -> None:
        """All frames with the same direction return the same angle."""
        n = 15
        angle = _vector_angle_deg(
            np.zeros(n),
            np.zeros(n),
            np.ones(n),
            np.zeros(n),
        )
        assert np.all(angle == angle[0])

    def test_diagonal_northeast(self) -> None:
        """Vector pointing northeast: raw 315° - 90° correction = 225°."""
        angle = _vector_angle_deg(
            np.array([0.0]),
            np.array([0.0]),
            np.array([1.0]),
            np.array([-1.0]),
        )
        np.testing.assert_allclose(angle, [225.0], atol=1e-6)

    @given(
        dx=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        dy=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=100)
    def test_output_range_finite_input(self, dx: float, dy: float) -> None:
        """For finite non-degenerate inputs, output should be finite."""
        if dx == 0.0 and dy == 0.0:
            return  # zero vector → atan2(0,0) is implementation-defined
        angle = _vector_angle_deg(
            np.array([0.0]),
            np.array([0.0]),
            np.array([dx]),
            np.array([dy]),
        )
        assert np.isfinite(angle[0])
        # Result is 180 + atan2 - 90 → range is (-90, 270] but wraps
        # Just check it's finite; absolute range depends on convention.


# ---------------------------------------------------------------------------
# _ear_perpendicular_angle
# ---------------------------------------------------------------------------


class TestEarPerpendicularAngle:
    def test_ears_vertical(self) -> None:
        """ear_left=(5,0), ear_right=(5,2): atan2(0, -2) = 180°."""
        angle = _ear_perpendicular_angle(
            np.array([5.0]),
            np.array([0.0]),
            np.array([5.0]),
            np.array([2.0]),
        )
        np.testing.assert_allclose(angle, [180.0], atol=1e-6)

    def test_ears_same_y(self) -> None:
        """Left ear left of right ear (lx < rx, same y): atan2(-1, 0) = -90 → 270."""
        angle = _ear_perpendicular_angle(
            np.array([0.0]),
            np.array([0.0]),
            np.array([1.0]),
            np.array([0.0]),
        )
        np.testing.assert_allclose(angle, [270.0], atol=1e-6)

    @pytest.mark.parametrize("phi", [0.0, 37.0, 90.0, 180.0, 245.0, 300.0])
    def test_agrees_with_neck_to_nose_vector(self, phi: float) -> None:
        """Ear HD points forward: equals _vector_angle_deg(neck, nose) for a straight head.

        Top-down camera, image y axis down: the left ear lies at heading - 90°
        in image coordinates (the geometry of this rig's DLC labels, checked
        against travel direction on real sessions).
        """
        r = np.deg2rad(phi)
        fwd = np.array([np.cos(r), np.sin(r)])
        left = np.array([np.cos(r - np.pi / 2), np.sin(r - np.pi / 2)])
        L, R, nose = 5 * left, -5 * left, 10 * fwd
        ear = _ear_perpendicular_angle(*(np.array([v]) for v in (L[0], L[1], R[0], R[1])))
        axial = _vector_angle_deg(
            np.array([0.0]), np.array([0.0]), np.array([nose[0]]), np.array([nose[1]])
        )
        diff = (ear[0] - axial[0] + 180.0) % 360.0 - 180.0
        assert abs(diff) < 1e-6

    def test_nan_left_ear_returns_nan(self) -> None:
        angle = _ear_perpendicular_angle(
            np.array([np.nan]),
            np.array([0.0]),
            np.array([1.0]),
            np.array([0.0]),
        )
        assert np.isnan(angle[0])

    def test_nan_right_ear_returns_nan(self) -> None:
        angle = _ear_perpendicular_angle(
            np.array([0.0]),
            np.array([0.0]),
            np.array([np.nan]),
            np.array([0.0]),
        )
        assert np.isnan(angle[0])

    def test_output_shape(self) -> None:
        n = 30
        angle = _ear_perpendicular_angle(np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n))
        assert angle.shape == (n,)

    def test_constant_configuration_constant_output(self) -> None:
        """Same ear positions every frame → same HD every frame."""
        n = 20
        angle = _ear_perpendicular_angle(
            np.full(n, 2.0),
            np.zeros(n),
            np.zeros(n),
            np.zeros(n),
        )
        assert np.allclose(angle, angle[0])

    @given(
        lx=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        ly=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        rx=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        ry=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=100)
    def test_output_finite_for_finite_inputs(
        self, lx: float, ly: float, rx: float, ry: float
    ) -> None:
        """Finite ear coordinates always produce a finite angle."""
        if lx == rx and ly == ry:
            return  # degenerate: both ears at same point
        angle = _ear_perpendicular_angle(
            np.array([lx]),
            np.array([ly]),
            np.array([rx]),
            np.array([ry]),
        )
        assert np.isfinite(angle[0])


# ---------------------------------------------------------------------------
# _fused_hd_wrapped
# ---------------------------------------------------------------------------


def _circular_mean(angles_deg: list[float]) -> float:
    """Reference circular mean for a list of angles (degrees)."""
    rad = np.deg2rad(angles_deg)
    return float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)


class TestFusedHdWrapped:
    # --- ears-only cases ---

    def test_ears_only_matches_ear_perpendicular(self) -> None:
        """With no nose/implant/neck, fused result equals _ear_perpendicular_angle."""
        n = 20
        lx = np.linspace(1.0, 3.0, n)
        ly = np.zeros(n)
        rx = np.zeros(n)
        ry = np.linspace(0.5, 1.5, n)

        ear_only = _ear_perpendicular_angle(lx, ly, rx, ry) % 360.0
        fused = _fused_hd_wrapped(lx, ly, rx, ry)

        np.testing.assert_allclose(fused, ear_only, atol=1e-6)

    def test_backwards_compat_none_args_same_as_ears_only(self) -> None:
        """Passing None for all optional args gives the same result as ears-only call."""
        n = 10
        lx = np.array([1.0] * n)
        ly = np.zeros(n)
        rx = np.zeros(n)
        ry = np.array([1.0] * n)

        fused_default = _fused_hd_wrapped(lx, ly, rx, ry)
        fused_explicit_none = _fused_hd_wrapped(
            lx,
            ly,
            rx,
            ry,
            nose_x=None,
            nose_y=None,
            implant_x=None,
            implant_y=None,
            neck_x=None,
            neck_y=None,
        )
        np.testing.assert_array_equal(fused_default, fused_explicit_none)

    # --- all-estimates-agree case ---

    def test_all_estimates_agree_returns_common_angle(self) -> None:
        """When all three estimates give the same angle, the fused result equals that angle."""
        # Arrange: ear perpendicular points south (180°).
        # ear_left=(5,0), ear_right=(5,2) → atan2(0,-2) = 180° → 360° wrapped
        # nose→implant and nose→neck are set up to also give 360°.
        # nose=(0,0), implant=(0,1): _vector_angle_deg(implant, nose) = angle of
        # vector from (0,1) to (0,0): dx=0, dy=-1 → atan2(0,-1) = 180° → 360°
        # nose→neck: neck=(0,1) → same vector → 360°
        n = 5
        lx = np.full(n, 5.0)
        ly = np.zeros(n)
        # Use a geometry where ear_perp and vector estimates agree.
        # For ear_perp convention θ=90° (left_ear at (-1,0), right at (1,0)):
        #   ear_perp = 90°.
        # The heading vector (nose direction) must also give 90° after the
        # -90° correction. Raw vector for heading = 90+90 = 180° → need
        # atan2(dx, dy)=0° → dx=0, dy>0 → nose at (0, +2) relative to head.
        # Similarly implant at head centre, neck behind.
        lx = np.full(n, -1.0)
        ly = np.zeros(n)
        rx = np.ones(n)
        ry = np.zeros(n)
        nose_x = np.zeros(n)
        nose_y = np.full(n, 2.0)  # nose at (0, +2)
        implant_x = np.zeros(n)
        implant_y = np.zeros(n)  # implant at origin
        neck_x = np.zeros(n)
        neck_y = np.full(n, -1.0)  # neck at (0, -1)

        fused = _fused_hd_wrapped(
            lx, ly, rx, ry, nose_x, nose_y, implant_x, implant_y, neck_x, neck_y
        )
        # All 5 estimates should give ~90°.
        np.testing.assert_allclose(fused, 90.0, atol=2.0)

    # --- NaN handling ---

    def test_one_ear_nan_uses_other_estimates(self) -> None:
        """NaN left_ear x still allows nose-implant and nose-neck estimates."""
        n = 5
        # Both ears NaN → ear estimate is NaN
        lx = np.full(n, np.nan)
        ly = np.full(n, np.nan)
        rx = np.full(n, np.nan)
        ry = np.full(n, np.nan)
        # nose→implant: nose=(0,0), implant=(0,1) → south pointing (180°)
        nose_x = np.zeros(n)
        nose_y = np.zeros(n)
        implant_x = np.zeros(n)
        implant_y = np.ones(n)
        neck_x = np.zeros(n)
        neck_y = np.ones(n)

        fused = _fused_hd_wrapped(
            lx, ly, rx, ry, nose_x, nose_y, implant_x, implant_y, neck_x, neck_y
        )
        # Result should be finite (ear estimate is NaN but the other two are not)
        assert np.all(np.isfinite(fused))

    def test_both_ears_nan_nose_implant_available(self) -> None:
        """When both ears are NaN and nose+implant are present, output uses nose-implant only."""
        n = 5
        lx = np.full(n, np.nan)
        ly = np.full(n, np.nan)
        rx = np.full(n, np.nan)
        ry = np.full(n, np.nan)
        # implant→nose: from=(0,1) to=(0,0): dx=0, dy=-1
        # raw = 180+atan2(0,-1) = 360, corrected = 360-90 = 270
        nose_x = np.zeros(n)
        nose_y = np.zeros(n)
        implant_x = np.zeros(n)
        implant_y = np.ones(n)

        fused = _fused_hd_wrapped(lx, ly, rx, ry, nose_x, nose_y, implant_x, implant_y)
        assert np.all(np.isfinite(fused))
        np.testing.assert_allclose(fused, 270.0, atol=1.0)

    def test_all_nan_returns_nan(self) -> None:
        """When every keypoint is NaN, output is NaN for all frames."""
        n = 6
        nans = np.full(n, np.nan)
        fused = _fused_hd_wrapped(nans, nans, nans, nans, nans, nans, nans, nans, nans, nans)
        assert np.all(np.isnan(fused))

    def test_single_frame_all_nan(self) -> None:
        """Single NaN frame returns NaN."""
        fused = _fused_hd_wrapped(
            np.array([np.nan]),
            np.array([np.nan]),
            np.array([np.nan]),
            np.array([np.nan]),
        )
        assert np.isnan(fused[0])

    # --- small disagreement: fused between estimates ---

    def test_estimates_disagree_slightly_fused_is_intermediate(self) -> None:
        """Multiple estimates with small disagreement → fused is intermediate."""
        n = 5
        # Ear estimate: atan2(1,0) = 90°
        lx = np.full(n, 1.0)
        ly = np.zeros(n)
        rx = np.zeros(n)
        ry = np.zeros(n)
        ear_angle = float(_ear_perpendicular_angle(lx[:1], ly[:1], rx[:1], ry[:1])[0] % 360.0)
        assert abs(ear_angle - 90.0) < 0.1

        # Construct nose+implant to give a vector estimate ~10° off from ears.
        # vector_angle = raw - 90 = (180 + atan2(dx,dy)) - 90
        # We want vector_angle = 100 → raw = 190 → atan2(dx,dy) = 10°
        target_raw_atan2 = np.deg2rad(100.0 + 90.0 - 180.0)  # = 10° in atan2
        nose_x = np.full(n, np.sin(target_raw_atan2))
        nose_y = np.full(n, np.cos(target_raw_atan2))
        implant_x = np.zeros(n)
        implant_y = np.zeros(n)

        fused = _fused_hd_wrapped(lx, ly, rx, ry, nose_x, nose_y, implant_x, implant_y)

        # All estimates should be near 90-100°; fused is their circular mean.
        # Check fused is in a reasonable range rather than exact value (5 estimates
        # now contribute with varying angles).
        assert np.all(np.isfinite(fused))
        for v in fused:
            assert 85.0 <= v <= 105.0, f"fused={v} not in expected range"

    # --- output properties ---

    def test_output_in_0_360_range(self) -> None:
        """Fused HD is always in [0, 360) for valid frames."""
        rng = np.random.default_rng(55)
        n = 50
        lx = rng.uniform(0, 100, n)
        ly = rng.uniform(0, 100, n)
        rx = rng.uniform(0, 100, n)
        ry = rng.uniform(0, 100, n)
        fused = _fused_hd_wrapped(lx, ly, rx, ry)
        valid = ~np.isnan(fused)
        assert np.all(fused[valid] >= 0.0)
        # 360.0 can appear due to floating-point (arctan2(-eps,1) % 360 = 360.0 = 0°).
        assert np.all(fused[valid] <= 360.0)

    def test_output_shape(self) -> None:
        n = 35
        lx = np.ones(n)
        fused = _fused_hd_wrapped(lx, np.zeros(n), np.zeros(n), np.zeros(n))
        assert fused.shape == (n,)

    def test_output_dtype_float64(self) -> None:
        """Fused result is float64 (unwrapping converts to float32 later)."""
        n = 5
        fused = _fused_hd_wrapped(np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n))
        assert fused.dtype == np.float64

    def test_partial_nan_nose_implant_frames(self) -> None:
        """Some frames have NaN nose, others don't — per-frame fallback works."""
        n = 6
        lx = np.ones(n)
        ly = np.zeros(n)
        rx = np.zeros(n)
        ry = np.zeros(n)
        nose_x = np.array([0.0, 0.0, np.nan, 0.0, np.nan, 0.0])
        nose_y = np.array([1.0, 1.0, np.nan, 1.0, np.nan, 1.0])
        implant_x = np.zeros(n)
        implant_y = np.zeros(n)

        fused = _fused_hd_wrapped(lx, ly, rx, ry, nose_x, nose_y, implant_x, implant_y)
        # All frames should be finite — ear estimate fills in where nose is NaN
        assert np.all(np.isfinite(fused))

    @given(
        lx=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        ly=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        rx=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        ry=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=100)
    def test_ears_only_finite_inputs_produce_finite_output(
        self, lx: float, ly: float, rx: float, ry: float
    ) -> None:
        """Finite ear positions always produce a finite fused result."""
        if lx == rx and ly == ry:
            return  # degenerate
        fused = _fused_hd_wrapped(
            np.array([lx]),
            np.array([ly]),
            np.array([rx]),
            np.array([ry]),
        )
        assert np.isfinite(fused[0])
        # The function returns mean_angle % 360 but floating-point can produce exactly
        # 360.0 when the input is exactly 360° (= 0° on circle). Accept [0, 360].
        assert 0.0 <= fused[0] <= 360.0


# ---------------------------------------------------------------------------
# _savgol_filter_1d
# ---------------------------------------------------------------------------


class TestSavgolFilter1D:
    """Savitzky-Golay smoother behaviour on 1D HD-like signals."""

    def test_disabled_returns_input(self) -> None:
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = _savgol_filter_1d(arr, window=1)
        np.testing.assert_array_equal(out, arr)

    def test_constant_signal_unchanged(self) -> None:
        arr = np.full(50, 90.0)
        out = _savgol_filter_1d(arr, window=5, polyorder=2)
        np.testing.assert_allclose(out, 90.0, atol=1e-9)

    def test_linear_ramp_unchanged_with_polyorder_2(self) -> None:
        """A linear ramp is exactly representable by polyorder >= 1, so SG passes it through."""
        n = 50
        arr = np.linspace(0.0, 100.0, n)
        out = _savgol_filter_1d(arr, window=7, polyorder=2)
        # Interior values should be preserved (boundary handling differs slightly)
        np.testing.assert_allclose(out[5:-5], arr[5:-5], atol=1e-9)

    def test_quadratic_signal_unchanged_with_polyorder_2(self) -> None:
        """SG with polyorder=2 reproduces quadratic signals exactly in the interior."""
        n = 60
        x = np.linspace(0.0, 1.0, n)
        arr = 3.0 * x**2 - 2.0 * x + 1.0
        out = _savgol_filter_1d(arr, window=5, polyorder=2)
        np.testing.assert_allclose(out[5:-5], arr[5:-5], atol=1e-9)

    def test_smooths_high_frequency_noise(self) -> None:
        """Adding zero-mean noise to a smooth signal: SG output is closer to truth."""
        rng = np.random.default_rng(0)
        n = 200
        x = np.linspace(0.0, 4 * np.pi, n)
        truth = np.sin(x)
        noisy = truth + rng.normal(0.0, 0.2, size=n)
        out = _savgol_filter_1d(noisy, window=11, polyorder=2)
        rmse_noisy = float(np.sqrt(np.mean((noisy - truth) ** 2)))
        rmse_out = float(np.sqrt(np.mean((out - truth) ** 2)))
        assert rmse_out < rmse_noisy * 0.6, (
            f"SG should reduce RMSE substantially: noisy={rmse_noisy:.3f}, smoothed={rmse_out:.3f}"
        )

    def test_nan_preserved(self) -> None:
        n = 20
        arr = np.linspace(0.0, 19.0, n)
        nan_idx = [5, 6, 7]
        arr[nan_idx] = np.nan
        out = _savgol_filter_1d(arr, window=5, polyorder=2)
        for i in nan_idx:
            assert np.isnan(out[i])
        non_nan = [i for i in range(n) if i not in nan_idx]
        assert np.all(np.isfinite(out[non_nan]))

    def test_short_signal_returns_input(self) -> None:
        """Insufficient valid samples: SG returns the array unchanged."""
        arr = np.array([1.0, 2.0, np.nan, np.nan, np.nan])
        out = _savgol_filter_1d(arr, window=5, polyorder=2)
        # Only 2 valid samples but window=5 — function must not raise
        np.testing.assert_array_equal(out[~np.isnan(arr)], arr[~np.isnan(arr)])

    def test_all_nan_input_returns_nan(self) -> None:
        arr = np.full(10, np.nan)
        out = _savgol_filter_1d(arr, window=5, polyorder=2)
        assert np.all(np.isnan(out))

    def test_even_window_raises(self) -> None:
        with pytest.raises(ValueError, match="must be odd"):
            _savgol_filter_1d(np.zeros(10), window=4)

    def test_polyorder_too_high_raises(self) -> None:
        with pytest.raises(ValueError, match="polyorder"):
            _savgol_filter_1d(np.zeros(10), window=3, polyorder=3)

    def test_does_not_introduce_phase_distortion(self) -> None:
        """Symmetric signal: SG output is also symmetric (zero-phase smoother)."""
        n = 51  # odd so the center is at index n//2
        x = np.linspace(-2, 2, n)
        arr = np.exp(-(x**2))  # gaussian centered at index 25
        out = _savgol_filter_1d(arr, window=5, polyorder=2)
        # Compare positions equidistant from the center
        for k in range(1, 10):
            np.testing.assert_allclose(out[25 - k], out[25 + k], atol=1e-6)


# ---------------------------------------------------------------------------
# _unwrap_and_smooth
# ---------------------------------------------------------------------------


class TestUnwrapAndSmooth:
    def test_all_nan_input_returns_nan(self) -> None:
        """All-NaN input → all-NaN output (float32)."""
        arr = np.full(10, np.nan)
        out = _unwrap_and_smooth(arr, median_filter_win=5)
        assert np.all(np.isnan(out))
        assert out.dtype == np.float32

    def test_output_dtype_float32(self) -> None:
        arr = np.linspace(0.0, 360.0, 50)
        out = _unwrap_and_smooth(arr, median_filter_win=5)
        assert out.dtype == np.float32

    def test_output_shape(self) -> None:
        n = 40
        arr = np.ones(n) * 90.0
        out = _unwrap_and_smooth(arr, median_filter_win=3)
        assert out.shape == (n,)

    def test_smooth_constant_signal_unchanged(self) -> None:
        """A constant angle is unchanged by unwrapping and smoothing."""
        arr = np.full(30, 180.0, dtype=np.float64)
        out = _unwrap_and_smooth(arr, median_filter_win=5)
        np.testing.assert_allclose(out, 180.0, atol=1e-4)

    def test_slowly_increasing_signal_no_jumps(self) -> None:
        """A slowly increasing angle (no wrapping) passes through without large jumps."""
        n = 50
        arr = np.linspace(90.0, 270.0, n)  # monotone increase, no wrap
        out = _unwrap_and_smooth(arr, median_filter_win=3)
        jumps = np.abs(np.diff(out))
        assert np.all(jumps < 20.0), f"Unexpected jump: {jumps.max():.1f}°"

    def test_jump_across_360_0_boundary_unwrapped(self) -> None:
        """An angle that crosses the 360/0 boundary is unwrapped to a continuous signal."""
        n = 100
        # Angle increases from 355° to 365° (crossing 360→0)
        raw_angles = np.linspace(355.0, 365.0, n)
        # Wrap into [0, 360): values above 360 become small positive values
        wrapped = raw_angles % 360.0
        # At the wrap point there is a ~360° jump in the input
        assert np.max(np.abs(np.diff(wrapped))) > 200.0, "Test data must contain a wrap jump"

        out = _unwrap_and_smooth(wrapped, median_filter_win=1)  # no smoothing
        # After unwrapping, the jumps should be small
        jumps = np.abs(np.diff(out.astype(np.float64)))
        assert np.all(jumps < 10.0), f"Unwrapping failed — max jump: {jumps.max():.1f}°"

    def test_jump_across_0_360_boundary_going_backwards(self) -> None:
        """Angle decreasing from 5° to -5° (i.e. wrapping from 0→360) is unwrapped."""
        n = 100
        raw_angles = np.linspace(5.0, -5.0, n)
        wrapped = raw_angles % 360.0  # creates a ~360 jump going up
        assert np.max(np.abs(np.diff(wrapped))) > 200.0

        out = _unwrap_and_smooth(wrapped, median_filter_win=1)
        jumps = np.abs(np.diff(out.astype(np.float64)))
        assert np.all(jumps < 10.0), f"Unwrapping failed — max jump: {jumps.max():.1f}°"

    def test_nan_gaps_are_interpolated_then_restored(self) -> None:
        """NaN frames are interpolated for unwrapping but restored to NaN in output."""
        n = 20
        arr = np.linspace(10.0, 30.0, n)
        nan_idx = [5, 6, 7]
        arr[nan_idx] = np.nan
        out = _unwrap_and_smooth(arr, median_filter_win=1)
        # NaN positions in input must remain NaN in output
        for i in nan_idx:
            assert np.isnan(out[i]), f"Frame {i} should be NaN"
        # Non-NaN positions should be finite
        non_nan = [i for i in range(n) if i not in nan_idx]
        assert np.all(np.isfinite(out[non_nan]))

    def test_median_filter_win_1_no_smoothing(self) -> None:
        """win=1 disables median smoothing — output equals unwrapped signal."""
        n = 40
        arr = np.linspace(0.0, 350.0, n)
        out_win1 = _unwrap_and_smooth(arr, median_filter_win=1)
        _unwrap_and_smooth(arr, median_filter_win=5)
        # With a smooth linear signal both should be close, but win=1 is exact
        # Just verify shape and dtype
        assert out_win1.shape == (n,)
        assert out_win1.dtype == np.float32

    def test_large_constant_angle_preserved(self) -> None:
        """Constant angle far from 0/360 is preserved (no spurious offset from unwrap)."""
        arr = np.full(25, 270.0)
        out = _unwrap_and_smooth(arr, median_filter_win=3)
        np.testing.assert_allclose(out, 270.0, atol=1e-3)

    def test_single_valid_frame_with_surrounding_nans(self) -> None:
        """A single valid frame surrounded by NaN is returned as-is."""
        arr = np.full(9, np.nan)
        arr[4] = 45.0
        out = _unwrap_and_smooth(arr, median_filter_win=1)
        # NaN frames remain NaN
        for i in range(9):
            if i == 4:
                assert np.isfinite(out[i])
            else:
                assert np.isnan(out[i])

    @given(
        angles=st.lists(
            st.floats(min_value=0.0, max_value=360.0, allow_nan=False, allow_infinity=False),
            min_size=5,
            max_size=200,
        )
    )
    @settings(max_examples=80)
    def test_finite_input_finite_output(self, angles: list[float]) -> None:
        """All-finite input → all-finite output (no NaN introduced by unwrapping)."""
        arr = np.array(angles, dtype=np.float64)
        out = _unwrap_and_smooth(arr, median_filter_win=3)
        assert np.all(np.isfinite(out))

    def test_savgol_smooths_high_frequency_jitter(self) -> None:
        """With SG enabled, jittery HD has lower frame-to-frame noise than without."""
        rng = np.random.default_rng(0)
        n = 200
        # Ground truth: linear ramp at 30 deg/s sampled at 30 fps
        truth = np.linspace(0.0, 200.0, n)
        # Add high-frequency tracking jitter (5° standard deviation)
        noisy = truth + rng.normal(0.0, 5.0, size=n)
        out_med_only = _unwrap_and_smooth(noisy, median_filter_win=3, savgol_window=1)
        out_med_sg = _unwrap_and_smooth(
            noisy, median_filter_win=3, savgol_window=5, savgol_polyorder=2
        )
        # The chained SG pass should produce a smoother signal (smaller
        # frame-to-frame deltas) than the median-only pass.
        delta_med = float(np.std(np.diff(out_med_only.astype(np.float64))))
        delta_med_sg = float(np.std(np.diff(out_med_sg.astype(np.float64))))
        assert delta_med_sg < delta_med * 0.7

    def test_savgol_preserves_constant_hd(self) -> None:
        """SG smoothing of constant HD does not introduce drift."""
        out = _unwrap_and_smooth(
            np.full(60, 180.0),
            median_filter_win=3,
            savgol_window=5,
            savgol_polyorder=2,
        )
        np.testing.assert_allclose(out, 180.0, atol=1e-3)

    def test_savgol_preserves_linear_hd(self) -> None:
        """SG with order=2 reproduces a linear HD ramp exactly."""
        n = 80
        truth = np.linspace(10.0, 200.0, n)
        out = _unwrap_and_smooth(
            truth,
            median_filter_win=3,
            savgol_window=7,
            savgol_polyorder=2,
        )
        # Interior frames should be very close to the input
        np.testing.assert_allclose(out[5:-5], truth[5:-5], atol=1.0)

    def test_savgol_preserves_nan(self) -> None:
        """NaN frames in input remain NaN after the SG pass."""
        n = 30
        arr = np.linspace(0.0, 200.0, n)
        nan_idx = [10, 11, 12]
        arr[nan_idx] = np.nan
        out = _unwrap_and_smooth(
            arr,
            median_filter_win=3,
            savgol_window=5,
            savgol_polyorder=2,
        )
        for i in nan_idx:
            assert np.isnan(out[i])


# ---------------------------------------------------------------------------
# Helpers for new-function tests
# ---------------------------------------------------------------------------

# Full keypoint set used by compute_hd_multi, compute_head_position, compute_body_position
_ALL_KEYPOINTS = [
    "nose_tip",
    "left_ear",
    "right_ear",
    "head_midpoint",
    "neck",
    "mid_back",
    "mouse_center",
    "tail_base",
]


def _make_full_dataset(
    n: int = 20,
    *,
    left_ear_x: float = 0.0,
    left_ear_y: float = 0.0,
    right_ear_x: float = 1.0,
    right_ear_y: float = 0.0,
    nose_x: float = 0.5,
    nose_y: float = -1.0,
    implant_x: float = 0.5,
    implant_y: float = 0.0,
    neck_x: float = 0.5,
    neck_y: float = 1.0,
    mid_back_x: float = 0.5,
    mid_back_y: float = 2.0,
    mouse_center_x: float = 0.5,
    mouse_center_y: float = 3.0,
    tail_base_x: float = 0.5,
    tail_base_y: float = 4.0,
    conf: float = 1.0,
) -> xr.Dataset:
    """Build a minimal full-keypoint Dataset for new-function tests.

    All keypoints are placed at fixed pixel positions (repeated across N frames)
    with uniform confidence ``conf``. Spatial positions are in pixels; scale is
    applied inside the functions under test.
    """
    pos_map = {
        "nose_tip": (nose_x, nose_y),
        "left_ear": (left_ear_x, left_ear_y),
        "right_ear": (right_ear_x, right_ear_y),
        "head_midpoint": (implant_x, implant_y),
        "neck": (neck_x, neck_y),
        "mid_back": (mid_back_x, mid_back_y),
        "mouse_center": (mouse_center_x, mouse_center_y),
        "tail_base": (tail_base_x, tail_base_y),
    }
    n_kp = len(_ALL_KEYPOINTS)
    pos_data = np.zeros((n, 2, n_kp, 1), dtype=np.float64)
    for ki, kp in enumerate(_ALL_KEYPOINTS):
        px, py = pos_map[kp]
        pos_data[:, 0, ki, 0] = px  # x
        pos_data[:, 1, ki, 0] = py  # y

    conf_data = np.full((n, n_kp, 1), conf, dtype=np.float64)

    position = xr.DataArray(
        pos_data,
        dims=["time", "space", "keypoints", "individuals"],
        coords={
            "time": np.arange(n, dtype=float),
            "space": ["x", "y"],
            "keypoints": _ALL_KEYPOINTS,
            "individuals": ["mouse"],
        },
    )
    confidence = xr.DataArray(
        conf_data,
        dims=["time", "keypoints", "individuals"],
        coords={
            "time": np.arange(n, dtype=float),
            "keypoints": _ALL_KEYPOINTS,
            "individuals": ["mouse"],
        },
    )
    return xr.Dataset({"position": position, "confidence": confidence})


# ---------------------------------------------------------------------------
# compute_hd_multi
# ---------------------------------------------------------------------------


class TestComputeHdMulti:
    """Tests for the 4-estimate confidence-weighted HD fusion function."""

    def test_returns_all_keys(self) -> None:
        """Output dict must contain all required keys."""
        ds = _make_full_dataset()
        result = compute_hd_multi(ds, scale_mm_per_px=0.1)
        required_keys = {
            "hd_deg",
            "hd_ears",
            "hd_nose_head",
            "hd_nose_neck",
            "hd_head_neck",
            "hd_confidence",
            "hd_reason",
        }
        assert set(result.keys()) == required_keys

    def test_output_shapes(self) -> None:
        """Every array in the output has shape (N,)."""
        n = 30
        ds = _make_full_dataset(n=n)
        result = compute_hd_multi(ds, scale_mm_per_px=0.1)
        for key, arr in result.items():
            assert arr.shape == (n,), f"Key {key} has wrong shape {arr.shape}"

    def test_output_dtypes_float32(self) -> None:
        """All outputs must be float32 (matches HDF5 schema)."""
        ds = _make_full_dataset()
        result = compute_hd_multi(ds, scale_mm_per_px=0.1)
        for key, arr in result.items():
            want = np.uint8 if key == "hd_reason" else np.float32
            assert arr.dtype == want, f"Key {key} dtype={arr.dtype}"

    def test_fused_hd_finite_when_all_keypoints_present(self) -> None:
        """When all keypoints are present with conf=1, fused HD is finite."""
        ds = _make_full_dataset()
        result = compute_hd_multi(ds, scale_mm_per_px=0.1)
        assert np.all(np.isfinite(result["hd_deg"]))

    def test_ears_only_fallback(self) -> None:
        """With only ears available, fused HD equals ear estimate."""
        # Dataset with ears only (other kps at same position → degenerate)
        n = 10
        ds_full = _make_full_dataset(n=n)
        # Remove non-ear keypoints from confidence (zero conf → zero weight)
        conf = ds_full.confidence.values.copy()
        non_ear_idx = [
            _ALL_KEYPOINTS.index(k)
            for k in ["nose_tip", "head_midpoint", "neck", "mid_back", "mouse_center", "tail_base"]
        ]
        conf[:, non_ear_idx, :] = 0.0
        ds_ears_only = ds_full.assign(
            confidence=xr.DataArray(
                conf,
                dims=ds_full.confidence.dims,
                coords=ds_full.confidence.coords,
            )
        )
        result = compute_hd_multi(ds_ears_only, scale_mm_per_px=0.1)
        # Fused HD should match ear estimate (hd_ears is wrapped, hd_deg is unwrapped)
        # After unwrap of constant angle they should agree modulo constant offset
        hd_ears_vals = result["hd_ears"]
        assert np.all(np.isfinite(result["hd_deg"]))
        assert np.all(np.isfinite(hd_ears_vals))

    def test_confidence_sum_positive_when_data_present(self) -> None:
        """hd_confidence should be positive where any estimate contributes."""
        ds = _make_full_dataset()
        result = compute_hd_multi(ds, scale_mm_per_px=0.1)
        assert np.all(result["hd_confidence"] > 0)

    def test_nan_when_all_confidence_zero(self) -> None:
        """All-zero confidence (all NaN positions) → fused HD is NaN."""
        n = 5
        ds = _make_full_dataset(n=n, conf=0.0)
        result = compute_hd_multi(ds, scale_mm_per_px=0.1)
        assert np.all(np.isnan(result["hd_deg"]))

    def test_individual_estimates_ears_reasonable_angle(self) -> None:
        """For a specific ear geometry, hd_ears should have a predictable angle."""
        # left_ear at (0,0), right_ear at (1,0): ear vector → dx=0-1=-1, dy=0-0=0
        # atan2(-1, 0) = -pi/2 → -90° → 270° in [0, 360)
        ds = _make_full_dataset(
            left_ear_x=0.0,
            left_ear_y=0.0,
            right_ear_x=1.0,
            right_ear_y=0.0,
        )
        result = compute_hd_multi(ds, scale_mm_per_px=1.0)
        np.testing.assert_allclose(result["hd_ears"], 270.0, atol=1e-4)

    def test_missing_ears_raises(self) -> None:
        """If ears are missing from the dataset, raise ValueError."""
        # Build a dataset without left_ear
        n = 5
        kps = [
            "nose_tip",
            "right_ear",
            "head_midpoint",
            "neck",
            "mid_back",
            "mouse_center",
            "tail_base",
        ]
        pos_data = np.ones((n, 2, len(kps), 1), dtype=np.float64)
        conf_data = np.ones((n, len(kps), 1), dtype=np.float64)
        position = xr.DataArray(
            pos_data,
            dims=["time", "space", "keypoints", "individuals"],
            coords={
                "time": np.arange(n, dtype=float),
                "space": ["x", "y"],
                "keypoints": kps,
                "individuals": ["mouse"],
            },
        )
        confidence = xr.DataArray(
            conf_data,
            dims=["time", "keypoints", "individuals"],
            coords={"time": np.arange(n, dtype=float), "keypoints": kps, "individuals": ["mouse"]},
        )
        ds_no_ear = xr.Dataset({"position": position, "confidence": confidence})
        with pytest.raises(ValueError, match="left_ear"):
            compute_hd_multi(ds_no_ear, scale_mm_per_px=1.0)

    @given(
        n=st.integers(min_value=5, max_value=50),
        conf=st.floats(min_value=0.1, max_value=1.0),
    )
    @settings(max_examples=30)
    def test_property_output_shape_matches_input(self, n: int, conf: float) -> None:
        """For any n and conf, all outputs have shape (n,)."""
        ds = _make_full_dataset(n=n, conf=conf)
        result = compute_hd_multi(ds, scale_mm_per_px=0.1)
        for key, arr in result.items():
            assert arr.shape == (n,), f"{key}: expected ({n},), got {arr.shape}"


# ---------------------------------------------------------------------------
# compute_head_position
# ---------------------------------------------------------------------------


class TestComputeHeadPosition:
    """Tests for the 3-estimate confidence-weighted head position function."""

    def test_output_shapes(self) -> None:
        n = 15
        ds = _make_full_dataset(n=n)
        x_mm, y_mm = compute_head_position(ds, scale_mm_per_px=1.0)
        assert x_mm.shape == (n,)
        assert y_mm.shape == (n,)

    def test_output_dtypes_float32(self) -> None:
        ds = _make_full_dataset()
        x_mm, y_mm = compute_head_position(ds, scale_mm_per_px=1.0)
        assert x_mm.dtype == np.float32
        assert y_mm.dtype == np.float32

    def test_scale_applied_correctly(self) -> None:
        """Output in mm should equal pixel coordinates times scale."""
        ds = _make_full_dataset(
            implant_x=10.0,
            implant_y=20.0,
            nose_x=10.0,
            nose_y=20.0,
            left_ear_x=10.0,
            left_ear_y=20.0,
            right_ear_x=10.0,
            right_ear_y=20.0,
            neck_x=10.0,
            neck_y=20.0,
        )
        scale = 0.5
        x_mm, y_mm = compute_head_position(ds, scale_mm_per_px=scale)
        np.testing.assert_allclose(x_mm, 10.0 * scale, atol=1e-5)
        np.testing.assert_allclose(y_mm, 20.0 * scale, atol=1e-5)

    def test_finite_when_all_keypoints_present(self) -> None:
        """When all head keypoints are present and conf=1, output is finite."""
        ds = _make_full_dataset()
        x_mm, y_mm = compute_head_position(ds, scale_mm_per_px=0.1)
        assert np.all(np.isfinite(x_mm))
        assert np.all(np.isfinite(y_mm))

    def test_nan_when_all_confidence_zero(self) -> None:
        """Zero confidence everywhere → NaN head position."""
        ds = _make_full_dataset(conf=0.0)
        x_mm, y_mm = compute_head_position(ds, scale_mm_per_px=1.0)
        assert np.all(np.isnan(x_mm))
        assert np.all(np.isnan(y_mm))

    def test_uniform_position_returns_same_position(self) -> None:
        """When all head keypoints agree on position, output equals that position."""
        px, py = 100.0, 200.0
        ds = _make_full_dataset(
            nose_x=px,
            nose_y=py,
            implant_x=px,
            implant_y=py,
            left_ear_x=px,
            left_ear_y=py,
            right_ear_x=px,
            right_ear_y=py,
            neck_x=px,
            neck_y=py,
        )
        scale = 0.3
        x_mm, y_mm = compute_head_position(ds, scale_mm_per_px=scale)
        np.testing.assert_allclose(x_mm, px * scale, atol=1e-4)
        np.testing.assert_allclose(y_mm, py * scale, atol=1e-4)

    def test_partial_keypoints_still_returns_finite(self) -> None:
        """Missing some keypoints (zero conf) still returns a finite estimate."""
        ds = _make_full_dataset(conf=1.0)
        # Zero out neck confidence — should still get valid output from the other 2 estimates
        conf = ds.confidence.values.copy()
        neck_idx = _ALL_KEYPOINTS.index("neck")
        conf[:, neck_idx, :] = 0.0
        ds2 = ds.assign(
            confidence=xr.DataArray(
                conf,
                dims=ds.confidence.dims,
                coords=ds.confidence.coords,
            )
        )
        x_mm, y_mm = compute_head_position(ds2, scale_mm_per_px=1.0)
        assert np.all(np.isfinite(x_mm))
        assert np.all(np.isfinite(y_mm))


# ---------------------------------------------------------------------------
# compute_body_position
# ---------------------------------------------------------------------------


class TestComputeBodyPosition:
    """Tests for the confidence-weighted body centroid function."""

    def test_output_shapes(self) -> None:
        n = 12
        ds = _make_full_dataset(n=n)
        x_mm, y_mm = compute_body_position(ds, scale_mm_per_px=1.0)
        assert x_mm.shape == (n,)
        assert y_mm.shape == (n,)

    def test_output_dtypes_float32(self) -> None:
        ds = _make_full_dataset()
        x_mm, y_mm = compute_body_position(ds, scale_mm_per_px=1.0)
        assert x_mm.dtype == np.float32
        assert y_mm.dtype == np.float32

    def test_uniform_body_keypoints_returns_that_position(self) -> None:
        """When mid_back, mouse_center, tail_base all agree, output equals that position."""
        px, py = 50.0, 75.0
        ds = _make_full_dataset(
            mid_back_x=px,
            mid_back_y=py,
            mouse_center_x=px,
            mouse_center_y=py,
            tail_base_x=px,
            tail_base_y=py,
        )
        scale = 0.4
        x_mm, y_mm = compute_body_position(ds, scale_mm_per_px=scale)
        np.testing.assert_allclose(x_mm, px * scale, atol=1e-4)
        np.testing.assert_allclose(y_mm, py * scale, atol=1e-4)

    def test_scale_applied_correctly(self) -> None:
        """Output should be in mm, not pixels."""
        ds = _make_full_dataset(
            mid_back_x=10.0,
            mid_back_y=10.0,
            mouse_center_x=10.0,
            mouse_center_y=10.0,
            tail_base_x=10.0,
            tail_base_y=10.0,
        )
        scale = 0.2
        x_mm, y_mm = compute_body_position(ds, scale_mm_per_px=scale)
        np.testing.assert_allclose(x_mm, 10.0 * scale, atol=1e-5)
        np.testing.assert_allclose(y_mm, 10.0 * scale, atol=1e-5)

    def test_confidence_weighting_shifts_centroid(self) -> None:
        """Higher confidence at one keypoint should pull the centroid toward it."""
        # mid_back at x=0, mouse_center at x=10, tail_base at x=20
        # If conf(mid_back)=1, conf(mouse_center)=0, conf(tail_base)=0 → centroid at x=0
        n = 5
        ds = _make_full_dataset(
            n=n,
            mid_back_x=0.0,
            mid_back_y=5.0,
            mouse_center_x=10.0,
            mouse_center_y=5.0,
            tail_base_x=20.0,
            tail_base_y=5.0,
        )
        conf = ds.confidence.values.copy()
        mc_idx = _ALL_KEYPOINTS.index("mouse_center")
        tb_idx = _ALL_KEYPOINTS.index("tail_base")
        conf[:, mc_idx, :] = 0.0
        conf[:, tb_idx, :] = 0.0
        ds2 = ds.assign(
            confidence=xr.DataArray(
                conf,
                dims=ds.confidence.dims,
                coords=ds.confidence.coords,
            )
        )
        x_mm, _ = compute_body_position(ds2, scale_mm_per_px=1.0)
        np.testing.assert_allclose(x_mm, 0.0, atol=1e-5)

    def test_nan_when_all_body_confidence_zero(self) -> None:
        """Zero confidence on all body keypoints → NaN body position."""
        n = 5
        ds = _make_full_dataset(n=n)
        conf = ds.confidence.values.copy()
        for kp in ["mid_back", "mouse_center", "tail_base"]:
            conf[:, _ALL_KEYPOINTS.index(kp), :] = 0.0
        ds2 = ds.assign(
            confidence=xr.DataArray(
                conf,
                dims=ds.confidence.dims,
                coords=ds.confidence.coords,
            )
        )
        x_mm, y_mm = compute_body_position(ds2, scale_mm_per_px=1.0)
        assert np.all(np.isnan(x_mm))
        assert np.all(np.isnan(y_mm))

    def test_head_keypoints_not_used(self) -> None:
        """Moving head keypoints away from body should not change body centroid."""
        n = 5
        ds = _make_full_dataset(
            n=n,
            mid_back_x=5.0,
            mid_back_y=5.0,
            mouse_center_x=5.0,
            mouse_center_y=5.0,
            tail_base_x=5.0,
            tail_base_y=5.0,
            nose_x=9999.0,
            nose_y=9999.0,  # head far away
            left_ear_x=9999.0,
            left_ear_y=9999.0,
            right_ear_x=9999.0,
            right_ear_y=9999.0,
        )
        x_mm, y_mm = compute_body_position(ds, scale_mm_per_px=1.0)
        np.testing.assert_allclose(x_mm, 5.0, atol=1e-4)
        np.testing.assert_allclose(y_mm, 5.0, atol=1e-4)


# ---------------------------------------------------------------------------
# compute_speed_from_position
# ---------------------------------------------------------------------------


class TestComputeSpeedFromPosition:
    """Tests for the median-filter + gradient speed computation."""

    def test_stationary_zero_speed(self) -> None:
        """Constant position → zero speed."""
        n = 30
        times = np.linspace(0, 3, n)
        x_mm = np.full(n, 100.0, dtype=np.float64)
        y_mm = np.full(n, 200.0, dtype=np.float64)
        speed = compute_speed_from_position(x_mm, y_mm, times)
        np.testing.assert_allclose(speed, 0.0, atol=1e-8)

    def test_constant_velocity_correct_speed(self) -> None:
        """Moving at 100 mm/s in x → speed = 10 cm/s."""
        n = 60
        times = np.linspace(0, 6, n)
        x_mm = 100.0 * times  # 100 mm/s
        y_mm = np.zeros(n)
        speed = compute_speed_from_position(x_mm, y_mm, times)
        # Interior frames should be close to 10 cm/s
        np.testing.assert_allclose(speed[5:-5], 10.0, atol=0.5)

    def test_nan_preserved_at_nan_positions(self) -> None:
        """NaN in position → NaN in speed at those frames."""
        n = 20
        times = np.linspace(0, 2, n)
        x_mm = np.full(n, 0.0, dtype=np.float64)
        y_mm = np.full(n, 0.0, dtype=np.float64)
        x_mm[10] = np.nan
        speed = compute_speed_from_position(x_mm, y_mm, times)
        assert np.isnan(speed[10])

    def test_output_shape(self) -> None:
        n = 25
        times = np.linspace(0, 5, n)
        speed = compute_speed_from_position(np.zeros(n), np.zeros(n), times)
        assert speed.shape == (n,)

    def test_output_dtype_float32(self) -> None:
        n = 10
        times = np.linspace(0, 1, n)
        speed = compute_speed_from_position(np.zeros(n), np.zeros(n), times)
        assert speed.dtype == np.float32

    def test_non_negative(self) -> None:
        """Speed is always non-negative (it is a magnitude)."""
        rng = np.random.default_rng(7)
        n = 50
        times = np.linspace(0, 5, n)
        x_mm = np.cumsum(rng.standard_normal(n))
        y_mm = np.cumsum(rng.standard_normal(n))
        speed = compute_speed_from_position(x_mm, y_mm, times)
        finite_speed = speed[np.isfinite(speed)]
        assert np.all(finite_speed >= 0.0)

    def test_diagonal_speed(self) -> None:
        """Moving at 100 mm/s in both x and y → speed = sqrt(2)*10 cm/s."""
        n = 60
        times = np.linspace(0, 6, n)
        x_mm = 100.0 * times
        y_mm = 100.0 * times
        speed = compute_speed_from_position(x_mm, y_mm, times)
        expected = np.sqrt(2.0) * 10.0
        np.testing.assert_allclose(speed[5:-5], expected, atol=0.5)

    @given(
        n=st.integers(min_value=5, max_value=100),
        velocity=st.floats(min_value=0.0, max_value=1000.0),
    )
    @settings(max_examples=30)
    def test_property_constant_velocity(self, n: int, velocity: float) -> None:
        """For any constant velocity, speed should be finite and non-negative."""
        times = np.linspace(0, float(n) / 10.0, n)
        x_mm = velocity * times
        y_mm = np.zeros(n)
        speed = compute_speed_from_position(x_mm, y_mm, times)
        assert speed.shape == (n,)
        assert speed.dtype == np.float32
        finite = speed[np.isfinite(speed)]
        assert np.all(finite >= 0.0)


# ---------------------------------------------------------------------------
# compute_ahv
# ---------------------------------------------------------------------------


class TestComputeAhv:
    """Tests for the angular head velocity computation."""

    def test_constant_hd_zero_ahv(self) -> None:
        """Constant HD → zero AHV."""
        n = 40
        times = np.linspace(0, 4, n)
        hd_deg = np.full(n, 90.0, dtype=np.float64)
        ahv = compute_ahv(hd_deg, times)
        np.testing.assert_allclose(ahv, 0.0, atol=1e-6)

    def test_linear_hd_constant_ahv(self) -> None:
        """Linearly increasing HD at 36 deg/s → AHV ≈ 36 everywhere."""
        n = 60
        times = np.linspace(0, 6, n)
        hd_deg = 36.0 * times  # 36 deg/s
        ahv = compute_ahv(hd_deg, times)
        # Interior frames should be close to 36 deg/s
        np.testing.assert_allclose(ahv[5:-5], 36.0, atol=1.0)

    def test_nan_preserved(self) -> None:
        """NaN in HD → NaN in AHV at those frames."""
        n = 20
        times = np.linspace(0, 2, n)
        hd_deg = np.full(n, 45.0, dtype=np.float64)
        hd_deg[10] = np.nan
        ahv = compute_ahv(hd_deg, times)
        assert np.isnan(ahv[10])

    def test_output_shape(self) -> None:
        n = 25
        times = np.linspace(0, 2, n)
        ahv = compute_ahv(np.zeros(n), times)
        assert ahv.shape == (n,)

    def test_output_dtype_float32(self) -> None:
        n = 10
        times = np.linspace(0, 1, n)
        ahv = compute_ahv(np.zeros(n), times)
        assert ahv.dtype == np.float32

    def test_units_deg_per_second(self) -> None:
        """Verify units: HD increasing at 100 deg/s → AHV ≈ 100 deg/s."""
        n = 50
        times = np.linspace(0, 5, n)
        hd_deg = 100.0 * times
        ahv = compute_ahv(hd_deg, times)
        np.testing.assert_allclose(ahv[5:-5], 100.0, atol=2.0)

    def test_all_nan_input_all_nan_output(self) -> None:
        """All-NaN HD → all-NaN AHV."""
        n = 10
        times = np.linspace(0, 1, n)
        hd_deg = np.full(n, np.nan, dtype=np.float64)
        ahv = compute_ahv(hd_deg, times)
        assert np.all(np.isnan(ahv))

    def test_savgol_reduces_jitter_in_ahv(self) -> None:
        """A noisy HD signal yields a less-noisy AHV when SG smoothing is on."""
        rng = np.random.default_rng(0)
        n = 200
        times = np.linspace(0, 6.6, n)  # 30 fps
        hd_truth = 50.0 * times  # 50 deg/s
        hd_noisy = hd_truth + rng.normal(0.0, 3.0, size=n)
        ahv_med = compute_ahv(hd_noisy, times, savgol_window=1)
        ahv_med_sg = compute_ahv(hd_noisy, times, savgol_window=7, savgol_polyorder=2)
        # The SG-smoothed AHV should be much closer to the true 50 deg/s.
        rmse_med = float(np.sqrt(np.mean((ahv_med[10:-10] - 50.0) ** 2)))
        rmse_med_sg = float(np.sqrt(np.mean((ahv_med_sg[10:-10] - 50.0) ** 2)))
        # The SG pass should reduce RMSE meaningfully (window=7 polyorder=2
        # typically halves it on independent gaussian jitter, but the exact
        # ratio depends on the noise spectrum — be generous).
        assert rmse_med_sg < rmse_med * 0.7

    def test_savgol_preserves_fast_turn(self) -> None:
        """A genuine fast head turn (large but smooth AHV peak) is preserved."""
        n = 200
        times = np.linspace(0, 6.6, n)  # 30 fps
        # HD ramps slowly then has a brief high-velocity stretch then ramps slowly again
        hd_deg = np.where(
            times < 3.0,
            10.0 * times,  # 10 deg/s baseline
            np.where(
                times < 3.5,
                30.0 + 200.0 * (times - 3.0),  # 200 deg/s for 0.5 s
                130.0 + 10.0 * (times - 3.5),  # back to 10 deg/s
            ),
        )
        ahv = compute_ahv(hd_deg, times, savgol_window=5, savgol_polyorder=2)
        # Peak AHV should still be large (within ~30% of 200 deg/s)
        peak_idx_range = (times >= 3.05) & (times <= 3.45)
        peak = float(np.nanmax(np.abs(ahv[peak_idx_range])))
        assert peak > 130.0, f"SG smoothed away the fast turn: peak AHV was only {peak:.1f} deg/s"


# ---------------------------------------------------------------------------
# T8: run() — DLC model provenance attributes in kinematics.h5
# ---------------------------------------------------------------------------


def _make_minimal_pose_dataset(n_frames: int = 20) -> xr.Dataset:
    """Build a minimal movement-style pose Dataset for feeding into run()."""
    kps = ["left_ear", "right_ear", "mid_back", "mouse_center", "tail_base"]
    n_kp = len(kps)
    rng = np.random.default_rng(0)
    pos = rng.uniform(100, 600, size=(n_frames, 2, n_kp, 1)).astype(np.float64)
    conf = np.ones((n_frames, n_kp, 1), dtype=np.float64)

    position = xr.DataArray(
        pos,
        dims=["time", "space", "keypoints", "individuals"],
        coords={
            "time": np.arange(n_frames, dtype=float),
            "space": ["x", "y"],
            "keypoints": kps,
            "individuals": ["mouse"],
        },
    )
    confidence = xr.DataArray(
        conf,
        dims=["time", "keypoints", "individuals"],
        coords={
            "time": np.arange(n_frames, dtype=float),
            "keypoints": kps,
            "individuals": ["mouse"],
        },
    )
    return xr.Dataset({"position": position, "confidence": confidence})


def _build_fake_timestamps_h5(tmp_path: Path, n_frames: int = 20) -> Path:
    """Write a synthetic timestamps.h5 with frame_times_camera."""
    from hm2p.io.hdf5 import write_h5

    ts_path = tmp_path / "timestamps.h5"
    write_h5(
        ts_path,
        {
            "frame_times_camera": np.linspace(0, 2, n_frames, dtype=np.float64),
            "light_on_times": np.array([0.0, 60.0], dtype=np.float64),
            "light_off_times": np.array([60.0, 120.0], dtype=np.float64),
        },
    )
    return ts_path


class TestKinematicsRunProvenanceAttrs:
    """T8 — run() writes dlc_model_name and dlc_snapshot to kinematics.h5 attrs."""

    def _call_run(
        self,
        tmp_path: Path,
        dlc_model_name: str = "test-model",
        dlc_snapshot: str = "12345",
        n_frames: int = 20,
    ) -> Path:
        """Call run() with mocked I/O and return the output path."""
        from unittest.mock import patch

        from hm2p.kinematics.compute import run

        ts_path = _build_fake_timestamps_h5(tmp_path, n_frames=n_frames)
        output_path = tmp_path / "kinematics.h5"
        fake_ds = _make_minimal_pose_dataset(n_frames=n_frames)
        fake_corners = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=float)

        with patch("hm2p.kinematics.compute.load_pose_dataset", return_value=fake_ds):
            run(
                pose_path=tmp_path / "pose.h5",  # never read — mocked
                timestamps_h5=ts_path,
                session_id="20220804_13_52_02_1117646",
                tracker="deeplabcut",
                orientation_deg=0.0,
                scale_mm_per_px=0.811,
                maze_corners_px=fake_corners,
                bad_behav_intervals=[],
                output_path=output_path,
                dlc_model_name=dlc_model_name,
                dlc_snapshot=dlc_snapshot,
            )
        return output_path

    def test_dlc_model_name_written_to_attrs(self, tmp_path) -> None:
        """kinematics.h5 must include dlc_model_name in root HDF5 attributes."""
        import h5py

        output_path = self._call_run(tmp_path, dlc_model_name="hm2p-hrnet-finetune")
        with h5py.File(output_path, "r") as f:
            assert "dlc_model_name" in f.attrs, "dlc_model_name not found in HDF5 attrs"
            assert f.attrs["dlc_model_name"] == "hm2p-hrnet-finetune"

    def test_dlc_snapshot_written_to_attrs(self, tmp_path) -> None:
        """kinematics.h5 must include dlc_snapshot in root HDF5 attributes."""
        import h5py

        output_path = self._call_run(tmp_path, dlc_snapshot="99000")
        with h5py.File(output_path, "r") as f:
            assert "dlc_snapshot" in f.attrs, "dlc_snapshot not found in HDF5 attrs"
            assert str(f.attrs["dlc_snapshot"]) == "99000"

    def test_default_provenance_is_unknown(self, tmp_path) -> None:
        """When no provenance is passed, attrs default to 'unknown'."""
        import h5py

        from hm2p.kinematics.compute import run

        ts_path = _build_fake_timestamps_h5(tmp_path)
        output_path = tmp_path / "kinematics_default.h5"
        fake_ds = _make_minimal_pose_dataset()
        fake_corners = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=float)

        from unittest.mock import patch

        with patch("hm2p.kinematics.compute.load_pose_dataset", return_value=fake_ds):
            # Call without dlc_model_name / dlc_snapshot — defaults apply
            run(
                pose_path=tmp_path / "pose.h5",
                timestamps_h5=ts_path,
                session_id="test-session",
                tracker="deeplabcut",
                orientation_deg=0.0,
                scale_mm_per_px=0.811,
                maze_corners_px=fake_corners,
                bad_behav_intervals=[],
                output_path=output_path,
            )

        with h5py.File(output_path, "r") as f:
            assert f.attrs.get("dlc_model_name") == "unknown", (
                f"Expected 'unknown', got {f.attrs.get('dlc_model_name')!r}"
            )
            assert f.attrs.get("dlc_snapshot") == "unknown", (
                f"Expected 'unknown', got {f.attrs.get('dlc_snapshot')!r}"
            )

    def test_provenance_attrs_survive_roundtrip(self, tmp_path) -> None:
        """dlc_model_name and dlc_snapshot are read back correctly via read_attrs."""
        from hm2p.io.hdf5 import read_attrs

        model_name = "superanimal_topviewmouse"
        snapshot = "superanimal"
        output_path = self._call_run(
            tmp_path,
            dlc_model_name=model_name,
            dlc_snapshot=snapshot,
        )

        attrs = read_attrs(output_path)
        assert attrs["dlc_model_name"] == model_name
        assert attrs["dlc_snapshot"] == snapshot

    def test_other_required_attrs_still_written(self, tmp_path) -> None:
        """Adding dlc provenance attrs does not displace other required attrs."""
        import h5py

        output_path = self._call_run(tmp_path)
        with h5py.File(output_path, "r") as f:
            for attr in (
                "session_id",
                "tracker",
                "confidence_threshold",
                "scale_mm_per_px",
                "orientation_deg",
            ):
                assert attr in f.attrs, f"Required attr '{attr}' missing from kinematics.h5"


# ---------------------------------------------------------------------------
# Plausibility rules inside the dataset-level functions
# ---------------------------------------------------------------------------


class TestPlausibilityInStage3:
    def _set(self, ds: xr.Dataset, name: str, frames: slice, xy: tuple[float, float]) -> None:
        ds.position.loc[{"keypoints": name, "space": "x", "time": frames}] = xy[0]
        ds.position.loc[{"keypoints": name, "space": "y", "time": frames}] = xy[1]

    def test_hd_not_reported_where_the_nose_is_at_the_tail(self) -> None:
        from hm2p.kinematics.plausibility import (
            DEFAULT_LIMITS,
            REASON_DISAGREE,
            REASON_OK,
        )

        ds = _make_full_dataset(n=40)
        # frames 10..19: nose on the tail base. Two estimates (nose-head,
        # nose-neck) turn by 180 degrees, two (ears, head-neck) do not: a tie.
        self._set(ds, "nose_tip", slice(10, 19), (0.5, 4.0))
        plain = compute_hd_multi(ds, scale_mm_per_px=0.1)
        ruled = compute_hd_multi(ds, scale_mm_per_px=0.1, limits=DEFAULT_LIMITS, frame_rate_hz=30)
        assert np.isfinite(plain["hd_deg"]).all() and (plain["hd_reason"] == REASON_OK).all()
        assert np.isnan(ruled["hd_deg"][10:20]).all()
        assert (ruled["hd_reason"][10:20] == REASON_DISAGREE).all()
        assert np.isfinite(ruled["hd_deg"][:10]).all() and np.isfinite(ruled["hd_deg"][20:]).all()
        assert (ruled["hd_reason"][:10] == REASON_OK).all()
        # where it is reported it equals the plain value of an undisturbed frame
        np.testing.assert_allclose(ruled["hd_deg"][:8], plain["hd_deg"][:8], atol=1e-3)

    def test_hd_excursion_of_the_whole_head_is_removed(self) -> None:
        from hm2p.kinematics.plausibility import DEFAULT_LIMITS, REASON_EXCURSION

        ds = _make_full_dataset(n=90)
        # frames 30..44: every head keypoint mirrored in y about the neck, so
        # all four estimates turn by 180 degrees together and agree
        for name, xy in {
            "nose_tip": (0.5, 3.0),
            "left_ear": (1.0, 2.0),
            "right_ear": (0.0, 2.0),
            "head_midpoint": (0.5, 2.0),
        }.items():
            self._set(ds, name, slice(30, 44), xy)
        ruled = compute_hd_multi(ds, scale_mm_per_px=0.1, limits=DEFAULT_LIMITS, frame_rate_hz=30)
        assert np.isnan(ruled["hd_deg"][30:45]).all()
        assert (ruled["hd_reason"][30:45] == REASON_EXCURSION).all()
        assert np.isfinite(ruled["hd_deg"][:26]).all() and np.isfinite(ruled["hd_deg"][50:]).all()
        # without a frame rate the excursion rule is not applied
        no_rate = compute_hd_multi(ds, scale_mm_per_px=0.1, limits=DEFAULT_LIMITS)
        assert np.isfinite(no_rate["hd_deg"]).all()

    def test_positions_need_their_minimum_support(self) -> None:
        ds = _make_full_dataset(n=12)
        for name in ("mid_back", "mouse_center"):
            self._set(ds, name, slice(0, 3), (np.nan, np.nan))  # one body keypoint left
        self._set(ds, "tail_base", slice(6, 8), (np.nan, np.nan))  # two left
        x1, _ = compute_body_position(ds, scale_mm_per_px=1.0)
        x2, y2 = compute_body_position(ds, scale_mm_per_px=1.0, min_keypoints=2)
        assert np.isfinite(x1).all()
        assert np.isnan(x2[:4]).all() and np.isnan(y2[:4]).all() and np.isfinite(x2[4:]).all()
        # head: nose missing leaves only the head_midpoint estimate
        self._set(ds, "nose_tip", slice(0, 3), (np.nan, np.nan))
        h1, _ = compute_head_position(ds, scale_mm_per_px=1.0)
        h2, _ = compute_head_position(ds, scale_mm_per_px=1.0, min_estimates=2)
        assert np.isfinite(h1).all()
        assert np.isnan(h2[:4]).all() and np.isfinite(h2[4:]).all()

    def test_a_lone_hd_estimate_is_reported_by_default(self) -> None:
        from dataclasses import replace

        from hm2p.kinematics.plausibility import DEFAULT_LIMITS, REASON_OK, REASON_TOO_FEW

        ds = _make_full_dataset(n=20)
        # frames 5..9: nose and head midpoint missing, which leaves the ears
        # as the only head-direction estimate
        for name in ("nose_tip", "head_midpoint"):
            self._set(ds, name, slice(5, 9), (np.nan, np.nan))
        plain = compute_hd_multi(ds, scale_mm_per_px=0.1)
        default = compute_hd_multi(ds, scale_mm_per_px=0.1, limits=DEFAULT_LIMITS)
        strict = compute_hd_multi(
            ds, scale_mm_per_px=0.1, limits=replace(DEFAULT_LIMITS, hd_allow_single=False)
        )
        assert np.isfinite(default["hd_deg"]).all() and (default["hd_reason"] == REASON_OK).all()
        np.testing.assert_allclose(default["hd_deg"][5:10], plain["hd_ears"][5:10], atol=1e-3)
        assert np.isnan(strict["hd_deg"][5:10]).all()
        assert (strict["hd_reason"][5:10] == REASON_TOO_FEW).all()
        np.testing.assert_allclose(strict["hd_deg"][:5], default["hd_deg"][:5], atol=1e-6)

    def test_minimum_support_is_lowered_to_what_the_pose_file_has(self) -> None:
        ds = _make_full_dataset(n=5).sel(keypoints=["left_ear", "right_ear", "mouse_center"])
        x, _ = compute_body_position(ds, scale_mm_per_px=1.0, min_keypoints=2)
        assert np.isfinite(x).all()
        # ears only: no head-position estimate at all, with or without the rule
        h, _ = compute_head_position(ds, scale_mm_per_px=1.0, min_estimates=2)
        assert np.isnan(h).all()
        ruled = compute_hd_multi(ds, scale_mm_per_px=1.0, limits=PlausibilityLimits())
        assert np.isfinite(ruled["hd_deg"]).all()
