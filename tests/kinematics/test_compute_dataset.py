"""Tests for kinematics/compute.py — dataset-level functions.

These tests use synthetic xarray Datasets that mirror the movement library's
output format, without requiring movement to be installed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import xarray as xr

from hm2p.kinematics.compute import (
    apply_orientation_rotation,
    compute_head_direction,
    compute_maze_coords,
    compute_position_mm,
    maze_inside_fraction,
    maze_units,
    rotation_centre,
    run,
)

KEYPOINTS = ["left_ear", "right_ear", "mid_back", "mouse_center", "tail_base"]


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------


def _make_ds(
    n_frames: int = 50,
    pos_data: np.ndarray | None = None,
    conf_data: np.ndarray | None = None,
) -> xr.Dataset:
    """Build a minimal movement-style xarray Dataset."""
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
# Mock movement modules for deferred imports
# ---------------------------------------------------------------------------


def _install_mock_movement() -> tuple[MagicMock, MagicMock, MagicMock, MagicMock]:
    """Install mock movement modules into sys.modules so deferred imports work.

    Returns (mock_movement, mock_io, mock_load_poses, mock_filtering).
    The actual code does ``from movement.io import load_poses`` then dispatches
    to a per-format loader, e.g. ``load_poses.from_dlc_file(pose_path)``.
    """
    mock_movement = MagicMock()
    mock_io = MagicMock()
    mock_load_poses = MagicMock()
    mock_filtering = MagicMock()
    mock_movement.io = mock_io
    mock_movement.io.load_poses = mock_load_poses
    mock_movement.filtering = mock_filtering
    sys.modules["movement"] = mock_movement
    sys.modules["movement.io"] = mock_io
    sys.modules["movement.io.load_poses"] = mock_load_poses
    sys.modules["movement.filtering"] = mock_filtering
    return mock_movement, mock_io, mock_load_poses, mock_filtering


def _remove_mock_movement() -> None:
    """Remove mock movement modules from sys.modules."""
    for key in [
        "movement",
        "movement.io",
        "movement.io.load_poses",
        "movement.filtering",
    ]:
        sys.modules.pop(key, None)


# ---------------------------------------------------------------------------
# load_pose_dataset
# ---------------------------------------------------------------------------


class TestLoadPoseDataset:
    def test_unknown_tracker_raises(self, tmp_path: Path) -> None:
        from hm2p.kinematics.compute import load_pose_dataset

        _, _, mock_lp, _ = _install_mock_movement()
        try:
            with pytest.raises(ValueError, match="Unknown tracker"):
                load_pose_dataset(tmp_path / "fake.h5", "nonexistent")
        finally:
            _remove_mock_movement()

    def test_known_tracker_calls_movement(self, tmp_path: Path) -> None:
        from hm2p.kinematics.compute import load_pose_dataset

        mock_ds = _make_ds(10)
        _, _, mock_lp, _ = _install_mock_movement()
        try:
            mock_lp.from_dlc_file.return_value = mock_ds
            result = load_pose_dataset(tmp_path / "pose.h5", "dlc")
            mock_lp.from_dlc_file.assert_called_once_with(tmp_path / "pose.h5")
            mock_lp.from_file.assert_not_called()
            assert result is mock_ds
        finally:
            _remove_mock_movement()

    def test_sleap_tracker_mapping(self, tmp_path: Path) -> None:
        from hm2p.kinematics.compute import load_pose_dataset

        mock_ds = _make_ds(10)
        _, _, mock_lp, _ = _install_mock_movement()
        try:
            mock_lp.from_sleap_file.return_value = mock_ds
            load_pose_dataset(tmp_path / "pose.h5", "sleap")
            mock_lp.from_sleap_file.assert_called_once_with(tmp_path / "pose.h5")
        finally:
            _remove_mock_movement()

    def test_lp_tracker_mapping(self, tmp_path: Path) -> None:
        from hm2p.kinematics.compute import load_pose_dataset

        mock_ds = _make_ds(10)
        _, _, mock_lp, _ = _install_mock_movement()
        try:
            mock_lp.from_lp_file.return_value = mock_ds
            load_pose_dataset(tmp_path / "pose.csv", "lp")
            mock_lp.from_lp_file.assert_called_once_with(tmp_path / "pose.csv")
        finally:
            _remove_mock_movement()


class TestNormaliseDimNames:
    def test_renames_singular_dims(self) -> None:
        """movement 0.17 singular dims are renamed to the plural 0.14 names."""
        from hm2p.kinematics.compute import _normalise_dim_names

        ds = _make_ds(10).rename({"keypoints": "keypoint", "individuals": "individual"})
        out = _normalise_dim_names(ds)
        assert "keypoints" in out.dims
        assert "individuals" in out.dims
        assert "keypoint" not in out.dims
        assert "individual" not in out.dims

    def test_noop_on_plural_dims(self) -> None:
        """A movement <0.17 Dataset (already plural) is returned unchanged."""
        from hm2p.kinematics.compute import _normalise_dim_names

        ds = _make_ds(10)
        out = _normalise_dim_names(ds)
        assert out is ds

    def test_partial_rename(self) -> None:
        """Only the singular dims present are renamed."""
        from hm2p.kinematics.compute import _normalise_dim_names

        ds = _make_ds(10).rename({"keypoints": "keypoint"})
        out = _normalise_dim_names(ds)
        assert "keypoints" in out.dims
        assert "individuals" in out.dims


# ---------------------------------------------------------------------------
# filter_low_confidence
# ---------------------------------------------------------------------------


class TestFilterLowConfidence:
    def test_calls_movement_filter(self) -> None:
        from hm2p.kinematics.compute import filter_low_confidence

        ds = _make_ds(10)
        _, _, _, mock_filtering = _install_mock_movement()
        try:
            mock_filtering.filter_by_confidence.return_value = ds.position
            result = filter_low_confidence(ds, threshold=0.9)
            mock_filtering.filter_by_confidence.assert_called_once()
            assert "position" in result.data_vars
        finally:
            _remove_mock_movement()

    def test_threshold_passed(self) -> None:
        from hm2p.kinematics.compute import filter_low_confidence

        ds = _make_ds(10)
        _, _, _, mock_filtering = _install_mock_movement()
        try:
            mock_filtering.filter_by_confidence.return_value = ds.position
            filter_low_confidence(ds, threshold=0.5)
            _, kwargs = mock_filtering.filter_by_confidence.call_args
            assert kwargs["threshold"] == 0.5
        finally:
            _remove_mock_movement()

    def test_nan_confidence_keyword_passed_when_supported(self) -> None:
        """movement >= 0.18: the keyword is passed as False."""
        from hm2p.kinematics.compute import filter_low_confidence

        ds = _make_ds(10)
        seen: dict[str, object] = {}

        def fake_filter(
            data: xr.DataArray,
            confidence: xr.DataArray,
            threshold: float = 0.6,
            keep_points_with_nan_confidence: bool = True,
        ) -> xr.DataArray:
            seen["keep"] = keep_points_with_nan_confidence
            seen["threshold"] = threshold
            return data

        _, _, _, mock_filtering = _install_mock_movement()
        try:
            mock_filtering.filter_by_confidence = fake_filter
            filter_low_confidence(ds, threshold=0.5)
            assert seen == {"keep": False, "threshold": 0.5}
        finally:
            _remove_mock_movement()

    def test_nan_confidence_keyword_omitted_when_unsupported(self) -> None:
        """movement < 0.18: the function has no such keyword and none is passed."""
        from hm2p.kinematics.compute import filter_low_confidence

        ds = _make_ds(10)
        seen: dict[str, object] = {}

        def fake_filter(
            data: xr.DataArray,
            confidence: xr.DataArray,
            threshold: float = 0.6,
        ) -> xr.DataArray:
            seen["threshold"] = threshold
            return data

        _, _, _, mock_filtering = _install_mock_movement()
        try:
            mock_filtering.filter_by_confidence = fake_filter
            filter_low_confidence(ds, threshold=0.5)
            assert seen == {"threshold": 0.5}
        finally:
            _remove_mock_movement()

    def test_nan_confidence_points_dropped_with_installed_movement(self) -> None:
        """With the installed movement (not mocked), NaN-confidence points become NaN.

        movement 0.18 keeps such points by default; filter_low_confidence asks
        for the earlier behaviour, so the result is the same on every version.
        """
        pytest.importorskip("movement.filtering")
        from hm2p.kinematics.compute import filter_low_confidence

        n_kp = len(KEYPOINTS)
        conf = np.ones((6, n_kp, 1), dtype=np.float64)
        conf[1, 0, 0] = np.nan  # NaN confidence
        conf[2, 0, 0] = 0.01  # below threshold
        ds = _make_ds(6, conf_data=conf)

        pos = filter_low_confidence(ds, threshold=0.5).position.values
        # dims: (time, space, keypoints, individuals)
        assert np.isnan(pos[1, :, 0, 0]).all()
        assert np.isnan(pos[2, :, 0, 0]).all()
        assert np.isfinite(pos[0, :, 0, 0]).all()
        assert np.isfinite(pos[1, :, 1, 0]).all()
        assert int(np.isnan(pos).sum()) == 4


# ---------------------------------------------------------------------------
# filter_by_keypoint_quantile
# ---------------------------------------------------------------------------


class TestFilterByKeypointQuantile:
    """Per-keypoint quantile threshold replaces the bottom Q fraction with NaN."""

    def _make_ds_with_conf(self, conf_per_kp: dict[str, np.ndarray]) -> xr.Dataset:
        """Build a Dataset where each keypoint has a custom 1D confidence array."""
        keypoints = list(conf_per_kp.keys())
        n_frames = len(next(iter(conf_per_kp.values())))
        n_kp = len(keypoints)
        pos = np.ones((n_frames, 2, n_kp, 1), dtype=np.float64) * 100.0
        conf = np.empty((n_frames, n_kp, 1), dtype=np.float64)
        for i, kp in enumerate(keypoints):
            conf[:, i, 0] = conf_per_kp[kp]
        position = xr.DataArray(
            pos,
            dims=["time", "space", "keypoints", "individuals"],
            coords={
                "time": np.arange(n_frames, dtype=float),
                "space": ["x", "y"],
                "keypoints": keypoints,
                "individuals": ["mouse"],
            },
        )
        confidence = xr.DataArray(
            conf,
            dims=["time", "keypoints", "individuals"],
            coords={
                "time": np.arange(n_frames, dtype=float),
                "keypoints": keypoints,
                "individuals": ["mouse"],
            },
        )
        return xr.Dataset({"position": position, "confidence": confidence})

    def test_returns_per_keypoint_thresholds(self) -> None:
        from hm2p.kinematics.compute import filter_by_keypoint_quantile

        # Two keypoints, very different confidence ranges.
        ds = self._make_ds_with_conf(
            {
                "tail_base": np.linspace(0.0, 0.4, 100),
                "head_midpoint": np.linspace(0.0, 0.8, 100),
            }
        )
        _, thresholds = filter_by_keypoint_quantile(ds, quantile=0.25)
        # 25th percentile of np.linspace(0, 0.4, 100) is ~0.1
        assert abs(thresholds["tail_base"] - 0.1) < 0.02
        # 25th percentile of np.linspace(0, 0.8, 100) is ~0.2
        assert abs(thresholds["head_midpoint"] - 0.2) < 0.02

    def test_drops_bottom_quartile_per_keypoint(self) -> None:
        from hm2p.kinematics.compute import filter_by_keypoint_quantile

        n = 100
        ds = self._make_ds_with_conf(
            {
                "left_ear": np.linspace(0.0, 1.0, n),
                "right_ear": np.linspace(0.0, 1.0, n),
            }
        )
        out, _ = filter_by_keypoint_quantile(ds, quantile=0.25)
        # The bottom 25% of frames should be NaN; the rest should be finite.
        for kp in ["left_ear", "right_ear"]:
            x = out.position.sel(keypoints=kp, space="x").values.squeeze()
            n_nan = int(np.isnan(x).sum())
            assert 24 <= n_nan <= 26, f"{kp}: expected ~25 NaN frames, got {n_nan}"

    def test_quantile_zero_drops_nothing(self) -> None:
        from hm2p.kinematics.compute import filter_by_keypoint_quantile

        n = 50
        ds = self._make_ds_with_conf({"left_ear": np.linspace(0.1, 1.0, n)})
        out, thresholds = filter_by_keypoint_quantile(ds, quantile=0.0)
        # Threshold equals the minimum value; nothing strictly below it.
        x = out.position.sel(keypoints="left_ear", space="x").values.squeeze()
        assert np.isnan(x).sum() == 0
        assert thresholds["left_ear"] <= 0.1 + 1e-9

    def test_quantile_one_drops_all_but_max(self) -> None:
        from hm2p.kinematics.compute import filter_by_keypoint_quantile

        n = 50
        ds = self._make_ds_with_conf({"left_ear": np.linspace(0.1, 1.0, n)})
        out, _ = filter_by_keypoint_quantile(ds, quantile=1.0)
        # Threshold is max; only the single frame at max survives.
        x = out.position.sel(keypoints="left_ear", space="x").values.squeeze()
        assert np.isnan(x).sum() == n - 1

    def test_independent_thresholds_per_keypoint(self) -> None:
        """High-confidence keypoint shouldn't drag down a low-confidence one."""
        from hm2p.kinematics.compute import filter_by_keypoint_quantile

        n = 100
        # tail_base is uniformly bad (0.05–0.2);
        # head_midpoint is uniformly good (0.4–0.9).
        ds = self._make_ds_with_conf(
            {
                "tail_base": np.linspace(0.05, 0.2, n),
                "head_midpoint": np.linspace(0.4, 0.9, n),
            }
        )
        out, thresholds = filter_by_keypoint_quantile(ds, quantile=0.25)
        # Low-conf keypoint gets a low threshold, high-conf gets a high one.
        assert thresholds["tail_base"] < 0.15
        assert thresholds["head_midpoint"] > 0.4
        # Each keypoint should drop ~25% of its own frames, independent of
        # the other keypoint's confidence range.
        for kp in ["tail_base", "head_midpoint"]:
            x = out.position.sel(keypoints=kp, space="x").values.squeeze()
            n_nan = int(np.isnan(x).sum())
            assert 24 <= n_nan <= 26

    def test_floor_overrides_low_quantile(self) -> None:
        from hm2p.kinematics.compute import filter_by_keypoint_quantile

        n = 50
        # All confidences below 0.05; quantile 0.25 ≈ 0.025, but floor=0.1
        # forces the threshold higher.
        ds = self._make_ds_with_conf({"tail_base": np.linspace(0.0, 0.05, n)})
        out, thresholds = filter_by_keypoint_quantile(ds, quantile=0.25, floor=0.1)
        assert thresholds["tail_base"] == 0.1
        # All frames are below 0.1 so all should be NaN.
        x = out.position.sel(keypoints="tail_base", space="x").values.squeeze()
        assert np.all(np.isnan(x))

    def test_invalid_quantile_raises(self) -> None:
        from hm2p.kinematics.compute import filter_by_keypoint_quantile

        ds = self._make_ds_with_conf({"left_ear": np.ones(10)})
        with pytest.raises(ValueError, match="quantile must be"):
            filter_by_keypoint_quantile(ds, quantile=-0.1)
        with pytest.raises(ValueError, match="quantile must be"):
            filter_by_keypoint_quantile(ds, quantile=1.1)

    def test_returns_dataset_with_position_var(self) -> None:
        from hm2p.kinematics.compute import filter_by_keypoint_quantile

        ds = self._make_ds_with_conf({"left_ear": np.linspace(0.0, 1.0, 20)})
        out, _ = filter_by_keypoint_quantile(ds, quantile=0.5)
        assert "position" in out.data_vars
        assert "confidence" in out.data_vars
        # Confidence array is unchanged.
        np.testing.assert_array_equal(out.confidence.values, ds.confidence.values)


# ---------------------------------------------------------------------------
# interpolate_gaps
# ---------------------------------------------------------------------------


class TestInterpolateGaps:
    def test_calls_movement_interpolation(self) -> None:
        from hm2p.kinematics.compute import interpolate_gaps

        ds = _make_ds(10)
        _, _, _, mock_filtering = _install_mock_movement()
        try:
            mock_filtering.interpolate_over_time.return_value = ds.position
            result = interpolate_gaps(ds, max_gap_frames=5)
            mock_filtering.interpolate_over_time.assert_called_once()
            _, kwargs = mock_filtering.interpolate_over_time.call_args
            assert kwargs["method"] == "linear"
            assert kwargs["max_gap"] == 5
            assert "position" in result.data_vars
        finally:
            _remove_mock_movement()


# ---------------------------------------------------------------------------
# apply_orientation_rotation
# ---------------------------------------------------------------------------


class TestApplyOrientationRotation:
    def test_zero_rotation_unchanged(self) -> None:
        ds = _make_ds(20)
        result = apply_orientation_rotation(ds, 0.0)
        xr.testing.assert_identical(result, ds)

    def test_rotation_changes_positions(self) -> None:
        ds = _make_ds(10)
        pos = ds.position.values.copy()
        pos[:, 0, :, :] = np.linspace(1, 10, 10)[:, None, None]
        pos[:, 1, :, :] = np.linspace(1, 5, 10)[:, None, None]
        ds = ds.assign(
            position=xr.DataArray(pos, dims=ds.position.dims, coords=ds.position.coords)
        )
        rotated = apply_orientation_rotation(ds, 45.0)
        assert not np.allclose(rotated.position.values, ds.position.values)

    def test_360_rotation_roundtrip(self) -> None:
        ds = _make_ds(10)
        pos = ds.position.values.copy()
        pos[:, 0, :, :] = np.linspace(1, 10, 10)[:, None, None]
        pos[:, 1, :, :] = np.linspace(1, 5, 10)[:, None, None]
        ds = ds.assign(
            position=xr.DataArray(pos, dims=ds.position.dims, coords=ds.position.coords)
        )
        result = apply_orientation_rotation(ds, 360.0)
        np.testing.assert_allclose(result.position.values, ds.position.values, atol=1e-10)


class TestRotationCentre:
    def test_centre_is_the_nan_mean_of_all_keypoints(self) -> None:
        ds = _make_ds(n_frames=4)
        pos = ds.position.values.copy()
        pos[:, 0] = 100.0
        pos[:, 1] = 40.0
        pos[0, 0, 0, 0] = 500.0
        pos[1, :, 1, 0] = np.nan
        ds = ds.assign(position=ds.position.copy(data=pos))
        cx, cy = rotation_centre(ds)
        assert cx == pytest.approx(np.nanmean(pos[:, 0])) and cy == pytest.approx(40.0)

    def test_given_centre_is_used_and_stays_fixed(self) -> None:
        ds = _make_ds(n_frames=3)
        pos = ds.position.values.copy()
        pos[:, 0] = 10.0
        pos[:, 1] = 0.0
        ds = ds.assign(position=ds.position.copy(data=pos))
        out = apply_orientation_rotation(ds, 90.0, centre=(0.0, 0.0))
        # clockwise in the y-up sense: (10, 0) goes to (0, -10)
        np.testing.assert_allclose(out.position.sel(space="x").values, 0.0, atol=1e-9)
        np.testing.assert_allclose(out.position.sel(space="y").values, -10.0, atol=1e-9)
        # default centre: the mean, here the point itself, so nothing moves
        same = apply_orientation_rotation(ds, 90.0)
        np.testing.assert_allclose(same.position.values, pos, atol=1e-9)


class TestMazeUnits:
    CORNERS = np.array([[100.0, 50.0], [800.0, 50.0], [800.0, 550.0], [100.0, 550.0]])

    def test_units_are_not_clipped(self) -> None:
        x_mm = np.array([100.0, 450.0, 800.0, 30.0, 900.0])
        y_mm = np.array([50.0, 300.0, 550.0, 300.0, 600.0])
        xm, ym = maze_units(x_mm, y_mm, self.CORNERS, 1.0)
        np.testing.assert_allclose(xm, [0.0, 3.5, 7.0, -0.7, 8.0], atol=1e-5)
        np.testing.assert_allclose(ym, [0.0, 2.5, 5.0, 2.5, 5.5], atol=1e-5)
        assert xm.dtype == np.float32
        # compute_maze_coords is the same, clipped to the polygon
        xc, yc = compute_maze_coords(x_mm, y_mm, self.CORNERS, 1.0)
        assert xc.min() >= 0.0 and xc.max() <= 7.0 and yc.max() <= 5.0

    def test_scale_and_corner_rotation(self) -> None:
        # corners in px, positions in mm: 0.5 mm per px
        xm, ym = maze_units(np.array([225.0]), np.array([150.0]), self.CORNERS, 0.5)
        np.testing.assert_allclose([xm[0], ym[0]], [3.5, 2.5], atol=1e-5)
        # outline and position turned together give the same maze coordinates
        rot = np.array([[0.0, -1.0], [1.0, 0.0]])
        xm, ym = maze_units(*(rot @ np.array([[450.0], [300.0]])), self.CORNERS @ rot.T, 1.0)
        np.testing.assert_allclose([xm[0], ym[0]], [3.5, 2.5], atol=1e-5)

    def test_keypoints_and_outline_turned_about_one_centre_keep_maze_coordinates(self) -> None:
        from hm2p.kinematics.compute import _rotate_xy

        rng = np.random.default_rng(0)
        n = 30
        pos = np.zeros((n, 2, len(KEYPOINTS), 1))
        pos[:, 0] = rng.uniform(150, 750, (n, 1, 1))
        pos[:, 1] = rng.uniform(80, 520, (n, 1, 1))
        ds = _make_ds(n, pos)
        centre = rotation_centre(ds)
        before = maze_units(pos[:, 0, 0, 0], pos[:, 1, 0, 0], self.CORNERS, 1.0)
        for angle in (0.7, -20.0, 90.0):
            turned = apply_orientation_rotation(ds, angle, centre).position.values
            cx, cy = _rotate_xy(self.CORNERS[:, 0], self.CORNERS[:, 1], angle, *centre)
            after = maze_units(
                turned[:, 0, 0, 0], turned[:, 1, 0, 0], np.column_stack([cx, cy]), 1.0
            )
            np.testing.assert_allclose(after[0], before[0], atol=1e-4)
            np.testing.assert_allclose(after[1], before[1], atol=1e-4)

    def test_half_turn_with_maze_order_corners_gives_the_standard_maze_frame(self) -> None:
        """A session turned by 180 degrees: corners in maze order, keypoints turned by run()."""
        from hm2p.kinematics.compute import _rotate_xy

        # as the video shows it: a point near the top-left of the outline
        x, y = np.array([170.0]), np.array([100.0])
        maze_order = self.CORNERS[[2, 3, 0, 1]]
        # in the standard maze frame that point is near the bottom right
        xm, ym = maze_units(x, y, maze_order, 1.0)
        np.testing.assert_allclose([xm[0], ym[0]], [6.3, 4.5], atol=1e-5)
        # turning point and corners by 180 degrees about one centre changes nothing
        centre = (431.0, 287.0)
        xr, yr = _rotate_xy(x, y, 180.0, *centre)
        cx, cy = _rotate_xy(maze_order[:, 0], maze_order[:, 1], 180.0, *centre)
        xm2, ym2 = maze_units(xr, yr, np.column_stack([cx, cy]), 1.0)
        np.testing.assert_allclose([xm2[0], ym2[0]], [6.3, 4.5], atol=1e-4)
        # and the turned corners are again top-left first
        assert cx[0] < cx[1] and cy[0] < cy[3]

    def test_inside_fraction(self) -> None:
        # (0.5, 0.5) and (6.5, 4.5) are in the maze; (3.5, 0.5) is in a gap; (9, 9) is outside
        x = np.array([0.5, 6.5, 3.5, 9.0, np.nan])
        y = np.array([0.5, 4.5, 0.5, 9.0, 1.0])
        assert maze_inside_fraction(x, y) == pytest.approx(0.5)
        assert maze_inside_fraction(x[:2], y[:2]) == 1.0
        assert np.isnan(maze_inside_fraction(np.array([np.nan]), np.array([np.nan])))
        assert np.isnan(maze_inside_fraction(np.array([]), np.array([])))


# ---------------------------------------------------------------------------
# compute_head_direction (dataset-level)
# ---------------------------------------------------------------------------


class TestComputeHeadDirectionDataset:
    def test_shape_matches_time(self) -> None:
        ds = _make_ds(30)
        hd = compute_head_direction(ds)
        assert hd.shape == (30,)

    def test_dtype_float32(self) -> None:
        ds = _make_ds(10)
        hd = compute_head_direction(ds)
        assert hd.dtype == np.float32


# ---------------------------------------------------------------------------
# compute_position_mm (dataset-level)
# ---------------------------------------------------------------------------


class TestComputePositionMmDataset:
    def test_shape(self) -> None:
        ds = _make_ds(25)
        x, y = compute_position_mm(ds, scale_mm_per_px=0.8)
        assert x.shape == (25,)
        assert y.shape == (25,)

    def test_dtype(self) -> None:
        ds = _make_ds(10)
        x, y = compute_position_mm(ds, scale_mm_per_px=1.0)
        assert x.dtype == np.float32
        assert y.dtype == np.float32


# ---------------------------------------------------------------------------
# run() — end-to-end Stage 3 (mocked movement)
# ---------------------------------------------------------------------------


class TestKinematicsRun:
    def _write_timestamps(self, path: Path, n_cam: int = 500) -> None:
        from hm2p.io.hdf5 import write_h5

        duration = n_cam / 100.0
        write_h5(
            path,
            {
                "frame_times_camera": np.linspace(0, duration, n_cam, dtype=np.float64),
                "frame_times_imaging": np.linspace(0, duration, 150, dtype=np.float64),
                "light_on_times": np.array([0.0, 2.0], dtype=np.float64),
                "light_off_times": np.array([1.0, 3.0], dtype=np.float64),
            },
        )

    def _make_pose_ds(self, n_frames: int = 500) -> xr.Dataset:
        pos_data = np.zeros((n_frames, 2, len(KEYPOINTS), 1), dtype=np.float64)
        kp_idx = {k: i for i, k in enumerate(KEYPOINTS)}

        t = np.linspace(0, 4 * np.pi, n_frames)
        pos_data[:, 0, kp_idx["left_ear"], 0] = 400 + 10 * np.cos(t)
        pos_data[:, 1, kp_idx["left_ear"], 0] = 300 + 10 * np.sin(t)
        pos_data[:, 0, kp_idx["right_ear"], 0] = 400 - 10 * np.cos(t)
        pos_data[:, 1, kp_idx["right_ear"], 0] = 300 - 10 * np.sin(t)
        for kp in ["mid_back", "mouse_center", "tail_base"]:
            pos_data[:, 0, kp_idx[kp], 0] = np.linspace(200, 600, n_frames)
            pos_data[:, 1, kp_idx[kp], 0] = np.linspace(100, 400, n_frames)

        conf_data = np.ones((n_frames, len(KEYPOINTS), 1), dtype=np.float64)
        return _make_ds(n_frames, pos_data, conf_data)

    def _setup_mocks(
        self, pose_ds: xr.Dataset
    ) -> tuple[MagicMock, MagicMock, MagicMock, MagicMock]:
        _, mock_io, mock_lp, mock_filtering = _install_mock_movement()
        mock_lp.from_dlc_file.return_value = pose_ds
        mock_lp.from_sleap_file.return_value = pose_ds
        mock_lp.from_lp_file.return_value = pose_ds
        mock_filtering.filter_by_confidence.return_value = pose_ds.position
        mock_filtering.interpolate_over_time.return_value = pose_ds.position
        return _, mock_io, mock_lp, mock_filtering

    def test_run_creates_output(self, tmp_path: Path) -> None:
        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=500)
        out_h5 = tmp_path / "kinematics.h5"
        pose_ds = self._make_pose_ds(500)
        corners = np.array([[149, 72], [764, 82], [757, 509], [143, 500]], dtype=np.float64)

        self._setup_mocks(pose_ds)
        try:
            run(
                pose_path=tmp_path / "fake_pose.h5",
                timestamps_h5=ts_h5,
                session_id="test_session",
                tracker="dlc",
                orientation_deg=0.0,
                scale_mm_per_px=0.811,
                maze_corners_px=corners,
                bad_behav_intervals=[(1.0, 2.0)],
                output_path=out_h5,
            )
            assert out_h5.exists()
        finally:
            _remove_mock_movement()

    def test_run_output_keys(self, tmp_path: Path) -> None:
        from hm2p.io.hdf5 import read_attrs, read_h5

        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=500)
        out_h5 = tmp_path / "kinematics.h5"
        pose_ds = self._make_pose_ds(500)
        corners = np.array([[149, 72], [764, 82], [757, 509], [143, 500]], dtype=np.float64)

        self._setup_mocks(pose_ds)
        try:
            run(
                pose_path=tmp_path / "fake_pose.h5",
                timestamps_h5=ts_h5,
                session_id="test_session",
                tracker="dlc",
                orientation_deg=15.0,
                scale_mm_per_px=0.811,
                maze_corners_px=corners,
                bad_behav_intervals=[],
                output_path=out_h5,
            )

            data = read_h5(out_h5)
            expected_keys = {
                "frame_times",
                "hd_deg",
                "x_mm",
                "y_mm",
                "x_maze",
                "y_maze",
                "speed_cm_s",
                "ahv_deg_s",
                "active",
                "light_on",
                "bad_behav",
            }
            assert expected_keys.issubset(set(data.keys()))

            attrs = read_attrs(out_h5)
            assert attrs["session_id"] == "test_session"
            assert attrs["tracker"] == "dlc"
        finally:
            _remove_mock_movement()

    def test_run_on_a_30_fps_copy_uses_the_camera_times_of_its_frames(
        self, tmp_path: Path
    ) -> None:
        from hm2p.io.hdf5 import read_attrs, read_h5
        from hm2p.pose.video_frames import source_frames

        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=1000)
        camera_times = read_h5(ts_h5)["frame_times_camera"]
        kept = source_frames(400, 100, 30)
        n_pose = int(np.count_nonzero(kept < 1000))
        out_h5 = tmp_path / "kinematics.h5"
        self._setup_mocks(self._make_pose_ds(n_pose))
        try:
            run(
                pose_path=tmp_path / "fake_pose.h5",
                timestamps_h5=ts_h5,
                session_id="test_session",
                tracker="dlc",
                orientation_deg=0.0,
                scale_mm_per_px=0.811,
                maze_corners_px=np.array([[149, 72], [764, 82], [757, 509], [143, 500]], float),
                bad_behav_intervals=[],
                output_path=out_h5,
            )
            np.testing.assert_allclose(read_h5(out_h5)["frame_times"], camera_times[kept[:n_pose]])
            assert read_attrs(out_h5)["frame_times_source"] == "ffmpeg"
        finally:
            _remove_mock_movement()

    def test_run_output_lengths(self, tmp_path: Path) -> None:
        from hm2p.io.hdf5 import read_h5

        n_cam = 500
        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=n_cam)
        out_h5 = tmp_path / "kinematics.h5"
        pose_ds = self._make_pose_ds(n_cam)
        corners = np.array([[149, 72], [764, 82], [757, 509], [143, 500]], dtype=np.float64)

        self._setup_mocks(pose_ds)
        try:
            run(
                pose_path=tmp_path / "fake_pose.h5",
                timestamps_h5=ts_h5,
                session_id="test",
                tracker="dlc",
                orientation_deg=0.0,
                scale_mm_per_px=0.811,
                maze_corners_px=corners,
                bad_behav_intervals=[],
                output_path=out_h5,
            )

            data = read_h5(out_h5)
            assert len(data["hd_deg"]) == n_cam
            assert len(data["speed_cm_s"]) == n_cam
            assert len(data["active"]) == n_cam
            assert len(data["light_on"]) == n_cam
        finally:
            _remove_mock_movement()

    def test_run_provenance_attrs_stored(self, tmp_path: Path) -> None:
        """dlc_model_name and dlc_snapshot are written to kinematics.h5 attrs."""
        from hm2p.io.hdf5 import read_attrs

        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=200)
        out_h5 = tmp_path / "kinematics.h5"
        pose_ds = self._make_pose_ds(200)
        corners = np.array([[149, 72], [764, 82], [757, 509], [143, 500]], dtype=np.float64)

        self._setup_mocks(pose_ds)
        try:
            run(
                pose_path=tmp_path / "fake_pose.h5",
                timestamps_h5=ts_h5,
                session_id="prov_test",
                tracker="dlc",
                orientation_deg=0.0,
                scale_mm_per_px=0.811,
                maze_corners_px=corners,
                bad_behav_intervals=[],
                output_path=out_h5,
                dlc_model_name="hm2p-retrain-2026",
                dlc_snapshot="150000",
            )

            attrs = read_attrs(out_h5)
            assert attrs["dlc_model_name"] == "hm2p-retrain-2026"
            assert attrs["dlc_snapshot"] == "150000"
        finally:
            _remove_mock_movement()

    def test_run_off_animal_filter_attrs(self, tmp_path: Path) -> None:
        """The off-animal limit and the per-keypoint rejected fractions are stored."""
        from hm2p.io.hdf5 import read_attrs

        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=200)
        pose_ds = self._make_pose_ds(200)
        corners = np.array([[149, 72], [764, 82], [757, 509], [143, 500]], dtype=np.float64)
        kwargs = {
            "pose_path": tmp_path / "fake_pose.h5",
            "timestamps_h5": ts_h5,
            "session_id": "off_animal_test",
            "tracker": "dlc",
            "orientation_deg": 0.0,
            "scale_mm_per_px": 0.5,
            "maze_corners_px": corners,
            "bad_behav_intervals": [],
        }

        self._setup_mocks(pose_ds)
        try:
            # default: 100 mm, here 200 px. The ears circle (400, 300) while the body
            # crosses the frame, so the ears are beyond the limit at both ends.
            run(output_path=tmp_path / "default.h5", **kwargs)
            attrs = read_attrs(tmp_path / "default.h5")
            assert float(attrs["max_dist_from_centre_mm"]) == 100.0
            assert 0.0 < float(attrs["off_animal_rejected_frac_left_ear"]) < 1.0
            assert float(attrs["off_animal_rejected_frac_mouse_center"]) == 0.0
            assert "off_animal_rejected_frac_nose_tip" not in attrs  # not in the pose file

            run(output_path=tmp_path / "wide.h5", max_dist_from_centre_mm=5000.0, **kwargs)
            attrs = read_attrs(tmp_path / "wide.h5")
            assert float(attrs["max_dist_from_centre_mm"]) == 5000.0
            assert float(attrs["off_animal_rejected_frac_left_ear"]) == 0.0

            run(output_path=tmp_path / "off.h5", max_dist_from_centre_mm=None, **kwargs)
            attrs = read_attrs(tmp_path / "off.h5")
            assert attrs["max_dist_from_centre_mm"] == "none"
            assert not [k for k in attrs if k.startswith("off_animal_rejected_frac_")]
        finally:
            _remove_mock_movement()

    def test_run_maze_frame_attrs(self, tmp_path: Path) -> None:
        """The outline, the inside fraction and extra attributes are stored."""
        from hm2p.io.hdf5 import read_attrs

        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=200)
        pose_ds = self._make_pose_ds(200)
        # the body crosses from (200, 100) to (600, 400): an outline around it
        corners = np.array([[100.0, 50.0], [800.0, 50.0], [800.0, 550.0], [100.0, 550.0]])
        kwargs = {
            "pose_path": tmp_path / "fake_pose.h5",
            "timestamps_h5": ts_h5,
            "session_id": "maze_frame_test",
            "tracker": "dlc",
            "scale_mm_per_px": 1.0,
            "bad_behav_intervals": [],
        }

        self._setup_mocks(pose_ds)
        try:
            run(
                output_path=tmp_path / "a.h5",
                orientation_deg=0.0,
                maze_corners_px=corners,
                extra_attrs={
                    "sheet_orientation_deg": 90.0,
                    "maze_roi_source": "raw",
                    "session_id": "must not replace",
                },
                **kwargs,
            )
            attrs = read_attrs(tmp_path / "a.h5")
            np.testing.assert_array_equal(attrs["maze_corners_px"], corners.ravel())
            assert 0.0 < float(attrs["maze_inside_frac"]) <= 1.0
            assert float(attrs["sheet_orientation_deg"]) == 90.0
            assert attrs["maze_roi_source"] == "raw"
            assert attrs["session_id"] == "maze_frame_test"

            # an outline that is nowhere near the animal: nothing inside
            run(
                output_path=tmp_path / "b.h5",
                orientation_deg=0.0,
                maze_corners_px=corners + 5000.0,
                **kwargs,
            )
            assert float(read_attrs(tmp_path / "b.h5")["maze_inside_frac"]) == 0.0

            run(
                output_path=tmp_path / "c.h5",
                orientation_deg=20.0,
                maze_corners_px=corners,
                **kwargs,
            )
            # the stored outline is the one that was passed, not the turned one
            np.testing.assert_array_equal(
                read_attrs(tmp_path / "c.h5")["maze_corners_px"], corners.ravel()
            )
        finally:
            _remove_mock_movement()

    def test_run_turns_the_camera_centre_with_the_keypoints(self, tmp_path: Path) -> None:
        """The camera centre is given in the video frame and turned about the same centre."""
        from unittest.mock import patch

        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=200)
        pose_ds = self._make_pose_ds(200)
        centre = rotation_centre(pose_ds)
        corners = np.array([[100.0, 50.0], [800.0, 50.0], [800.0, 550.0], [100.0, 550.0]])
        seen: list[tuple[float, float]] = []

        def fake_correct(ds, camera_center_px, camera_height_mm, bodypart_heights):
            seen.append(camera_center_px)
            return ds

        self._setup_mocks(pose_ds)
        try:
            with patch("hm2p.kinematics.perspective.correct_dataset_perspective", fake_correct):
                for angle in (0.0, 180.0):
                    run(
                        pose_path=tmp_path / "fake_pose.h5",
                        timestamps_h5=ts_h5,
                        session_id="camera_centre_test",
                        tracker="dlc",
                        orientation_deg=angle,
                        scale_mm_per_px=1.0,
                        maze_corners_px=corners,
                        bad_behav_intervals=[],
                        output_path=tmp_path / f"cam{int(angle)}.h5",
                        camera_center_px=(550.0, 260.0),
                    )
        finally:
            _remove_mock_movement()
        # two calls per run (filtered and raw pose), the same centre in both
        assert seen[0] == seen[1] == (550.0, 260.0)
        assert seen[2] == seen[3]
        np.testing.assert_allclose(
            seen[2], (2 * centre[0] - 550.0, 2 * centre[1] - 260.0), atol=1e-6
        )

    def test_run_plausibility_reasons_and_speed_gate(self, tmp_path: Path) -> None:
        """Reason arrays and attributes are stored; a jump of the body is removed."""
        from hm2p.io.hdf5 import read_attrs, read_h5
        from hm2p.kinematics.plausibility import REASON_OK, REASON_SPEED

        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=300)
        pose_ds = self._make_pose_ds(300)
        # the body is 300 px away for frames 150..152: far above 100 cm/s
        pos = pose_ds.position.values.copy()
        for kp in ("mid_back", "mouse_center", "tail_base"):
            pos[150:153, 0, KEYPOINTS.index(kp), 0] += 300.0
        pose_ds = pose_ds.assign(position=pose_ds.position.copy(data=pos))
        corners = np.array([[100.0, 50.0], [800.0, 50.0], [800.0, 550.0], [100.0, 550.0]])
        kwargs = {
            "pose_path": tmp_path / "fake_pose.h5",
            "timestamps_h5": ts_h5,
            "session_id": "plausibility_test",
            "tracker": "dlc",
            "orientation_deg": 0.0,
            "scale_mm_per_px": 1.0,
            "maze_corners_px": corners,
            "bad_behav_intervals": [],
            "max_dist_from_centre_mm": None,
        }

        self._setup_mocks(pose_ds)
        try:
            run(output_path=tmp_path / "on.h5", **kwargs)
            run(output_path=tmp_path / "off.h5", plausibility=None, **kwargs)
        finally:
            _remove_mock_movement()

        on, off = read_h5(tmp_path / "on.h5"), read_h5(tmp_path / "off.h5")
        a_on, a_off = read_attrs(tmp_path / "on.h5"), read_attrs(tmp_path / "off.h5")
        for d in (on, off):
            for key in ("hd_reason", "head_reason", "body_reason"):
                assert d[key].shape == (300,) and d[key].dtype == np.uint8
        # rules off: the jump is in the output
        assert np.isfinite(off["x_body_mm"]).all() and np.nanmax(off["speed_body_cm_s"]) > 100
        assert (off["body_reason"] == REASON_OK).all() and a_off["plausibility"] == "off"
        assert "plausibility_max_ahv_deg_s" not in a_off
        # rules on: the frames of the jump and two either side are removed
        gone = on["body_reason"] == REASON_SPEED
        assert gone[148:155].all() and not gone[:140].any() and not gone[165:].any()
        assert np.isnan(on["x_body_mm"][gone]).all() and np.isnan(on["x_maze"][gone]).all()
        assert np.nanmax(on["speed_body_cm_s"]) < 100
        assert a_on["plausibility"] == "on" and float(a_on["plausibility_max_ahv_deg_s"]) == 1500.0
        assert float(a_on["body_reason_frac_speed"]) == pytest.approx(gone.mean())
        assert float(a_on["hd_reason_frac_ok"]) == 1.0

    def test_run_writes_movement_state(self, tmp_path: Path) -> None:
        """The movement state, its measures and its limits are stored."""
        from hm2p.io.hdf5 import read_attrs, read_h5
        from hm2p.kinematics.movement_states import STATE_NAMES, MovementStateParams

        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=300)
        pose_ds = self._make_pose_ds(300)
        corners = np.array([[100.0, 50.0], [800.0, 50.0], [800.0, 550.0], [100.0, 550.0]])
        kwargs = {
            "pose_path": tmp_path / "fake_pose.h5",
            "timestamps_h5": ts_h5,
            "session_id": "movement_state_test",
            "tracker": "dlc",
            "orientation_deg": 0.0,
            "scale_mm_per_px": 1.0,
            "maze_corners_px": corners,
            "bad_behav_intervals": [],
        }
        self._setup_mocks(pose_ds)
        try:
            run(output_path=tmp_path / "default.h5", **kwargs)
            run(
                output_path=tmp_path / "strict.h5",
                movement_state_params=MovementStateParams(still_head_speed_cm_s=1e6),
                **kwargs,
            )
        finally:
            _remove_mock_movement()

        d, a = read_h5(tmp_path / "default.h5"), read_attrs(tmp_path / "default.h5")
        assert d["move_state"].shape == (300,) and d["move_state"].dtype == np.uint8
        assert set(np.unique(d["move_state"])) <= set(STATE_NAMES)
        for key in ("speed_head_smooth_cm_s", "speed_body_smooth_cm_s", "net_displacement_cm"):
            assert d[key].shape == (300,) and d[key].dtype == np.float32
        assert float(a["move_state_still_head_speed_cm_s"]) == 1.5
        assert float(a["move_state_travel_displacement_cm"]) == 1.5
        assert "0 still" in str(a["move_state_codes"]) and "255 unknown" in str(
            a["move_state_codes"]
        )
        fracs = [float(a[f"move_state_frac_{name}"]) for name in STATE_NAMES.values()]
        assert sum(fracs) == pytest.approx(1.0)
        # the stored frame-by-frame flag is unchanged by this
        assert d["active"].dtype == bool

        strict = read_h5(tmp_path / "strict.h5")
        known = strict["move_state"] != 255
        assert (strict["move_state"][known] == 0).all()
        assert float(read_attrs(tmp_path / "strict.h5")["move_state_still_head_speed_cm_s"]) == 1e6

    def test_run_provenance_attrs_default_unknown(self, tmp_path: Path) -> None:
        """dlc_model_name and dlc_snapshot default to 'unknown' when not provided."""
        from hm2p.io.hdf5 import read_attrs

        ts_h5 = tmp_path / "timestamps.h5"
        self._write_timestamps(ts_h5, n_cam=200)
        out_h5 = tmp_path / "kinematics.h5"
        pose_ds = self._make_pose_ds(200)
        corners = np.array([[149, 72], [764, 82], [757, 509], [143, 500]], dtype=np.float64)

        self._setup_mocks(pose_ds)
        try:
            run(
                pose_path=tmp_path / "fake_pose.h5",
                timestamps_h5=ts_h5,
                session_id="default_prov",
                tracker="dlc",
                orientation_deg=0.0,
                scale_mm_per_px=0.811,
                maze_corners_px=corners,
                bad_behav_intervals=[],
                output_path=out_h5,
                # no dlc_model_name or dlc_snapshot passed
            )

            attrs = read_attrs(out_h5)
            assert attrs["dlc_model_name"] == "unknown"
            assert attrs["dlc_snapshot"] == "unknown"
        finally:
            _remove_mock_movement()
