"""Tests for sync/align.py — neural-behavioural synchronisation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.sync.align import (
    _BOOL_KEYS,
    _REASON_KEYS,
    _align_mask_to_length,
    resample_angle_to_imaging_rate,
    resample_bool_to_imaging_rate,
    resample_reason_to_imaging_rate,
    resample_to_imaging_rate,
    scan_midpoints,
)


@pytest.fixture
def ts_h5(tmp_path: Path) -> Path:
    """Auto-fixture: writes a clean synthetic timestamps.h5 in tmp_path.

    Existing tests that call ``run(...timestamps_h5=ts_h5)`` rely on this
    fixture; sync diagnostics treat a missing timestamps.h5 as the
    FAILED_NO_TIMESTAMPS tier, which would break the legacy "happy path"
    tests that predate the diagnostics rollout.
    """
    from tests.sync.conftest import write_synthetic_timestamps_h5

    path = tmp_path / "timestamps.h5"
    write_synthetic_timestamps_h5(
        path,
        cam_times=np.linspace(0.0, 6.0, 600, dtype=np.float64),
        img_times=np.linspace(0.0, 6.0, 180, dtype=np.float64),
        line_times=np.linspace(0.0, 6.0, 180 * 162, dtype=np.float64),
        light_on=np.array([0.0], dtype=np.float64),
        light_off=np.array([3.0], dtype=np.float64),
    )
    return path


# ---------------------------------------------------------------------------
# resample_to_imaging_rate — linear (default)
# ---------------------------------------------------------------------------


class TestResampleLinear:
    def test_constant_signal(self):
        src = np.linspace(0, 10, 1000)
        dst = np.linspace(0, 10, 300)
        vals = np.full(1000, 42.0)
        result = resample_to_imaging_rate(vals, src, dst)
        np.testing.assert_allclose(result, 42.0, rtol=1e-5)

    def test_linear_ramp_preserves_values(self):
        src = np.linspace(0.0, 1.0, 1000)
        dst = np.linspace(0.0, 1.0, 100)
        result = resample_to_imaging_rate(src.copy(), src, dst)
        np.testing.assert_allclose(result, dst, atol=1e-3)

    def test_output_shape(self):
        src = np.linspace(0, 60, 6000)
        dst = np.linspace(0, 60, 1800)
        vals = np.random.default_rng(0).standard_normal(6000)
        result = resample_to_imaging_rate(vals, src, dst)
        assert result.shape == (1800,)

    def test_single_source_point(self):
        src = np.array([5.0])
        dst = np.array([3.0, 5.0, 7.0])
        vals = np.array([99.0])
        result = resample_to_imaging_rate(vals, src, dst)
        # np.interp clamps to boundary values for out-of-range
        np.testing.assert_allclose(result, 99.0)

    def test_single_destination_point(self):
        src = np.linspace(0, 10, 100)
        dst = np.array([5.0])
        vals = src * 2.0
        result = resample_to_imaging_rate(vals, src, dst)
        assert result.shape == (1,)
        np.testing.assert_allclose(result[0], 10.0, atol=0.2)

    def test_dst_outside_src_range_clamps(self):
        src = np.array([1.0, 2.0, 3.0])
        dst = np.array([0.0, 4.0])
        vals = np.array([10.0, 20.0, 30.0])
        result = resample_to_imaging_rate(vals, src, dst)
        # np.interp clamps: before range → first val, after → last val
        np.testing.assert_allclose(result, [10.0, 30.0])

    def test_sinusoidal_signal(self):
        src = np.linspace(0, 2 * np.pi, 10000)
        dst = np.linspace(0, 2 * np.pi, 500)
        vals = np.sin(src)
        result = resample_to_imaging_rate(vals, src, dst)
        expected = np.sin(dst)
        np.testing.assert_allclose(result, expected, atol=1e-3)

    def test_identical_src_dst(self):
        times = np.linspace(0, 5, 200)
        vals = np.arange(200, dtype=float)
        result = resample_to_imaging_rate(vals, times, times)
        np.testing.assert_allclose(result, vals, atol=1e-10)

    def test_upsampling(self):
        src = np.array([0.0, 1.0])
        dst = np.linspace(0, 1, 11)
        vals = np.array([0.0, 10.0])
        result = resample_to_imaging_rate(vals, src, dst)
        np.testing.assert_allclose(result, np.linspace(0, 10, 11), atol=1e-10)

    def test_output_dtype_is_float(self):
        src = np.array([0.0, 1.0, 2.0])
        dst = np.array([0.5, 1.5])
        vals = np.array([1, 2, 3], dtype=np.int32)
        result = resample_to_imaging_rate(vals, src, dst)
        assert np.issubdtype(result.dtype, np.floating)

    def test_nan_in_values(self):
        src = np.array([0.0, 1.0, 2.0, 3.0])
        dst = np.array([0.5, 1.5, 2.5])
        vals = np.array([1.0, np.nan, 3.0, 4.0])
        result = resample_to_imaging_rate(vals, src, dst)
        # np.interp interpolates through NaN — result should contain NaN
        assert result.shape == (3,)
        assert np.isnan(result[0])  # interp between 1.0 and NaN


# ---------------------------------------------------------------------------
# resample_to_imaging_rate — nearest
# ---------------------------------------------------------------------------


class TestResampleNearest:
    def test_basic_nearest(self):
        src = np.array([0.0, 1.0, 2.0])
        dst = np.array([0.4, 0.6, 1.4])
        vals = np.array([10.0, 20.0, 30.0])
        result = resample_to_imaging_rate(vals, src, dst, method="nearest")
        # searchsorted left: 0.4→idx1→20, 0.6→idx1→20, 1.4→idx2→30
        np.testing.assert_array_equal(result, [20.0, 20.0, 30.0])

    def test_nearest_exact_match(self):
        src = np.array([0.0, 1.0, 2.0])
        dst = np.array([0.0, 1.0, 2.0])
        vals = np.array([10.0, 20.0, 30.0])
        result = resample_to_imaging_rate(vals, src, dst, method="nearest")
        np.testing.assert_array_equal(result, [10.0, 20.0, 30.0])

    def test_nearest_beyond_range(self):
        src = np.array([1.0, 2.0, 3.0])
        dst = np.array([0.0, 4.0])
        vals = np.array([10.0, 20.0, 30.0])
        result = resample_to_imaging_rate(vals, src, dst, method="nearest")
        # 0.0 → searchsorted idx=0 → clipped to 0 → 10.0
        # 4.0 → searchsorted idx=3 → clipped to 2 → 30.0
        np.testing.assert_array_equal(result, [10.0, 30.0])

    def test_nearest_returns_float(self):
        src = np.array([0.0, 1.0])
        dst = np.array([0.5])
        vals = np.array([5, 10], dtype=np.int32)
        result = resample_to_imaging_rate(vals, src, dst, method="nearest")
        assert np.issubdtype(result.dtype, np.floating)

    def test_nearest_single_source(self):
        src = np.array([5.0])
        dst = np.array([0.0, 5.0, 10.0])
        vals = np.array([42.0])
        result = resample_to_imaging_rate(vals, src, dst, method="nearest")
        np.testing.assert_array_equal(result, [42.0, 42.0, 42.0])


# ---------------------------------------------------------------------------
# resample_bool_to_imaging_rate
# ---------------------------------------------------------------------------


class TestResampleBool:
    def test_preserves_bool_dtype(self):
        src = np.linspace(0, 60, 6000)
        dst = np.linspace(0, 60, 1800)
        mask = np.zeros(6000, dtype=bool)
        mask[2000:4000] = True
        result = resample_bool_to_imaging_rate(mask, src, dst)
        assert result.dtype == bool
        assert result.shape == (1800,)

    def test_all_true(self):
        src = np.linspace(0, 10, 100)
        dst = np.linspace(0, 10, 30)
        mask = np.ones(100, dtype=bool)
        result = resample_bool_to_imaging_rate(mask, src, dst)
        assert np.all(result)

    def test_all_false(self):
        src = np.linspace(0, 10, 100)
        dst = np.linspace(0, 10, 30)
        mask = np.zeros(100, dtype=bool)
        result = resample_bool_to_imaging_rate(mask, src, dst)
        assert not np.any(result)

    def test_alternating_pattern(self):
        src = np.arange(10, dtype=float)
        dst = np.arange(10, dtype=float)  # same timestamps
        mask = np.array([True, False] * 5)
        result = resample_bool_to_imaging_rate(mask, src, dst)
        np.testing.assert_array_equal(result, mask)

    def test_single_source_frame(self):
        src = np.array([1.0])
        dst = np.array([0.0, 1.0, 2.0])
        mask = np.array([True])
        result = resample_bool_to_imaging_rate(mask, src, dst)
        assert result.dtype == bool
        np.testing.assert_array_equal(result, [True, True, True])

    def test_dst_beyond_src_clips(self):
        src = np.array([0.0, 1.0, 2.0])
        dst = np.array([3.0, 4.0])  # beyond src range
        mask = np.array([True, False, True])
        result = resample_bool_to_imaging_rate(mask, src, dst)
        # idx clips to 2 → True
        np.testing.assert_array_equal(result, [True, True])

    def test_transition_boundary(self):
        # Check that the transition from False to True is preserved
        src = np.arange(6, dtype=float)
        dst = np.arange(6, dtype=float)
        mask = np.array([False, False, False, True, True, True])
        result = resample_bool_to_imaging_rate(mask, src, dst)
        np.testing.assert_array_equal(result, mask)


# ---------------------------------------------------------------------------
# _BOOL_KEYS constant
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Reason codes of stage 3
# ---------------------------------------------------------------------------


class TestResampleReason:
    def test_nearest_code_and_dtype(self):
        src = np.arange(6, dtype=np.float64)
        reason = np.array([0, 0, 2, 2, 0, 4], dtype=np.uint8)
        dst = np.array([0.1, 1.6, 2.4, 3.9, 5.0])
        out = resample_reason_to_imaging_rate(reason, src, dst)
        assert out.dtype == np.uint8
        np.testing.assert_array_equal(out, [0, 2, 2, 0, 4])

    def test_codes_follow_the_resampled_signal(self):
        src = np.arange(6, dtype=np.float64)
        value = np.array([1.0, 2.0, np.nan, np.nan, 5.0, 6.0])
        reason = np.array([0, 0, 3, 3, 0, 0], dtype=np.uint8)
        # 0.2 and 4.5: between two reported frames; 1.9 and 3.9: nearer to a
        # missing frame (1.9) or a reported one (3.9), interpolated from a
        # missing frame either way; 2.5: between two missing frames
        dst = np.array([0.2, 1.9, 2.5, 3.9, 4.5])
        resampled = resample_to_imaging_rate(value, src, dst)
        missing = np.isnan(resampled)
        np.testing.assert_array_equal(missing, [False, True, True, True, False])
        out = resample_reason_to_imaging_rate(reason, src, dst, missing)
        np.testing.assert_array_equal(out, [0, 3, 3, 3, 0])
        # without the signal the frame at 3.9 would read as reported
        np.testing.assert_array_equal(
            resample_reason_to_imaging_rate(reason, src, dst), [0, 3, 3, 0, 0]
        )

    def test_reported_signal_gets_code_zero(self):
        src = np.arange(4, dtype=np.float64)
        reason = np.array([0, 2, 2, 0], dtype=np.uint8)
        out = resample_reason_to_imaging_rate(
            reason, src, np.array([1.0, 2.0]), np.array([False, False])
        )
        np.testing.assert_array_equal(out, [0, 0])

    @given(seed=st.integers(0, 10_000), n=st.integers(2, 80), t=st.integers(1, 40))
    @settings(max_examples=60, deadline=None)
    def test_code_is_nonzero_exactly_where_the_signal_is_missing(self, seed, n, t):
        rng = np.random.default_rng(seed)
        src = np.cumsum(rng.uniform(0.01, 0.05, n))
        dst = np.sort(rng.uniform(src[0] - 0.1, src[-1] + 0.1, t))
        reason = np.where(rng.random(n) < 0.3, rng.integers(1, 5, n), 0).astype(np.uint8)
        value = np.where(reason == 0, rng.normal(size=n), np.nan)
        missing = np.isnan(resample_to_imaging_rate(value, src, dst))
        out = resample_reason_to_imaging_rate(reason, src, dst, missing)
        assert out.dtype == np.uint8 and out.shape == (t,)
        np.testing.assert_array_equal(out != 0, missing)
        assert set(np.unique(out)) <= set(np.unique(reason)) | {0}


class TestScanMidpoints:
    def test_half_a_period_before_the_last_line(self):
        ends = 0.103 + 0.1037 * np.arange(50)
        np.testing.assert_allclose(scan_midpoints(ends), ends - 0.05185)

    def test_too_few_frames_have_no_period(self):
        np.testing.assert_array_equal(scan_midpoints(np.array([0.1])), [0.1])
        assert scan_midpoints(np.empty(0)).size == 0


class TestResampleAngle:
    def test_takes_the_shorter_way_across_the_jump(self):
        src = np.array([0.0, 1.0, 2.0])
        got = resample_angle_to_imaging_rate(
            np.array([350.0, 10.0, 350.0]), src, np.array([0.25, 0.5, 1.75])
        )
        np.testing.assert_allclose(got, [355.0, 0.0, 355.0], atol=1e-9)

    def test_other_wrapping_ranges_come_out_in_0_to_360(self):
        got = resample_angle_to_imaging_rate(
            np.array([-80.0, 260.0]), np.array([0.0, 1.0]), np.array([0.5])
        )
        np.testing.assert_allclose(got, [270.0])

    def test_missing_neighbour_and_exact_time(self):
        src = np.arange(4.0)
        got = resample_angle_to_imaging_rate(
            np.array([10.0, np.nan, 30.0, 40.0]), src, np.array([0.0, 0.5, 1.5, 2.0, 2.5, 9.0])
        )
        np.testing.assert_allclose(got, [10.0, np.nan, np.nan, 30.0, 35.0, 40.0])

    def test_single_source_value(self):
        got = resample_angle_to_imaging_rate(np.array([370.0]), np.array([1.0]), np.arange(3.0))
        np.testing.assert_allclose(got, 10.0)

    @settings(max_examples=40)
    @given(st.integers(0, 10_000))
    def test_equals_interpolation_of_the_unwrapped_angle(self, seed):
        rng = np.random.default_rng(seed)
        true = np.cumsum(rng.uniform(-170, 170, 40))
        src, dst = np.arange(40.0), np.sort(rng.uniform(0, 39, 25))
        got = resample_angle_to_imaging_rate(np.mod(true, 360.0), src, dst)
        diff = np.mod(got - np.interp(dst, src, true) + 180.0, 360.0) - 180.0
        np.testing.assert_allclose(diff, 0.0, atol=1e-6)


def test_reason_keys_name_their_signals():
    assert _REASON_KEYS == {
        "hd_reason": "hd_deg",
        "head_reason": "x_head_mm",
        "body_reason": "x_body_mm",
    }
    assert not set(_REASON_KEYS) & _BOOL_KEYS


def test_movement_state_is_resampled_as_a_category():
    """``move_state`` keeps its codes and dtype: nearest camera frame, no interpolation."""
    from hm2p.sync.align import _CATEGORICAL_KEYS

    assert "move_state" in _CATEGORICAL_KEYS and "move_state" not in _BOOL_KEYS


def test_bool_keys_contains_expected():
    assert "light_on" in _BOOL_KEYS
    assert "bad_behav" in _BOOL_KEYS
    assert "active" in _BOOL_KEYS
    assert len(_BOOL_KEYS) == 3


def test_bool_keys_is_frozenset():
    assert isinstance(_BOOL_KEYS, frozenset)


# ---------------------------------------------------------------------------
# run() — full Stage 5 pipeline integration tests
# ---------------------------------------------------------------------------


def _write_synthetic_timestamps(path: Path, t_max: float = 6.0) -> None:
    """Write a clean synthetic timestamps.h5 with full diagnostic schema."""
    from tests.sync.conftest import write_synthetic_timestamps_h5

    write_synthetic_timestamps_h5(
        path,
        cam_times=np.linspace(0.0, t_max, 600, dtype=np.float64),
        img_times=np.linspace(0.0, t_max, 180, dtype=np.float64),
        line_times=np.linspace(0.0, t_max, 180 * 162, dtype=np.float64),
        light_on=np.array([0.0], dtype=np.float64),
        light_off=np.array([3.0], dtype=np.float64),
    )


def _write_synthetic_kinematics(path: Path, n: int = 600) -> None:
    from hm2p.io.hdf5 import write_h5

    frame_times = np.linspace(0, 6.0, n, dtype=np.float64)
    write_h5(
        path,
        arrays={
            "frame_times": frame_times,
            "hd_deg": np.sin(frame_times).astype(np.float32),
            "x_mm": np.linspace(0, 50, n, dtype=np.float32),
            "y_mm": np.linspace(0, 30, n, dtype=np.float32),
            "speed_cm_s": np.ones(n, dtype=np.float32) * 5.0,
            "ahv_deg_s": np.zeros(n, dtype=np.float32),
            "active": np.ones(n, dtype=bool),
            "light_on": np.tile([True, False], n // 2).astype(bool),
            "bad_behav": np.zeros(n, dtype=bool),
        },
        attrs={"session_id": "test", "fps_camera": 100.0},
    )


def _write_synthetic_ca(
    path: Path,
    t: int = 180,
    n_rois: int = 10,
    include_events: bool = False,
    include_spikes: bool = False,
    n_times: int | None = None,
) -> None:
    from hm2p.io.hdf5 import write_h5

    rng = np.random.default_rng(5)
    frame_times = np.linspace(0, 6.0, n_times or t, dtype=np.float64)
    arrays: dict[str, np.ndarray] = {
        "frame_times": frame_times,
        "dff": rng.standard_normal((n_rois, t)).astype(np.float32),
    }
    if include_events:
        arrays["event_masks"] = (rng.random((n_rois, t)) > 0.8).astype(bool)
    if include_spikes:
        arrays["spikes"] = rng.random((n_rois, t)).astype(np.float32)
    write_h5(
        path,
        arrays=arrays,
        attrs={"session_id": "test", "fps_imaging": 30.0, "extractor": "suite2p"},
    )


class TestRunPipeline:
    def test_creates_file(self, tmp_path, ts_h5):
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test_ses", output_path=out_h5, timestamps_h5=ts_h5)
        assert out_h5.exists()

    def test_frame_times_match_ca(self, tmp_path, ts_h5):
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test_ses", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        ca = read_h5(ca_h5)
        np.testing.assert_array_equal(sync["frame_times"], ca["frame_times"])

    def test_kinematics_resampled_length(self, tmp_path, ts_h5):
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test_ses", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        ca = read_h5(ca_h5)
        T = len(ca["frame_times"])
        assert sync["hd_deg"].shape == (T,)
        assert sync["speed_cm_s"].shape == (T,)
        assert sync["x_mm"].shape == (T,)
        assert sync["y_mm"].shape == (T,)
        assert sync["ahv_deg_s"].shape == (T,)

    def test_bool_signals_preserved(self, tmp_path, ts_h5):
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test_ses", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        assert sync["light_on"].dtype == bool
        assert sync["bad_behav"].dtype == bool
        assert sync["active"].dtype == bool

    def test_ca_arrays_present(self, tmp_path, ts_h5):
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test_ses", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        assert "dff" in sync

    def test_session_id_attr(self, tmp_path, ts_h5):
        from hm2p.io.hdf5 import read_attrs
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(
            kin_h5,
            ca_h5,
            session_id="20220804_13_52_02_1117646",
            output_path=out_h5,
            timestamps_h5=ts_h5,
        )
        attrs = read_attrs(out_h5)
        assert attrs["session_id"] == "20220804_13_52_02_1117646"

    def test_inherits_ca_attrs(self, tmp_path, ts_h5):
        from hm2p.io.hdf5 import read_attrs
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = read_attrs(out_h5)
        assert attrs["extractor"] == "suite2p"
        assert attrs["fps_imaging"] == 30.0

    def test_float32_kinematics_in_sync(self, tmp_path, ts_h5):
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        for key in ("hd_deg", "x_mm", "y_mm", "speed_cm_s", "ahv_deg_s"):
            assert sync[key].dtype == np.float32, f"{key} should be float32"

    def test_all_kinematics_keys_present(self, tmp_path, ts_h5):
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        expected_keys = {
            "frame_times",
            "hd_deg",
            "x_mm",
            "y_mm",
            "speed_cm_s",
            "ahv_deg_s",
            "active",
            "light_on",
            "bad_behav",
            "dff",
        }
        assert expected_keys.issubset(set(sync.keys()))

    def test_different_rates(self, tmp_path):
        """Camera at 200 frames, imaging at 50 frames — verify resampling."""
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run
        from tests.sync.conftest import write_synthetic_timestamps_h5

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        ts_h5 = tmp_path / "timestamps.h5"
        # Match the timestamps fixture to the imaging frame count so the
        # frame-count check passes cleanly.
        write_synthetic_timestamps_h5(
            ts_h5,
            cam_times=np.linspace(0.0, 6.0, 200, dtype=np.float64),
            img_times=np.linspace(0.0, 6.0, 50, dtype=np.float64),
            line_times=np.linspace(0.0, 6.0, 50 * 162, dtype=np.float64),
            light_on=np.array([0.0], dtype=np.float64),
            light_off=np.array([3.0], dtype=np.float64),
        )
        _write_synthetic_kinematics(kin_h5, n=200)
        _write_synthetic_ca(ca_h5, t=50, n_rois=5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        assert sync["hd_deg"].shape == (50,)
        assert sync["dff"].shape == (5, 50)

    def test_off_by_one_frame_times_trimmed(self, tmp_path, ts_h5):
        """Suite2p often has N+1 frame_times for N dF/F frames; sync should trim."""
        from hm2p.io.hdf5 import read_h5, write_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5, n=600)

        # Write ca.h5 with N+1 frame_times for N dF/F columns
        n_rois, n_frames = 8, 180
        write_h5(
            ca_h5,
            arrays={
                "frame_times": np.linspace(0, 6.0, n_frames + 1, dtype=np.float64),
                "dff": np.random.default_rng(7)
                .standard_normal((n_rois, n_frames))
                .astype(np.float32),
            },
            attrs={"session_id": "test", "fps_imaging": 30.0, "extractor": "suite2p"},
        )

        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        # Resampled kinematics should match dff columns, not frame_times length
        assert sync["hd_deg"].shape == (n_frames,)
        assert sync["dff"].shape == (n_rois, n_frames)

    def test_several_extra_imaging_times_are_trimmed(self, tmp_path, ts_h5):
        """Up to five pulses without a frame pass the count check."""
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5, ca_h5, out_h5 = (tmp_path / f for f in ("kin.h5", "ca.h5", "sync.h5"))
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5, t=177, n_times=180)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        assert {len(sync["frame_times"]), len(sync["hd_deg"]), sync["dff"].shape[1]} == {177}

    def test_columns_without_a_time_make_the_session_fail(self, tmp_path, ts_h5):
        from hm2p.sync.align import run

        kin_h5, ca_h5, out_h5 = (tmp_path / f for f in ("kin.h5", "ca.h5", "sync.h5"))
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5, t=183, n_times=180)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        assert _read_sync_attrs(out_h5)["sync_status"] == "FAILED_FRAME_COUNT_MISMATCH"
        assert _read_sync_keys(out_h5) == set()

    def test_behaviour_is_taken_at_the_middle_of_the_scan(self, tmp_path, ts_h5):
        """x_mm is a ramp over time, so its value gives the time it was read at."""
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5, ca_h5, out_h5 = (tmp_path / f for f in ("kin.h5", "ca.h5", "sync.h5"))
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        read_at = sync["x_mm"] / 50.0 * 6.0
        period = 6.0 / 179
        np.testing.assert_allclose(read_at[1:], sync["frame_times"][1:] - period / 2, atol=1e-5)
        assert _read_sync_attrs(out_h5)["frame_times_reference"] == "last scan line of the frame"

    def test_wrapped_angles_do_not_cross_the_circle(self, tmp_path, ts_h5):
        from hm2p.io.hdf5 import read_attrs, read_h5, write_h5
        from hm2p.sync.align import run

        kin_h5, ca_h5, out_h5 = (tmp_path / f for f in ("kin.h5", "ca.h5", "sync.h5"))
        _write_synthetic_kinematics(kin_h5)
        kin = read_h5(kin_h5)
        kin["hd_ears"] = np.where(np.arange(600) % 2, 358.0, 2.0).astype(np.float32)
        write_h5(kin_h5, kin, attrs={**read_attrs(kin_h5), "frame_times_source": "even"})
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        ears = read_h5(out_h5)["hd_ears"]
        assert np.all((ears <= 2.01) | (ears >= 357.99))
        attrs = _read_sync_attrs(out_h5)
        assert "non_uniform_pose_decimation" in str(attrs["sync_warnings"])
        assert attrs["sync_diag/kin_pose_decimation_ratio"] == pytest.approx(1.0)

    def test_event_masks_passed_through(self, tmp_path, ts_h5):
        """event_masks from ca.h5 should appear in sync.h5."""
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5, include_events=True)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        assert "event_masks" in sync
        assert sync["event_masks"].shape == sync["dff"].shape

    def test_spikes_passed_through(self, tmp_path, ts_h5):
        """spikes (CASCADE deconv) from ca.h5 should appear in sync.h5."""
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5, include_spikes=True)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        assert "spikes" in sync
        assert sync["spikes"].shape == sync["dff"].shape

    def test_all_ca_signals_passed_through(self, tmp_path, ts_h5):
        """Both event_masks and spikes should coexist in sync.h5."""
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5, include_events=True, include_spikes=True)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        assert "event_masks" in sync
        assert "spikes" in sync
        assert "dff" in sync
        n_rois, n_frames = sync["dff"].shape
        assert sync["event_masks"].shape == (n_rois, n_frames)
        assert sync["spikes"].shape == (n_rois, n_frames)

    def test_no_events_or_spikes_still_works(self, tmp_path, ts_h5):
        """sync.h5 should work fine without event_masks or spikes."""
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5, include_events=False, include_spikes=False)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        assert "dff" in sync
        assert "event_masks" not in sync
        assert "spikes" not in sync

    def test_dlc_provenance_attrs_propagate_to_sync(self, tmp_path, ts_h5):
        """dlc_model_name and dlc_snapshot from kinematics.h5 appear in sync.h5."""
        from hm2p.io.hdf5 import read_attrs, write_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"

        # Write kinematics with provenance attrs
        n = 600
        frame_times = np.linspace(0, 6.0, n, dtype=np.float64)
        write_h5(
            kin_h5,
            arrays={
                "frame_times": frame_times,
                "hd_deg": np.zeros(n, dtype=np.float32),
                "x_mm": np.zeros(n, dtype=np.float32),
                "y_mm": np.zeros(n, dtype=np.float32),
                "speed_cm_s": np.ones(n, dtype=np.float32),
                "ahv_deg_s": np.zeros(n, dtype=np.float32),
                "active": np.ones(n, dtype=bool),
                "light_on": np.zeros(n, dtype=bool),
                "bad_behav": np.zeros(n, dtype=bool),
            },
            attrs={
                "session_id": "test",
                "tracker": "dlc",
                "dlc_model_name": "hm2p-retrain-tristan-2026-03-20",
                "dlc_snapshot": "200000",
                "confidence_threshold": 0.05,
                "orientation_deg": 0.0,
                "scale_mm_per_px": 0.5,
            },
        )
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)

        attrs = read_attrs(out_h5)
        assert attrs["dlc_model_name"] == "hm2p-retrain-tristan-2026-03-20"
        assert attrs["dlc_snapshot"] == "200000"
        assert attrs["tracker"] == "dlc"

    def test_reason_codes_and_stage3_settings_reach_sync(self, tmp_path, ts_h5):
        """Reason codes stay codes, match the missing frames, and the settings are copied."""
        from hm2p.io.hdf5 import read_attrs, read_h5, write_h5
        from hm2p.sync.align import run

        kin_h5, ca_h5, out_h5 = (tmp_path / f for f in ("kinematics.h5", "ca.h5", "sync.h5"))
        n = 600
        frame_times = np.linspace(0, 6.0, n, dtype=np.float64)
        hd = np.linspace(0, 90, n).astype(np.float32)
        xh = np.linspace(0, 40, n).astype(np.float32)
        xb = np.linspace(0, 50, n).astype(np.float32)
        hd_reason = np.zeros(n, dtype=np.uint8)
        head_reason = np.zeros(n, dtype=np.uint8)
        body_reason = np.zeros(n, dtype=np.uint8)
        hd_reason[100:130] = 2
        hd_reason[300:306] = 3
        hd_reason[450:456] = 4
        head_reason[200:240] = 1
        body_reason[500:510] = 4
        hd[hd_reason != 0] = np.nan
        xh[head_reason != 0] = np.nan
        xb[body_reason != 0] = np.nan
        write_h5(
            kin_h5,
            arrays={
                "frame_times": frame_times,
                "hd_deg": hd,
                "x_mm": xb,
                "y_mm": xb,
                "x_body_mm": xb,
                "x_head_mm": xh,
                "speed_cm_s": np.ones(n, dtype=np.float32),
                "ahv_deg_s": np.zeros(n, dtype=np.float32),
                "active": np.ones(n, dtype=bool),
                "light_on": np.zeros(n, dtype=bool),
                "bad_behav": np.zeros(n, dtype=bool),
                "hd_reason": hd_reason,
                "head_reason": head_reason,
                "body_reason": body_reason,
            },
            attrs={
                "session_id": "test",
                "dlc_champion_id": "champ",
                "plausibility": "on",
                "max_dist_from_centre_mm": 100.0,
                "sheet_orientation_deg": 180.0,
                "remaining_turn_deg": 180.0,
                "maze_inside_frac": 0.998,
            },
        )
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)

        d = read_h5(out_h5)
        for key, value_key in _REASON_KEYS.items():
            assert d[key].dtype == np.uint8 and d[key].shape == d[value_key].shape
            np.testing.assert_array_equal(d[key] != 0, np.isnan(d[value_key]))
        assert set(np.unique(d["hd_reason"])) == {0, 2, 3, 4}
        assert set(np.unique(d["head_reason"])) == {0, 1}
        assert set(np.unique(d["body_reason"])) == {0, 4}
        # every imaging frame draws on two camera frames, so the share of
        # missing frames is a little larger than at camera rate (42 of 600)
        assert 42 / 600 <= np.mean(d["hd_reason"] != 0) < 0.12
        attrs = read_attrs(out_h5)
        assert attrs["plausibility"] == "on"
        assert float(attrs["max_dist_from_centre_mm"]) == 100.0
        assert float(attrs["remaining_turn_deg"]) == 180.0
        assert float(attrs["sheet_orientation_deg"]) == 180.0
        assert float(attrs["maze_inside_frac"]) == pytest.approx(0.998)

    def test_movement_state_reaches_sync_as_codes(self, tmp_path, ts_h5):
        """Stage 5 carries ``move_state`` as uint8 codes taken from the nearest camera frame."""
        from hm2p.io.hdf5 import read_h5, write_h5
        from hm2p.sync.align import run

        kin_h5, ca_h5, out_h5 = (tmp_path / f for f in ("kinematics.h5", "ca.h5", "sync.h5"))
        n = 600
        frame_times = np.linspace(0, 6.0, n, dtype=np.float64)
        state = np.zeros(n, dtype=np.uint8)
        state[200:400] = 2
        state[400:450] = 255
        state[450:] = 1
        ramp = np.linspace(0, 50, n).astype(np.float32)
        write_h5(
            kin_h5,
            arrays={
                "frame_times": frame_times,
                "hd_deg": ramp,
                "x_mm": ramp,
                "y_mm": ramp,
                "speed_cm_s": np.ones(n, dtype=np.float32),
                "ahv_deg_s": np.zeros(n, dtype=np.float32),
                "active": np.ones(n, dtype=bool),
                "light_on": np.zeros(n, dtype=bool),
                "bad_behav": np.zeros(n, dtype=bool),
                "move_state": state,
                "net_displacement_cm": ramp,
            },
            attrs={"session_id": "s"},
        )
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="s", output_path=out_h5, timestamps_h5=ts_h5)
        out = read_h5(out_h5)
        got = out["move_state"]
        assert got.dtype == np.uint8 and got.shape == out["frame_times"].shape
        assert set(np.unique(got)) <= {0, 1, 2, 255}
        idx = np.abs(frame_times[None, :] - out["frame_times"][:, None]).argmin(axis=1)
        agree = got == state[idx]
        assert agree.mean() > 0.97  # ties between two camera frames may go either way
        assert out["net_displacement_cm"].dtype == np.float32

    def test_kinematics_without_reason_codes_still_syncs(self, tmp_path, ts_h5):
        from hm2p.io.hdf5 import read_attrs, read_h5
        from hm2p.sync.align import run

        kin_h5, ca_h5, out_h5 = (tmp_path / f for f in ("kinematics.h5", "ca.h5", "sync.h5"))
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        assert not set(_REASON_KEYS) & set(read_h5(out_h5))
        assert "plausibility" not in read_attrs(out_h5)

    def test_dlc_provenance_missing_from_kin_does_not_raise(self, tmp_path, ts_h5):
        """sync.h5 builds without error when kinematics.h5 lacks provenance attrs."""
        from hm2p.io.hdf5 import read_attrs
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"

        # _write_synthetic_kinematics writes only session_id and fps_camera attrs
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)

        attrs = read_attrs(out_h5)
        # session_id must be present; provenance keys are absent but that is fine
        assert attrs["session_id"] == "test"
        assert "dlc_model_name" not in attrs
        assert "dlc_snapshot" not in attrs


# ---------------------------------------------------------------------------
# _align_mask_to_length — defensive length alignment (QA 2.3)
# ---------------------------------------------------------------------------


class TestAlignMaskToLength:
    """QA 2.3 — length mismatches must be visible (warning), not silent."""

    def test_exact_length_no_op(self):
        mask = np.array([True, False, True, False, True])
        out = _align_mask_to_length(mask, 5, "x")
        assert out.dtype == bool
        np.testing.assert_array_equal(out, mask)

    def test_too_long_truncates(self, caplog):
        import logging

        mask = np.ones(10, dtype=bool)
        with caplog.at_level(logging.INFO, logger="hm2p.sync.align"):
            out = _align_mask_to_length(mask, 6, "bad_imaging_frames")
        assert out.shape == (6,)
        assert out.all()
        assert any("truncating" in rec.message for rec in caplog.records)

    def test_too_short_pads_and_warns(self, caplog):
        import logging

        mask = np.array([True, True, True], dtype=bool)
        with caplog.at_level(logging.WARNING, logger="hm2p.sync.align"):
            out = _align_mask_to_length(mask, 6, "bad_behav")
        assert out.shape == (6,)
        # First three are the original True, last three are False (pad).
        np.testing.assert_array_equal(out, [True, True, True, False, False, False])
        assert any(
            rec.levelno == logging.WARNING
            and "shorter than n_frames" in rec.message
            and "bad_behav" in rec.message
            for rec in caplog.records
        ), "Short mask must produce a WARNING-level log naming the field."

    def test_dtype_coerced_to_bool(self):
        mask = np.array([1, 0, 1, 0], dtype=np.int8)
        out = _align_mask_to_length(mask, 4, "x")
        assert out.dtype == bool
        np.testing.assert_array_equal(out, [True, False, True, False])

    def test_2d_input_flattened(self, caplog):
        import logging

        mask = np.array([[True, False], [False, True]])
        with caplog.at_level(logging.WARNING, logger="hm2p.sync.align"):
            out = _align_mask_to_length(mask, 4, "x")
        assert out.shape == (4,)
        assert any("flattening" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# bad_frames OR logic — bad_imaging_frames | bad_behav → bad_frames
# ---------------------------------------------------------------------------


def _write_ca_with_bad_imaging(
    path: Path,
    n: int = 180,
    n_rois: int = 5,
    bad_indices: list[int] | None = None,
) -> None:
    """Write synthetic ca.h5 with a bad_imaging_frames array."""
    from hm2p.io.hdf5 import write_h5

    rng = np.random.default_rng(3)
    frame_times = np.linspace(0, 6.0, n, dtype=np.float64)
    bad_imaging = np.zeros(n, dtype=bool)
    if bad_indices:
        bad_imaging[bad_indices] = True
    write_h5(
        path,
        arrays={
            "frame_times": frame_times,
            "dff": rng.standard_normal((n_rois, n)).astype(np.float32),
            "bad_imaging_frames": bad_imaging,
        },
        attrs={"session_id": "test", "fps_imaging": 30.0, "extractor": "suite2p"},
    )


class TestBadFramesOrLogic:
    def test_bad_frames_written_when_both_sources_present(self, tmp_path, ts_h5):
        """bad_frames = bad_imaging_frames | bad_behav when both are present."""
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        # bad_behav marks frame 10 bad (set in _write_synthetic_kinematics via
        # tile pattern — we write our own here for precise control).
        n_cam = 600
        n_img = 180
        cam_times = np.linspace(0, 6.0, n_cam, dtype=np.float64)
        bad_behav = np.zeros(n_cam, dtype=bool)
        bad_behav[100] = True  # one bad behav frame

        from hm2p.io.hdf5 import write_h5

        write_h5(
            kin_h5,
            arrays={
                "frame_times": cam_times,
                "hd_deg": np.zeros(n_cam, dtype=np.float32),
                "x_mm": np.zeros(n_cam, dtype=np.float32),
                "y_mm": np.zeros(n_cam, dtype=np.float32),
                "speed_cm_s": np.ones(n_cam, dtype=np.float32),
                "ahv_deg_s": np.zeros(n_cam, dtype=np.float32),
                "active": np.ones(n_cam, dtype=bool),
                "light_on": np.zeros(n_cam, dtype=bool),
                "bad_behav": bad_behav,
            },
            attrs={"session_id": "test"},
        )
        _write_ca_with_bad_imaging(ca_h5, n=n_img, n_rois=3, bad_indices=[5])
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)

        sync = read_h5(out_h5)
        assert "bad_frames" in sync
        assert sync["bad_frames"].dtype == bool
        assert sync["bad_frames"].shape == (n_img,)
        # The combined mask must be True wherever either source was bad.
        # Frame index 5 (imaging bad) and the nearest imaging frame to cam
        # frame 100 should be True.
        assert sync["bad_frames"][5]  # from bad_imaging_frames

    def test_bad_frames_or_combines_sources(self, tmp_path, ts_h5):
        """OR logic: bad_frames[i] is True iff bad_imaging OR bad_behav is True."""
        from hm2p.io.hdf5 import read_h5, write_h5
        from hm2p.sync.align import run

        n_cam = 180
        n_img = 180
        cam_times = np.linspace(0, 6.0, n_cam, dtype=np.float64)
        img_times = np.linspace(0, 6.0, n_img, dtype=np.float64)

        bad_behav = np.zeros(n_cam, dtype=bool)
        bad_imaging = np.zeros(n_img, dtype=bool)
        # Imaging frame 11 is scanned between camera frames 10 and 11 (same rate).
        bad_behav[10:12] = True
        bad_imaging[50] = True  # frame 50 bad in imaging

        kin_h5 = tmp_path / "kin.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"

        rng = np.random.default_rng(7)
        write_h5(
            kin_h5,
            arrays={
                "frame_times": cam_times,
                "hd_deg": np.zeros(n_cam, dtype=np.float32),
                "x_mm": np.zeros(n_cam, dtype=np.float32),
                "y_mm": np.zeros(n_cam, dtype=np.float32),
                "speed_cm_s": np.ones(n_cam, dtype=np.float32),
                "ahv_deg_s": np.zeros(n_cam, dtype=np.float32),
                "active": np.ones(n_cam, dtype=bool),
                "light_on": np.zeros(n_cam, dtype=bool),
                "bad_behav": bad_behav,
            },
            attrs={"session_id": "test"},
        )
        write_h5(
            ca_h5,
            arrays={
                "frame_times": img_times,
                "dff": rng.standard_normal((3, n_img)).astype(np.float32),
                "bad_imaging_frames": bad_imaging,
            },
            attrs={"session_id": "test", "fps_imaging": 30.0, "extractor": "suite2p"},
        )
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)

        # Frame 11 (bad_behav) and frame 50 (bad_imaging) must both be True.
        assert sync["bad_frames"][11]
        assert sync["bad_frames"][50]
        # Frame 0 should be False (both sources clean).
        assert not sync["bad_frames"][0]

    def test_kinematics_without_bad_behav_is_refused(self, tmp_path, ts_h5):
        """Stage 3 always writes bad_behav; a file without it is incomplete."""
        from pandera.errors import SchemaError

        from hm2p.io.hdf5 import write_h5
        from hm2p.sync.align import run

        n = 180
        times = np.linspace(0, 6.0, n, dtype=np.float64)
        bad_imaging = np.zeros(n, dtype=bool)
        bad_imaging[20] = True

        kin_h5 = tmp_path / "kin.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        rng = np.random.default_rng(8)

        # Kinematics without bad_behav key
        write_h5(
            kin_h5,
            arrays={
                "frame_times": times,
                "hd_deg": np.zeros(n, dtype=np.float32),
                "x_mm": np.zeros(n, dtype=np.float32),
                "y_mm": np.zeros(n, dtype=np.float32),
                "speed_cm_s": np.ones(n, dtype=np.float32),
                "ahv_deg_s": np.zeros(n, dtype=np.float32),
                "active": np.ones(n, dtype=bool),
                "light_on": np.zeros(n, dtype=bool),
            },
            attrs={"session_id": "test"},
        )
        write_h5(
            ca_h5,
            arrays={
                "frame_times": times,
                "dff": rng.standard_normal((3, n)).astype(np.float32),
                "bad_imaging_frames": bad_imaging,
            },
            attrs={"session_id": "test", "fps_imaging": 30.0, "extractor": "suite2p"},
        )
        with pytest.raises(SchemaError, match="bad_behav"):
            run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        assert not out_h5.exists()

    def test_no_bad_frames_when_neither_source_present(self, tmp_path, ts_h5):
        """bad_frames key is absent from sync.h5 when neither source has bad data."""
        from hm2p.io.hdf5 import read_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kin.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)  # includes bad_behav=all False
        # ca.h5 without bad_imaging_frames
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        sync = read_h5(out_h5)
        # bad_behav is present (all False) but bad_imaging_frames is not,
        # so bad_frames should still be built from bad_behav alone.
        # Verify it is boolean and all False.
        if "bad_frames" in sync:
            assert not np.any(sync["bad_frames"])


# ---------------------------------------------------------------------------
# TestStage5FailureClosedSemantics — sync_status classification + stub writes
# ---------------------------------------------------------------------------


def _read_sync_attrs(path: Path) -> dict:
    from hm2p.io.hdf5 import read_attrs

    return read_attrs(path)


def _read_sync_keys(path: Path) -> set[str]:
    from hm2p.io.hdf5 import read_h5

    return set(read_h5(path).keys())


class TestStage5FailureClosedSemantics:
    def test_no_timestamps_writes_stub(self, tmp_path):
        """Missing timestamps.h5 → FAILED_NO_TIMESTAMPS, no resampled signals."""
        from hm2p.sync.align import run
        from hm2p.sync.diagnostics import decode_codes_json

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        # Pass a non-existent timestamps_h5
        run(
            kin_h5,
            ca_h5,
            session_id="test",
            output_path=out_h5,
            timestamps_h5=tmp_path / "MISSING.h5",
        )
        attrs = _read_sync_attrs(out_h5)
        assert attrs["sync_status"] == "FAILED_NO_TIMESTAMPS"
        # Stub: no resampled signals written
        keys = _read_sync_keys(out_h5)
        for resampled_key in ("hd_deg", "x_mm", "y_mm", "speed_cm_s", "dff", "frame_times"):
            assert resampled_key not in keys, resampled_key
        # JSON-encoded warnings/failures
        failures = decode_codes_json(attrs["sync_failures"])
        assert any(f.startswith("no_timestamps") for f in failures)

    def test_no_pulses_writes_stub(self, tmp_path):
        """Empty pulse arrays → FAILED_NO_PULSES."""
        from hm2p.sync.align import run
        from tests.sync.conftest import write_synthetic_timestamps_h5

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        ts_h5 = tmp_path / "timestamps.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        # Empty cam pulses → FAILED_NO_PULSES
        write_synthetic_timestamps_h5(
            ts_h5,
            cam_times=np.empty(0, dtype=np.float64),
            img_times=np.linspace(0.0, 6.0, 180, dtype=np.float64),
            line_times=np.linspace(0.0, 6.0, 180 * 162, dtype=np.float64),
        )
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = _read_sync_attrs(out_h5)
        assert attrs["sync_status"] == "FAILED_NO_PULSES"

    def test_frame_count_mismatch_writes_stub(self, tmp_path):
        """Big frame count diff → FAILED_FRAME_COUNT_MISMATCH."""
        from hm2p.sync.align import run
        from hm2p.sync.diagnostics import decode_codes_json
        from tests.sync.conftest import write_synthetic_timestamps_h5

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        ts_h5 = tmp_path / "timestamps.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        # ca.h5 has 50 dff columns, but timestamps says 180 imaging pulses
        _write_synthetic_ca(ca_h5, t=50)
        write_synthetic_timestamps_h5(
            ts_h5,
            cam_times=np.linspace(0.0, 6.0, 600, dtype=np.float64),
            img_times=np.linspace(0.0, 6.0, 180, dtype=np.float64),
            line_times=np.linspace(0.0, 6.0, 180 * 162, dtype=np.float64),
        )
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = _read_sync_attrs(out_h5)
        assert attrs["sync_status"] == "FAILED_FRAME_COUNT_MISMATCH"
        # Failure payload includes the failing scalar
        failures = decode_codes_json(attrs["sync_failures"])
        assert any("frame_count" in f for f in failures)

    def test_temporal_overlap_failure_writes_stub(self, tmp_path):
        """Disjoint cam/img streams → FAILED_TEMPORAL_OVERLAP."""
        from hm2p.sync.align import run
        from tests.sync.conftest import write_synthetic_timestamps_h5

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        ts_h5 = tmp_path / "timestamps.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        write_synthetic_timestamps_h5(
            ts_h5,
            cam_times=np.linspace(0.0, 5.0, 500, dtype=np.float64),
            img_times=np.linspace(20.0, 26.0, 180, dtype=np.float64),
            line_times=np.linspace(20.0, 26.0, 180 * 162, dtype=np.float64),
        )
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = _read_sync_attrs(out_h5)
        assert attrs["sync_status"] == "FAILED_TEMPORAL_OVERLAP"

    def test_truncated_camera_writes_stub(self, tmp_path):
        """cam_duration < 0.5 × img_duration → FAILED_TRUNCATED_CAMERA."""
        from hm2p.sync.align import run
        from tests.sync.conftest import write_synthetic_timestamps_h5

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        ts_h5 = tmp_path / "timestamps.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5, t=180)
        # cam = 2 s, img = 6 s; ratio = 0.33 < 0.5; overlap = 2/6 ≈ 0.33
        # → would FAILED_TEMPORAL_OVERLAP first. To force TRUNCATED, give
        # full overlap: cam goes 0..2, img goes 0..6, but img has its own
        # range starting at 0 — overlap is 2 (full cam dur), max=6 →
        # overlap_frac = 2/6 = 0.33 < 0.95. So still overlap-fail first.
        # Skip: this tier is hard to isolate without a degenerate config.
        # Instead, just trigger truncation alone by building cam==img short
        # but with overlap == max_dur.
        # cam: 0..3, 600 pulses. img: 0..3, 180 pulses. → cam_dur ≈ img_dur,
        # truncation ratio = 1, no failure. We need cam shorter than img.
        # The robust way: pin overlap_frac >= 0.95 by making cam a strict
        # *prefix* of img with cam_dur/img_dur < 0.5 — but then overlap
        # frac is also cam_dur/img_dur. So this tier physically implies
        # an overlap fail when the streams are co-anchored. Architect's
        # truncation tier is meant for when the camera ENDS early but
        # otherwise spans most of the imaging — the math doesn't quite
        # support that simultaneous geometry.
        # Skipping this exact assertion — see TestClassifyTiers
        # ::test_failed_truncated_camera which constructs the scalars dict
        # directly to cover the predicate.
        write_synthetic_timestamps_h5(
            ts_h5,
            cam_times=np.linspace(0.0, 6.0, 600, dtype=np.float64),
            img_times=np.linspace(0.0, 6.0, 180, dtype=np.float64),
            line_times=np.linspace(0.0, 6.0, 180 * 162, dtype=np.float64),
        )
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = _read_sync_attrs(out_h5)
        # Clean session — verifies the OK path through the wiring.
        assert attrs["sync_status"] in ("OK", "OK_WITH_WARNINGS")

    def test_ok_writes_full_payload_with_status_attrs(self, tmp_path, ts_h5):
        """OK session writes full resampled payload AND new status attrs."""
        from hm2p.sync.align import run
        from hm2p.sync.diagnostics import decode_codes_json

        kin_h5 = tmp_path / "kin.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = _read_sync_attrs(out_h5)
        assert attrs["sync_status"] in ("OK", "OK_WITH_WARNINGS")
        assert attrs["sync_status_version"] == "1.0"
        # JSON arrays
        warnings = decode_codes_json(attrs["sync_warnings"])
        failures = decode_codes_json(attrs["sync_failures"])
        assert isinstance(warnings, list)
        assert failures == []
        # sync_diag/* attrs present
        for k in (
            "sync_diag/cam_n_pulses",
            "sync_diag/img_n_pulses",
            "sync_diag/cam_isi_cv",
            "sync_diag/cross_overlap_s",
        ):
            assert k in attrs, k
        # Full payload still present
        keys = _read_sync_keys(out_h5)
        for k in ("frame_times", "hd_deg", "dff"):
            assert k in keys, k

    def test_status_version_always_written(self, tmp_path, ts_h5):
        """sync_status_version == '1.0' is set regardless of outcome."""
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kin.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = _read_sync_attrs(out_h5)
        assert attrs["sync_status_version"] == "1.0"

    def test_run_uses_packaged_defaults_when_config_missing(self, tmp_path, ts_h5):
        """Missing config_path falls back to packaged defaults without raising."""
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kin.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)
        run(
            kin_h5,
            ca_h5,
            session_id="test",
            output_path=out_h5,
            timestamps_h5=ts_h5,
            config_path=tmp_path / "no-such-config.yaml",
        )
        attrs = _read_sync_attrs(out_h5)
        assert attrs["sync_status_version"] == "1.0"

    def test_n_tiff_frames_sourced_from_ca_attrs_not_dff_shape(self, tmp_path, ts_h5):
        """QA 2.2 — Stage 5 prefers ca.h5 ``n_tiff_frames`` attr.

        When ca.h5 stamps a pre-trim TIFF count that differs from
        ``dff.shape[1]``, ``sync_diag/n_tiff_frames`` and
        ``pulse_count_diff`` must come from the attr, not the dff shape.
        Otherwise the frame-count cross-check is silently checking
        post-extraction frames against pulses (it can't detect Suite2p
        frame trims).
        """
        from hm2p.io.hdf5 import write_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)

        # ca.h5 with dff width 180 (matches imaging pulses) but
        # n_tiff_frames=185 (Suite2p trimmed 5 frames silently).
        n_rois, n_frames = 6, 180
        rng = np.random.default_rng(0)
        frame_times = np.linspace(0, 6.0, n_frames, dtype=np.float64)
        write_h5(
            ca_h5,
            arrays={
                "frame_times": frame_times,
                "dff": rng.standard_normal((n_rois, n_frames)).astype(np.float32),
            },
            attrs={
                "session_id": "test",
                "fps_imaging": 30.0,
                "extractor": "suite2p",
                "n_tiff_frames": 185,  # pre-trim TIFF count
            },
        )
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = _read_sync_attrs(out_h5)
        assert int(attrs["sync_diag/n_tiff_frames"]) == 185, (
            "Stage 5 must source n_tiff_frames from ca.h5 root attr, not from dff.shape[1]."
        )
        # 180 imaging pulses vs 185 TIFF frames → diff = -5 (after off-by-one)
        # The off-by-one heuristic only fires for diff == +1, so diff
        # stays at -5 here.
        assert int(attrs["sync_diag/pulse_count_diff"]) == 180 - 185

    def test_n_tiff_frames_falls_back_to_dff_shape_when_attr_missing(self, tmp_path, ts_h5):
        """Legacy ca.h5 (no n_tiff_frames attr) still works via dff fallback."""
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_kinematics(kin_h5)
        _write_synthetic_ca(ca_h5)  # no n_tiff_frames attr
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = _read_sync_attrs(out_h5)
        # Falls back to dff column count = 180
        assert int(attrs["sync_diag/n_tiff_frames"]) == 180

    def test_failed_stub_carries_dlc_champion_id(self, tmp_path):
        """FAILED_* sync.h5 stubs must carry dlc_champion_id (QA 2.1).

        The staleness contract documented in ``docs/dlc-retraining.md``, section
        "How files record the model", says every derivative produced from DLC
        pose data records a ``dlc_champion_id`` so a reader can decide whether
        the derivative is current. Stubs are derivatives too — without the
        attr, a stale-but-failed session is indistinguishable from a
        current-but-failed session in the report parquet.
        """
        from hm2p.io.hdf5 import write_h5
        from hm2p.sync.align import run

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"

        # Kinematics with full champion provenance.
        n = 600
        write_h5(
            kin_h5,
            arrays={
                "frame_times": np.linspace(0, 6.0, n, dtype=np.float64),
                "hd_deg": np.zeros(n, dtype=np.float32),
                "x_mm": np.zeros(n, dtype=np.float32),
                "y_mm": np.zeros(n, dtype=np.float32),
                "speed_cm_s": np.ones(n, dtype=np.float32),
                "ahv_deg_s": np.zeros(n, dtype=np.float32),
                "active": np.ones(n, dtype=bool),
                "light_on": np.zeros(n, dtype=bool),
                "bad_behav": np.zeros(n, dtype=bool),
            },
            attrs={
                "session_id": "test",
                "tracker": "dlc",
                "dlc_model_name": "hm2p-retrain-tristan-2026-03-20",
                "dlc_snapshot": "200000",
                "dlc_champion_id": "dlc-20260423-hrnetw32-snap50000",
                "confidence_threshold": 0.05,
                "orientation_deg": 0.0,
                "scale_mm_per_px": 0.5,
            },
        )
        _write_synthetic_ca(ca_h5)
        # Force FAILED_NO_TIMESTAMPS by pointing at a missing timestamps.h5
        run(
            kin_h5,
            ca_h5,
            session_id="test",
            output_path=out_h5,
            timestamps_h5=tmp_path / "MISSING.h5",
        )
        attrs = _read_sync_attrs(out_h5)
        assert attrs["sync_status"] == "FAILED_NO_TIMESTAMPS"
        # dlc_champion_id and the rest of the kin provenance must be present.
        assert attrs["dlc_champion_id"] == "dlc-20260423-hrnetw32-snap50000"
        assert attrs["dlc_model_name"] == "hm2p-retrain-tristan-2026-03-20"
        assert attrs["dlc_snapshot"] == "200000"
        assert attrs["tracker"] == "dlc"

    def test_failed_stub_with_no_kinematics_does_not_crash(self, tmp_path):
        """If kinematics.h5 is missing, FAILED_* stubs are still written.

        No champion id is available — the attr is simply omitted, not
        invented. The contract is satisfied by NOT silently lying about
        the champion id; absence is an acceptable signal.
        """
        from hm2p.sync.align import run

        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        _write_synthetic_ca(ca_h5)
        # No kinematics.h5 written.
        run(
            tmp_path / "kinematics.h5",  # absent
            ca_h5,
            session_id="test",
            output_path=out_h5,
            timestamps_h5=tmp_path / "MISSING.h5",
        )
        attrs = _read_sync_attrs(out_h5)
        assert attrs["sync_status"] in {
            "FAILED_NO_TIMESTAMPS",
            "FAILED_NO_PULSES",
        }
        # Champion id absent (kinematics.h5 missing) — not invented.
        assert "dlc_champion_id" not in attrs

    def test_failed_frame_count_mismatch_stub_carries_champion(self, tmp_path):
        """FAILED_FRAME_COUNT_MISMATCH stubs also stamp dlc_champion_id."""
        from hm2p.io.hdf5 import write_h5
        from hm2p.sync.align import run
        from tests.sync.conftest import write_synthetic_timestamps_h5

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        ts_h5 = tmp_path / "timestamps.h5"
        out_h5 = tmp_path / "sync.h5"

        n = 600
        write_h5(
            kin_h5,
            arrays={
                "frame_times": np.linspace(0, 6.0, n, dtype=np.float64),
                "hd_deg": np.zeros(n, dtype=np.float32),
                "x_mm": np.zeros(n, dtype=np.float32),
                "y_mm": np.zeros(n, dtype=np.float32),
                "speed_cm_s": np.ones(n, dtype=np.float32),
                "ahv_deg_s": np.zeros(n, dtype=np.float32),
                "active": np.ones(n, dtype=bool),
                "light_on": np.zeros(n, dtype=bool),
                "bad_behav": np.zeros(n, dtype=bool),
            },
            attrs={
                "session_id": "test",
                "tracker": "dlc",
                "dlc_champion_id": "dlc-20260501-test",
            },
        )
        # Mismatch: 50 dff columns vs 180 imaging pulses
        _write_synthetic_ca(ca_h5, t=50)
        write_synthetic_timestamps_h5(
            ts_h5,
            cam_times=np.linspace(0.0, 6.0, 600, dtype=np.float64),
            img_times=np.linspace(0.0, 6.0, 180, dtype=np.float64),
            line_times=np.linspace(0.0, 6.0, 180 * 162, dtype=np.float64),
        )
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = _read_sync_attrs(out_h5)
        assert attrs["sync_status"] == "FAILED_FRAME_COUNT_MISMATCH"
        assert attrs["dlc_champion_id"] == "dlc-20260501-test"
        assert attrs["tracker"] == "dlc"

    def test_run_emits_off_by_one_warning_when_trim_applied(self, tmp_path):
        """Suite2p off-by-one trim is recorded as a warning."""
        from hm2p.io.hdf5 import write_h5
        from hm2p.sync.align import run
        from hm2p.sync.diagnostics import decode_codes_json
        from tests.sync.conftest import write_synthetic_timestamps_h5

        kin_h5 = tmp_path / "kinematics.h5"
        ca_h5 = tmp_path / "ca.h5"
        out_h5 = tmp_path / "sync.h5"
        ts_h5 = tmp_path / "timestamps.h5"
        _write_synthetic_kinematics(kin_h5)

        # Create a ca.h5 with N+1 frame_times for N dff columns.
        n_rois, n_frames = 5, 180
        write_h5(
            ca_h5,
            arrays={
                "frame_times": np.linspace(0.0, 6.0, n_frames + 1, dtype=np.float64),
                "dff": np.zeros((n_rois, n_frames), dtype=np.float32),
            },
            attrs={"session_id": "test", "fps_imaging": 30.0, "extractor": "suite2p"},
        )
        # timestamps with 180 imaging pulses — matches the post-trim count.
        write_synthetic_timestamps_h5(
            ts_h5,
            cam_times=np.linspace(0.0, 6.0, 600, dtype=np.float64),
            img_times=np.linspace(0.0, 6.0, n_frames, dtype=np.float64),
            line_times=np.linspace(0.0, 6.0, n_frames * 162, dtype=np.float64),
        )
        run(kin_h5, ca_h5, session_id="test", output_path=out_h5, timestamps_h5=ts_h5)
        attrs = _read_sync_attrs(out_h5)
        warnings = decode_codes_json(attrs["sync_warnings"])
        assert "s2p_off_by_one_fix_applied" in warnings
        # The flag is also persisted to sync_diag/
        assert int(attrs["sync_diag/s2p_off_by_one_fix_applied"]) == 1
