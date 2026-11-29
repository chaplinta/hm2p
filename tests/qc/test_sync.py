"""Tests for hm2p.qc.sync (synthetic pulse trains only)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.qc.sync import (
    _bin_max,
    _step_contrast,
    interval_seconds,
    light_flag_mismatch,
    light_state_at,
    light_step,
    light_summary,
    mask_runs,
    overview_row,
    parse_frame_ranges,
    pose_camera_mismatch,
    pulse_summary,
    stored_status,
    summarise_sync,
    window_summary,
)

FPS_IMG = 10.0


def _session(n_img: int = 6000, cam_extra_s: float = 5.0) -> tuple[dict, dict]:
    """Camera at 100 Hz, imaging at 10 Hz starting one frame later, lights 60 s on / 60 s off."""
    img = 0.1 + np.arange(n_img) / FPS_IMG
    cam = np.arange(int((img[-1] + cam_extra_s) * 100)) / 100.0
    on = np.arange(60.0, img[-1], 120.0)
    off = np.arange(120.0, img[-1], 120.0)
    ts = {
        "frame_times_camera": cam,
        "frame_times_imaging": img,
        "light_on_times": on,
        "light_off_times": off,
    }
    return ts, {"fps_camera": 100.0, "fps_imaging": FPS_IMG}


def test_bin_max_keeps_partial_bin():
    np.testing.assert_array_equal(
        _bin_max(np.array([1.0, 5.0, 2.0, 3.0, 9.0]), 2), [5.0, 3.0, 9.0]
    )


def test_stored_status_decodes_codes_and_diag():
    attrs = {
        "sync_status": b"OK_WITH_WARNINGS",
        "sync_warnings": '["cross_start_offset_high", "frame_count_off_by_one"]',
        "sync_failures": "[]",
        "sync_diag/cam_n_pulses": np.int64(100),
        "sync_diag/label": "text",
        "fps_imaging": 9.77,
    }
    s = stored_status(attrs)
    assert s["status"] == "OK_WITH_WARNINGS" and s["failures"] == []
    assert s["warnings"] == ["cross_start_offset_high", "frame_count_off_by_one"]
    assert s["diag"] == {"cam_n_pulses": 100.0, "label": None}
    empty = stored_status({"sync_warnings": "not json"})
    assert empty["status"] is None and empty["warnings"] == ["not json"]
    json.dumps(s)


def test_pulse_summary_regular_gap_and_duplicate():
    t = np.arange(1000) / 100.0
    s = pulse_summary(t)
    assert s["n"] == 1000 and s["isi_median_ms"] == pytest.approx(10.0)
    assert s["max_dev_ms"] == pytest.approx(0.0, abs=1e-6)
    assert s["n_gaps"] == 0 and s["n_duplicates"] == 0 and s["rate_hz"] == pytest.approx(100.0)
    missing = np.delete(t, 500)  # one pulse lost: one interval of 20 ms
    assert pulse_summary(missing)["n_gaps"] == 1
    assert pulse_summary(missing)["max_dev_ms"] == pytest.approx(10.0, abs=1e-3)
    dup = np.sort(np.append(t, t[300] + 0.001))  # one extra pulse 1 ms after another
    assert pulse_summary(dup)["n_duplicates"] == 1
    short = pulse_summary([0.0, 1.0])
    assert short["n"] == 2 and short["max_dev_ms"] is None and short["dev_ms"] == []
    json.dumps(s)


def test_window_summary_offsets_and_coverage():
    ts, _ = _session()
    w = window_summary(ts["frame_times_camera"], ts["frame_times_imaging"])
    assert w["start_offset_ms"] == pytest.approx(100.0) and w[
        "start_offset_frames"
    ] == pytest.approx(1.0)
    assert w["cam_after_img_s"] == pytest.approx(5.0, abs=0.02) and w["covered_frac"] == 1.0
    # camera stops 60 s before imaging: the last 600 imaging frames have no camera frames
    cut = ts["frame_times_camera"][ts["frame_times_camera"] < ts["frame_times_imaging"][-1] - 60]
    w2 = window_summary(cut, ts["frame_times_imaging"])
    assert w2["covered_frac"] == pytest.approx(0.9, abs=0.001) and w2["cam_after_img_s"] < -59
    assert window_summary([0.0], ts["frame_times_imaging"])["covered_frac"] is None


def test_pose_camera_mismatch():
    p = pose_camera_mismatch(n_pose=3000, n_cam=10000, fps_cam=100.0)
    assert p["pose_rate_hz"] == pytest.approx(30.0) and p["end_mismatch_ms"] == pytest.approx(0.0)
    late = pose_camera_mismatch(n_pose=3003, n_cam=10000, fps_cam=100.0)
    assert late["end_mismatch_ms"] == pytest.approx(100.0)
    assert pose_camera_mismatch(None, 10000, 100.0)["end_mismatch_ms"] is None


def test_light_state_at_and_summary():
    on, off = np.array([60.0, 180.0]), np.array([120.0, 240.0])
    t = np.array([0.0, 59.9, 60.0, 119.9, 120.0, 200.0, 300.0])
    np.testing.assert_array_equal(
        light_state_at(t, on, off), [False, False, True, True, False, True, False]
    )
    # first switch is "off": the lights were on before it
    assert light_state_at([0.0], [200.0], [100.0])[0]
    assert not light_state_at([1.0, 2.0], [], []).any()
    s = light_summary(on, off, t0=50.0, t1=190.0)
    assert s["n_on"] == 2 and s["n_off"] == 2 and s["n_in_window"] == 3
    assert s["period_median_s"] == 120.0 and s["half_period_median_s"] == 60.0
    assert s["half_period_max_dev_s"] == 0.0 and s["first_switch_s"] == 60.0
    assert light_summary([], [], 0.0, 1.0)["period_median_s"] is None


def test_light_flag_mismatch_near_and_far():
    ts, _ = _session()
    ft, on, off = ts["frame_times_imaging"], ts["light_on_times"], ts["light_off_times"]
    stored = light_state_at(ft, on, off)
    assert light_flag_mismatch(ft, stored, on, off) == {
        "n_frames": 6000,
        "n_mismatch": 0,
        "n_far": 0,
    }
    near = stored.copy()
    k = int(np.searchsorted(ft, on[0]))
    near[k] = ~near[k]  # the frame at the switch
    m = light_flag_mismatch(ft, near, on, off)
    assert m["n_mismatch"] == 1 and m["n_far"] == 0
    shifted = np.roll(stored, 50)  # flag 5 s late
    assert light_flag_mismatch(ft, shifted, on, off)["n_far"] > 400
    assert light_flag_mismatch([0.0], [True], on, off)["n_mismatch"] is None
    none = light_flag_mismatch(ft, np.zeros(6000, bool), [], [])
    assert none["n_mismatch"] == 0 and none["n_far"] == 0
    one = light_flag_mismatch(ft, np.zeros(6000, bool), [300.0], [])
    assert one["n_far"] > 0


def test_mask_runs_and_frame_ranges():
    t = np.arange(10) / 2.0
    m = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1], dtype=bool)
    assert mask_runs(m, t) == [[0.5, 1.0], [2.5, 2.5], [4.0, 4.5]]
    assert mask_runs(np.zeros(10, bool), t) == [] and mask_runs([], []) == []
    assert parse_frame_ranges("16840-18000") == [(16840, 18000)]
    assert parse_frame_ranges("12561-14577;") == [(12561, 14577)]
    assert parse_frame_ranges("10-20; 30-40") == [(10, 20), (30, 40)]
    assert parse_frame_ranges("") == [] and parse_frame_ranges(float("nan")) == []
    assert parse_frame_ranges(None) == [] and parse_frame_ranges("?") is None
    assert parse_frame_ranges("oops") == []
    assert interval_seconds([(0.0, 10.0), (50.0, 70.0), (200.0, 300.0)], 5.0, 60.0) == 15.0
    assert interval_seconds([], 0.0, 10.0) == 0.0


def test_step_contrast_matches_direct_means():
    s = np.arange(20, dtype=float) ** 2
    cs = np.concatenate([[0.0], np.cumsum(s)])
    got = _step_contrast(cs, np.array([9]), 3)
    assert got[0] == pytest.approx(s[10:13].mean() - s[7:10].mean())


def test_light_step_finds_lag_and_reports_unmeasurable():
    rng = np.random.default_rng(0)
    ts, _ = _session()
    light = light_state_at(ts["frame_times_imaging"], ts["light_on_times"], ts["light_off_times"])
    base = 100 + rng.normal(0, 1.0, light.size)
    aligned = light_step(base + 5.0 * light, light, FPS_IMG)
    assert aligned["measurable"] and aligned["lag_frames"] == 0 and aligned["n_switches"] >= 5
    assert aligned["step_rel"] == pytest.approx(0.05, abs=0.01)
    assert len(aligned["profile"]) == len(aligned["lags"]) == 41
    late = light_step(base + 5.0 * np.roll(light, 6), light, FPS_IMG)
    assert (
        late["measurable"] and late["lag_frames"] == 6 and late["lag_ms"] == pytest.approx(600.0)
    )
    flat = light_step(base, light, FPS_IMG)
    assert not flat["measurable"] and flat["lag_frames"] is not None
    assert light_step(base[:50], light[:50], FPS_IMG)["lag_frames"] is None
    assert light_step(base, np.zeros(light.size, bool), FPS_IMG)["n_switches"] == 0
    with_nan = base + 5.0 * light
    with_nan[100:110] = np.nan
    assert light_step(with_nan, light, FPS_IMG)["lag_frames"] == 0
    json.dumps(aligned)


def test_summarise_sync_and_overview():
    rng = np.random.default_rng(1)
    ts, ts_attrs = _session()
    ft = ts["frame_times_imaging"]
    light = light_state_at(ft, ts["light_on_times"], ts["light_off_times"])
    bad_behav = (ft >= 100) & (ft < 130)
    sync = {
        "frame_times": ft,
        "light_on": light,
        "bad_behav": bad_behav,
        "bad_imaging_frames": np.zeros(ft.size, bool),
        "Fneu_raw": 100 + rng.normal(0, 1, (4, ft.size)) + 5.0 * light,
    }
    attrs = {
        "sync_status": "OK_WITH_WARNINGS",
        "sync_warnings": '["cross_start_offset_high"]',
        "sync_failures": "[]",
        "n_tiff_frames": 6000,
    }
    n_pose = int(round(ts["frame_times_camera"].size * 0.3))
    s = summarise_sync(
        ts,
        ts_attrs,
        sync,
        attrs,
        n_pose=n_pose,
        kin_times=np.linspace(0, ts["frame_times_camera"][-1], n_pose),
        bad_behav_sheet_s=30.0,
        bad_2p_sheet=[(5000, 6000)],
    )
    json.dumps(s)
    assert s["frames"] == {
        "img_pulses": 6000,
        "tiff": 6000,
        "sync": 6000,
        "pulses_minus_sync": 0,
        "times_equal": True,
    }
    assert s["window"]["covered_frac"] == 1.0 and abs(s["pose"]["end_mismatch_ms"]) < 40
    assert s["pose"]["kin_start_ms"] == 0.0 and s["pose"]["kin_end_ms"] == 0.0
    assert s["light"]["n_in_window"] == 9 and s["light_flag"]["n_far"] == 0
    assert (
        s["masks"]["bad_behav_s"] == pytest.approx(30.0)
        and s["masks"]["bad_behav_sheet_s"] == 30.0
    )
    assert s["masks"]["bad_behav_runs"] == [[100.0, 129.9]]
    assert s["masks"]["bad_2p_frames"] == 0 and s["masks"]["bad_2p_sheet_frames"] == 1000
    # the annotated frames are in neither mask of sync.h5
    assert s["masks"]["bad_2p_sheet_unmasked"] == 1000
    assert s["masks"]["bad_2p_sheet_runs"] == [[500.1, 600.0]]
    masked = summarise_sync(
        ts, ts_attrs, {**sync, "bad_frames": ft >= 550.05}, attrs, bad_2p_sheet=[(5000, 6000)]
    )
    assert masked["masks"]["bad_2p_sheet_unmasked"] == 500
    assert s["light_step"]["lag_frames"] == 0 and len(s["neuropil_1s"]) == 600
    row = overview_row(s)
    assert row["status"] == "OK_WITH_WARNINGS" and row["n_other_warnings"] == 0
    assert row["light_lag_frames"] == 0 and row["n_gaps"] == 0 and row["light_flag_far"] == 0
    # one imaging pulse more than frames in sync.h5; no light array, no masks, no neuropil
    bare = summarise_sync(ts, ts_attrs, {"frame_times": ft[:-1]}, {"sync_warnings": '["x"]'})
    assert bare["frames"]["pulses_minus_sync"] == 1 and bare["frames"]["tiff"] is None
    assert bare["light_flag"] is None and bare["light_step"] is None
    assert bare["masks"]["bad_behav_s"] is None and bare["masks"]["bad_2p_sheet_frames"] is None
    assert overview_row(bare)["n_other_warnings"] == 1
    assert overview_row(bare)["light_lag_frames"] is None


@given(shift=st.integers(-15, 15), seed=st.integers(0, 20))
@settings(max_examples=30, deadline=None)
def test_light_step_recovers_any_shift(shift, seed):
    rng = np.random.default_rng(seed)
    ts, _ = _session()
    light = light_state_at(ts["frame_times_imaging"], ts["light_on_times"], ts["light_off_times"])
    sig = 50 + rng.normal(0, 0.5, light.size) + 4.0 * np.roll(light, shift)
    out = light_step(sig, light, FPS_IMG)
    assert out["measurable"] and out["lag_frames"] == shift
