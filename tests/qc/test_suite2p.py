"""Tests for hm2p.qc.suite2p (synthetic arrays only)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.qc.suite2p import (
    LARGE_SHIFT_PX,
    frame_checks,
    overlapping_pairs,
    raw_f_change,
    registration_summary,
    suite2p_checks,
)


def _square(y0: int, x0: int, side: int) -> dict:
    yy, xx = np.mgrid[y0 : y0 + side, x0 : x0 + side]
    return {"ypix": yy.ravel(), "xpix": xx.ravel()}


def test_registration_summary_still_session():
    n = 6000
    s = registration_summary(np.full(n, 3.0), np.full(n, -2.0), np.full(n, 0.02), fps=10.0)
    assert s["n_frames"] == n
    assert s["shift_p50"] == 0.0 and s["shift_max"] == 0.0 and s["large_shift_frac"] == 0.0
    assert s["drift_px"] == 0.0 and s["step_px"] == 0.0
    assert s["corr_median"] == pytest.approx(0.02) and s["low_corr_frac"] == 0.0
    assert s["bad_frame_frac"] is None
    json.dumps(s)


def test_registration_summary_detects_step_drift_and_low_correlation():
    n = 6000  # 10 blocks of 60 s at 10 Hz
    x = np.zeros(n)
    y = np.zeros(n)
    x[3000:] = 8.0  # the plane moves by 8 px halfway through and stays there
    y[100:110] = 30.0  # ten frames of large motion
    corr = np.full(n, 0.02)
    corr[100:110] = 0.004
    bad = np.zeros(n, dtype=bool)
    bad[100:110] = True
    s = registration_summary(x, y, corr, fps=10.0, bad_frames=bad)
    assert s["step_px"] == pytest.approx(8.0) and s["drift_px"] == pytest.approx(8.0)
    assert s["shift_max"] >= 30.0
    assert s["large_shift_frac"] == pytest.approx(10 / n, abs=1e-4)
    assert s["low_corr_frac"] == pytest.approx(10 / n, abs=1e-4)
    assert s["bad_frame_frac"] == pytest.approx(10 / n, abs=1e-4)


def test_registration_summary_slow_drift_without_step():
    n = 6000
    x = np.linspace(0.0, 9.0, n)  # 9 px over the session, 1 px per block
    s = registration_summary(x, np.zeros(n), None, fps=10.0)
    assert s["drift_px"] == pytest.approx(8.1, abs=0.2)
    assert s["step_px"] == pytest.approx(0.9, abs=0.1)
    assert s["corr_median"] is None and s["low_corr_frac"] is None


def test_registration_summary_empty_and_single_block():
    e = registration_summary([], [], None, fps=10.0)
    assert e["n_frames"] == 0 and e["shift_max"] is None and e["drift_px"] is None
    one = registration_summary(np.ones(50), np.ones(50), np.full(50, np.nan), fps=0.0)
    assert one["drift_px"] == 0.0 and one["step_px"] == 0.0 and one["corr_median"] is None


def test_frame_checks_match_and_mismatch():
    ok = frame_checks(18000, 18000, 18000, pipeline_fps=9.77, imaging_fps=9.7656)
    assert ok["f_matches_ops"] is True and ok["ca_matches_f"] is True and ok["fps_match"] is True
    assert ok["duration_min"] == pytest.approx(18000 / 9.7656 / 60, abs=0.01)
    bad = frame_checks(18000, 17990, 18000, pipeline_fps=29.97, imaging_fps=9.7656)
    assert bad["f_matches_ops"] is False and bad["ca_matches_f"] is False
    assert bad["fps_match"] is False
    none = frame_checks(None, 100)
    assert none["f_matches_ops"] is None and none["ca_matches_f"] is None
    assert none["fps_match"] is None and none["duration_min"] is None


def test_overlapping_pairs_uses_smaller_roi_and_keep_mask():
    stat = [
        _square(0, 0, 10),  # 100 px
        _square(0, 4, 10),  # shares 60 px with ROI 0
        _square(50, 50, 10),  # apart
        _square(2, 2, 4),  # inside ROI 0: 16 of 16 px
        {"ypix": np.array([], dtype=int), "xpix": np.array([], dtype=int)},
    ]
    pairs = overlapping_pairs(stat, [True] * 5, lx=128)
    assert [(p["a"], p["b"]) for p in pairs] == [(0, 3), (0, 1)]
    assert pairs[0]["frac"] == 1.0 and pairs[1]["frac"] == pytest.approx(0.6)
    # ROI 3 lies outside ROI 1's overlap threshold: 8 of 16 px is not above 0.5
    assert overlapping_pairs(stat, [False, True, True, True, True], lx=128) == []
    assert overlapping_pairs(stat, [True, False, False, True, False], lx=128)[0]["frac"] == 1.0


def test_raw_f_change_median_over_kept_rois():
    t = np.linspace(1.0, 0.5, 1000)  # falls to half
    f = np.vstack([100 * t, 200 * t, np.full(1000, 50.0), np.zeros(1000)])
    assert raw_f_change(f, [True, True, False, False]) == pytest.approx(-0.4615, abs=0.01)
    assert raw_f_change(f, [False, False, True, False]) == 0.0
    assert raw_f_change(f, [False, False, False, True]) is None  # 0 / 0
    assert raw_f_change(f, [False] * 4) is None
    assert raw_f_change(np.zeros((2, 1)), [True, True]) is None
    # 100 -> 60 counts, of which 20 are the detector's offset: the light halves
    g = np.linspace(100, 60, 1000)[None, :]
    assert raw_f_change(g, [True], edge_frac=0.01) == pytest.approx(-0.4, abs=0.01)
    assert raw_f_change(g, [True], edge_frac=0.01, dark_level=20.0) == pytest.approx(
        -0.5, abs=0.01
    )


def test_suite2p_checks_assembles_and_handles_missing():
    n = 1200
    ops = {
        "fs": 10.0,
        "nframes": n,
        "Ly": 64,
        "Lx": 64,
        "xoff": np.zeros(n),
        "yoff": np.zeros(n),
        "corrXY": np.full(n, 0.02),
        "badframes": np.zeros(n, dtype=bool),
    }
    stat = [_square(0, 0, 8), _square(0, 2, 8), _square(30, 30, 8)]
    f = np.ones((3, n))
    s = suite2p_checks(ops, stat, labels=[1, 2, 0], f=f, ca_nframes=n, imaging_fps=10.0)
    json.dumps(s)
    assert (
        s["frames"]["f_matches_ops"] and s["frames"]["ca_matches_f"] and s["frames"]["fps_match"]
    )
    assert s["registration"]["bad_frame_frac"] == 0.0 and s["image_size"] == [64, 64]
    assert s["n_cells"] == 2 and s["n_overlap_pairs"] == 1 and s["raw_f_change"] == 0.0
    bare = suite2p_checks({}, stat, labels=[0, 0, 0], f=None)
    assert bare["registration"] is None and bare["overlap_pairs"] is None
    assert bare["n_overlap_pairs"] is None and bare["raw_f_change"] is None
    assert bare["frames"]["pipeline_fps"] is None and bare["image_size"] is None


@given(
    step=st.floats(0.0, 40.0),
    at=st.integers(1, 9),
    seed=st.integers(0, 20),
)
@settings(max_examples=40, deadline=None)
def test_registration_summary_properties(step, at, seed):
    rng = np.random.default_rng(seed)
    n, per = 6000, 600
    x = rng.normal(0, 0.3, n)
    x[at * per :] += step
    s = registration_summary(x, rng.normal(0, 0.3, n), rng.uniform(0.01, 0.03, n), fps=10.0)
    assert 0.0 <= s["large_shift_frac"] <= 1.0 and 0.0 <= s["low_corr_frac"] <= 1.0
    assert s["shift_p50"] <= s["shift_p99"] <= s["shift_max"]
    assert s["step_px"] <= s["drift_px"] + 1e-9  # a step between neighbours is also a drift
    assert s["drift_px"] == pytest.approx(step, abs=0.5)
    if step < LARGE_SHIFT_PX - 3:
        assert s["large_shift_frac"] == 0.0


def _transients(rng, n_frames: int, starts, amp: float = 5.0, width: int = 30) -> np.ndarray:
    x = rng.normal(0, 0.2, n_frames)
    for s in starts:
        x[s : s + width] += amp * np.exp(-np.arange(min(width, n_frames - s)) / 10.0)
    return x


def test_preview_traces_subtracts_neuropil_and_scales_to_baseline():
    from hm2p.qc.suite2p import preview_traces

    rng = np.random.default_rng(0)
    fneu = 50 + rng.normal(0, 1, (2, 1200))
    cell = 100 + np.stack([_transients(rng, 1200, [300, 800], amp=40.0) for _ in range(2)])
    out = preview_traces(cell + 0.7 * fneu, fneu, fps=10.0)
    assert out["F_corr"].shape == out["dff"].shape == (2, 1200)
    assert out["F_corr"].dtype == np.float32
    np.testing.assert_allclose(out["F_corr"], cell, atol=1e-3)
    # the transient stands out of a baseline near zero
    assert out["dff"][0, 300:310].max() > 0.2
    assert abs(np.median(out["dff"][0])) < 0.05
    empty = preview_traces(np.zeros((0, 10)), np.zeros((0, 10)), fps=10.0)
    assert empty["dff"].shape == (0, 10)


def test_correlated_neighbours_needs_both_closeness_and_similar_traces():
    from hm2p.qc.suite2p import correlated_neighbours

    rng = np.random.default_rng(1)
    shared = _transients(rng, 3000, [200, 900, 1700, 2500])
    other = _transients(rng, 3000, [500, 1300, 2100])
    traces = np.stack(
        [
            shared + rng.normal(0, 0.05, 3000),  # 0
            shared + rng.normal(0, 0.05, 3000),  # 1: near 0, same trace
            shared + rng.normal(0, 0.05, 3000),  # 2: same trace, far away
            other,  # 3: near 0, different trace
        ]
    )
    stat = [{"med": (10, 10)}, {"med": (16, 12)}, {"med": (90, 90)}, {"med": (12, 18)}]
    pairs = correlated_neighbours(stat, traces, [0, 1, 2, 3], fps=10.0)
    assert [(p["a"], p["b"]) for p in pairs] == [(0, 1)]
    assert pairs[0]["corr"] > 0.7 and pairs[0]["dist"] == pytest.approx(6.3, abs=0.1)
    # only the listed ROIs are compared
    assert correlated_neighbours(stat, traces, [0, 2, 3], fps=10.0) == []
    assert correlated_neighbours(stat, traces, [0], fps=10.0) == []
    assert correlated_neighbours(stat, np.zeros(5), [0, 1], fps=10.0) == []


def test_population_synchrony_separates_shared_from_independent_activity():
    from hm2p.qc.suite2p import population_synchrony

    rng = np.random.default_rng(2)
    n, t = 12, 6000
    independent = np.stack([_transients(rng, t, rng.integers(0, t - 40, 6)) for _ in range(n)])
    lone = population_synchrony(independent, np.arange(n), fps=10.0)
    assert lone["n_rois"] == n
    assert lone["n_coactive_events"] == 0 and lone["coactive_s"] == 0
    assert abs(lone["median_pair_corr"]) < 0.2
    shared = independent + _transients(rng, t, [1000, 3000, 5000], amp=20.0, width=100)
    both = population_synchrony(shared, np.arange(n), fps=10.0)
    assert both["max_coactive_frac"] == 1.0
    assert both["n_coactive_events"] == 3 and both["coactive_s"] >= 3
    assert both["median_pair_corr"] > lone["median_pair_corr"]


def test_population_synchrony_handles_too_few_or_constant_traces():
    from hm2p.qc.suite2p import population_synchrony

    assert population_synchrony(np.zeros(4), [0], fps=10.0)["n_rois"] == 0
    one = population_synchrony(np.random.default_rng(0).normal(size=(1, 100)), [0], fps=10.0)
    assert one["n_rois"] == 1 and one["max_coactive_frac"] is None
    flat = population_synchrony(np.ones((3, 100)), [0, 1, 2], fps=10.0)
    assert flat["median_pair_corr"] is None and flat["coactive_s"] is None
