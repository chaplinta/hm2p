"""Tests for ``hm2p.kinematics.movement_states`` (synthetic tracks only)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.kinematics import movement_states as ms

FPS = 30.0


def times(n: int, fps: float = FPS) -> np.ndarray:
    return np.arange(n) / fps


def track(segments: list[tuple[str, float]], fps: float = FPS, seed: int = 0) -> dict:
    """Body and head positions (mm) for a sequence of (kind, seconds) segments.

    still: body and head fixed. spot: body fixed, head swinging 20 mm at 1 Hz
    (about 12 cm/s at the peak). travel: body and head moving at 80 mm/s.
    """
    rng = np.random.default_rng(seed)
    xb, xh, kinds = [0.0], [30.0], []
    for kind, seconds in segments:
        for i in range(int(round(seconds * fps))):
            step = 80.0 / fps if kind == "travel" else 0.0
            xb.append(xb[-1] + step)
            swing = 20.0 * np.sin(2 * np.pi * i / fps) if kind == "spot" else 0.0
            xh.append(xb[-1] + 30.0 + swing)
            kinds.append(kind)
    n = len(kinds)
    jitter = rng.normal(0.0, 0.05, size=(4, n))
    return {
        "xb": np.array(xb[1:]) + jitter[0],
        "yb": jitter[1],
        "xh": np.array(xh[1:]) + jitter[2],
        "yh": jitter[3],
        "t": times(n, fps),
        "kind": np.array(kinds),
    }


# ---- parameters -----------------------------------------------------------


def test_default_params_are_the_documented_limits() -> None:
    p = ms.DEFAULT_PARAMS
    assert (p.still_head_speed_cm_s, p.travel_displacement_cm) == (1.5, 1.5)
    assert (p.smooth_window_s, p.displacement_window_s, p.min_duration_s) == (0.33, 2.0, 0.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"smooth_window_s": 0.0},
        {"still_head_speed_cm_s": -1.0},
        {"travel_displacement_cm": 0.0},
        {"min_duration_s": 0.0},
        {"smooth_polyorder": 0},
    ],
)
def test_params_reject_non_positive_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ms.MovementStateParams(**kwargs)


def test_params_from_mapping() -> None:
    assert ms.params_from_mapping(None) is ms.DEFAULT_PARAMS
    assert ms.params_from_mapping({}) is ms.DEFAULT_PARAMS
    p = ms.params_from_mapping({"still_head_speed_cm_s": 2, "smooth_polyorder": 3.0})
    assert p.still_head_speed_cm_s == 2.0 and isinstance(p.still_head_speed_cm_s, float)
    assert p.smooth_polyorder == 3 and isinstance(p.smooth_polyorder, int)
    assert p.travel_displacement_cm == ms.DEFAULT_PARAMS.travel_displacement_cm
    base = ms.MovementStateParams(min_duration_s=1.0)
    assert ms.params_from_mapping({"max_gap_s": 0.2}, base).min_duration_s == 1.0


@pytest.mark.parametrize(
    "bad",
    [
        {"no_such_limit": 1.0},
        {"min_duration_s": "long"},
        {"min_duration_s": True},
        {"smooth_polyorder": 2.5},
        {"travel_displacement_cm": -1.0},
    ],
)
def test_params_from_mapping_rejects(bad: dict) -> None:
    with pytest.raises(ValueError):
        ms.params_from_mapping(bad)


def test_state_names_cover_all_codes() -> None:
    assert set(ms.STATE_NAMES) == {ms.STILL, ms.ON_THE_SPOT, ms.TRAVELLING, ms.UNKNOWN}
    assert len(set(ms.STATE_NAMES.values())) == 4


# ---- helpers --------------------------------------------------------------


def test_frame_interval_is_the_mean_interval() -> None:
    t = np.array([0.0, 0.03, 0.07, 0.10, 0.13])  # intervals of 0.03 and 0.04
    assert ms._frame_interval(t) == pytest.approx(0.0325)


@pytest.mark.parametrize("bad", [np.array([0.0]), np.array([0.0, 0.0, 0.1]), np.zeros((2, 2))])
def test_frame_interval_rejects_bad_times(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        ms._frame_interval(bad)


def test_window_frames_is_odd_and_long_enough() -> None:
    assert ms._window_frames(0.33, 1 / 30.0, 2) == 11  # 9.9 frames -> 10 -> 11
    assert ms._window_frames(0.01, 1 / 30.0, 2) == 5  # at least polyorder + 2, made odd
    assert ms._window_frames(0.3, 0.1, 2) == 5


def test_fill_short_gaps_interpolates_and_marks_long_gaps() -> None:
    v = np.array([0.0, np.nan, 2.0, np.nan, np.nan, np.nan, 6.0])
    filled, long_gap = ms.fill_short_gaps(v, max_gap_frames=2)
    np.testing.assert_allclose(filled, [0, 1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(long_gap, [False, False, False, True, True, True, False])


def test_fill_short_gaps_without_gaps_or_without_data() -> None:
    v = np.array([1.0, 2.0, 3.0])
    filled, long_gap = ms.fill_short_gaps(v, 1)
    np.testing.assert_array_equal(filled, v)
    assert not long_gap.any()
    filled, long_gap = ms.fill_short_gaps(np.full(4, np.nan), 1)
    assert np.isnan(filled).all() and long_gap.all()


def test_fill_short_gaps_holds_edges() -> None:
    filled, long_gap = ms.fill_short_gaps(np.array([np.nan, 1.0, 2.0, np.nan]), 5)
    np.testing.assert_allclose(filled, [1, 1, 2, 2])
    assert not long_gap.any()


# ---- measures -------------------------------------------------------------


def test_smoothed_speed_of_constant_velocity() -> None:
    t = times(90)
    speed = ms.smoothed_speed(50.0 * t, 0 * t, t)  # 50 mm/s = 5 cm/s
    np.testing.assert_allclose(speed[10:-10], 5.0, atol=1e-6)


def test_smoothed_speed_uses_frame_times_not_a_fixed_rate() -> None:
    # the same path sampled at uneven times (0.03 s and 0.04 s apart)
    t = np.cumsum(np.tile([0.03, 0.04, 0.03], 40))
    speed = ms.smoothed_speed(100.0 * t, 0 * t, t)
    assert np.median(speed[10:-10]) == pytest.approx(10.0, rel=0.02)


def test_smoothed_speed_suppresses_jitter() -> None:
    rng = np.random.default_rng(1)
    t = times(600)
    x, y = rng.normal(0, 1.0, 600), rng.normal(0, 1.0, 600)  # 1 mm of jitter, no movement
    raw = np.hypot(np.gradient(x, t), np.gradient(y, t)) / 10.0
    assert np.median(ms.smoothed_speed(x, y, t)) < 0.5 * np.median(raw)


def test_smoothed_speed_rejects_short_or_unequal_input() -> None:
    t = times(5)
    with pytest.raises(ValueError):
        ms.smoothed_speed(t, t, t)
    with pytest.raises(ValueError):
        ms.smoothed_speed(np.zeros(40), np.zeros(39), times(40))


def test_net_displacement_of_travel_and_of_oscillation() -> None:
    t = times(150)
    travel = ms.net_displacement(60.0 * t, 0 * t, t, window_s=1.0)  # 6 cm/s -> 6 cm in 1 s
    np.testing.assert_allclose(travel[20:-20], 6.0, atol=0.05)
    np.testing.assert_allclose(ms.net_displacement(60.0 * t, 0 * t, t)[35:-35], 12.0, atol=0.1)
    wobble = 20.0 * np.sin(2 * np.pi * t)  # back at the start after each second
    assert np.max(ms.net_displacement(wobble, 0 * t, t)[35:-35]) < 0.3


def test_net_displacement_rejects_unequal_or_short_input() -> None:
    with pytest.raises(ValueError):
        ms.net_displacement(np.zeros(40), np.zeros(40), times(39))
    with pytest.raises(ValueError):
        ms.net_displacement(np.zeros(5), np.zeros(5), times(5))


# ---- rule -----------------------------------------------------------------


def test_classify_frames_applies_the_rule() -> None:
    speed = np.array([0.2, 3.0, 3.0, 0.2, np.nan, 3.0])
    disp = np.array([0.1, 0.5, 4.0, 4.0, 1.0, np.nan])
    got = ms.classify_frames(speed, disp)
    want = [ms.STILL, ms.ON_THE_SPOT, ms.TRAVELLING, ms.STILL, ms.UNKNOWN, ms.UNKNOWN]
    np.testing.assert_array_equal(got, want)
    assert got.dtype == np.uint8


def test_classify_frames_limits_are_inclusive_for_travel() -> None:
    p = ms.MovementStateParams(still_head_speed_cm_s=1.0, travel_displacement_cm=2.0)
    got = ms.classify_frames(np.array([1.0, 1.0]), np.array([2.0, 1.99]), p)
    np.testing.assert_array_equal(got, [ms.TRAVELLING, ms.ON_THE_SPOT])


def test_classify_frames_rejects_unequal_shapes() -> None:
    with pytest.raises(ValueError):
        ms.classify_frames(np.zeros(3), np.zeros(4))


def test_runs() -> None:
    start, stop = ms._runs(np.array([0, 0, 1, 2, 2, 2]))
    np.testing.assert_array_equal(start, [0, 2, 3])
    np.testing.assert_array_equal(stop, [2, 3, 6])


def test_enforce_min_duration_gives_short_runs_to_the_state_before() -> None:
    s = np.array([0, 0, 0, 0, 1, 0, 0, 0, 2, 2, 2, 2], dtype=np.uint8)
    np.testing.assert_array_equal(
        ms.enforce_min_duration(s, 3), [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2]
    )


def test_enforce_min_duration_first_run_goes_to_the_next() -> None:
    s = np.array([1, 2, 2, 2, 2], dtype=np.uint8)
    np.testing.assert_array_equal(ms.enforce_min_duration(s, 3), [2, 2, 2, 2, 2])


def test_enforce_min_duration_two_short_neighbours_do_not_swap() -> None:
    s = np.array([0, 0, 0, 0, 1, 2, 0, 0, 0, 0], dtype=np.uint8)
    np.testing.assert_array_equal(ms.enforce_min_duration(s, 3), np.zeros(10, dtype=np.uint8))


def test_enforce_min_duration_keeps_unknown_runs() -> None:
    u = ms.UNKNOWN
    s = np.array([0, 0, 0, u, 1, u, u, 2, 2, 2], dtype=np.uint8)
    # the single unknown frame stays; the short run between unknown runs stays too
    np.testing.assert_array_equal(ms.enforce_min_duration(s, 3), s)


def test_enforce_min_duration_short_run_after_unknown_goes_forward() -> None:
    u = ms.UNKNOWN
    s = np.array([u, u, 1, 2, 2, 2], dtype=np.uint8)
    np.testing.assert_array_equal(ms.enforce_min_duration(s, 3), [u, u, 2, 2, 2, 2])


def test_enforce_min_duration_no_op_cases() -> None:
    s = np.array([0, 1, 0], dtype=np.uint8)
    np.testing.assert_array_equal(ms.enforce_min_duration(s, 1), s)
    assert len(ms.enforce_min_duration(np.array([], dtype=np.uint8), 5)) == 0
    # one state only: nothing to give the short run to
    np.testing.assert_array_equal(ms.enforce_min_duration(np.zeros(2, dtype=np.uint8), 5), [0, 0])


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.sampled_from([0, 1, 2]), min_size=1, max_size=80),
    st.integers(min_value=2, max_value=8),
)
def test_enforce_min_duration_leaves_no_short_run_inside(states: list[int], n: int) -> None:
    out = ms.enforce_min_duration(np.array(states, dtype=np.uint8), n)
    start, stop = ms._runs(out)
    assert len(out) == len(states)
    if len(start) > 1:
        assert (stop - start).min() >= n
    assert set(np.unique(out)) <= set(states)


# ---- whole rule on synthetic tracks ---------------------------------------


def test_movement_states_recovers_the_three_states() -> None:
    tr = track([("still", 4), ("spot", 4), ("travel", 4), ("still", 4)])
    out = ms.movement_states(tr["xb"], tr["yb"], tr["xh"], tr["yh"], tr["t"])
    state = out["move_state"]
    want = {"still": ms.STILL, "spot": ms.ON_THE_SPOT, "travel": ms.TRAVELLING}
    margin = int(FPS)  # one second either side of a change is not scored
    for seg_start in range(0, len(state), int(4 * FPS)):
        inner = slice(seg_start + margin, seg_start + int(4 * FPS) - margin)
        kind = tr["kind"][inner][0]
        assert np.mean(state[inner] == want[kind]) > 0.95, kind
    assert out["move_state"].dtype == np.uint8
    for key in ("speed_head_smooth_cm_s", "speed_body_smooth_cm_s", "net_displacement_cm"):
        assert out[key].dtype == np.float32 and len(out[key]) == len(state)


def test_movement_states_changes_state_rarely() -> None:
    tr = track([("still", 5), ("travel", 5), ("spot", 5)], seed=3)
    state = ms.movement_states(tr["xb"], tr["yb"], tr["xh"], tr["yh"], tr["t"])["move_state"]
    start, stop = ms._runs(state)
    assert len(start) <= 6
    assert (stop - start).min() >= int(round(0.5 * FPS)) or len(start) == 1


def test_movement_states_short_gap_is_bridged_long_gap_is_unknown() -> None:
    tr = track([("travel", 10)])
    xh = tr["xh"].copy()
    xh[30:33] = np.nan  # 0.1 s: bridged
    xh[150:200] = np.nan  # 1.7 s: unknown, and so are the frames beside it
    out = ms.movement_states(tr["xb"], tr["yb"], xh, tr["yh"], tr["t"])
    state = out["move_state"]
    assert (state[25:40] == ms.TRAVELLING).all()
    assert (state[150:200] == ms.UNKNOWN).all()
    assert state[140] == ms.UNKNOWN and state[209] == ms.UNKNOWN  # within the windows
    assert state[100] == ms.TRAVELLING and state[250] == ms.TRAVELLING
    assert np.isnan(out["speed_head_smooth_cm_s"][150:200]).all()


def test_movement_states_all_missing() -> None:
    n = 60
    nan = np.full(n, np.nan)
    out = ms.movement_states(nan, nan, nan, nan, times(n))
    assert (out["move_state"] == ms.UNKNOWN).all()
    assert np.isnan(out["net_displacement_cm"]).all()


def test_movement_states_rejects_unequal_lengths() -> None:
    with pytest.raises(ValueError):
        ms.movement_states(np.zeros(50), np.zeros(50), np.zeros(49), np.zeros(50), times(50))


def test_movement_states_custom_limits() -> None:
    tr = track([("spot", 6)])
    strict = ms.MovementStateParams(still_head_speed_cm_s=50.0)
    state = ms.movement_states(tr["xb"], tr["yb"], tr["xh"], tr["yh"], tr["t"], strict)
    assert (state["move_state"] == ms.STILL).all()


# ---- tables ---------------------------------------------------------------


def test_bout_table() -> None:
    s = np.array([0, 0, 2, 2, 2, 1], dtype=np.uint8)
    t = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    tab = ms.bout_table(s, t)
    np.testing.assert_array_equal(tab["state"], [0, 2, 1])
    np.testing.assert_array_equal(tab["start_frame"], [0, 2, 5])
    np.testing.assert_array_equal(tab["stop_frame"], [2, 5, 6])
    np.testing.assert_allclose(tab["start_s"], [0.0, 0.2, 0.5])
    np.testing.assert_allclose(tab["duration_s"], [0.2, 0.3, 0.0])


def test_bout_table_empty_and_unequal() -> None:
    tab = ms.bout_table(np.array([], dtype=np.uint8), np.array([]))
    assert all(len(v) == 0 for v in tab.values())
    with pytest.raises(ValueError):
        ms.bout_table(np.zeros(3, dtype=np.uint8), np.zeros(2))


def test_state_fractions() -> None:
    s = np.array([0, 0, 1, 2, 255, 255, 255, 255], dtype=np.uint8)
    got = ms.state_fractions(s)
    assert got == {"still": 0.25, "on_the_spot": 0.125, "travelling": 0.125, "unknown": 0.5}
    assert ms.state_fractions(np.array([], dtype=np.uint8)) == dict.fromkeys(got, 0.0)
