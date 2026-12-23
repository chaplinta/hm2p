"""Tests for hm2p.maze.route on synthetic head tracks."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.maze import route as R
from hm2p.maze.route import RouteParams, build_route, remove_peeks
from hm2p.maze.topology import build_rose_maze
from tests.maze.route_helpers import centre, path, times, walk

MAZE = build_rose_maze()


def idx(cell):
    return MAZE.cell_to_idx[cell]


def run(x, y, **kw):
    return build_route(MAZE, times(x.size), x, y, x, y, **kw)


# --- map from mm to maze units ------------------------------------------------


def test_fit_maze_affine_recovers_map_and_ignores_clipped_frames():
    rng = np.random.default_rng(0)
    xm, ym = rng.uniform(0, 500, 400), rng.uniform(0, 350, 400)
    xz, yz = (xm - 40) / 70, (ym - 25) / 70
    xz[:40] += 0.3  # frames moved by the polygon clip
    xm[-1] = np.nan
    fit = R.fit_maze_affine(xm, ym, xz, yz)
    np.testing.assert_allclose(fit.cx, [1 / 70, 0, -40 / 70], atol=1e-9)
    np.testing.assert_allclose(fit.cy, [0, 1 / 70, -25 / 70], atol=1e-9)
    assert fit.exact_frac == pytest.approx(359 / 399)
    assert fit.max_residual < 1e-6
    assert fit.mm_per_square == pytest.approx((70.0, 70.0))


def test_maze_affine_apply():
    fit = R.MazeAffine(np.array([0.5, 0.0, 1.0]), np.array([0.0, 0.25, -1.0]), 0.0, 1.0)
    x, y = fit.apply([2.0, 4.0, np.nan], [8.0, 12.0, 1.0])
    np.testing.assert_allclose(x[:2], [2.0, 3.0])
    np.testing.assert_allclose(y[:2], [1.0, 2.0])
    assert np.isnan(x[2])  # a missing position stays missing
    assert fit.mm_per_square == pytest.approx((2.0, 4.0))


def test_fit_maze_affine_rejects_too_few_collinear_and_unrelated_points():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="fewer than three"):
        R.fit_maze_affine([1.0, np.nan], [1.0, 2.0], [0.0, 1.0], [0.0, 1.0])
    line = np.arange(50.0)
    with pytest.raises(ValueError, match="one line"):
        R.fit_maze_affine(line, line, line / 70, line / 70)
    xm, ym = rng.uniform(0, 500, 200), rng.uniform(0, 350, 200)
    with pytest.raises(ValueError, match="not related"):
        R.fit_maze_affine(xm, ym, rng.uniform(0, 7, 200), rng.uniform(0, 5, 200))


# --- squares and doorways -----------------------------------------------------


def test_nearest_square_inside_over_a_wall_and_missing():
    sq, dist = R.nearest_square(MAZE, [0.5, 3.2, np.nan], [0.5, 0.5, 0.5])
    assert sq.tolist() == [idx((0, 0)), idx((2, 0)), -1]
    assert dist[0] == 0.0 and dist[1] == pytest.approx(0.2) and np.isnan(dist[2])
    empty_sq, empty_dist = R.nearest_square(MAZE, [], [])
    assert empty_sq.size == 0 and empty_dist.size == 0


def test_doorway_depth_is_positive_on_the_side_of_the_square():
    a, b = idx((1, 0)), idx((2, 0))
    np.testing.assert_allclose(R.doorway_depth(MAZE, [2.3, 1.8], [0.5, 0.5], b, a), [0.3, -0.2])
    np.testing.assert_allclose(R.doorway_depth(MAZE, [2.3, 1.8], [0.5, 0.5], a, b), [-0.3, 0.2])
    up, down = idx((1, 0)), idx((1, 1))
    assert R.doorway_depth(MAZE, [1.5], [1.4], down, up)[0] == pytest.approx(0.4)
    assert R.doorway_depth(MAZE, [1.5], [0.7], up, down)[0] == pytest.approx(0.3)


def test_doorway_clearance_takes_the_nearest_doorway():
    sq = np.array([idx((1, 1)), idx((0, 0)), -1])
    out = R.doorway_clearance(MAZE, [1.5, 0.2, 1.5], [1.1, 0.5, 1.5], sq)
    assert out[0] == pytest.approx(0.1)  # corridor: doorways above and below
    assert out[1] == pytest.approx(0.8)  # dead end: one doorway
    assert np.isnan(out[2])


def test_gap_segments_breaks_only_after_long_stretches():
    valid = np.array([1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1], dtype=bool)
    seg = R.gap_segments(valid, np.arange(11.0), gap_s=2.5)
    assert seg.tolist() == [0] * 9 + [1, 1]
    lead = R.gap_segments(np.array([0, 0, 0, 1], dtype=bool), np.arange(4.0), gap_s=2.5)
    assert lead.tolist() == [0, 0, 0, 1]
    assert R.gap_segments(np.ones(5, dtype=bool), np.arange(5.0), 1.0).tolist() == [0] * 5


def test_frame_squares_applies_every_condition_for_a_position():
    hx = np.array([0.5, 0.5, 0.5, 0.5, 0.95, 3.5, -1.0])
    hy = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 1.5, 0.5])
    bx = np.array([0.4, 0.4, np.nan, 2.5, 0.9, 3.5, -1.0])
    bad = np.array([0, 1, 0, 0, 0, 0, 0], dtype=bool)
    sq, inside, seg = R.frame_squares(MAZE, times(7), hx, hy, bx, hy, bad=bad)
    #      ok        bad  no body  body far  at doorway  over a wall  far outside
    assert sq.tolist() == [idx((0, 0)), -1, -1, -1, idx((0, 0)), idx((3, 2)), -1]
    assert inside.tolist() == [True, False, False, False, False, True, False]
    assert seg.tolist() == [0] * 7
    sq2, _, _ = R.frame_squares(MAZE, times(7), hx, hy, bx, hy)
    assert sq2[1] == idx((0, 0))  # without the bad flag the frame has a position


def test_entry_frame_walks_back_over_missing_frames_but_not_past_the_floor():
    sq = np.array([5, 5, 5, -1, 7, 7, 7])
    seg = np.zeros(7, dtype=np.int32)
    assert R._entry_frame(sq, seg, 6, 7, 0) == 4
    assert R._entry_frame(sq, seg, 6, 7, 5) == 5
    other_segment = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
    assert R._entry_frame(sq, other_segment, 6, 7, 0) == 4


def test_commit_events_needs_min_frames_in_a_row():
    sq = np.array([1, 1, 1, 1, 2, 2, 3, 3, 3])
    inside = np.ones(9, dtype=bool)
    assert R._commit_events(sq, inside, 3) == [(2, 1), (8, 3)]
    inside[1] = False  # splits the first run into 1 and 2 frames
    assert R._commit_events(sq, inside, 3) == [(8, 3)]
    assert R._commit_events(np.array([], dtype=int), np.array([], dtype=bool), 3) == []


def test_visit_record():
    v = R._visit(np.int32(4), np.int64(10), 2, R.BREAK_GAP, filled=True)
    assert v == {
        "square": 4,
        "frame_in": 10,
        "gap_segment": 2,
        "break_before": "gap",
        "filled": True,
    }


def test_find_visits_closes_the_last_visit_at_the_last_frame_with_position():
    sq = np.array([3] * 5 + [-1] * 2)
    visits = R._find_visits(MAZE, sq, sq >= 0, np.zeros(7, dtype=np.int32), 3)
    assert len(visits) == 1
    assert visits[0]["frame_in"] == 0 and visits[0]["frame_out"] == 5 and visits[0]["segment_end"]


# --- the route ----------------------------------------------------------------


def test_walk_along_a_row_gives_one_visit_per_square():
    cells = [(0, 0), (1, 0), (2, 0)]
    x, y = walk(cells, frames_per_unit=7, hold=5)
    r = run(x, y)
    v = r.visits
    assert v["square"].tolist() == [idx(c) for c in cells]
    assert v[["col", "row"]].to_numpy().tolist() == [list(c) for c in cells]
    assert v["type"].tolist() == ["dead_end", "t_junction", "dead_end"]
    assert v["break_before"].tolist() == ["first", "", ""]
    assert v["segment"].tolist() == [0, 0, 0]
    assert v["segment_end"].tolist() == [False, False, True]
    assert v["from_square"].tolist() == [-1, idx((0, 0)), idx((1, 0))]
    assert v["to_square"].tolist() == [idx((1, 0)), idx((2, 0)), -1]
    # a move is timed at the frame the head crossed the doorway, not when it was well inside
    assert v["frame_in"].tolist() == [0, np.flatnonzero(x > 1)[0], np.flatnonzero(x > 2)[0]]
    assert v["frame_out"].tolist() == [*v["frame_in"].tolist()[1:], x.size]
    assert np.isnan(v["depth"][0]) and v["depth"][1] > 0.9 and v["depth"][2] == pytest.approx(0.5)
    assert not v["returns"].any() and not v["filled"].any() and v["body_entered"].all()
    assert v["dwell_s"][1] == pytest.approx((v["frame_out"][1] - v["frame_in"][1]) / 30.0)
    assert v["light_at_entry"].isna().all() and v["frac_travel"].isna().all()
    assert (r.n_gap_breaks, r.n_jump_breaks) == (0, 0)
    assert list(v.columns) == R.VISIT_COLUMNS


def test_jitter_at_a_doorway_makes_no_moves():
    k = np.arange(60)
    x = np.r_[np.full(10, 0.5), 1.0 + 0.1 * np.sin(k)]
    y = np.full(x.size, 0.5)
    assert len(run(x, y).visits) == 1
    loose = run(x, y, params=RouteParams(margin=0.0, min_frames=1))
    assert len(loose.visits) > 5


def test_two_frames_inside_the_next_square_are_not_a_move():
    x = np.r_[np.full(10, 0.5), [1.3, 1.3], np.full(10, 0.5)]
    y = np.full(x.size, 0.5)
    assert run(x, y).visits["square"].tolist() == [idx((0, 0))]
    three = np.r_[np.full(10, 0.5), [1.3, 1.3, 1.3], np.full(10, 0.5)]
    v = run(three, np.full(three.size, 0.5)).visits
    assert v["square"].tolist() == [idx((0, 0)), idx((1, 0)), idx((0, 0))]
    assert v["returns"].tolist() == [False, True, False]
    assert v["depth"][1] == pytest.approx(0.3)


def test_square_two_steps_away_has_the_square_between_filled_in():
    x = np.r_[np.full(6, 0.5), np.full(3, np.nan), np.full(6, 2.5)]
    y = np.full(x.size, 0.5)
    r = run(x, y)
    v = r.visits
    assert v["square"].tolist() == [idx((0, 0)), idx((1, 0)), idx((2, 0))]
    assert v["filled"].tolist() == [False, True, False]
    assert v["frame_in"].tolist() == [0, 6, 9]  # filled square: from when the head left (0, 0)
    assert v["frame_out"].tolist() == [6, 9, 15]
    assert v["break_before"].tolist() == ["first", "", ""]
    assert (r.n_gap_breaks, r.n_jump_breaks) == (0, 0)


def test_longer_jump_starts_a_new_segment():
    x = np.r_[np.full(6, 0.5), np.full(6, 5.5)]
    y = np.r_[np.full(6, 0.5), np.full(6, 2.5)]
    r = run(x, y)
    v = r.visits
    assert v["square"].tolist() == [idx((0, 0)), idx((5, 2))]
    assert v["break_before"].tolist() == ["first", "jump"]
    assert v["segment"].tolist() == [0, 1]
    assert v["segment_end"].tolist() == [True, True]
    assert v["frame_out"].tolist() == [6, 12]
    assert v["from_square"].tolist() == [-1, -1] and v["to_square"].tolist() == [-1, -1]
    assert (r.n_gap_breaks, r.n_jump_breaks) == (0, 1)


def test_long_stretch_without_position_starts_a_new_segment():
    x = np.r_[np.full(6, 0.5), np.full(60, np.nan), np.full(6, 1.5)]
    y = np.full(x.size, 0.5)
    r = run(x, y)
    assert r.visits["break_before"].tolist() == ["first", "gap"]
    assert r.visits["frame_out"].tolist() == [6, 72]
    assert (r.n_gap_breaks, r.n_jump_breaks) == (1, 0)
    assert r.gap_segment[0] == 0 and r.gap_segment[-1] == 1


def test_no_position_gives_an_empty_route_with_all_columns():
    x, y = walk([(0, 0), (1, 0)])
    r = run(x, y, bad=np.ones(x.size, dtype=bool))
    assert len(r.visits) == 0 and list(r.visits.columns) == R.VISIT_COLUMNS
    assert (r.square == -1).all()
    route, peeks = remove_peeks(r.visits)
    assert len(route) == 0 and list(route.columns) == R.ROUTE_COLUMNS
    assert len(peeks) == 0 and list(peeks.columns) == R.PEEK_COLUMNS


def test_head_far_from_body_counts_as_no_position():
    x, y = walk([(0, 0), (1, 0), (2, 0)], hold=3)
    body_x = x.copy()
    in_last = x > 2
    body_x[in_last] = 0.5  # the head keypoints are off the mouse
    r = build_route(MAZE, times(x.size), x, y, body_x, y)
    assert r.visits["square"].tolist() == [idx((0, 0)), idx((1, 0))]
    assert (r.square[in_last] == -1).all()


def test_light_and_movement_state_columns():
    x, y = walk([(0, 0), (1, 0), (2, 0)], hold=5)
    light = np.arange(x.size) < np.flatnonzero(x > 1)[0] + 2
    state = np.full(x.size, 2, dtype=np.uint8)
    state[:3] = 0
    v = run(x, y, light_on=light, move_state=state).visits
    assert v["light_at_entry"].tolist() == [1.0, 1.0, 0.0]
    assert v["frac_light"][0] == 1.0 and 0 < v["frac_light"][1] < 1 and v["frac_light"][2] == 0.0
    assert v["frac_still"][0] == pytest.approx(3 / v["frame_out"][0])
    assert v["frac_travel"][1] == 1.0 and v["frac_on_spot"].tolist() == [0.0, 0.0, 0.0]


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 100_000),
    n_steps=st.integers(1, 30),
    frames_per_unit=st.sampled_from([7, 10, 13]),
)
def test_a_walk_through_square_centres_is_recovered(seed, n_steps, frames_per_unit):
    rng = np.random.default_rng(seed)
    cells = [MAZE.cell_list[rng.integers(len(MAZE.cell_list))]]
    for _ in range(n_steps):
        nb = MAZE.adj[cells[-1]]
        cells.append(nb[rng.integers(len(nb))])
    x, y = walk(cells, frames_per_unit, hold=2)
    r = run(x, y)
    assert [MAZE.cell_list[i] for i in r.visits["square"]] == cells
    assert not r.visits["filled"].any()
    assert (r.n_gap_breaks, r.n_jump_breaks) == (0, 0)
    assert (r.visits["frame_out"].to_numpy()[:-1] == r.visits["frame_in"].to_numpy()[1:]).all()


# --- peeks --------------------------------------------------------------------


def _peek_track(depth: float):
    """From (1, 1) into the junction (1, 0), a look into (0, 0) to ``depth``, then on to (2, 0)."""
    pts = [centre((1, 1)), centre((1, 0)), (1.0 - depth, 0.5), centre((1, 0)), centre((2, 0))]
    return path(pts, frames_per_unit=10, hold=5)


def test_shallow_there_and_back_is_a_peek_and_leaves_the_route():
    x, y = _peek_track(0.3)
    v = run(x, y).visits
    cells = [(1, 1), (1, 0), (0, 0), (1, 0), (2, 0)]
    assert v["square"].tolist() == [idx(c) for c in cells]
    assert v["returns"].tolist() == [False, False, True, False, False]
    assert v["depth"][2] == pytest.approx(0.3)
    route, peeks = remove_peeks(v)
    assert route["square"].tolist() == [idx((1, 1)), idx((1, 0)), idx((2, 0))]
    assert route["n_peeks"].tolist() == [0, 1, 0]
    # the stay in the junction runs from its first entry to the move to (2, 0)
    assert route["frame_in"][1] == v["frame_in"][1] and route["frame_out"][1] == v["frame_out"][3]
    assert route["t_out"][1] == v["t_out"][3]
    assert peeks.to_dict("records") == [
        {
            "route_index": 1,
            "from_square": idx((1, 0)),
            "square": idx((0, 0)),
            "frame_in": v["frame_in"][2],
            "frame_out": v["frame_out"][2],
            "t_in": v["t_in"][2],
            "depth": v["depth"][2],
        }
    ]


def test_deep_there_and_back_stays_in_the_route():
    x, y = _peek_track(0.8)
    v = run(x, y).visits
    route, peeks = remove_peeks(v)
    assert len(route) == 5 and len(peeks) == 0 and route["n_peeks"].sum() == 0
    shallow, _ = remove_peeks(run(*_peek_track(0.3)).visits, peek_depth=0.2)
    assert len(shallow) == 5  # 0.3 is not below a depth limit of 0.2


def test_filled_square_and_visit_after_a_break_are_never_peeks():
    x, y = _peek_track(0.3)
    v = run(x, y).visits.copy()
    v.loc[2, "filled"] = True
    assert len(remove_peeks(v)[0]) == 5
    v.loc[2, "filled"] = False
    v.loc[2, "break_before"] = R.BREAK_GAP
    assert len(remove_peeks(v)[0]) == 5


def test_hovering_at_a_doorway_is_one_stay_with_peeks_into_the_other_square_only():
    lo, hi = (1.5, 1.7), (1.5, 2.3)  # 0.3 either side of the doorway between (1, 1) and (1, 2)
    x, y = path([centre((1, 1)), hi, lo, hi, lo, centre((1, 0))], frames_per_unit=10, hold=5)
    v = run(x, y).visits
    a, b = idx((1, 1)), idx((1, 2))
    assert v["square"].tolist() == [a, b, a, b, a, idx((1, 0))]
    route, peeks = remove_peeks(v)
    assert route["square"].tolist() == [a, idx((1, 0))]
    assert route["n_peeks"].tolist() == [2, 0]
    assert peeks["square"].tolist() == [b, b] and peeks["from_square"].tolist() == [a, a]
    assert route["frame_out"][0] == route["frame_in"][1]


# --- counts -------------------------------------------------------------------


def test_route_stats():
    x, y = _peek_track(0.3)
    r = run(x, y)
    s = R.route_stats(r)
    assert s["n_visits"] == 5 and s["n_moves"] == 4 and s["n_segments"] == 1
    assert s["n_gap_breaks"] == 0 and s["n_jump_breaks"] == 0 and s["n_filled"] == 0
    assert s["position_frac"] == 1.0 and s["route_frac"] == 1.0
    assert s["n_returns"] == 1 and s["n_squares"] == 4
    assert s["median_dwell_s"] == pytest.approx(float(np.median(r.visits["dwell_s"])))
    assert s["body_entered_dead_end"] == 1.0 and s["body_entered_other"] == 1.0
    bad = np.zeros(x.size, dtype=bool)
    bad[:4] = True
    half = R.route_stats(r, bad=bad)
    assert half["route_frac"] == 1.0  # the fractions are over the frames not marked bad
    empty = R.route_stats(run(x, y, bad=np.ones(x.size, dtype=bool)))
    assert empty["n_visits"] == 0 and np.isnan(empty["median_dwell_s"])
    assert np.isnan(empty["body_entered_dead_end"]) and empty["position_frac"] == 0.0
