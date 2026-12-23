"""Tests for hm2p.maze.junctions on synthetic head tracks."""

from __future__ import annotations

import numpy as np
import pytest

from hm2p.maze import junctions as J
from hm2p.maze.analysis import classify_turn
from hm2p.maze.route import build_route, remove_peeks
from hm2p.maze.topology import (
    RoseMaze,
    build_adjacency,
    build_rose_maze,
    classify_nodes,
    compute_distances,
)
from tests.maze.route_helpers import FPS, centre, path, times

MAZE = build_rose_maze()


def idx(cell):
    return MAZE.cell_to_idx[cell]


def route_of(x, y):
    built = build_route(MAZE, times(x.size), x, y, x, y)
    return remove_peeks(built.visits)


def _corner_track():
    """Three passes through the junction (1, 0): from the stem, along the bar, to the stem."""
    pts = [
        centre((1, 2)),
        centre((1, 1)),
        centre((1, 0)),
        (2.8, 0.5),
        centre((1, 0)),
        (0.2, 0.5),
        centre((1, 0)),
        centre((1, 1)),
    ]
    return path(pts, frames_per_unit=10, hold=3)


def test_junction_arms_of_the_rose_maze():
    arms = J.junction_arms(MAZE)
    assert set(arms) == {(1, 0), (5, 0), (1, 2), (3, 2), (5, 2), (1, 4), (5, 4)}
    assert {j for j, a in arms.items() if a.role == "corner"} == {(1, 0), (5, 0), (1, 4), (5, 4)}
    assert {j for j, a in arms.items() if a.role == "side"} == {(1, 2), (5, 2)}
    assert arms[(3, 2)].role == "centre"
    assert arms[(1, 0)].stem == (1, 1) and arms[(1, 0)].bar == ((0, 0), (2, 0))
    assert arms[(3, 2)].stem == (3, 3) and arms[(3, 2)].bar == ((2, 2), (4, 2))
    assert arms[(1, 2)].stem == (2, 2) and arms[(1, 2)].bar == ((1, 1), (1, 3))
    assert arms[(5, 4)].stem == (5, 3)


def test_junction_arms_leaves_out_a_crossroads():
    cells = {(1, 1), (0, 1), (2, 1), (1, 0), (1, 2)}
    adj = build_adjacency(cells)
    dist, cell_list = compute_distances(cells, adj)
    plus = RoseMaze(
        cells=cells, adj=adj, node_types=classify_nodes(adj), dist=dist, cell_list=cell_list
    )
    assert plus.junctions == [(1, 1)] and J.junction_arms(plus) == {}


def test_junction_beyond():
    assert not J._junction_beyond(MAZE, (3, 2), (3, 3))  # the pillar ends in a dead end
    assert J._junction_beyond(MAZE, (1, 2), (2, 2))  # the centre junction lies that way
    assert J._junction_beyond(MAZE, (1, 0), (1, 1))
    assert not J._junction_beyond(MAZE, (1, 0), (0, 0))


def test_turn_direction_in_the_image_frame():
    # y runs down the image: coming up the image into (1, 0), (2, 0) is to the right
    assert J.turn_direction((1, 1), (1, 0), (2, 0)) == "right"
    assert J.turn_direction((1, 1), (1, 0), (0, 0)) == "left"
    assert J.turn_direction((0, 0), (1, 0), (2, 0)) == "straight"
    assert J.turn_direction((0, 0), (1, 0), (0, 0)) == "back"
    # heading right along the top row of the image, down the image is to the right
    assert J.turn_direction((0, 0), (1, 0), (1, 1)) == "right"
    assert J.turn_direction((2, 0), (1, 0), (1, 1)) == "left"


@pytest.mark.parametrize("junction", sorted(J.junction_arms(MAZE)))
def test_turn_direction_names_left_and_right_opposite_to_classify_turn(junction):
    swap = {"left": "right", "right": "left", "forward": "straight", "back": "back"}
    arms = MAZE.adj[junction]
    for a in arms:
        for b in arms:
            assert J.turn_direction(a, junction, b) == swap[classify_turn(a, junction, b)]


def test_head_sweep_deg_wraps_and_skips_missing():
    assert J.head_sweep_deg([350.0, 10.0, 30.0]) == pytest.approx(40.0)
    assert J.head_sweep_deg([10.0, np.nan, 350.0, 340.0]) == pytest.approx(30.0)
    assert J.head_sweep_deg([5.0]) == 0.0 and J.head_sweep_deg([np.nan, np.nan]) == 0.0


def test_passes_through_a_corner_junction():
    x, y = _corner_track()
    route, peeks = route_of(x, y)
    cells = [(1, 2), (1, 1), (1, 0), (2, 0), (1, 0), (0, 0), (1, 0), (1, 1)]
    assert route["square"].tolist() == [idx(c) for c in cells] and len(peeks) == 0
    p = J.junction_passes(MAZE, route, peeks, times(x.size), FPS)
    assert list(p.columns) == J.PASS_COLUMNS
    assert p["route_index"].tolist() == [2, 4, 6]
    assert p["junction"].tolist() == [idx((1, 0))] * 3 and p["role"].tolist() == ["corner"] * 3
    assert p["arm_in"].tolist() == [idx((1, 1)), idx((2, 0)), idx((0, 0))]
    assert p["arm_out"].tolist() == [idx((2, 0)), idx((0, 0)), idx((1, 1))]
    assert p["entry"].tolist() == ["stem", "bar", "bar"]
    assert p["choice"].tolist() == ["right", "straight", "right"]
    assert p["out_is"].tolist() == ["bar", "bar", "stem"]
    assert p["out_type"].tolist() == ["dead_end", "dead_end", "corridor"]
    assert p[["out_dx", "out_dy"]].to_numpy().tolist() == [[1, 0], [-1, 0], [0, 1]]
    assert (p["frame_in"] == route["frame_in"].to_numpy()[[2, 4, 6]]).all()
    assert (p["frame_out"] == route["frame_out"].to_numpy()[[2, 4, 6]]).all()
    np.testing.assert_allclose(p["dwell_s"], (p["frame_out"] - p["frame_in"]) / FPS)
    assert p["third"].tolist() == [1, 2, 3]
    # neither dead end had been visited at the first pass: no arm was left longer ago
    assert np.isnan(p["chose_least_recent"][0]) and np.isnan(p["since_out_s"][0])
    # second pass: (0, 0) never visited, the stem was; third: the stem was left before (2, 0)
    assert p["chose_least_recent"].tolist()[1:] == [1.0, 1.0]
    assert np.isnan(p["since_out_s"][1]) and p["since_other_s"][1] > 0
    assert p["since_out_s"][2] > p["since_other_s"][2] > 0
    assert p["visits_before_out"].tolist() == [0, 0, 1]
    assert p["n_peeks"].sum() == 0 and not p["filled"].any()
    # without lights, movement state or head direction those columns are empty
    assert p["light_in"].isna().all() and p["still_s"].isna().all()
    assert p["head_sweep_deg"].isna().all() and not p["paused"].any()


def test_going_back_has_no_least_recent_choice():
    pts = [centre((1, 1)), centre((1, 0)), centre((1, 1)), centre((1, 2))]
    x, y = path(pts, frames_per_unit=10, hold=3)
    route, peeks = route_of(x, y)
    p = J.junction_passes(MAZE, route, peeks, times(x.size), FPS)
    assert p["choice"].tolist() == ["back"]
    assert np.isnan(p["chose_least_recent"][0]) and np.isnan(p["since_other_s"][0])
    assert p["since_out_s"][0] > 0 and p["visits_before_out"][0] == 1


def test_pass_with_lights_pause_head_turn_and_peek():
    pts = [centre((1, 1)), centre((1, 0)), (0.7, 0.5), centre((1, 0)), centre((2, 0))]
    x, y = path(pts, frames_per_unit=10, hold=5)
    route, peeks = route_of(x, y)
    assert route["square"].tolist() == [idx((1, 1)), idx((1, 0)), idx((2, 0))] and len(peeks) == 1
    a = int(route["frame_in"][1])
    n = x.size
    state = np.full(n, 2, dtype=np.uint8)
    state[a : a + 18] = 0  # 0.6 s still in the junction
    light = np.arange(n) < a + 1
    hd = np.zeros(n)
    hd[a + 2 :] = 90.0
    p = J.junction_passes(
        MAZE, route, peeks, times(n), FPS, light_on=light, move_state=state, hd_deg=hd
    )
    assert len(p) == 1
    r = p.iloc[0]
    assert (r["n_peeks"], r["peeks_into_other"], r["peeks_into_out"], r["peeks_into_in"]) == (
        1,
        1,
        0,
        0,
    )
    assert r["still_s"] == pytest.approx(0.6) and r["paused"]
    assert r["light_in"] == 1.0 and r["light_out"] == 0.0
    assert r["head_sweep_deg"] == pytest.approx(90.0)
    short = J.junction_passes(MAZE, route, peeks, times(n), FPS, move_state=state, pause_s=1.0)
    assert not short["paused"][0]


def test_peek_into_the_arm_taken_and_the_arm_come_from():
    pts = [
        centre((1, 1)),
        centre((1, 0)),
        (1.5, 1.3),  # back towards the stem
        centre((1, 0)),
        (2.3, 0.5),  # into the arm then taken
        centre((1, 0)),
        (2.8, 0.5),
    ]
    x, y = path(pts, frames_per_unit=10, hold=5)
    route, peeks = route_of(x, y)
    p = J.junction_passes(MAZE, route, peeks, times(x.size), FPS)
    assert len(p) == 1 and p["choice"][0] == "right"
    assert p[["n_peeks", "peeks_into_in", "peeks_into_out", "peeks_into_other"]].iloc[
        0
    ].tolist() == [2, 1, 1, 0]


def test_no_pass_at_a_break_or_at_the_ends_of_the_route():
    x = np.r_[np.full(6, 1.5), np.full(6, 1.5), np.full(6, 5.5), np.full(6, 5.5)]
    y = np.r_[np.full(6, 1.5), np.full(6, 0.5), np.full(6, 2.5), np.full(6, 1.5)]
    route, peeks = route_of(x, y)
    assert route["square"].tolist() == [idx((1, 1)), idx((1, 0)), idx((5, 2)), idx((5, 1))]
    assert route["break_before"].tolist() == ["first", "", "jump", ""]
    p = J.junction_passes(MAZE, route, peeks, times(x.size), FPS)
    assert len(p) == 0 and list(p.columns) == J.PASS_COLUMNS
