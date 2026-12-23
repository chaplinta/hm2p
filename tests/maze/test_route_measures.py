"""Tests for hm2p.maze.route_measures on synthetic tables and tracks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import wilcoxon

from hm2p.maze import route_measures as M
from hm2p.maze.route import RouteParams
from hm2p.maze.topology import build_rose_maze
from tests.maze.route_helpers import FPS, MM_PER_SQUARE, centre, kinematics, path

MAZE = build_rose_maze()


def idx(cell):
    return MAZE.cell_to_idx[cell]


def _session(**kw):
    """Three passes through the corner junction (1, 0), ending in the stem."""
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
    x, y = path(pts, frames_per_unit=10, hold=3)
    return M.analyse_session(kinematics(x, y), **kw), x.size


# --- entropy ------------------------------------------------------------------


def test_entropy_bits_adds_the_miller_madow_term():
    assert M.entropy_bits([5, 5]) == pytest.approx(1.0 + 1.0 / (2 * 10 * np.log(2)))
    assert M.entropy_bits([10, 0, 0]) == 0.0  # one category: no correction
    assert np.isnan(M.entropy_bits([])) and np.isnan(M.entropy_bits([0, 0]))
    big = M.entropy_bits([1_000_000] * 4)
    assert big == pytest.approx(2.0, abs=1e-5)


@given(st.lists(st.integers(0, 500), min_size=1, max_size=12).filter(lambda c: sum(c) > 0))
def test_entropy_bits_bounds(counts):
    k = sum(c > 0 for c in counts)
    h = M.entropy_bits(counts)
    assert h >= 0.0
    assert h <= np.log2(k) + (k - 1) / (2 * sum(counts) * np.log(2)) + 1e-9


def test_choice_entropy_bits_weights_the_ways_in():
    passes = pd.DataFrame(
        {
            "junction": [1] * 40,
            "arm_in": [2] * 20 + [3] * 20,
            "arm_out": [3] * 10 + [4] * 10 + [2] * 20,
        }
    )
    assert M.choice_entropy_bits(passes) == pytest.approx(0.5 * M.entropy_bits([10, 10]))
    assert np.isnan(M.choice_entropy_bits(passes.iloc[:29]))
    assert M.choice_entropy_bits(passes.iloc[:20], min_passes=5) == pytest.approx(
        M.entropy_bits([10, 10])
    )
    assert np.isnan(M.choice_entropy_bits(passes.iloc[:0], min_passes=0))


# --- frames and blocks --------------------------------------------------------


def test_route_frame_squares():
    route = pd.DataFrame({"square": [2, 5], "frame_in": [1, 4], "frame_out": [4, 6]})
    assert M.route_frame_squares(route, 8).tolist() == [-1, 2, 2, 2, 5, 5, -1, -1]
    assert M.route_frame_squares(route.iloc[:0], 3).tolist() == [-1, -1, -1]


def test_recording_blocks():
    b = M.recording_blocks(9)
    assert list(b) == ["all", "third1", "third2", "third3"]
    assert b["all"].all() and b["third1"].tolist() == [True] * 3 + [False] * 6
    assert b["third3"].tolist() == [False] * 6 + [True] * 3
    light = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1], dtype=bool)
    b = M.recording_blocks(10, light)
    assert tuple(b) == M.BLOCKS
    assert (b["light"] == light).all() and (b["dark"] == ~light).all()
    assert [int(b[k].sum()) for k in ("third1", "third2", "third3")] == [4, 3, 3]
    assert list(M.recording_blocks(0)) == ["all", "third1", "third2", "third3"]


def test_dead_end_discovery_counts_route_time_and_skips_filled_squares():
    a, b, j = idx((0, 0)), idx((2, 0)), idx((1, 0))
    route = pd.DataFrame(
        {
            "square": [a, j, b, j, b],
            "frame_in": [0, 30, 60, 90, 120],
            "filled": [False, False, True, False, False],
        }
    )
    sq = np.zeros(150, dtype=np.int32)
    sq[40:50] = -1  # ten frames outside the route do not count as route time
    found = M.dead_end_discovery(MAZE, route, sq, fps=30.0)
    np.testing.assert_allclose(found, [1 / 1800, 111 / 1800])
    assert M.dead_end_discovery(MAZE, route.iloc[:0], sq, 30.0).size == 0


def test_transition_counts():
    a, b, c = idx((0, 0)), idx((1, 0)), idx((5, 2))
    route = pd.DataFrame(
        {
            "square": [a, b, a, c],
            "frame_in": [0, 10, 20, 30],
            "break_before": ["first", "", "", "jump"],
        }
    )
    n = len(MAZE.cell_list)
    full = M.transition_counts(route, np.ones(40, dtype=bool), n)
    assert full.sum() == 2 and full[a, b] == 1 and full[b, a] == 1 and full[a, c] == 0
    early = M.transition_counts(route, np.arange(40) < 15, n)
    assert early.sum() == 1 and early[a, b] == 1
    assert M.transition_counts(route.iloc[:0], np.ones(40, dtype=bool), n).sum() == 0


def test_share():
    assert M._share(1, 4) == 0.25
    assert np.isnan(M._share(1, 0))


# --- measures -----------------------------------------------------------------


def test_block_measures_on_three_passes():
    s, n = _session()
    m = M.block_measures(
        MAZE, s.route, s.peeks, s.passes, s.frame_square, np.ones(n, dtype=bool), s.fps
    )
    assert set(m) == set(M.MEASURES) - {"min_to_5_dead_ends", "min_to_all_dead_ends"}
    assert m["route_min"] == pytest.approx(n / FPS / 60)
    assert m["moves_per_min"] == pytest.approx(7 / m["route_min"])
    assert m["peeks_per_min"] == 0.0
    assert m["passes"] == 3 and m["passes_per_min"] == pytest.approx(3 / m["route_min"])
    assert m["back_share"] == 0.0
    assert m["stem_entries"] == 1 and m["left_share_from_stem"] == 0.0  # turned right
    assert m["corner_stem_entries"] == 1 and m["left_share_corner"] == 0.0
    assert m["bar_entries"] == 2 and m["straight_share_from_bar"] == 0.5
    assert m["least_recent_n"] == 2 and m["least_recent_share"] == 1.0
    assert m["pass_with_peek_share"] == 0.0 and m["pass_paused_share"] == 0.0
    assert m["pass_dwell_median_s"] == pytest.approx(float(s.passes["dwell_s"].median()))
    assert m["dead_ends_entered"] == 2
    assert m["dead_end_entries_per_min"] == pytest.approx(2 / m["route_min"])
    assert m["time_dead_end"] + m["time_junction"] + m["time_corridor"] == pytest.approx(1.0)
    assert m["time_left"] == 1.0 and m["time_middle"] == 0.0 and m["time_right"] == 0.0
    assert np.isnan(m["choice_entropy_bits"])  # too few passes
    occupied = np.bincount(s.frame_square, minlength=len(MAZE.cell_list))
    assert m["squares_1s"] == (occupied >= FPS).sum()
    assert m["occupancy_entropy_bits"] == pytest.approx(M.entropy_bits(occupied))


def test_block_measures_of_an_empty_block():
    s, n = _session()
    m = M.block_measures(
        MAZE, s.route, s.peeks, s.passes, s.frame_square, np.zeros(n, dtype=bool), s.fps
    )
    assert m["route_min"] == 0.0 and m["passes"] == 0 and m["dead_ends_entered"] == 0
    for k in ("moves_per_min", "back_share", "occupancy_entropy_bits", "pass_dwell_median_s"):
        assert np.isnan(m[k])
    assert m["time_junction"] == 0.0


def test_block_measures_counts_a_peek_in_the_block_of_its_own_frame():
    pts = [centre((1, 1)), centre((1, 0)), (0.7, 0.5), centre((1, 0)), centre((2, 0))]
    x, y = path(pts, frames_per_unit=10, hold=5)
    s = M.analyse_session(kinematics(x, y))
    assert len(s.peeks) == 1
    peek_frame = int(s.peeks["frame_in"][0])
    stay_start = int(s.route["frame_in"][1])
    assert stay_start < peek_frame
    args = (MAZE, s.route, s.peeks, s.passes, s.frame_square)
    before = M.block_measures(*args, np.arange(x.size) < peek_frame, s.fps)
    after = M.block_measures(*args, np.arange(x.size) >= peek_frame, s.fps)
    assert before["peeks_per_min"] == 0.0 and after["peeks_per_min"] > 0.0
    assert after["pass_with_peek_share"] == 1.0  # the pass ends in the later block


def test_measures_table_has_every_block_and_the_discovery_times_for_the_whole_recording():
    s, n = _session()
    t = s.measures
    assert tuple(t.index) == M.BLOCKS and tuple(t.columns) == M.MEASURES
    assert t.loc["third1", "route_min"] + t.loc["third2", "route_min"] + t.loc[
        "third3", "route_min"
    ] == pytest.approx(t.loc["all", "route_min"])
    assert t.loc["light", "passes"] + t.loc["dark", "passes"] == t.loc["all", "passes"] == 3
    assert t["min_to_5_dead_ends"].isna().all()  # two dead ends entered
    no_light = M.measures_table(MAZE, s.route, s.peeks, s.passes, n, s.fps)
    assert list(no_light.index) == ["all", "third1", "third2", "third3"]


def test_measures_table_reports_the_time_to_all_dead_ends():
    dead = [MAZE.cell_to_idx[c] for c in MAZE.dead_ends]
    route = pd.DataFrame(
        {
            "segment": 0,
            "square": dead,
            "col": 0,
            "row": 0,
            "type": "dead_end",
            "frame_in": np.arange(len(dead)) * 30,
            "frame_out": (np.arange(len(dead)) + 1) * 30,
            "t_in": 0.0,
            "t_out": 0.0,
            "break_before": "jump",
            "segment_end": True,
            "filled": False,
            "n_peeks": 0,
        }
    )
    s, _ = _session()
    empty_passes, empty_peeks = s.passes.iloc[:0], s.peeks.iloc[:0]
    n = len(dead) * 30
    t = M.measures_table(MAZE, route, empty_peeks, empty_passes, n, 30.0)
    assert t.loc["all", "dead_ends_entered"] == len(dead) == 9
    assert t.loc["all", "min_to_5_dead_ends"] == pytest.approx((4 * 30 + 1) / 1800)
    assert t.loc["all", "min_to_all_dead_ends"] == pytest.approx((8 * 30 + 1) / 1800)
    assert np.isnan(t.loc["third1", "min_to_all_dead_ends"])


# --- statistics ---------------------------------------------------------------


def test_paired_wilcoxon_matches_scipy_and_reports_the_direction():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, np.nan])
    b = a + np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, -0.2, 1.0])
    out = M.paired_wilcoxon(a, b)
    assert out["n"] == 8 and out["n_higher"] == 7
    assert out["median_first"] == 4.5 and out["median_second"] == pytest.approx(6.75)
    assert out["p"] == pytest.approx(wilcoxon(a[:8], b[:8]).pvalue)


def test_paired_wilcoxon_gives_no_p_value_without_enough_or_differing_pairs():
    few = M.paired_wilcoxon([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    assert few["n"] == 3 and np.isnan(few["p"]) and few["n_higher"] == 3
    same = M.paired_wilcoxon(np.arange(8.0), np.arange(8.0))
    assert np.isnan(same["p"]) and same["n_higher"] == 0
    none = M.paired_wilcoxon([np.nan], [1.0])
    assert none["n"] == 0 and np.isnan(none["median_first"]) and np.isnan(none["median_second"])


# --- whole recording ----------------------------------------------------------


def test_frame_rate():
    assert M.frame_rate(np.arange(31) / 30.0) == pytest.approx(30.0)
    for bad in ([0.0], [1.0, 1.0], [0.0, np.nan]):
        with pytest.raises(ValueError):
            M.frame_rate(bad)


def test_analyse_session_runs_the_chain_from_positions_in_mm():
    s, n = _session()
    cells = [(1, 2), (1, 1), (1, 0), (2, 0), (1, 0), (0, 0), (1, 0), (1, 1)]
    assert s.route["square"].tolist() == [idx(c) for c in cells]
    assert s.passes["choice"].tolist() == ["right", "straight", "right"]
    assert s.fps == pytest.approx(FPS)
    assert s.affine.mm_per_square == pytest.approx((MM_PER_SQUARE, MM_PER_SQUARE), rel=1e-5)
    assert s.affine.max_residual < 1e-3 and s.affine.exact_frac == 1.0
    assert s.head_x.size == n and s.frame_square.size == n
    assert s.head_x.min() == pytest.approx(0.2, abs=1e-5)  # head in maze units, not clipped
    assert (s.frame_square >= 0).all() and s.maze.n_cells == 23
    assert s.built.visits["frac_travel"].eq(1.0).all()  # movement state was passed on
    assert s.passes["light_in"].notna().all()
    assert s.params == RouteParams()


def test_analyse_session_settings_and_optional_datasets():
    pts = [centre((1, 1)), centre((1, 0)), (0.7, 0.5), centre((1, 0)), centre((2, 0))]
    x, y = path(pts, frames_per_unit=10, hold=5)
    kin = kinematics(x, y)
    assert len(M.analyse_session(kin).peeks) == 1
    assert len(M.analyse_session(kin, params=RouteParams(peek_depth=0.2)).peeks) == 0
    assert M.analyse_session(kin, fps=60.0).fps == 60.0
    for k in ("light_on", "bad_behav", "move_state", "hd_deg"):
        del kin[k]
    s = M.analyse_session(kin, maze=MAZE)
    assert list(s.measures.index) == ["all", "third1", "third2", "third3"]
    assert s.passes["light_in"].isna().all() and s.passes["head_sweep_deg"].isna().all()
    del kin["x_head_mm"]
    with pytest.raises(KeyError):
        M.analyse_session(kin)
