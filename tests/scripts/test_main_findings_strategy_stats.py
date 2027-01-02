"""Tests of scripts/main_findings/strategy_stats.py: walks, choice model, retracing, search."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import strategy_stats as ss  # noqa: E402

from hm2p.maze.topology import build_rose_maze  # noqa: E402

MAZE = build_rose_maze()
G = ss.graph(MAZE)
IDX = MAZE.cell_to_idx
JUNCTION = np.array([c in set(MAZE.junctions) for c in MAZE.cell_list])


def path(*cells):
    """Squares along the shortest way through ``cells``."""
    out = [cells[0]]
    for a, b in zip(cells, cells[1:], strict=False):
        out += MAZE.path(a, b)[1:]
    return np.array([IDX[c] for c in out])


def start(n):
    return np.arange(n) == 0


@pytest.mark.parametrize(
    "prev, cur, nxt, expected",
    [
        ((1, 1), (1, 0), (0, 0), ("corner from stem", "side")),
        ((5, 3), (5, 4), (6, 4), ("corner from stem", "side")),
        ((0, 0), (1, 0), (2, 0), ("corner from bar", "straight")),
        ((0, 0), (1, 0), (1, 1), ("corner from bar", "stem")),
        ((0, 0), (1, 0), (0, 0), ("corner from bar", "back")),
        ((1, 1), (1, 2), (2, 2), ("side from bar", "stem")),
        ((2, 2), (3, 2), (3, 3), ("centre from bar", "stem")),
        ((1, 0), (0, 0), (1, 0), ("dead end", "back")),
        ((1, 2), (1, 1), (1, 0), ("corridor corner-side from side", "on")),
    ],
)
def test_step_class(prev, cur, nxt, expected):
    assert ss.step_class(MAZE, IDX[prev], IDX[cur], IDX[nxt]) == expected


def test_kind_of():
    assert ss._kind_of(MAZE, (1, 0)) == "corner"
    assert ss._kind_of(MAZE, (3, 4)) == "dead_end"


def test_classes_are_the_same_on_both_sides():
    for (p, c), v in G.cls.items():
        mirror = [IDX[(6 - MAZE.cell_list[k][0], MAZE.cell_list[k][1])] for k in (p, c)]
        assert sorted(G.cls[tuple(mirror)]) == sorted(v)


def test_steps_leave_out_breaks():
    sq = path((0, 0), (1, 2))
    s = ss.steps(sq, start(len(sq)))
    assert len(s) == len(sq) - 2
    broken = start(len(sq))
    broken[2] = True
    assert len(ss.steps(sq, broken)) == len(sq) - 4


def test_class_rates_and_walk_table():
    sq = path((0, 0), (2, 0), (0, 0), (2, 0), (1, 2))
    r = ss.class_rates(G, ss.steps(sq, start(len(sq))))
    assert r["corner from bar", "straight"] == pytest.approx(3.5 / 5.5)
    for v in ss.walk_table(G, r).values():
        assert v.sum() == pytest.approx(1)
    t = ss.walk_table(G, r)[IDX[(1, 1)], IDX[(1, 0)]]
    left, right = (G.nb[IDX[(1, 0)]].index(IDX[c]) for c in ((0, 0), (2, 0)))
    assert t[left] == t[right]


def test_own_table_follows_the_recording():
    sq = path(*[(0, 0), (1, 2)] * 20)
    s = ss.steps(sq, start(len(sq)))
    prior = {k: np.full(len(v), 1 / len(v)) for k, v in G.cls.items()}
    own = ss.own_table(G, s, prior)
    assert own[IDX[(1, 1)], IDX[(1, 0)]][G.nb[IDX[(1, 0)]].index(IDX[(0, 0)])] > 0.85
    assert sum(own[IDX[(1, 1)], IDX[(1, 0)]]) == pytest.approx(1)


def test_simulate_keeps_to_the_graph_and_to_the_stretches():
    sq = np.concatenate([path((0, 0), (6, 4)), path((3, 4), (1, 0))])
    st = start(len(sq))
    cut = len(path((0, 0), (6, 4)))
    st[cut] = True
    table = {k: np.full(len(v), 1 / len(v)) for k, v in G.cls.items()}
    w = ss.simulate(G, table, sq, st, np.random.default_rng(0))
    for a in (0, cut):
        assert w[a : a + 2].tolist() == sq[a : a + 2].tolist()
    for i in range(1, len(w)):
        assert i == cut or w[i] in G.nb[w[i - 1]]


def test_log_softmax():
    u = np.array([[0.0, 0.0, 5.0]])
    p = np.exp(ss.log_softmax(u))
    assert p.sum() == pytest.approx(1)
    np.testing.assert_allclose(p[0, 2] / p[0, 0], np.exp(5))


def test_fit_logit_finds_the_weights():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6000, 3, 2))
    w = np.array([0.8, -0.5])
    p = np.exp(ss.log_softmax(x @ w))
    chosen = (rng.random(6000)[:, None] > p.cumsum(1)).sum(1)
    fit = ss.fit_logit(x, chosen, np.zeros((6000, 3)), 1e-6)
    np.testing.assert_allclose(fit, w, atol=0.08)
    small = ss.fit_logit(x, chosen, np.zeros((6000, 3)), 1e6)
    assert np.abs(small).max() < 0.01
    assert ss.log2_taken(x, chosen, np.zeros((6000, 3)), fit).mean() > -np.log2(3)
    assert ss.fit_logit(x[:0], chosen[:0], np.zeros((0, 3)), 1.0).tolist() == [0, 0]


def test_retrace_events_follow_the_way_back():
    # from the centre up to a dead end and all the way back, then on to the other side
    sq = path((3, 2), (0, 0), (5, 2))
    ev = ss.retrace_events(sq, start(len(sq)), JUNCTION)
    assert [e["depth"] for e in ev] == [1, 2]
    assert all(e["out"] == e["came_by"] for e in ev)
    assert [MAZE.cell_list[e["cur"]] for e in ev] == [(1, 0), (1, 2)]
    # on to the other dead end of the corner: the first junction is not retraced
    sq = path((3, 2), (0, 0), (2, 0))
    ev = ss.retrace_events(sq, start(len(sq)), JUNCTION)
    assert len(ev) == 1 and ev[0]["out"] != ev[0]["came_by"]


def test_retrace_events_stop_at_a_break():
    sq = path((3, 2), (0, 0), (5, 2))
    st = start(len(sq))
    st[int(np.flatnonzero(sq == IDX[(0, 0)])[0]) + 2] = True
    assert ss.retrace_events(sq, st, JUNCTION) == []


def test_expected_share_leaves_the_choice_itself_out():
    e = ss.expected_share([1] * 5, [2] * 5, [7, 7, 7, 8, 8], [7] * 5)
    np.testing.assert_allclose(e, [0.5, 0.5, 0.5, 0.75, 0.75])
    assert np.isnan(ss.expected_share([1] * 3, [2] * 3, [7, 7, 8], [7] * 3)).all()


def test_dead_end_sequence_and_lags():
    sq = path((0, 0), (2, 0), (0, 0), (2, 0))
    seq, at = ss.dead_end_sequence(sq, start(len(sq)), G.dead)
    assert seq.tolist() == [IDX[(0, 0)], IDX[(2, 0)]] * 2
    assert sq[at].tolist() == seq.tolist()
    np.testing.assert_allclose(ss.return_by_lag(seq, 2), [0, 1])
    assert np.isnan(ss.return_by_lag(seq, 5)[-1])


def test_distinct_in_window():
    assert ss.distinct_in_window([1, 2, 1, 2], 2) == 2
    assert ss.distinct_in_window([1, 1, 2], 2) == 1.5
    assert np.isnan(ss.distinct_in_window([1], 2))


def test_moves_to_cover():
    assert ss.moves_to_cover([5, 1, 5, 2, 1], [1, 2]) == 3
    assert np.isnan(ss.moves_to_cover([5, 1], [1, 2]))


def test_repeated_triplets():
    assert ss.repeated_triplets([1, 2, 3, 1, 2, 3]) == pytest.approx(1 / 4)
    assert np.isnan(ss.repeated_triplets([1, 2]))


def test_excursions_and_their_ways():
    base = IDX[(3, 2)]
    sq = path((3, 2), (0, 0), (3, 2), (3, 4))
    trips = ss.excursions(sq, start(len(sq)), base)
    assert len(trips) == 1  # the second one is not finished
    t = np.arange(len(sq), dtype=float)
    r = ss.out_and_back(sq, t, t + 1, *trips[0], G.dist[:, base])
    assert r["far"] == 5 and r["moves"] == 10
    assert r["out_moves"] == 5 and r["back_moves"] == 5
    assert r["out_s"] == 4 and r["back_s"] == 4


def test_excursion_cut_by_a_break_is_left_out():
    sq = path((3, 2), (0, 0), (3, 2))
    st = start(len(sq))
    st[4] = True
    assert ss.excursions(sq, st, IDX[(3, 2)]) == []


def test_rank_within():
    r = ss.rank_within([1, 2, 3, 10, 20, np.nan], [0, 0, 0, 1, 1, 1])
    np.testing.assert_allclose(r[:5], [-0.5, 0, 0.5, -0.5, 0.5])
    assert np.isnan(r[5])


def test_spearman():
    assert ss.spearman([1, 2, 3, 4, 5, np.nan], [2, 4, 6, 8, 10, 0]) == pytest.approx(1)
    assert np.isnan(ss.spearman([1, 1, 1, 1, 1], [1, 2, 3, 4, 5]))
    assert np.isnan(ss.spearman([1, 2], [1, 2]))
