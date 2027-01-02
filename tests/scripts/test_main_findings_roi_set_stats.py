"""Tests of scripts/main_findings/roi_set_stats.py on small synthetic arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import roi_set_stats as rs  # noqa: E402

SOMA, DEND, LIKE = rs.KINDS


def test_rank_puts_somata_first_then_dendrites_then_rejected_rois():
    rank = rs.rank_rois(
        [LIKE, DEND, SOMA, DEND, SOMA],
        p_soma=[0.1, 0.1, 0.85, 0.1, 0.99],
        snr=[50.0, 5.0, 3.0, 9.0, np.nan],
    )
    # the soma with the higher probability, then the dendrite with the clearer transients
    assert np.argsort(rank).tolist() == [4, 2, 3, 1, 0]


def test_rank_puts_missing_values_last_in_their_kind_and_keeps_ties_in_order():
    rank = rs.rank_rois([DEND] * 4, [0.0] * 4, [np.nan, 4.0, 4.0, 8.0])
    assert np.argsort(rank).tolist() == [3, 1, 2, 0]
    with pytest.raises(ValueError, match="control"):
        rs.rank_rois(["control"], [0.0], [1.0])


def test_pixel_overlap_is_the_share_of_the_smaller_roi():
    got = rs.pixel_overlap([np.arange(10), np.arange(8, 12), np.arange(50, 60), np.zeros(0)])
    assert got[0, 1] == got[1, 0] == pytest.approx(0.5)  # 2 of the 4 pixels of the smaller
    assert got[0, 2] == 0 and got[0, 3] == 0


def test_may_be_one_cell_needs_one_criterion():
    share = [0.5, 0.49, 0.9, 0.9, 0.0, 0.0, np.nan]
    n_joint = [3, 30, 2, 30, 0, 0, 0]
    p = [0.0009, 0.0009, 0.0009, 0.01, np.nan, np.nan, np.nan]
    corr = [0.0, 0.69, 0.0, np.nan, 0.7, 0.0, np.nan]
    overlap = [0.0, 0.49, 0.0, 0.0, 0.0, 0.5, 0.0]
    got = rs.may_be_one_cell(share, n_joint, p, corr, overlap)
    assert got.tolist() == [
        True,  # transients together
        False,  # every value just below its limit
        False,  # too few together
        False,  # no more than by chance
        False,  # traces alike, which is not a criterion
        True,  # outlines overlap
        False,  # nothing measured
    ]
    assert rs.may_be_one_cell(share, n_joint, p, corr, overlap, min_share=0.4)[1]
    assert rs.may_be_one_cell(share, n_joint, p, corr, overlap, min_corr=0.7)[4]


def test_two_somata_are_linked_only_when_their_outlines_overlap():
    got = rs.links([True, True, True, False], [True, True, False, True], [0.25, 0.24, 0.0, 0.3])
    assert got.tolist() == [True, False, True, False]


def test_soma_stays_and_its_dendrites_and_processes_go():
    # 0 soma, 1 and 2 dendrites, 3 rejected ROI linked to dendrite 2 only, 4 a dendrite alone
    stays = rs.one_per_cell([0, 1, 2, 4, 3], a=[0, 2, 3], b=[1, 0, 2])
    assert stays.tolist() == [0, 0, 0, 0, 4]


def test_without_a_soma_one_dendrite_stays():
    # 0 and 1 are dendrites of one cell, 2 a rejected ROI of it
    assert rs.one_per_cell([1, 0, 2], a=[0, 0], b=[1, 2]).tolist() == [1, 1, 1]
    assert rs.one_per_cell([0, 1, 2], [], []).tolist() == [0, 1, 2]


@given(st.integers(1, 12), st.data())
def test_one_per_cell_leaves_one_roi_of_every_group(n: int, data) -> None:
    rank = np.array(data.draw(st.permutations(range(n))))
    pair = st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)).filter(lambda q: q[0] != q[1])
    links = data.draw(st.lists(pair, max_size=20)) if n > 1 else []
    a, b = [q[0] for q in links], [q[1] for q in links]
    got = rs.one_per_cell(rank, a, b)
    stays = got == np.arange(n)
    assert not any(stays[x] and stays[y] for x, y in links)  # no cell is left twice
    assert stays[got].all()  # every ROI leads to one that stays, so no cell is lost
    assert (rank[got] <= rank).all()
    linked = np.zeros(n, dtype=bool)
    linked[a], linked[b] = True, True
    assert stays[~linked].all()


def test_matched_share():
    assert rs.matched_share(["a", "b", "c", "d"], ["a", "x"], ["b", "a"]) == pytest.approx(0.5)
    assert np.isnan(rs.matched_share([], [], []))
