"""Tests of scripts/main_findings/exposure_stats.py on small synthetic routes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hm2p.maze.route_measures import choice_entropy_bits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import exposure_stats as es  # noqa: E402

# a line of five squares, 0 - 1 - 2 - 3 - 4, with dead ends at both ends
DEAD = np.array([True, False, False, False, True])
DIST = np.abs(np.subtract.outer(np.arange(5), np.arange(5)))


def route(square, t_in, t_out, start=None):
    start = [i == 0 for i in range(len(square))] if start is None else start
    return pd.DataFrame({"square": square, "t_in": t_in, "t_out": t_out, "start": start})


def test_window_route_cuts_stays_and_counts_route_minutes():
    r = route([0, 1, 2, 3], [0.0, 60.0, 120.0, 300.0], [60.0, 120.0, 180.0, 360.0])
    r.loc[3, "start"] = True  # two minutes without position before the last stay
    w = es.window_route(r, 90.0, 330.0)
    assert w["square"].tolist() == [1, 2, 3]
    assert w["t_in"].tolist() == [90.0, 120.0, 300.0]
    assert w["t_out"].tolist() == [120.0, 180.0, 330.0]
    assert w["entered"].tolist() == [False, True, True]
    assert w["start"].tolist() == [True, False, True]
    # the gap between 180 and 300 s is not route time
    np.testing.assert_allclose(w["entry_min"], [0.0, 0.5, 1.5])


def test_window_route_without_a_stay_in_the_window():
    w = es.window_route(route([0, 1], [0.0, 10.0], [10.0, 20.0]), 50.0, 60.0)
    assert len(w) == 0 and "entry_min" in w


def test_time_to_coverage_is_the_first_entry_of_the_nth_square():
    square = [0, 1, 0, 2, 1, 3]
    minutes = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert es.time_to_coverage(square, minutes, 3, 6.0) == (3.0, False)
    assert es.time_to_coverage(square, minutes, 4, 6.0) == (5.0, False)


def test_time_to_coverage_is_censored_when_not_reached():
    assert es.time_to_coverage([0, 1, 0, 1], [0.0, 1.0, 2.0, 3.0], 3, 4.5) == (4.5, True)


def test_censored_change():
    assert es.censored_change(2.0, 5.0, False, False) == 1.0
    assert es.censored_change(5.0, 2.0, False, False) == -1.0
    assert es.censored_change(3.0, 10.0, False, True) == 1.0  # at least 10 against 3
    assert es.censored_change(10.0, 3.0, True, False) == -1.0
    assert np.isnan(es.censored_change(8.0, 5.0, False, True))  # more than 5: either way
    assert np.isnan(es.censored_change(5.0, 6.0, True, True))


def test_dead_end_returns_within_and_after_the_limit():
    # dead end 0 is left at 10 s and entered again at 30 s, left at 40 s and entered at 140 s
    square = [0, 1, 0, 1, 2, 1, 0, 1]
    t_in = [0.0, 10.0, 30.0, 40.0, 60.0, 80.0, 140.0, 150.0]
    t_out = [10.0, 30.0, 40.0, 60.0, 80.0, 140.0, 150.0, 400.0]
    start = [True] + [False] * 7
    assert es.dead_end_returns(square, t_in, t_out, start, DEAD, 60.0) == (3, 1)
    assert es.dead_end_returns(square, t_in, t_out, start, DEAD, 120.0) == (3, 2)


def test_dead_end_returns_counts_a_return_past_another_dead_end():
    square = [0, 1, 2, 3, 4, 3, 2, 1, 0]
    t_in = np.arange(9) * 5.0
    start = [True] + [False] * 8
    # 0 is entered again 30 s after it was left; 4 and the last 0 are followed by too little
    assert es.dead_end_returns(square, t_in, t_in + 5.0, start, DEAD, 60.0) == (1, 1)


def test_dead_end_returns_leaves_out_entries_that_could_not_be_followed():
    square = [0, 1, 0, 1]
    t_in = [0.0, 10.0, 200.0, 210.0]
    t_out = [10.0, 30.0, 210.0, 220.0]
    # a break 20 s after the first entry, and the route ends 10 s after the second
    assert es.dead_end_returns(square, t_in, t_out, [True, False, True, False], DEAD, 60.0) == (
        0,
        0,
    )
    # the same first entry with 60 s of route after it and no return
    t_out[1] = 70.0
    assert es.dead_end_returns(square, t_in, t_out, [True, False, True, False], DEAD, 60.0) == (
        1,
        0,
    )


def test_dead_end_pairs_direct_and_with_a_reversal():
    start = [True] + [False] * 6
    assert es.dead_end_pairs([0, 1, 2, 3, 4], start[:5], DEAD, DIST) == (1, 4, 4, 0)
    # turns round at square 2, goes back to 1, then on to 4: 6 moves for a path of 4
    assert es.dead_end_pairs([0, 1, 2, 1, 2, 3, 4], start, DEAD, DIST) == (1, 4, 6, 0)


def test_dead_end_pairs_counts_repeats_and_stops_at_a_break():
    # 0, out and back to 0 (a repeat), then to 4: one pair, measured from the second visit to 0
    square = [0, 1, 0, 1, 2, 3, 4]
    assert es.dead_end_pairs(square, [True] + [False] * 6, DEAD, DIST) == (1, 4, 4, 1)
    # a break after the repeat: no pair
    start = [True, False, False, False, True, False, False]
    assert es.dead_end_pairs(square, start, DEAD, DIST) == (0, 0, 0, 1)
    # a break before the second visit to 0: neither a repeat nor a pair from the first visit
    start = [True, False, True, False, False, False, False]
    assert es.dead_end_pairs(square, start, DEAD, DIST) == (1, 4, 4, 0)


def test_conditional_entropy_agrees_with_the_package():
    rng = np.random.default_rng(0)
    passes = pd.DataFrame(
        {
            "junction": rng.integers(0, 3, 300),
            "arm_in": rng.integers(0, 3, 300),
            "arm_out": rng.integers(0, 3, 300),
        }
    )
    got = es.conditional_entropy_bits(
        passes["junction"] * 10 + passes["arm_in"], passes["arm_out"]
    )
    assert got == pytest.approx(choice_entropy_bits(passes))


def test_conditional_entropy_of_a_fixed_and_of_an_even_choice():
    context = np.repeat([0, 1], 300)
    assert es.conditional_entropy_bits(context, context) == 0.0
    even = np.tile([0, 1, 2], 200)
    assert es.conditional_entropy_bits(context, even) == pytest.approx(np.log2(3), abs=0.01)
    assert np.isnan(es.conditional_entropy_bits([], []))


def test_equalised_entropy_with_every_observation_is_the_plain_estimate():
    rng = np.random.default_rng(1)
    context, outcome = rng.integers(0, 4, 120), rng.integers(0, 3, 120)
    data, _ = es.equalised_entropy(context, outcome, 120, n_draws=3)
    assert data == pytest.approx(es.conditional_entropy_bits(context, outcome))


def test_equalised_entropy_compares_unequal_numbers_at_the_same_number():
    # the same stereotyped choice (one arm in 80 %) seen 60 and 600 times
    rng = np.random.default_rng(2)
    few_c, many_c = rng.integers(0, 7, 60), rng.integers(0, 7, 600)
    few_o, many_o = rng.choice(3, 60, p=[0.8, 0.1, 0.1]), rng.choice(3, 600, p=[0.8, 0.1, 0.1])
    few, walk_few = es.equalised_entropy(few_c, few_o, 60, n_draws=50)
    many, walk_many = es.equalised_entropy(many_c, many_o, 60, n_draws=50)
    assert many == pytest.approx(few, abs=0.15)
    assert walk_few == pytest.approx(walk_many, abs=0.05)
    assert walk_many > many + 0.4  # the walk takes every arm equally often
    assert walk_many == pytest.approx(np.log2(3), abs=0.1)


def test_equalised_entropy_with_too_few_observations():
    assert np.isnan(es.equalised_entropy([0, 0, 1], [0, 1, 2], 10)).all()
