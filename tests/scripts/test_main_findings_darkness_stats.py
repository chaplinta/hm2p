"""Tests of scripts/main_findings/darkness_stats.py on small synthetic arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import darkness_stats as ds  # noqa: E402

from hm2p.maze.route_measures import choice_entropy_bits  # noqa: E402
from hm2p.maze.topology import build_rose_maze  # noqa: E402


def test_straight_axis_of_the_maze():
    maze = build_rose_maze()
    axis = ds.straight_axis(maze.cell_list, maze.adj)
    by_cell = dict(zip(maze.cell_list, axis.tolist(), strict=True))
    assert by_cell[(2, 2)] == 0 and by_cell[(4, 2)] == 0  # the two corridor squares along x
    assert all(by_cell[c] == 1 for c in ((1, 1), (5, 1), (1, 3), (5, 3), (3, 3)))
    assert by_cell[(0, 0)] == 0 and by_cell[(3, 4)] == 1  # dead ends open along x and along y
    assert all(by_cell[c] == -1 for c in maze.junctions)


def test_midline_distance_is_across_the_corridor():
    cells = [(2, 2), (1, 1), (1, 0)]
    axis = np.array([0, 1, -1])
    px = np.array([2.9, 1.5, 1.1, 1.2, 0.0])
    py = np.array([2.6, 1.9, 1.5, 0.3, 0.0])
    sq = np.array([0, 1, 1, 2, -1])
    d = ds.midline_distance(px, py, sq, cells, axis)
    # along x only y counts, along y only x; a junction and a frame without a square give NaN
    np.testing.assert_allclose(d[:3], [0.1, 0.0, 0.4])
    assert np.isnan(d[3:]).all()


def test_switch_bins_periods_and_bins():
    period, b = ds.switch_bins([5.0, 60.0, 69.9, 70.0, 119.9, 125.0, 185.0], [60.0, 120.0], 10, 6)
    assert period.tolist() == [-1, 0, 0, 0, 0, 1, 1]
    assert b.tolist() == [-1, 0, 0, 1, 5, 0, -1]  # 65 s after the last switch is past the bins


def test_switch_bins_without_a_switch():
    period, b = ds.switch_bins([1.0, 2.0], [], 10, 6)
    assert period.tolist() == [-1, -1] and b.tolist() == [-1, -1]


def test_group_mean_min_count_and_missing_values():
    mean, count = ds.group_mean([1.0, 3.0, np.nan, 5.0, 7.0], [0, 0, 0, 2, -1], 3, min_count=2)
    assert count.tolist() == [2, 0, 1]
    assert mean[0] == 2.0 and np.isnan(mean[1:]).all()


def test_flank_difference_removes_a_linear_drift():
    light = np.arange(10) % 2 == 1
    drift = 10.0 - 0.5 * np.arange(10)
    d, n = ds.flank_difference(drift + 2.0 * light, light)
    assert n == 8
    np.testing.assert_allclose(d, 2.0)
    # the plain difference of the means of the light and the dark periods keeps the drift
    assert (
        abs((drift + 2.0 * light)[light].mean() - (drift + 2.0 * light)[~light].mean() - 2) > 0.2
    )


def test_flank_difference_skips_periods_without_both_neighbours():
    light = np.array([False, True, False, True, False, True])
    v = np.array([1.0, 4.0, np.nan, 5.0, 1.0, 3.0])
    d, n = ds.flank_difference(v, light)
    # usable centres: period 4 (dark, 1 against 5 and 3). Periods 1 to 3 touch the missing one.
    assert n == 1
    np.testing.assert_allclose(d, 3.0)
    for values, lights in (([1.0, 2.0], [True, False]), ([1.0, 2.0, 3.0], [True, True, False])):
        d, n = ds.flank_difference(values, lights)  # too short; neighbour of the same light
        assert np.isnan(d) and n == 0


def test_with_other_floor_on_gaussian_values():
    rng = np.random.default_rng(1)
    signal = rng.normal(0, 5.0, 200_000)
    low, high = rng.normal(0, 1.0, 200_000), rng.normal(0, 3.0, 200_000)
    measured_low = np.abs(signal + low).mean()
    predicted = ds.with_other_floor(measured_low, np.abs(low).mean(), np.abs(high).mean())
    np.testing.assert_allclose(predicted, np.abs(signal + high).mean(), rtol=0.01)
    assert ds.with_other_floor(4.0, 1.0, 1.0) == 4.0
    assert ds.with_other_floor(1.0, 2.0, 3.0) == 3.0  # a floor above the value is all of it


def test_with_other_jitter_on_wrapped_noise():
    rng = np.random.default_rng(2)
    angle = rng.vonmises(0.3, 4.0, 200_000)
    low, high = rng.normal(0, 0.05, 200_000), rng.normal(0, 0.4, 200_000)

    def variance(x):
        return 1.0 - np.cos(x - 0.3).mean()

    predicted = ds.with_other_jitter(
        variance(angle + low), 1.0 - np.cos(low).mean(), 1.0 - np.cos(high).mean()
    )
    np.testing.assert_allclose(predicted, variance(angle + high), rtol=0.01)


def test_window_dispersion_uses_whole_windows_only():
    rng = np.random.default_rng(3)
    sd = 3.0
    angle = 40.0 + rng.normal(0, sd, 5000)
    angle[:1000] += np.repeat(rng.uniform(0, 360, 100), 10)  # windows about different directions
    use = np.ones(5000, dtype=bool)
    use[1005] = False  # one frame missing: that window does not count
    v, n = ds.window_dispersion(angle, use, 10)
    assert n == 499
    # for small angles 1 - R is half the variance in radians squared
    np.testing.assert_allclose(v, np.radians(sd) ** 2 / 2, rtol=0.15)
    none, n_none = ds.window_dispersion(angle, np.zeros(5000, dtype=bool), 10)
    assert np.isnan(none) and n_none == 0


def test_pooled_rates():
    v = np.array([[2.0, 1.0, 1.0, 2.0], [4.0, 1.0, 0.0, 2.0]])
    assert ds.pooled_rate(v[:, :2]) == 3.0
    assert ds.pooled_rate_difference(v) == 3.0 - 0.25


def test_choice_entropy_of_counts_matches_the_library():
    rng = np.random.default_rng(4)
    passes = pd.DataFrame(
        {
            "junction": rng.integers(0, 3, 300),
            "arm_in": rng.integers(0, 3, 300),
            "arm_out": rng.choice(3, 300, p=[0.6, 0.3, 0.1]),
        }
    )
    table = passes.value_counts().reset_index(name="n")
    context = (table.junction * 10 + table.arm_in).to_numpy()
    h = ds.choice_entropy_of_counts(table.n.to_numpy(), context)
    np.testing.assert_allclose(h, choice_entropy_bits(passes, min_passes=1))
    assert np.isnan(ds.choice_entropy_of_counts(table.n.to_numpy(), context, min_passes=301))
    assert np.isnan(ds.choice_entropy_of_counts(np.zeros(4), np.arange(4)))
