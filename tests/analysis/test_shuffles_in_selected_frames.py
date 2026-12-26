"""Tests of the stage 6 shuffles, place grid and signal choice (synthetic arrays)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.analysis import egocentric as ego
from hm2p.analysis import significance as sig
from hm2p.analysis.activity import split_conditions
from hm2p.analysis.comparison import rate_map_correlation
from hm2p.analysis.run import AnalysisParams, analyze_cell, signals_to_analyse
from hm2p.analysis.tuning import (
    _circular_smooth_1d,
    _smooth_rate_map,
    compute_hd_tuning_curve,
    compute_place_rate_map,
    hd_bin_index,
    mean_vector_length,
    place_bin_edges,
    place_bin_index,
    spatial_information,
)


def _smooth_walk(rng: np.random.Generator, n: int, step: float) -> np.ndarray:
    return np.cumsum(rng.normal(0, step, n))


def _bouts(rng: np.random.Generator, n: int, length: int = 40) -> np.ndarray:
    """Alternating blocks of False and True."""
    return np.repeat(rng.random(n // length + 1) < 0.5, length)[:n]


class TestShiftOffsets:
    def test_distinct_and_at_least_the_shortest_shift(self) -> None:
        off = sig.shift_offsets(2000, 500, np.random.default_rng(0))
        assert len(np.unique(off)) == 500
        assert off.min() >= sig.MIN_SHIFT_FRAMES and off.max() < 2000 - sig.MIN_SHIFT_FRAMES

    def test_all_possible_shifts_when_there_are_fewer(self) -> None:
        off = sig.shift_offsets(40, 500, np.random.default_rng(0))
        np.testing.assert_array_equal(off, np.arange(10, 30))

    @pytest.mark.parametrize(("n", "expected"), [(0, []), (1, []), (3, [1, 2])])
    def test_very_short_series(self, n: int, expected: list[int]) -> None:
        assert sig.shift_offsets(n, 10, np.random.default_rng(0)).tolist() == expected


@settings(max_examples=30, deadline=None)
@given(st.integers(2, 60), st.integers(1, 6), st.integers(0, 2**31))
def test_shifted_bin_sums_equal_rolled_sums(n: int, n_bins: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    signal, bins = rng.normal(size=n), rng.integers(0, n_bins, n)
    offsets = np.arange(n)
    got = sig.shifted_bin_sums(signal, bins, n_bins, offsets)
    want = [np.bincount(bins, np.roll(signal, k), minlength=n_bins) for k in offsets]
    np.testing.assert_allclose(got, want, atol=1e-8)


def test_shifted_bin_sums_of_nothing() -> None:
    empty = sig.shifted_bin_sums(np.array([]), np.array([], dtype=int), 3, np.array([1, 2]))
    np.testing.assert_array_equal(empty, np.zeros((2, 3)))


def test_shuffle_p_value() -> None:
    null = np.array([0.1, 0.2, 0.3, 0.3 - 1e-13])
    assert sig.shuffle_p_value(0.3, null) == pytest.approx(3 / 5)
    assert np.isnan(sig.shuffle_p_value(np.nan, null))


def test_only_the_valid_frames_are_shifted() -> None:
    signal = np.arange(12.0)
    valid = np.tile([True, True, False], 4)
    seen: list[np.ndarray] = []

    def tuning_fn(shifted: np.ndarray) -> float:
        seen.append(shifted.copy())
        return 0.0

    sig.circular_shift_significance(signal, tuning_fn, 1.0, n_shuffles=3, valid=valid)
    for shifted in seen:
        np.testing.assert_array_equal(shifted[~valid], signal[~valid])
        assert sorted(shifted[valid]) == sorted(signal[valid])
        assert not np.array_equal(shifted, signal)


class TestVectorisedStatistics:
    """The all-shifts-at-once versions against the one-curve functions."""

    def test_mean_vector_lengths_and_smoothing(self) -> None:
        rng = np.random.default_rng(1)
        curves = rng.normal(0.2, 1, (5, 12))
        curves[:, 3] = np.nan
        curves[4] = -1.0
        centres = np.arange(12) * 30.0 + 15.0
        smooth = _circular_smooth_1d(curves, 20.0, 30.0)
        for k in range(5):
            np.testing.assert_allclose(smooth[k], _circular_smooth_1d(curves[k], 20.0, 30.0))
        want = [mean_vector_length(c, centres) for c in curves]
        np.testing.assert_allclose(sig._mean_vector_lengths(curves, centres), want)

    def test_spatial_informations_and_smoothing(self) -> None:
        rng = np.random.default_rng(2)
        maps = rng.random((4, 5, 6))
        maps[:, 1, 2] = np.nan
        maps[3] = 0.0
        occupancy = rng.random((5, 6))
        occupancy[0, 0] = 0.0
        smooth = _smooth_rate_map(maps, 1.0)
        for k in range(4):
            np.testing.assert_allclose(smooth[k], _smooth_rate_map(maps[k], 1.0))
        want = [spatial_information(m, occupancy) for m in maps]
        np.testing.assert_allclose(sig._spatial_informations(maps, occupancy), want)
        assert sig._spatial_informations(np.zeros((0, 5, 6)), occupancy).size == 0
        np.testing.assert_array_equal(sig._spatial_informations(maps * np.nan, occupancy), 0)

    def test_hd_null_is_that_of_the_generic_test(self) -> None:
        rng = np.random.default_rng(3)
        n = 900
        hd, mask = _smooth_walk(rng, n, 12.0), _bouts(rng, n)
        hd[50:60] = np.nan
        signal = rng.random(n)

        def tuning_fn(s: np.ndarray) -> float:
            return mean_vector_length(*compute_hd_tuning_curve(s, hd, mask))

        fast = sig.hd_tuning_significance(
            signal, hd, mask, n_shuffles=50, rng=np.random.default_rng(4)
        )
        slow = sig.circular_shift_significance(
            signal,
            tuning_fn,
            tuning_fn(signal),
            n_shuffles=50,
            rng=np.random.default_rng(4),
            valid=mask & np.isfinite(hd),
        )
        np.testing.assert_allclose(fast["shuffle_distribution"], slow["shuffle_distribution"])
        assert fast["p_value"] == slow["p_value"]

    def test_place_null_is_that_of_the_generic_test(self) -> None:
        rng = np.random.default_rng(5)
        n = 900
        x, y = (np.abs(_smooth_walk(rng, n, 1.0) % 40 - 20) for _ in range(2))
        x[10:15] = np.nan
        mask, signal = _bouts(rng, n), rng.random(n)

        def tuning_fn(s: np.ndarray) -> float:
            rate, occ, _, _ = compute_place_rate_map(s, x, y, mask)
            return spatial_information(rate, occ)

        fast = sig.place_tuning_significance(
            signal, x, y, mask, n_shuffles=50, rng=np.random.default_rng(6)
        )
        slow = sig.circular_shift_significance(
            signal,
            tuning_fn,
            tuning_fn(signal),
            n_shuffles=50,
            rng=np.random.default_rng(6),
            valid=mask & np.isfinite(x),
        )
        np.testing.assert_allclose(fast["shuffle_distribution"], slow["shuffle_distribution"])


def _p_values(tuned: bool, n_cells: int = 200, n: int = 3000) -> np.ndarray:
    """p values of cells that are four times as active in the selected frames."""
    rng = np.random.default_rng(7)
    p = np.empty(n_cells)
    for i in range(n_cells):
        hd, mask = _smooth_walk(rng, n, 15.0), _bouts(rng, n)
        rate = np.where(mask, 0.04, 0.01)
        if tuned:
            rate = rate * 3 * (np.cos(np.deg2rad(hd)) > 0.5)
        signal = (rng.random(n) < rate).astype(float)
        p[i] = sig.hd_tuning_significance(signal, hd, mask, n_shuffles=199, rng=rng)["p_value"]
    return p


def test_false_positive_rate_with_a_partial_mask() -> None:
    share = np.mean(_p_values(tuned=False) <= 0.05)
    # 99.9 % range of a binomial share of 200 at 5 % is about 1 to 11 %.
    assert 0.01 <= share <= 0.11


def test_tuned_cells_pass_with_a_partial_mask() -> None:
    assert np.mean(_p_values(tuned=True, n_cells=20) <= 0.05) > 0.8


class TestPlaceGrid:
    def test_edges_cover_the_selected_frames(self) -> None:
        x, y = np.array([0.0, 9.0, 50.0, np.nan]), np.array([1.0, 1.0, 1.0, 1.0])
        ex, ey = place_bin_edges(x, y, np.array([True, True, False, True]), 2.5)
        assert ex[0] == 0.0 and 9.0 <= ex[-1] < 14.0
        assert len(ey) >= 2 and ey[0] == 1.0

    def test_no_positions(self) -> None:
        ex, ey = place_bin_edges(np.full(3, np.nan), np.zeros(3), np.ones(3, bool))
        assert ex.tolist() == [0.0, 1.0] and ey.tolist() == [0.0, 1.0]

    def test_bin_index_is_row_major_and_clipped(self) -> None:
        edges = (np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]))
        idx = place_bin_index(np.array([0.5, 1.5, 9.0]), np.array([0.5, 1.5, -1.0]), edges)
        assert idx.tolist() == [0, 3, 1]

    def test_maps_of_two_conditions_share_the_grid(self) -> None:
        rng = np.random.default_rng(8)
        x, y, s = rng.random(500) * 30, rng.random(500) * 20, rng.random(500)
        first = np.arange(500) < 250
        x[~first] *= 0.5
        edges = place_bin_edges(x, y, np.ones(500, bool))
        a = compute_place_rate_map(s, x, y, first, bin_edges=edges)[0]
        b = compute_place_rate_map(s, x, y, ~first, bin_edges=edges)[0]
        assert a.shape == b.shape
        none = compute_place_rate_map(s, x, y, np.zeros(500, bool), bin_edges=edges)[0]
        assert none.shape == a.shape and np.isnan(none).all()

    def test_correlation_refuses_different_grids(self) -> None:
        with pytest.raises(ValueError, match="different grids"):
            rate_map_correlation(np.zeros((3, 4)), np.zeros((4, 3)))


def test_hd_bin_index_wraps() -> None:
    assert hd_bin_index(np.array([0.0, 359.9, 360.0, -1.0]), 36).tolist() == [0, 35, 0, 35]


def test_frames_without_speed_are_in_no_condition() -> None:
    speed = np.array([0.0, 5.0, np.nan])
    masks = split_conditions(speed, np.ones(3, bool), np.ones(3, bool), 2.5)
    assert masks["stationary_light"].tolist() == [True, False, False]
    assert masks["moving_light"].tolist() == [False, True, False]


class TestSignalsToAnalyse:
    def test_empty_deconvolution_and_sd_events_are_left_out(self) -> None:
        zeros, ones = np.zeros((2, 5)), np.ones((2, 5))
        extra = {"deconv_norm": np.full((2, 5), np.nan), "event_masks_sd": ones, "spikes": ones}
        assert signals_to_analyse(zeros, ones > 0, extra) == ["dff", "events", "spikes"]

    def test_filled_deconvolution_is_used(self) -> None:
        ones = np.ones((2, 5))
        assert signals_to_analyse(ones, None, {"deconv_norm": ones}) == [
            "dff",
            "deconv",
            "deconv_norm",
        ]
        assert signals_to_analyse(None, None, {}) == ["dff"]


def test_analyze_cell_compares_place_maps_on_one_grid_smoothed_in_cm() -> None:
    rng = np.random.default_rng(9)
    n = 2400
    light = np.arange(n) % 800 < 400
    x, y = rng.random(n) * 30, rng.random(n) * 20
    x[~light] *= 0.6  # a smaller area in the dark
    dff = rng.random((1, n))
    params = AnalysisParams(n_shuffles=5)
    cell = analyze_cell(
        roi_idx=0,
        dff=dff,
        deconv=None,
        event_masks=None,
        hd_deg=_smooth_walk(rng, n, 10.0),
        x_cm=x,
        y_cm=y,
        speed=np.full(n, 5.0),
        light_on=light,
        active_mask=np.ones(n, bool),
        fps=9.8,
        params=params,
    )
    assert cell.place_light["rate_map"].shape == cell.place_dark["rate_map"].shape
    assert np.isfinite(cell.place_comparison["correlation"])
    want = compute_place_rate_map(
        dff[0], x, y, np.ones(n, bool), smoothing_sigma=3.0 / 2.5, fps=9.8
    )[0]
    np.testing.assert_allclose(cell.place_all["rate_map"], want)


class TestEgocentricShifts:
    def test_stack_rolls_only_the_valid_frames(self) -> None:
        s = np.array([1.0, np.nan, 2.0, 3.0])
        valid = np.isfinite(s)
        stack = ego._shifted_stack(s, np.array([1]), valid)
        np.testing.assert_array_equal(stack[:, 0], [1, 0, 2, 3])
        np.testing.assert_array_equal(stack[:, 1], [3, 0, 1, 2])

    def test_no_valid_frame(self) -> None:
        stack = ego._shifted_stack(np.ones(3), np.array([1]), np.zeros(3, bool))
        np.testing.assert_array_equal(stack, np.zeros((3, 2)))

    def test_false_positive_rate_with_a_partial_mask(self) -> None:
        rng = np.random.default_rng(10)
        p = []
        for _ in range(100):
            n = 1500
            angle, mask = _smooth_walk(rng, n, 15.0), _bouts(rng, n)
            signal = (rng.random(n) < np.where(mask, 0.08, 0.02)).astype(float)
            p.append(
                ego.angle_tuning_significance(signal, angle, mask, n_shuffles=99, rng=rng)["p"]
            )
        assert np.mean(np.array(p) <= 0.05) <= 0.14
