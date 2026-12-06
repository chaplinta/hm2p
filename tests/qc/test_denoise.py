"""Tests for the denoiser comparison measures (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.qc import denoise as dn


def _roi(ypix, xpix, lam=None) -> dict:
    ypix, xpix = np.asarray(ypix), np.asarray(xpix)
    return {
        "ypix": ypix,
        "xpix": xpix,
        "lam": np.ones(ypix.size) if lam is None else np.asarray(lam),
    }


def _transient(
    n: int, onsets: list[int], rise: int, decay: float, height: float = 1.0
) -> np.ndarray:
    """Trace with a linear rise over ``rise`` frames and an exponential decay."""
    kernel = np.concatenate(
        (np.linspace(0, height, rise + 1), height * np.exp(-np.arange(1, 40) / decay))
    )
    trace = np.zeros(n)
    for t in onsets:
        stop = min(n, t + kernel.size)
        trace[t:stop] += kernel[: stop - t]
    return trace


class TestMaskTraces:
    def test_weighted_mean(self) -> None:
        movie = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
        stat = [_roi([1, 1], [2, 3], lam=[1.0, 3.0]), _roi([4], [5])]
        got = dn.mask_traces(movie, stat, chunk=3)
        np.testing.assert_allclose(got[0], 0.25 * movie[:, 1, 2] + 0.75 * movie[:, 1, 3])
        np.testing.assert_allclose(got[1], movie[:, 4, 5])
        assert got.dtype == np.float32 and got.shape == (2, 4)

    def test_cropped_movie(self) -> None:
        full = np.random.default_rng(0).normal(size=(6, 10, 12)).astype(np.float32)
        crop = full[:, 2:9, 3:11]
        stat = [_roi([4, 5], [6, 6]), _roi([0, 2], [3, 3]), _roi([0], [0])]
        got = dn.mask_traces(crop, stat, y0=2, x0=3)
        np.testing.assert_allclose(got[0], full[:, [4, 5], [6, 6]].mean(axis=1), rtol=1e-6)
        # one pixel of the second mask lies above the crop: the other is used alone
        np.testing.assert_allclose(got[1], full[:, 2, 3], rtol=1e-6)
        assert np.isnan(got[2]).all()

    def test_zero_weights_and_no_rois(self) -> None:
        movie = np.ones((3, 4, 4), dtype=np.float32)
        assert np.isnan(dn.mask_traces(movie, [_roi([1], [1], lam=[0.0])])).all()
        assert dn.mask_traces(movie, []).shape == (0, 3)

    @given(st.integers(1, 7), st.integers(0, 10_000))
    @settings(max_examples=30, deadline=None)
    def test_chunking_does_not_change_the_result(self, chunk: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        movie = rng.normal(size=(9, 6, 6)).astype(np.float32)
        stat = [_roi(rng.integers(0, 6, 4), rng.integers(0, 6, 4), rng.uniform(0.1, 1, 4))]
        np.testing.assert_allclose(
            dn.mask_traces(movie, stat, chunk=chunk),
            dn.mask_traces(movie, stat, chunk=100),
            rtol=1e-5,
        )


class TestEvents:
    def test_onsets(self) -> None:
        mask = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool)
        np.testing.assert_array_equal(dn.event_onsets(mask), [0, 4, 6])
        np.testing.assert_array_equal(dn.event_onsets(~mask), [2, 5])
        assert dn.event_onsets(np.zeros(5, dtype=bool)).size == 0
        assert dn.event_onsets(np.array([], dtype=bool)).size == 0

    def test_triggered_average(self) -> None:
        trace = np.arange(20.0)
        avg, n = dn.event_triggered_average(trace, np.array([1, 5, 10, 18]), pre=2, post=3)
        # onsets 1 (too close to the start) and 18 (too close to the end) are left out
        assert n == 2
        np.testing.assert_allclose(avg, (np.arange(3, 9) + np.arange(8, 14)) / 2)

    def test_triggered_average_without_usable_onsets(self) -> None:
        trace = np.arange(10.0)
        trace[4] = np.nan
        avg, n = dn.event_triggered_average(trace, np.array([0, 5]), pre=2, post=2)
        assert n == 0 and avg.shape == (5,) and np.isnan(avg).all()

    def test_average_recovers_the_transient_under_noise(self) -> None:
        rng = np.random.default_rng(1)
        onsets = list(range(50, 9000, 60))
        clean = _transient(9100, onsets, rise=1, decay=6.0)
        noisy = clean + rng.normal(0, 0.5, clean.size)
        avg, n = dn.event_triggered_average(noisy, np.array(onsets), pre=10, post=30)
        want, _ = dn.event_triggered_average(clean, np.array(onsets), pre=10, post=30)
        assert n == len(onsets)
        assert np.abs(avg - want).max() < 0.2


class TestShape:
    def test_transient_shape(self) -> None:
        avg = np.array([0, 0, 0, 0, 2, 4, 3, 2, 1, 0.5, 0, 0], dtype=float) + 10.0
        shape = dn.transient_shape(avg, pre=4)
        assert shape["peak"] == pytest.approx(4.0)
        assert shape["time_to_peak"] == 1.0
        assert shape["half_width"] == 4.0  # frames with 2, 4, 3, 2

    @pytest.mark.parametrize(
        ("avg", "pre"),
        [
            ([0, 0, np.nan, 1], 2),
            ([1, 1, 1, 1], 2),
            ([3, 3, 1, 0], 2),
            ([1, 2, 3], 0),
            ([1, 2], 2),
        ],
    )
    def test_transient_shape_undefined(self, avg, pre) -> None:
        assert all(
            np.isnan(v) for v in dn.transient_shape(np.array(avg, dtype=float), pre).values()
        )

    def test_smoothing_shows_as_blunting_and_widening(self) -> None:
        onsets = np.arange(50, 4000, 80)
        clean = _transient(4100, list(onsets), rise=1, decay=4.0)
        smooth = np.convolve(clean, np.ones(7) / 7, mode="same")
        ref, _ = dn.event_triggered_average(clean, onsets, pre=10, post=40)
        den, _ = dn.event_triggered_average(smooth, onsets, pre=10, post=40)
        change = dn.shape_change(ref, den, pre=10)
        assert change["peak_ratio"] < 0.8
        assert change["half_width_change"] >= 2
        same = dn.shape_change(ref, ref, pre=10)
        assert same == {"peak_ratio": 1.0, "time_to_peak_change": 0.0, "half_width_change": 0.0}


class TestNoiseLevel:
    def test_matches_the_definition(self) -> None:
        rng = np.random.default_rng(0)
        dff = rng.normal(0, 0.1, (3, 5000))
        got = dn.noise_level(dff, fps=9.8)
        want = np.median(np.abs(np.diff(dff, axis=1)), axis=1) / np.sqrt(9.8) * 100
        np.testing.assert_allclose(got, want)
        # half the noise, half the level
        np.testing.assert_allclose(dn.noise_level(dff / 2, fps=9.8), want / 2)

    def test_nan_handling_and_one_trace(self) -> None:
        got = dn.noise_level(np.array([[np.nan] * 6, [0.0, 1.0, np.nan, 3.0, 5.0, 4.0]]), fps=4.0)
        assert np.isnan(got[0])
        assert got[1] == pytest.approx(np.median([1.0, 2.0, 1.0]) / 2.0 * 100)
        assert dn.noise_level(np.array([0.0, 0.1, 0.0]), fps=1.0).shape == (1,)

    def test_refuses_a_bad_frame_rate(self) -> None:
        with pytest.raises(ValueError):
            dn.noise_level(np.zeros((1, 5)), fps=0)


class TestResidual:
    def test_noise_only_removal_is_uncorrelated(self) -> None:
        rng = np.random.default_rng(2)
        signal = _transient(6000, list(range(40, 5900, 70)), rise=1, decay=5.0)
        raw = signal + rng.normal(0, 0.3, signal.size)
        got = dn.residual_signal_correlation(raw, signal)
        assert got.shape == (1,) and abs(got[0]) < 0.05

    def test_blunting_gives_a_positive_value(self) -> None:
        signal = _transient(6000, list(range(40, 5900, 70)), rise=1, decay=5.0)
        rng = np.random.default_rng(3)
        raw = signal + rng.normal(0, 0.05, signal.size)
        blunted = 0.6 * signal
        assert dn.residual_signal_correlation(raw, blunted)[0] > 0.3

    def test_undefined_cases(self) -> None:
        got = dn.residual_signal_correlation(
            np.array([[1.0, 2.0, 3.0, 4.0], [np.nan, 1.0, np.nan, 2.0]]),
            np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, 3.0]]),
        )
        assert np.isnan(got).all()  # constant kept part; too few finite frames
        with pytest.raises(ValueError, match="shapes differ"):
            dn.residual_signal_correlation(np.zeros((2, 4)), np.zeros((2, 5)))


class TestCorrelations:
    def test_bin_traces(self) -> None:
        got = dn.bin_traces(np.arange(10.0), 3)
        np.testing.assert_allclose(got, [[1.0, 4.0, 7.0]])
        with pytest.raises(ValueError):
            dn.bin_traces(np.arange(10.0), 0)

    def test_binned_rank_correlation(self) -> None:
        rng = np.random.default_rng(4)
        shared = rng.normal(size=3000)
        traces = np.vstack(
            [
                shared + rng.normal(0, 0.2, 3000),
                shared**3 + rng.normal(0, 0.2, 3000),
                rng.normal(size=3000),
                np.ones(3000),
                np.full(3000, np.nan),
            ]
        )
        c = dn.binned_rank_correlation(traces, 1)
        assert c.shape == (5, 5)
        np.testing.assert_allclose(np.diag(c)[:3], 1.0)
        assert c[0, 1] > 0.85 and abs(c[0, 2]) < 0.1
        assert np.isnan(c[3]).all() and np.isnan(c[:, 4]).all()
        np.testing.assert_allclose(c[:3, :3], c[:3, :3].T)
        # too few bins: nothing is computed
        assert np.isnan(dn.binned_rank_correlation(traces, 1500)).all()

    def test_binning_removes_independent_noise(self) -> None:
        rng = np.random.default_rng(5)
        slow = np.repeat(rng.normal(size=300), 10)
        traces = np.vstack([slow + rng.normal(0, 3, 3000), slow + rng.normal(0, 3, 3000)])
        assert (
            dn.binned_rank_correlation(traces, 10)[0, 1]
            > dn.binned_rank_correlation(traces, 1)[0, 1] + 0.2
        )

    def test_shared_signal_added_by_a_denoiser_is_detected(self) -> None:
        rng = np.random.default_rng(6)
        raw = rng.normal(size=(6, 4000))
        leaked = raw + 0.8 * raw.mean(axis=0, keepdims=True) * 6
        shift = dn.correlation_shift(
            dn.binned_rank_correlation(raw, 10), dn.binned_rank_correlation(leaked, 10)
        )
        assert shift["n_pairs"] == 15 and shift["median_change"] > 0.3
        none = dn.correlation_shift(
            dn.binned_rank_correlation(raw, 10), dn.binned_rank_correlation(raw, 10)
        )
        assert none == {"median_change": 0.0, "mean_abs_change": 0.0, "n_pairs": 15}

    def test_correlation_shift_undefined(self) -> None:
        nan = np.full((3, 3), np.nan)
        assert dn.correlation_shift(nan, nan)["n_pairs"] == 0
        with pytest.raises(ValueError, match="shapes differ"):
            dn.correlation_shift(np.zeros((2, 2)), np.zeros((3, 3)))


class TestStripes:
    def test_horizontal_stripes(self) -> None:
        rng = np.random.default_rng(7)
        noise = rng.normal(0, 1.0, (120, 180))
        base = dn.stripe_fraction(noise)
        assert base["rows"] < 0.03 and base["columns"] < 0.03
        striped = noise + 2.0 * (np.arange(120) % 2)[:, None]
        got = dn.stripe_fraction(striped)
        assert got["rows"] > 0.4 and got["columns"] < 0.03
        assert dn.stripe_fraction(striped.T)["columns"] > 0.4
        assert got["rms"] == pytest.approx(np.sqrt((striped**2).mean()))

    def test_constant_and_wrong_shape(self) -> None:
        got = dn.stripe_fraction(np.full((4, 5), 2.0))
        assert np.isnan(got["rows"]) and np.isnan(got["columns"]) and got["rms"] == 2.0
        with pytest.raises(ValueError):
            dn.stripe_fraction(np.zeros(5))

    @given(st.integers(0, 10_000))
    @settings(max_examples=30, deadline=None)
    def test_shares_lie_between_zero_and_one(self, seed: int) -> None:
        img = np.random.default_rng(seed).normal(size=(8, 9))
        got = dn.stripe_fraction(img)
        assert 0 <= got["rows"] <= 1 and 0 <= got["columns"] <= 1


class TestMatchRois:
    def test_pairs_and_unmatched(self) -> None:
        a = [_roi([0, 0, 1, 1], [0, 1, 0, 1]), _roi([5, 5], [5, 6]), _roi([9], [9])]
        b = [_roi([5, 5], [5, 6]), _roi([0, 0, 1], [0, 1, 0]), _roi([20], [20])]
        got = dn.match_rois(a, b, lx=30)
        assert sorted(got["pairs"]) == [(0, 1, 0.75), (1, 0, 1.0)]
        assert got["only_a"] == [2] and got["only_b"] == [2]

    def test_offsets_bring_a_crop_into_the_full_frame(self) -> None:
        full = [_roi([12, 12], [20, 21])]
        crop = [_roi([2, 2], [4, 5])]  # the same pixels in a crop that starts at row 10, column 16
        assert dn.match_rois(full, crop, lx=64, offset_b=(10, 16))["pairs"] == [(0, 0, 1.0)]
        assert dn.match_rois(full, crop, lx=64)["pairs"] == []

    def test_one_to_one_and_threshold(self) -> None:
        a = [_roi([0, 0, 0, 0], [0, 1, 2, 3])]
        b = [_roi([0, 0, 0], [0, 1, 2]), _roi([0, 0, 0, 0], [0, 1, 2, 3])]
        got = dn.match_rois(a, b, lx=10)
        assert got["pairs"] == [(0, 1, 1.0)] and got["only_b"] == [0]
        low = dn.match_rois(
            [_roi([0, 0, 0, 0], [0, 1, 2, 3])], [_roi([0, 1, 1, 1], [0, 5, 6, 7])], lx=10
        )
        assert low["pairs"] == [] and low["only_a"] == [0] and low["only_b"] == [0]

    def test_empty(self) -> None:
        assert dn.match_rois([], [], lx=5) == {"pairs": [], "only_a": [], "only_b": []}
        assert dn.match_rois([_roi([0], [0])], [], lx=5)["only_a"] == [0]
