"""Tests for patching.ephys — filtering, deconcat, spike detection."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.patching.ephys import (
    build_stim_vector,
    deconcat_traces,
    detect_spikes,
    lowpass_filter,
    resting_potential,
)

# ---------------------------------------------------------------------------
# lowpass_filter
# ---------------------------------------------------------------------------


class TestLowpassFilter:
    """Test Butterworth low-pass filter."""

    def test_dc_signal_unchanged(self) -> None:
        """A constant (DC) signal should pass through a low-pass filter."""
        dc = np.full(500, 42.0)
        filtered = lowpass_filter(dc, fs=20000, cutoff=1000)
        np.testing.assert_allclose(filtered, 42.0, atol=1e-10)

    def test_high_frequency_attenuated(self) -> None:
        """A signal well above cutoff should be strongly attenuated."""
        fs = 20000
        t = np.arange(5000) / fs
        # 5 kHz sine — well above 1 kHz cutoff
        signal = np.sin(2 * np.pi * 5000 * t)
        filtered = lowpass_filter(signal, fs=fs, cutoff=1000, order=4)
        # RMS of filtered should be much less than RMS of original
        rms_orig = np.sqrt(np.mean(signal**2))
        rms_filt = np.sqrt(np.mean(filtered**2))
        assert rms_filt < 0.05 * rms_orig

    def test_low_frequency_passes(self) -> None:
        """A signal well below cutoff should pass with minimal attenuation."""
        fs = 20000
        t = np.arange(5000) / fs
        signal = np.sin(2 * np.pi * 50 * t)  # 50 Hz
        filtered = lowpass_filter(signal, fs=fs, cutoff=1000, order=4)
        rms_orig = np.sqrt(np.mean(signal**2))
        rms_filt = np.sqrt(np.mean(filtered**2))
        assert rms_filt > 0.95 * rms_orig

    def test_empty_signal(self) -> None:
        result = lowpass_filter(np.array([]))
        assert len(result) == 0

    def test_cutoff_above_nyquist_raises(self) -> None:
        with pytest.raises(ValueError, match="Nyquist"):
            lowpass_filter(np.ones(100), cutoff=10001, fs=20000)

    @given(
        dc_val=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
    )
    @settings(max_examples=20)
    def test_dc_hypothesis(self, dc_val: float) -> None:
        """Any DC value should pass through unchanged."""
        dc = np.full(200, dc_val)
        filtered = lowpass_filter(dc, fs=20000, cutoff=1000)
        np.testing.assert_allclose(filtered, dc_val, atol=1e-6)

    def test_output_shape_matches_input(self) -> None:
        signal = np.random.randn(1000)
        filtered = lowpass_filter(signal)
        assert filtered.shape == signal.shape


# ---------------------------------------------------------------------------
# deconcat_traces
# ---------------------------------------------------------------------------


class TestDeconcatTraces:
    """Test concatenated trace slicing."""

    def test_basic_slicing(self) -> None:
        """Known geometry: 3 pulses, check shape and values."""
        delay = 200  # samples
        pulse_dur = 1000
        delay_bp = 200
        n_pulses = 3
        # Total length: at least half_delay + n_pulses * (pulse_dur + delay_bp)
        total = delay // 2 + n_pulses * (pulse_dur + delay_bp) + delay
        trace = np.arange(total, dtype=np.float64)
        result = deconcat_traces(
            trace,
            delay=delay,
            delay_bp=delay_bp,
            pulse_dur=pulse_dur,
            n_pulses=n_pulses,
            sr=20000,
        )
        assert result.shape[1] == n_pulses
        assert result.shape[0] == pulse_dur + delay_bp

    def test_single_pulse(self) -> None:
        delay = 100
        pulse_dur = 500
        delay_bp = 100
        total = 1000
        trace = np.ones(total)
        result = deconcat_traces(
            trace,
            delay=delay,
            delay_bp=delay_bp,
            pulse_dur=pulse_dur,
            n_pulses=1,
            sr=20000,
        )
        assert result.shape[1] == 1

    def test_values_are_correct_slice(self) -> None:
        """Each column should contain the corresponding slice of the input."""
        delay = 100
        pulse_dur = 200
        delay_bp = 50
        step = pulse_dur + delay_bp
        half_delay = delay // 2
        n_pulses = 2
        total = half_delay + (n_pulses + 1) * step
        trace = np.arange(total, dtype=np.float64)
        result = deconcat_traces(
            trace,
            delay=delay,
            delay_bp=delay_bp,
            pulse_dur=pulse_dur,
            n_pulses=n_pulses,
            sr=20000,
        )
        # First column starts at half_delay
        expected_start_0 = half_delay
        np.testing.assert_array_equal(
            result[:, 0], trace[expected_start_0 : expected_start_0 + step]
        )


# ---------------------------------------------------------------------------
# build_stim_vector
# ---------------------------------------------------------------------------


class TestBuildStimVector:
    """Test stimulus amplitude vector construction."""

    def test_basic(self) -> None:
        vec = build_stim_vector(first_amp=-200, amp_change=50, n_pulses=5)
        np.testing.assert_array_equal(vec, [-200, -150, -100, -50, 0])

    def test_single_pulse(self) -> None:
        vec = build_stim_vector(first_amp=10, amp_change=5, n_pulses=1)
        np.testing.assert_array_equal(vec, [10])

    def test_length(self) -> None:
        vec = build_stim_vector(first_amp=0, amp_change=10, n_pulses=19)
        assert len(vec) == 19

    @given(
        first_amp=st.floats(min_value=-1000, max_value=1000, allow_nan=False),
        amp_change=st.floats(min_value=-100, max_value=100, allow_nan=False),
        n_pulses=st.integers(min_value=1, max_value=50),
    )
    @settings(max_examples=30)
    def test_length_hypothesis(self, first_amp: float, amp_change: float, n_pulses: int) -> None:
        vec = build_stim_vector(first_amp, amp_change, n_pulses)
        assert len(vec) == n_pulses

    @given(
        first_amp=st.floats(min_value=-1000, max_value=1000, allow_nan=False),
        amp_change=st.floats(min_value=0.1, max_value=100, allow_nan=False),
        n_pulses=st.integers(min_value=2, max_value=50),
    )
    @settings(max_examples=30)
    def test_monotonic_increasing(
        self, first_amp: float, amp_change: float, n_pulses: int
    ) -> None:
        vec = build_stim_vector(first_amp, amp_change, n_pulses)
        assert np.all(np.diff(vec) > 0)


# ---------------------------------------------------------------------------
# detect_spikes
# ---------------------------------------------------------------------------

SR = 20_000.0


def _with_peaks(*peaks: tuple[float, float], base: float = -60.0) -> np.ndarray:
    """0.5 s trace with 1 ms triangular peaks given as (time in s, voltage in mV)."""
    v = np.full(int(0.5 * SR), base)
    for at, height in peaks:
        i = int(at * SR)
        v[i - 10 : i + 11] = np.interp(np.arange(-10, 11), [-10, 0, 10], [base, height, base])
    return v


class TestDetectSpikes:
    def test_peak_positions(self) -> None:
        found = detect_spikes(_with_peaks((0.1, 30.0), (0.2, 25.0)), SR)
        np.testing.assert_array_equal(found, [0.1 * SR, 0.2 * SR])

    def test_small_spike_next_to_a_large_one_counts(self) -> None:
        """A threshold set from the largest peak would miss the second one."""
        assert detect_spikes(_with_peaks((0.1, 40.0), (0.2, 5.0)), SR).size == 2

    def test_depolarised_sweep_without_spikes(self) -> None:
        """A sweep above 0 mV has no spike just because it has a maximum."""
        v = 5.0 + np.sin(np.arange(int(0.5 * SR)) / 400.0)
        assert detect_spikes(v, SR).size == 0

    def test_subthreshold_peak_ignored(self) -> None:
        assert detect_spikes(_with_peaks((0.1, -30.0)), SR).size == 0

    def test_flat_and_empty(self) -> None:
        assert detect_spikes(np.full(100, -70.0), SR).size == 0
        assert detect_spikes(np.array([]), SR).size == 0

    def test_parameters(self) -> None:
        v = _with_peaks((0.1, -30.0))
        assert detect_spikes(v, SR, min_peak_mv=-35.0).size == 1
        assert detect_spikes(v, SR, min_peak_mv=-35.0, min_prominence_mv=40.0).size == 0


# ---------------------------------------------------------------------------
# resting_potential
# ---------------------------------------------------------------------------


class TestRestingPotential:
    def test_uses_only_the_baseline_before_the_first_pulse(self) -> None:
        v = np.full(int(2 * SR), -50.0)
        v[: int(0.24 * SR)] = -70.0
        assert resting_potential(v, int(0.25 * SR), SR) == pytest.approx(-70.0)

    def test_median_ignores_a_brief_event(self) -> None:
        v = np.full(int(SR), -70.0)
        v[2000:2100] = 20.0
        assert resting_potential(v, int(0.25 * SR), SR) == pytest.approx(-70.0)

    def test_no_baseline(self) -> None:
        assert np.isnan(resting_potential(np.zeros(100), 0, SR))
