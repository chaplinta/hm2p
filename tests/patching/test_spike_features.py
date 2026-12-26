"""Tests for hm2p.patching.spike_features on spikes of known shape."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.patching.spike_features import measure_spikes

SR = 20_000.0


def add_spike(
    v: np.ndarray,
    at_s: float,
    base: float = -40.0,
    peak: float = 30.0,
    trough: float = -50.0,
    rise_ms: float = 0.5,
    fall_ms: float = 2.0,
) -> None:
    """Write a triangular spike into *v*: base -> peak -> trough -> back to the trace."""
    start = int(round(at_s * SR))
    rise, fall = int(rise_ms * SR / 1000), int(fall_ms * SR / 1000)
    v[start : start + rise + 1] = np.linspace(base, peak, rise + 1)
    v[start + rise : start + rise + fall + 1] = np.linspace(peak, trough, fall + 1)
    back = int(0.003 * SR)
    tail = slice(start + rise + fall, start + rise + fall + back + 1)
    v[tail] = np.linspace(trough, base, back + 1)


def trace(duration_s: float = 0.5, base: float = -40.0) -> np.ndarray:
    return np.full(int(duration_s * SR), base)


def test_known_shape() -> None:
    v = trace()
    add_spike(v, 0.1)
    (s,) = measure_spikes(v, SR)
    assert s.peak == pytest.approx(30.0)
    assert s.peak_index == pytest.approx(0.1005 * SR, abs=1)
    assert s.threshold == pytest.approx(-40.0, abs=3.6)  # within one sample of the foot
    assert s.trough == pytest.approx(-50.0)
    assert s.amplitude == pytest.approx(s.peak - s.threshold)
    assert s.ahp == pytest.approx(s.threshold - s.trough)
    # half-way up the rise (0.25 ms) to half-way down to threshold level
    half = (s.peak + s.threshold) / 2
    expected = (30 - half) / 70 * 0.5 + (30 - half) / 80 * 2.0
    assert s.half_width == pytest.approx(expected, abs=0.01)
    assert s.upstroke == pytest.approx(140.0, rel=0.02)  # 70 mV in 0.5 ms
    assert s.downstroke == pytest.approx(-40.0, rel=0.02)  # 80 mV in 2 ms


def test_no_spike() -> None:
    assert measure_spikes(trace(), SR) == []
    assert measure_spikes(np.zeros(0), SR) == []


def test_ahp_does_not_depend_on_the_next_spike_interval() -> None:
    """The trough window is fixed, so slower firing does not deepen it."""
    slow, fast = trace(), trace()
    for v, gap in ((slow, 0.2), (fast, 0.03)):
        add_spike(v, 0.05)
        add_spike(v, 0.05 + gap)
        v[int(0.069 * SR) : int(0.075 * SR)] = -60.0  # a later dip, after the window
    assert measure_spikes(slow, SR)[0].ahp == pytest.approx(measure_spikes(fast, SR)[0].ahp)
    assert measure_spikes(slow, SR)[0].trough == pytest.approx(-50.0)


def test_trough_stops_before_the_next_spike() -> None:
    v = trace()
    add_spike(v, 0.10)
    add_spike(v, 0.106, trough=-70.0)
    first, second = measure_spikes(v, SR)
    assert first.trough == pytest.approx(-50.0)
    assert second.trough == pytest.approx(-70.0)


def test_spike_at_the_end_of_the_segment() -> None:
    v = trace(0.11)
    v[int(0.109 * SR) :] = np.linspace(-40, 30, v.size - int(0.109 * SR))
    v[-1] = 0.0  # just past the peak
    (s,) = measure_spikes(v, SR)
    assert np.isfinite([s.half_width, s.trough, s.downstroke]).all()


@settings(max_examples=30, deadline=None)
@given(shift=st.floats(-15, 15), rise=st.sampled_from([0.4, 0.5, 0.8]))
def test_shape_is_independent_of_a_voltage_offset(shift: float, rise: float) -> None:
    a, b = trace(), trace(base=-40.0 + shift)
    add_spike(a, 0.1, rise_ms=rise)
    add_spike(b, 0.1, base=-40.0 + shift, peak=30.0 + shift, trough=-50.0 + shift, rise_ms=rise)
    (x,), (y,) = measure_spikes(a, SR), measure_spikes(b, SR)
    assert y.amplitude == pytest.approx(x.amplitude)
    assert y.half_width == pytest.approx(x.half_width)
    assert y.ahp == pytest.approx(x.ahp)
