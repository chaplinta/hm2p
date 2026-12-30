"""Tests for ``hm2p.calcium.deconv``."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from scipy.optimize import nnls

from hm2p.calcium.deconv import decay_factor, deconvolve_ar1


def _kernel(n: int, g: float) -> np.ndarray:
    """Lower-triangular matrix that turns events into calcium: K[t, j] = g ** (t - j)."""
    lag = np.subtract.outer(np.arange(n), np.arange(n))
    return np.where(lag >= 0, g ** np.maximum(lag, 0), 0.0)


def _reference(trace: np.ndarray, g: float) -> np.ndarray:
    """The same fit by non-negative least squares on the events."""
    k = _kernel(trace.size, g)
    events, _ = nnls(k, trace, maxiter=50 * trace.size)
    return k @ events


def test_decay_factor() -> None:
    assert decay_factor(1.0, 10.0) == pytest.approx(np.exp(-0.1))
    assert 0.0 < decay_factor(0.05, 10.0) < decay_factor(2.0, 10.0) < 1.0


@pytest.mark.parametrize(("tau", "fps"), [(0.0, 10.0), (-1.0, 10.0), (1.0, 0.0)])
def test_decay_factor_rejects_non_positive(tau: float, fps: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        decay_factor(tau, fps)


def test_recovers_events_from_a_clean_trace() -> None:
    g = 0.8
    events = np.zeros(60)
    events[[5, 20, 21, 40]] = [1.0, 2.0, 0.5, 3.0]
    trace = _kernel(60, g) @ events
    calcium, found = deconvolve_ar1(trace, g)
    assert calcium == pytest.approx(trace, abs=1e-9)
    assert found == pytest.approx(events, abs=1e-9)


def test_output_is_non_negative_and_consistent() -> None:
    rng = np.random.default_rng(0)
    g = 0.7
    trace = rng.normal(0.0, 1.0, 300)
    calcium, events = deconvolve_ar1(trace, g)
    assert (calcium >= 0).all()
    assert (events >= 0).all()
    rebuilt = np.zeros_like(calcium)
    rebuilt[0] = events[0]
    for t in range(1, calcium.size):
        rebuilt[t] = g * rebuilt[t - 1] + events[t]
    assert rebuilt == pytest.approx(calcium, abs=1e-9)


@pytest.mark.parametrize("g", [0.0, 0.3, 0.8, 0.95])
def test_matches_non_negative_least_squares(g: float) -> None:
    rng = np.random.default_rng(1)
    events = (rng.random(80) < 0.1) * rng.uniform(0.5, 3.0, 80)
    trace = _kernel(80, g) @ events + rng.normal(0.0, 0.4, 80)
    calcium, _ = deconvolve_ar1(trace, g)
    assert calcium == pytest.approx(_reference(trace, g), abs=1e-6)


@settings(max_examples=60, deadline=None)
@given(
    hnp.arrays(float, st.integers(1, 40), elements=st.floats(-5.0, 5.0)),
    st.floats(0.0, 0.97),
)
def test_matches_non_negative_least_squares_on_any_trace(trace: np.ndarray, g: float) -> None:
    calcium, events = deconvolve_ar1(trace, g)
    reference = _reference(trace, g)
    assert np.sum((trace - calcium) ** 2) == pytest.approx(
        np.sum((trace - reference) ** 2), rel=1e-6, abs=1e-8
    )
    assert (events >= 0).all()


def test_g_zero_is_rectification() -> None:
    trace = np.array([1.0, -2.0, 0.5, 0.0, -0.1, 3.0])
    calcium, events = deconvolve_ar1(trace, 0.0)
    assert calcium == pytest.approx(np.maximum(trace, 0.0))
    assert events == pytest.approx(np.maximum(trace, 0.0))


def test_all_negative_trace_gives_zeros() -> None:
    calcium, events = deconvolve_ar1(-np.ones(20), 0.9)
    assert not calcium.any()
    assert not events.any()


def test_empty_trace() -> None:
    calcium, events = deconvolve_ar1(np.zeros(0), 0.5)
    assert calcium.size == 0
    assert events.size == 0


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="1-D"):
        deconvolve_ar1(np.zeros((2, 3)), 0.5)
    with pytest.raises(ValueError, match="g must be"):
        deconvolve_ar1(np.zeros(3), 1.0)
    with pytest.raises(ValueError, match="non-finite"):
        deconvolve_ar1(np.array([0.0, np.nan]), 0.5)
