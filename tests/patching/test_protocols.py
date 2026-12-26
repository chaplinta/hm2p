"""Tests for hm2p.patching.protocols.

Uses synthetic WaveSurfer-like data structures — never real data files.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from hm2p.patching.protocols import (
    IVResult,
    PassiveResult,
    RampResult,
    RheobaseResult,
    SagResult,
    _parse_stim_params,
    extract_iv,
    extract_passive,
    extract_ramp,
    extract_rheobase,
    extract_sag,
    identify_protocol,
    process_all_protocols,
)

# ---------------------------------------------------------------------------
# Helpers: build synthetic WaveSurfer-like data
# ---------------------------------------------------------------------------

_SR = 20_000  # 20 kHz


def _make_stim_element(
    delay: float = 0.5,
    delay_bp: float = 0.0,
    pulse_dur: float = 0.5,
    n_pulses: int = 5,
    first_amp: float = -0.2,
    amp_change: float = 0.05,
) -> dict:
    """Create a stimulus element dict mirroring HDF5 header structure.

    All time values in seconds (as stored in WaveSurfer H5).
    """
    return {
        "Delegate": {
            "Delay": str(delay),
            "DelayBetweenPulses": str(delay_bp),
            "PulseDuration": str(pulse_dur),
            "PulseCount": str(int(n_pulses)),
            "FirstPulseAmplitude": str(first_amp),
            "AmplitudeChangePerPulse": str(amp_change),
        }
    }


# ---------------------------------------------------------------------------
# Tests for _parse_stim_params
# ---------------------------------------------------------------------------


class TestParseStimParams:
    """Tests for _parse_stim_params."""

    def test_basic_parsing(self):
        header = {
            "StimulusLibrary": {
                "Stimuli": {
                    "element1": _make_stim_element(
                        delay=0.5,
                        pulse_dur=0.5,
                        n_pulses=19,
                        first_amp=-0.2,
                        amp_change=0.025,
                    )
                }
            }
        }
        params = _parse_stim_params(header, "element1", sr=_SR)

        assert params["delay"] == int(0.5 * _SR)
        assert params["pulse_dur"] == int(0.5 * _SR)
        assert params["n_pulses"] == 19
        assert params["first_amp"] == pytest.approx(-0.2)
        assert params["amp_change"] == pytest.approx(0.025)

    def test_bytes_values(self):
        """WaveSurfer H5 may store values as byte strings."""
        header = {
            "StimulusLibrary": {
                "Stimuli": {
                    "element6": {
                        "Delegate": {
                            "Delay": b"0.25",
                            "DelayBetweenPulses": b"0.0",
                            "PulseDuration": b"0.5",
                            "PulseCount": b"7",
                            "FirstPulseAmplitude": b"-0.05",
                            "AmplitudeChangePerPulse": b"0.01",
                        }
                    }
                }
            }
        }
        params = _parse_stim_params(header, "element6", sr=_SR)
        assert params["n_pulses"] == 7
        assert params["first_amp"] == pytest.approx(-0.05)

    def test_numeric_values(self):
        """Values may already be numeric (not strings)."""
        header = {
            "StimulusLibrary": {
                "Stimuli": {
                    "element5": {
                        "Delegate": {
                            "Delay": 0.5,
                            "DelayBetweenPulses": 0.0,
                            "PulseDuration": 1.0,
                            "PulseCount": 3,
                            "FirstPulseAmplitude": -0.3,
                            "AmplitudeChangePerPulse": 0.0,
                        }
                    }
                }
            }
        }
        params = _parse_stim_params(header, "element5", sr=_SR)
        assert params["n_pulses"] == 3
        assert params["delay"] == int(0.5 * _SR)


# ---------------------------------------------------------------------------
# Tests for identify_protocol
# ---------------------------------------------------------------------------


class TestIdentifyProtocol:
    """Tests for identify_protocol."""

    @pytest.mark.parametrize(
        "filename, expected",
        [
            ("SW0001_IV_001.h5", "iv"),
            ("cell3_Rheobase_002.h5", "rheobase"),
            ("SW0005_Passive.h5", "passive"),
            ("experiment_Sag_test.h5", "sag"),
            ("SW0002_Ramp_001.h5", "ramp"),
            ("something_else.h5", "unknown"),
            # Case insensitive
            ("CELL1_iv_recording.h5", "iv"),
            ("myfile_RHEOBASE.h5", "rheobase"),
            ("data_PASSIVE_01.h5", "passive"),
        ],
    )
    def test_identification(self, filename: str, expected: str):
        assert identify_protocol(filename) == expected

    def test_rheobase_before_iv(self):
        """'Rheobase' contains 'base' not 'iv', but test that order is correct."""
        # A filename with both should match the more specific one first
        assert identify_protocol("IV_Rheobase.h5") == "rheobase"


# ---------------------------------------------------------------------------
# A model cell with known properties
# ---------------------------------------------------------------------------

REST = -70.0


def record(
    element: str,
    amps: list[float],
    respond: Callable[[float, np.ndarray], np.ndarray],
    delay: float = 0.25,
    gap: float = 0.25,
    dur: float = 1.0,
    cut_s: float = 0.0,
) -> dict:
    """One sweep of pulses. *respond(amp, t)* gives the voltage from pulse onset (s)."""
    step = amps[1] - amps[0] if len(amps) > 1 else 0.0
    n = int((delay + len(amps) * (dur + gap) - cut_s) * _SR)
    v = np.full(n, REST)
    for k, amp in enumerate(amps):
        on = int((delay + k * (dur + gap)) * _SR)
        t = np.arange(min(int((dur + gap) * _SR), n - on)) / _SR
        v[on : on + t.size] = respond(amp, t)
    header = {
        "StimulationSampleRate": float(_SR),
        "StimulusLibrary": {
            "Stimuli": {element: _make_stim_element(delay, gap, dur, len(amps), amps[0], step)}
        },
    }
    return {"traces": v, "header": header}


def rc_cell(rin: float = 150.0, tau_ms: float = 20.0, rectification: float = 1.0) -> Callable:
    """Passive cell; depolarising responses are larger by *rectification*."""

    def respond(amp: float, t: np.ndarray, dur: float = 1.0) -> np.ndarray:
        size = amp * rin / 1000.0 * (rectification if amp > 0 else 1.0)
        tau = tau_ms / 1000.0
        during = size * (1 - np.exp(-t / tau))
        after = size * (1 - np.exp(-dur / tau)) * np.exp(-(t - dur) / tau)
        return REST + np.where(t < dur, during, after)

    return respond


def firing_cell(n_spikes: Callable[[float], int], rebound: bool = False) -> Callable:
    """Cell that fires *n_spikes(amp)* spikes spread over the pulse."""

    def respond(amp: float, t: np.ndarray) -> np.ndarray:
        v = np.full(t.size, REST)
        v[t < 1.0] = REST + amp * 0.05
        times = [0.05 + 0.9 * k / max(n_spikes(amp), 1) for k in range(n_spikes(amp))]
        if rebound and amp < 0:
            times.append(1.05)
        for at in times:
            i = int(at * _SR)
            shape = np.interp(np.arange(-10, 31), [-10, 0, 30], [v[i], 30.0, v[i] - 5.0])
            v[i - 10 : i + 31] = shape
        return v

    return respond


# ---------------------------------------------------------------------------
# extract_iv
# ---------------------------------------------------------------------------


class TestExtractIV:
    def test_counts_stimuli_and_rest(self) -> None:
        amps = [-100.0, 0.0, 100.0, 200.0]
        r = extract_iv(record("element1", amps, firing_cell(lambda a: int(max(a, 0) / 50))))
        assert isinstance(r, IVResult)
        np.testing.assert_allclose(r.stim_vec, amps)
        np.testing.assert_array_equal(r.spike_counts, [0, 0, 2, 4])
        assert r.rmp == pytest.approx(REST)
        assert r.traces.shape == (int(1.25 * _SR), 4)

    def test_rebound_spike_after_the_pulse_is_not_counted(self) -> None:
        r = extract_iv(record("element1", [-300.0, -250.0], firing_cell(lambda a: 0, True)))
        assert r.spike_counts.sum() == 0

    def test_rest_is_taken_before_the_first_pulse_only(self) -> None:
        """A cell that stays depolarised after firing keeps its resting potential."""
        ws = record("element1", [100.0, 200.0, 300.0], firing_cell(lambda a: 3))
        first = int(0.25 * _SR)
        ws["traces"][first + int(1.05 * _SR) :] += 8.0
        assert extract_iv(ws).rmp == pytest.approx(REST)

    def test_spike_times(self) -> None:
        r = extract_iv(record("element1", [0.0, 100.0], firing_cell(lambda a: int(a / 50))))
        times = r.spike_times_s()
        assert times[0].size == 0
        np.testing.assert_allclose(times[1], [0.05, 0.5], atol=1e-3)

    def test_incomplete_last_pulse_is_left_out(self) -> None:
        r = extract_iv(record("element1", [0.0, 50.0, 100.0], rc_cell(), cut_s=0.5))
        assert r.stim_vec.size == r.spike_counts.size == 2

    def test_recording_shorter_than_one_pulse(self) -> None:
        ws = record("element1", [0.0, 50.0], rc_cell())
        ws["traces"] = ws["traces"][: int(0.5 * _SR)]
        with pytest.raises(ValueError, match="shorter than its first pulse"):
            extract_iv(ws)


# ---------------------------------------------------------------------------
# extract_rheobase
# ---------------------------------------------------------------------------


class TestExtractRheobase:
    def test_first_step_with_a_spike(self) -> None:
        amps = [30.0, 40.0, 50.0, 60.0]
        r = extract_rheobase(record("element9", amps, firing_cell(lambda a: int(a >= 50))))
        assert isinstance(r, RheobaseResult)
        assert r.rheo_current == 50.0
        assert not r.at_floor
        assert r.first_spike.peak == pytest.approx(30.0)
        assert r.first_spike.peak_index == pytest.approx(0.05 * _SR, abs=1)

    def test_firing_at_the_smallest_step_is_marked(self) -> None:
        r = extract_rheobase(record("element9", [30.0, 40.0], firing_cell(lambda a: 1)))
        assert r.rheo_current == 30.0 and r.at_floor

    def test_no_spikes_raises(self) -> None:
        with pytest.raises(ValueError, match="No spikes found"):
            extract_rheobase(record("element9", [30.0, 40.0], rc_cell()))


# ---------------------------------------------------------------------------
# extract_passive
# ---------------------------------------------------------------------------

STEPS = [-50.0 + 10.0 * k for k in range(11)]


class TestExtractPassive:
    @pytest.mark.parametrize(("rin", "tau"), [(80.0, 10.0), (150.0, 20.0), (400.0, 40.0)])
    def test_recovers_known_values(self, rin: float, tau: float) -> None:
        """The baseline must not include the response: it would give a smaller Rin."""
        r = extract_passive(record("element6", STEPS, rc_cell(rin, tau)))
        assert isinstance(r, PassiveResult)
        assert r.rin == pytest.approx(rin, rel=0.005)
        assert r.tau == pytest.approx(tau, rel=0.01)
        assert r.capacitance == pytest.approx(tau / rin * 1000.0, rel=0.02)
        assert r.rmp == pytest.approx(REST)
        assert r.tau_steps.size == 3  # -50, -40 and -30 pA

    def test_rectification_does_not_change_rin(self) -> None:
        r = extract_passive(record("element6", STEPS, rc_cell(150.0, 20.0, rectification=1.8)))
        assert r.rin == pytest.approx(150.0, rel=0.005)

    def test_failed_time_constant_is_nan_not_huge(self) -> None:
        """A drifting response has no time constant; it must not return a large number."""

        def drift(amp: float, t: np.ndarray) -> np.ndarray:
            return REST + amp * 0.05 * t

        r = extract_passive(record("element6", STEPS, drift))
        assert np.isnan(r.tau) or r.tau < 200.0
        assert np.isnan(r.capacitance) == np.isnan(r.tau)

    def test_without_hyperpolarising_steps(self) -> None:
        r = extract_passive(record("element6", [10.0, 20.0, 30.0], rc_cell()))
        assert np.isnan([r.rin, r.tau, r.capacitance]).all()


# ---------------------------------------------------------------------------
# extract_sag
# ---------------------------------------------------------------------------


class TestExtractSag:
    @staticmethod
    def _sagging(fraction: float) -> Callable:
        def respond(amp: float, t: np.ndarray) -> np.ndarray:
            depth = 40.0
            v = -depth * (1 - np.exp(-t / 0.01))
            v += fraction * depth * (1 - np.exp(-np.clip(t - 0.1, 0, None) / 0.05))
            return REST + np.where(t < 1.0, v, 0.0)

        return respond

    @pytest.mark.parametrize("fraction", [0.0, 0.05, 0.2])
    def test_known_sag(self, fraction: float) -> None:
        r = extract_sag(record("element5", [-300.0] * 3, self._sagging(fraction)))
        assert isinstance(r, SagResult)
        np.testing.assert_allclose(r.sag_ratio, 100 * fraction, atol=0.5)
        np.testing.assert_allclose(r.stim_vec, -300.0)

    def test_no_deflection_is_nan(self) -> None:
        r = extract_sag(record("element5", [-300.0] * 2, lambda a, t: np.full(t.size, REST)))
        assert np.isnan(r.sag_ratio).all()


# ---------------------------------------------------------------------------
# process_all_protocols
# ---------------------------------------------------------------------------


def test_process_all_protocols(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each file goes to its extractor; unknown and unreadable files are skipped."""
    good = record("element1", [0.0, 50.0], rc_cell())
    good["header"]["StimulusLibrary"]["Stimuli"]["element6"] = _make_stim_element(
        0.25, 0.25, 1.0, 2, -50.0, 10.0
    )

    def fake_load(path: Path) -> dict:
        if "Sag" in path.name:
            raise OSError("truncated file")
        return good

    monkeypatch.setattr("hm2p.patching.io.load_wavesurfer", fake_load)
    for name in ("IV2_0001.h5", "Passive_0001.h5", "Sag_0001.h5", "notes.h5"):
        (tmp_path / name).touch()
    out = process_all_protocols(tmp_path)
    assert set(out) == {"iv", "passive"}


# ---------------------------------------------------------------------------
# Tests for extract_ramp
# ---------------------------------------------------------------------------


class TestExtractRamp:
    """Tests for extract_ramp."""

    def test_basic_ramp(self):
        # Ramp needs element3 in header but doesn't parse pulse params
        header = {
            "StimulationSampleRate": float(_SR),
            "StimulusLibrary": {
                "Stimuli": {
                    "element3": {
                        "Delegate": {
                            "Delay": "0.5",
                            "Duration": "2.0",
                            "EndTime": str(3.0 * _SR),
                            "Amplitude": "0.5",
                        }
                    }
                }
            },
        }
        trace = np.linspace(-70, -70, int(3.0 * _SR))  # 3s flat
        ws = {"traces": trace, "header": header}

        result = extract_ramp(ws)

        assert isinstance(result, RampResult)
        assert len(result.filtered) == len(trace)
        assert len(result.traces) == len(trace)
