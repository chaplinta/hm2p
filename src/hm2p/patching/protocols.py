"""Protocol-specific extraction from WaveSurfer patch-clamp recordings.

Five current-clamp protocols, each a train of square pulses in one sweep:

- **IV**: steps from hyperpolarising to strongly depolarising current
- **Rheobase**: small depolarising steps up to the first spike and beyond
- **Passive**: small steps around zero, for input resistance and time constant
- **Sag**: repeated large hyperpolarising steps
- **Ramp**: ramping current

All windows are placed relative to the onset of each pulse in the unfiltered
trace. Each extractor reads a ``ws_data`` dict as returned by
``hm2p.patching.io.load_wavesurfer``.

The stimulus names and header positions follow the 2022 MATLAB analysis
(``old-penk-patching/ephys/ephys_intr.m``). Its measurement windows are not
used: its baseline for the input resistance included the first half of the
response (see ``docs/patching-review/ephys.html``).
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

from hm2p.patching.ephys import (
    build_stim_vector,
    deconcat_traces,
    lowpass_filter,
    resting_potential,
)
from hm2p.patching.spike_features import Spike, measure_spikes

logger = logging.getLogger(__name__)

#: Baseline before each pulse (s).
_BASELINE_S = 0.1
#: The steady state is the last quarter of the pulse.
_STEADY_STATE_FROM = 0.75
#: The sag minimum is looked for in this first part of the pulse.
_SAG_MIN_UNTIL = 0.3
#: Smallest response (mV) for which a sag ratio is defined.
_SAG_MIN_DEPTH_MV = 0.1
#: Steps used for the time constant (pA) and the part of the response fitted (s).
_TAU_MAX_STEP = -30.0
_TAU_WINDOW_S = (0.0005, 0.1)
#: Time constants outside this range (ms) are failed fits.
_TAU_RANGE_MS = (1.0, 200.0)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class IVResult:
    """Results from IV protocol extraction."""

    traces: np.ndarray  # (samples_per_pulse, n_pulses), unfiltered
    stim_vec: np.ndarray  # (n_pulses,) in pA
    spike_counts: np.ndarray  # (n_pulses,), spikes during the pulse
    rmp: float  # resting membrane potential in mV
    spikes: list[list[Spike]] = field(default_factory=list)  # per pulse, from pulse onset
    sample_rate: float = float("nan")

    def spike_times_s(self) -> list[np.ndarray]:
        """Spike peak times in seconds from pulse onset, one array per pulse."""
        return [np.array([s.peak_index for s in p]) / self.sample_rate for p in self.spikes]


@dataclass
class RheobaseResult:
    """Results from rheobase protocol extraction."""

    traces: np.ndarray  # (samples_per_pulse, n_pulses), unfiltered
    stim_vec: np.ndarray  # (n_pulses,) in pA
    spike_counts: np.ndarray  # (n_pulses,), spikes during the pulse
    rheo_current: float  # first step with a spike, in pA
    rmp: float
    first_spike: Spike  # first spike of the rheobase step
    at_floor: bool = False  # fired at the smallest step, so the rheobase is an upper bound


@dataclass
class PassiveResult:
    """Results from passive protocol extraction."""

    traces: np.ndarray  # (samples_per_pulse, n_pulses), unfiltered
    stim_vec: np.ndarray  # (n_pulses,) in pA
    rin: float  # input resistance in MOhm, hyperpolarising steps
    tau: float  # membrane time constant in ms, median over the fitted steps
    tau_steps: np.ndarray  # time constant of each fitted step (ms), NaN where the fit failed
    capacitance: float  # tau / rin in pF
    rmp: float


@dataclass
class SagResult:
    """Results from sag protocol extraction."""

    traces: np.ndarray  # (samples_per_pulse, n_pulses), unfiltered
    stim_vec: np.ndarray
    sag_ratio: np.ndarray  # sag ratio per pulse (%)
    rmp: float


@dataclass
class RampResult:
    """Results from ramp protocol extraction."""

    traces: np.ndarray
    filtered: np.ndarray


# ---------------------------------------------------------------------------
# Stimulus parameter parsing
# ---------------------------------------------------------------------------


def _parse_stim_params(header: dict, element_key: str, sr: float) -> dict:
    """Extract stimulus parameters from the WaveSurfer HDF5 header.

    The MATLAB code reads from paths like::

        header.StimulusLibrary.Stimuli.<element_key>.Delegate.<param>

    Parameters
    ----------
    header : dict
        The ``ws_data["header"]`` dictionary from a loaded WaveSurfer file.
    element_key : str
        Stimulus element name, e.g. ``"element1"`` for IV.
    sr : float
        Sampling rate in Hz.

    Returns
    -------
    dict
        Keys: ``delay``, ``delay_bp``, ``pulse_dur``, ``n_pulses``,
        ``first_amp``, ``amp_change`` (all in samples where applicable,
        amplitudes in native units).
    """
    stim = header["StimulusLibrary"]["Stimuli"][element_key]["Delegate"]

    def _num(val: Any) -> float:
        """Convert a value that may be bytes, str, or numeric to float."""
        if isinstance(val, (bytes, np.bytes_)):
            val = val.decode("utf-8")
        if isinstance(val, str):
            return float(val)
        return float(val)

    delay = _num(stim["Delay"]) * sr
    delay_bp = _num(stim["DelayBetweenPulses"]) * sr
    n_pulses = int(_num(stim["PulseCount"]))
    pulse_dur = _num(stim["PulseDuration"]) * sr
    first_amp = _num(stim["FirstPulseAmplitude"])
    amp_change = _num(stim["AmplitudeChangePerPulse"])

    return {
        "delay": int(round(delay)),
        "delay_bp": int(round(delay_bp)),
        "pulse_dur": int(round(pulse_dur)),
        "n_pulses": n_pulses,
        "first_amp": first_amp,
        "amp_change": amp_change,
    }


# ---------------------------------------------------------------------------
# Pulses
# ---------------------------------------------------------------------------


@dataclass
class _Pulses:
    """The pulse train of one recording."""

    voltage: np.ndarray  # unfiltered, whole recording
    sr: float
    stim: np.ndarray  # pA, complete pulses only
    onsets: np.ndarray  # samples, complete pulses only
    duration: int  # samples
    traces: np.ndarray  # one column per pulse

    @property
    def rmp(self) -> float:
        return resting_potential(self.voltage, int(self.onsets[0]), self.sr)

    def baseline(self) -> np.ndarray:
        """Mean voltage just before each pulse."""
        n = int(_BASELINE_S * self.sr)
        return np.array([self.voltage[max(0, on - n) : on].mean() for on in self.onsets])

    def steady_state(self, voltage: np.ndarray | None = None) -> np.ndarray:
        """Mean voltage over the last quarter of each pulse."""
        v = self.voltage if voltage is None else voltage
        start = int(_STEADY_STATE_FROM * self.duration)
        return np.array([v[on + start : on + self.duration].mean() for on in self.onsets])

    def spikes(self) -> list[list[Spike]]:
        """Spikes whose peak falls within each pulse."""
        pad = int(0.005 * self.sr)  # room to measure a spike at the very end
        return [
            [
                s
                for s in measure_spikes(self.voltage[on : on + self.duration + pad], self.sr)
                if s.peak_index < self.duration
            ]
            for on in self.onsets
        ]


def _read_pulses(ws_data: dict, element_key: str, constant_amplitude: bool = False) -> _Pulses:
    """Locate the pulses described by one stimulus of the header."""
    sr = float(ws_data["header"]["StimulationSampleRate"])
    p = _parse_stim_params(ws_data["header"], element_key, sr)
    voltage = np.asarray(ws_data["traces"], dtype=np.float64)
    onsets = p["delay"] + np.arange(p["n_pulses"]) * (p["pulse_dur"] + p["delay_bp"])
    complete = onsets + p["pulse_dur"] <= voltage.size
    if not complete.any():
        raise ValueError("The recording is shorter than its first pulse.")
    step = 0.0 if constant_amplitude else p["amp_change"]
    return _Pulses(
        voltage=voltage,
        sr=sr,
        stim=build_stim_vector(p["first_amp"], step, p["n_pulses"])[complete],
        onsets=onsets[complete],
        duration=p["pulse_dur"],
        traces=deconcat_traces(
            voltage, p["delay"], p["delay_bp"], p["pulse_dur"], p["n_pulses"], sr
        ),
    )


# ---------------------------------------------------------------------------
# Protocol extractors
# ---------------------------------------------------------------------------


def extract_iv(ws_data: dict) -> IVResult:
    """Extract the IV protocol: spikes per pulse and the resting potential.

    Reads the stimulus from header ``element1``.

    Parameters
    ----------
    ws_data : dict
        Loaded WaveSurfer data with keys ``"traces"`` (raw voltage, 1-D) and
        ``"header"`` (nested dict of HDF5 header).

    Returns
    -------
    IVResult
    """
    pulses = _read_pulses(ws_data, "element1")
    spikes = pulses.spikes()
    return IVResult(
        traces=pulses.traces,
        stim_vec=pulses.stim,
        spike_counts=np.array([len(s) for s in spikes], dtype=np.intp),
        rmp=pulses.rmp,
        spikes=spikes,
        sample_rate=pulses.sr,
    )


def extract_rheobase(ws_data: dict) -> RheobaseResult:
    """Extract the rheobase: the first pulse with at least one spike.

    Reads the stimulus from header ``element9``.

    Parameters
    ----------
    ws_data : dict
        Loaded WaveSurfer data.

    Returns
    -------
    RheobaseResult

    Raises
    ------
    ValueError
        If no spikes are found in any pulse.
    """
    pulses = _read_pulses(ws_data, "element9")
    spikes = pulses.spikes()
    counts = np.array([len(s) for s in spikes], dtype=np.intp)
    fired = np.flatnonzero(counts > 0)
    if fired.size == 0:
        raise ValueError("No spikes found in any rheobase sweep.")
    first = int(fired[0])
    return RheobaseResult(
        traces=pulses.traces,
        stim_vec=pulses.stim,
        spike_counts=counts,
        rheo_current=float(pulses.stim[first]),
        rmp=pulses.rmp,
        first_spike=spikes[first][0],
        at_floor=first == 0,
    )


def extract_passive(ws_data: dict) -> PassiveResult:
    """Extract passive membrane properties from the small steps.

    Reads the stimulus from header ``element6``.

    - Input resistance: slope of the steady-state deflection (last quarter of
      the pulse minus the 100 ms before it) against current, over the
      hyperpolarising steps. Depolarising steps are left out because the
      response grows with depolarisation and some cells fire.
    - Time constant: single exponential fitted from 0.5 to 100 ms after the
      onset of each step of -30 pA or more negative; median over the steps.
    - Capacitance: time constant divided by input resistance.

    Parameters
    ----------
    ws_data : dict
        Loaded WaveSurfer data.

    Returns
    -------
    PassiveResult
        Values that cannot be measured are NaN.
    """
    pulses = _read_pulses(ws_data, "element6")
    deflection = pulses.steady_state() - pulses.baseline()
    down = pulses.stim < 0
    rin = float("nan")
    if down.sum() >= 2:
        # mV / pA is GOhm
        rin = float(np.polyfit(pulses.stim[down], deflection[down], 1)[0] * 1000.0)

    first, last = (int(t * pulses.sr) for t in _TAU_WINDOW_S)
    tau_steps = np.array(
        [
            _fit_time_constant(
                pulses.voltage[on + first : on + min(last, pulses.duration)], pulses.sr
            )
            for on in pulses.onsets[pulses.stim <= _TAU_MAX_STEP]
        ]
    )
    tau = float(np.nanmedian(tau_steps)) if np.isfinite(tau_steps).any() else float("nan")
    return PassiveResult(
        traces=pulses.traces,
        stim_vec=pulses.stim,
        rin=rin,
        tau=tau,
        tau_steps=tau_steps,
        capacitance=tau / rin * 1000.0 if rin > 0 else float("nan"),
        rmp=pulses.rmp,
    )


def _fit_time_constant(response: np.ndarray, sr: float) -> float:
    """Time constant (ms) of a single exponential, NaN if the fit fails."""

    def model(t: np.ndarray, v_inf: float, a: float, tau: float) -> np.ndarray:
        return v_inf + a * np.exp(-t / tau)

    t_ms = np.arange(response.size) / sr * 1000.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)  # the range check decides
            popt, _ = curve_fit(
                model,
                t_ms,
                response,
                p0=[response[-1], response[0] - response[-1], 15.0],
                maxfev=20000,
            )
    except (RuntimeError, ValueError, TypeError):
        return float("nan")
    tau = float(popt[2])
    return tau if _TAU_RANGE_MS[0] < tau < _TAU_RANGE_MS[1] else float("nan")


def extract_sag(ws_data: dict) -> SagResult:
    """Extract the sag ratio from the large hyperpolarising pulses.

    Reads the stimulus from header ``element5``. The ratio of each pulse is
    ``100 * (Vss - Vmin) / (Vbase - Vmin)``: *Vbase* is the mean of the 100 ms
    before the pulse, *Vmin* the minimum in its first 30 % and *Vss* the mean of
    its last quarter. *Vmin* and *Vss* are read after a 1 kHz low-pass filter so
    that single noisy samples do not set the minimum.

    Parameters
    ----------
    ws_data : dict
        Loaded WaveSurfer data.

    Returns
    -------
    SagResult
    """
    pulses = _read_pulses(ws_data, "element5", constant_amplitude=True)
    smooth = lowpass_filter(pulses.voltage, fs=pulses.sr)
    until = int(_SAG_MIN_UNTIL * pulses.duration)
    v_min = np.array([smooth[on : on + until].min() for on in pulses.onsets])
    depth = pulses.baseline() - v_min
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            depth > _SAG_MIN_DEPTH_MV,
            100.0 * (pulses.steady_state(smooth) - v_min) / depth,
            np.nan,
        )
    return SagResult(traces=pulses.traces, stim_vec=pulses.stim, sag_ratio=ratio, rmp=pulses.rmp)


def extract_ramp(ws_data: dict) -> RampResult:
    """Extract ramp protocol data.

    Reads from header ``element3``. Simply filters the trace; no
    deconcatenation is needed for ramp protocols.

    Parameters
    ----------
    ws_data : dict
        Loaded WaveSurfer data.

    Returns
    -------
    RampResult
    """
    sr = float(ws_data["header"]["StimulationSampleRate"])

    filtered = lowpass_filter(ws_data["traces"], fs=sr)

    return RampResult(
        traces=ws_data["traces"],
        filtered=filtered,
    )


# ---------------------------------------------------------------------------
# Protocol identification and batch processing
# ---------------------------------------------------------------------------


def identify_protocol(filename: str) -> str:
    """Identify the protocol type from a WaveSurfer filename.

    The MATLAB code uses ``contains(stimuli_type, 'IV')``, etc.

    Parameters
    ----------
    filename : str
        Filename (not full path) of the WaveSurfer H5 file.

    Returns
    -------
    str
        One of ``"iv"``, ``"rheobase"``, ``"passive"``, ``"sag"``, ``"ramp"``,
        or ``"unknown"``.
    """
    name_lower = filename.lower()
    # Order matters: check more specific names first
    if "rheobase" in name_lower:
        return "rheobase"
    if "passive" in name_lower:
        return "passive"
    if "sag" in name_lower:
        return "sag"
    if "ramp" in name_lower:
        return "ramp"
    if "iv" in name_lower:
        return "iv"
    return "unknown"


def process_all_protocols(h5_dir: Path) -> dict:
    """Find all H5 files in a directory, identify protocols, and extract each.

    Parameters
    ----------
    h5_dir : Path
        Directory containing WaveSurfer ``.h5`` files.

    Returns
    -------
    dict
        Keys are protocol names (``"iv"``, ``"rheobase"``, etc.), values are
        the corresponding result dataclasses. Missing protocols are not included.
    """
    from hm2p.patching.io import load_wavesurfer

    h5_dir = Path(h5_dir)
    results: dict = {}

    extractors = {
        "iv": extract_iv,
        "rheobase": extract_rheobase,
        "passive": extract_passive,
        "sag": extract_sag,
        "ramp": extract_ramp,
    }

    for h5_file in sorted(h5_dir.glob("*.h5")):
        protocol = identify_protocol(h5_file.name)
        if protocol == "unknown":
            logger.warning("Unknown protocol for file: %s", h5_file.name)
            continue

        try:
            ws_data = load_wavesurfer(h5_file)
            results[protocol] = extractors[protocol](ws_data)
            logger.info("Extracted %s from %s", protocol, h5_file.name)
        except Exception:
            logger.exception("Failed to extract %s from %s", protocol, h5_file.name)

    return results
