"""Electrophysiology trace processing: filtering, sweeps, spike detection.

References
----------
Filter (4-pole Butterworth at 1 kHz, as in the 2022 MATLAB analysis):
    Chen & Regehr 2000. "Developmental remodeling of the retinogeniculate
    synapse." Neuron 28(3):955-966. doi:10.1016/S0896-6273(00)00166-5
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from .config import FILTER_CUTOFF, FILTER_ORDER, SAMPLE_RATE


def lowpass_filter(
    signal: np.ndarray,
    order: int = FILTER_ORDER,
    cutoff: float = FILTER_CUTOFF,
    fs: float = SAMPLE_RATE,
) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter.

    Parameters
    ----------
    signal : np.ndarray
        1-D input signal.
    order : int
        Filter order (number of poles).
    cutoff : float
        Cutoff frequency in Hz.
    fs : float
        Sampling rate in Hz.

    Returns
    -------
    np.ndarray
        Filtered signal, same shape as *signal*.

    Raises
    ------
    ValueError
        If *signal* is empty or *cutoff* >= Nyquist frequency.
    """
    if signal.size == 0:
        return signal.copy()

    nyq = fs / 2.0
    if cutoff >= nyq:
        raise ValueError(f"Cutoff ({cutoff} Hz) must be below the Nyquist frequency ({nyq} Hz).")

    b, a = butter(order, cutoff / nyq, btype="low")
    # padlen must be < signal length; filtfilt default is 3 * max(len(a), len(b))
    padlen = min(3 * max(len(a), len(b)), signal.size - 1)
    return filtfilt(b, a, signal, padlen=padlen)


def deconcat_traces(
    filtered: np.ndarray,
    delay: int,
    delay_bp: int,
    pulse_dur: int,
    n_pulses: int,
    sr: float,
) -> np.ndarray:
    """Slice a concatenated trace into per-sweep columns.

    Mirrors the MATLAB deconcatenation logic in ``ephys_intr.m``::

        startpoint = delay/2 : pulse_dur + delay_bp : trace_length
        endpoint   = startpoint(2) : pulse_dur + delay_bp : trace_length
        traces_deconc(:, t) = filtered(startpoint(t)+1 : endpoint(t))

    Parameters
    ----------
    filtered : np.ndarray
        1-D filtered concatenated trace.
    delay : int
        Pre-stimulus delay in *samples*.
    delay_bp : int
        Delay between pulses in *samples*.
    pulse_dur : int
        Pulse duration in *samples*.
    n_pulses : int
        Number of stimulus pulses (sweeps).
    sr : float
        Sampling rate in Hz (unused here but kept for API consistency).

    Returns
    -------
    np.ndarray
        2-D array of shape ``(samples_per_pulse, n_pulses)`` where each
        column is one deconcat sweep.
    """
    step = pulse_dur + delay_bp
    half_delay = delay // 2

    # Build start indices (0-based, matching MATLAB startpoint(t)+1 → Python [start:end])
    startpoints = np.arange(half_delay, len(filtered), step)
    # Endpoints start from the second startpoint
    endpoints = np.arange(half_delay + step, len(filtered) + 1, step)

    n_available = min(len(startpoints), len(endpoints), n_pulses)

    # Determine samples per sweep from first pair
    samples_per_sweep = endpoints[0] - startpoints[0]

    traces = np.empty((samples_per_sweep, n_available), dtype=filtered.dtype)
    for t in range(n_available):
        traces[:, t] = filtered[startpoints[t] : startpoints[t] + samples_per_sweep]

    return traces


def build_stim_vector(first_amp: float, amp_change: float, n_pulses: int) -> np.ndarray:
    """Build the stimulus amplitude vector for a step protocol.

    Matches the MATLAB expression::

        stimvec = [firstamp : ampch : (pulsenr * ampch + (firstamp - ampch))]

    Parameters
    ----------
    first_amp : float
        Amplitude of the first pulse (pA or nA).
    amp_change : float
        Amplitude increment per pulse.
    n_pulses : int
        Number of pulses.

    Returns
    -------
    np.ndarray
        1-D array of length *n_pulses* with stimulus amplitudes.
    """
    return np.arange(n_pulses) * amp_change + first_amp


def detect_spikes(
    trace: np.ndarray,
    sr: float,
    min_peak_mv: float = -20.0,
    min_prominence_mv: float = 15.0,
) -> np.ndarray:
    """Indices of the action potential peaks in a voltage trace.

    A spike is a peak of at least *min_peak_mv* that stands at least
    *min_prominence_mv* above its surroundings. Both are absolute, so whether a
    peak counts does not depend on the largest peak in the same sweep.

    Parameters
    ----------
    trace : np.ndarray
        1-D membrane voltage in mV, not filtered.
    sr : float
        Sampling rate in Hz.
    min_peak_mv : float
        Lowest voltage a spike peak can have.
    min_prominence_mv : float
        Smallest rise above the surrounding trace.

    Returns
    -------
    np.ndarray
        1-D int array of peak indices, empty if there is no spike.
    """
    peaks, _ = find_peaks(
        np.asarray(trace, dtype=np.float64),
        height=min_peak_mv,
        prominence=min_prominence_mv,
        distance=max(1, int(0.0015 * sr)),
    )
    return np.asarray(peaks, dtype=np.intp)


def resting_potential(voltage: np.ndarray, first_onset: int, sr: float) -> float:
    """Resting potential from the baseline before the first pulse of a recording.

    Median of the 210 ms that end 10 ms before the pulse. Baselines between
    later pulses are not used, because they follow the response to the previous
    one.

    Parameters
    ----------
    voltage : np.ndarray
        1-D unfiltered voltage of the whole recording, in mV.
    first_onset : int
        Sample at which the first pulse starts.
    sr : float
        Sampling rate in Hz.

    Returns
    -------
    float
        Voltage in mV, NaN if there is no baseline.
    """
    window = voltage[max(0, first_onset - int(0.22 * sr)) : max(0, first_onset - int(0.01 * sr))]
    return float(np.median(window)) if window.size else float("nan")
