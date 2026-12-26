"""Action potential detection result and shape measures.

Every measure is taken from the unfiltered voltage trace:

- threshold: voltage where dV/dt first reaches 20 V/s on the way to the peak;
- amplitude: peak minus threshold;
- half-width: width at half the amplitude, interpolated between samples;
- upstroke, downstroke: largest and smallest dV/dt around the peak;
- trough: lowest voltage in the 10 ms after the peak, or up to the next spike;
- after-hyperpolarisation: threshold minus trough. The fixed window keeps it
  independent of the firing rate.

These follow common practice for current-clamp feature extraction:

Gouwens et al. 2019. "Classification of electrophysiological and morphological
neuron types in the mouse visual cortex." Nature Neuroscience 22:1182-1195.
doi:10.1038/s41593-019-0417-0. Code: https://github.com/AllenInstitute/ipfx

The 2022 MATLAB analysis used the PANDORA toolbox (Günay et al. 2009.
"Database analysis of simulated and recorded electrophysiological datasets with
PANDORA's toolbox." Neuroinformatics 7:93-111. doi:10.1007/s12021-009-9048-z.
Code: https://github.com/cengique/pandora-matlab). It measured the second spike
after a 1 kHz low-pass filter, so its values are not directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hm2p.patching.ephys import detect_spikes

#: dV/dt (V/s) that marks the spike threshold.
THRESHOLD_SLOPE = 20.0
#: How far before the peak the threshold is looked for (s).
_PRE_PEAK_S = 0.005
#: How far after the peak the trough is looked for (s).
_TROUGH_S = 0.010


@dataclass(frozen=True)
class Spike:
    """One action potential. Indices are samples from the start of the segment."""

    peak_index: int
    threshold_index: int
    threshold: float  # mV
    peak: float  # mV
    trough: float  # mV
    amplitude: float  # mV
    half_width: float  # ms
    upstroke: float  # V/s
    downstroke: float  # V/s, negative
    ahp: float  # mV


def measure_spikes(voltage: np.ndarray, sr: float) -> list[Spike]:
    """Detect the spikes in a voltage segment and measure their shape.

    Parameters
    ----------
    voltage : np.ndarray
        Unfiltered membrane voltage in mV, shape ``(N,)``.
    sr : float
        Sampling rate in Hz.

    Returns
    -------
    list[Spike]
        In time order; empty if there is no spike.
    """
    v = np.asarray(voltage, dtype=np.float64)
    peaks = detect_spikes(v, sr)
    if peaks.size == 0:
        return []
    dvdt = np.gradient(v) * sr / 1000.0  # mV per sample -> V/s
    spikes = []
    for i, pk in enumerate(peaks):
        lo = max(pk - int(_PRE_PEAK_S * sr), int(peaks[i - 1]) + 1 if i else 0)
        fastest = lo + int(np.argmax(dvdt[lo : pk + 1]))
        start = fastest
        while start > lo and dvdt[start - 1] >= THRESHOLD_SLOPE:
            start -= 1

        hi = min(v.size - 1, pk + int(_TROUGH_S * sr))
        if i + 1 < peaks.size:
            hi = min(hi, int(peaks[i + 1]) - int(0.001 * sr))
        hi = max(hi, pk + 1)
        trough = pk + int(np.argmin(v[pk : hi + 1]))

        amplitude = v[pk] - v[start]
        spikes.append(
            Spike(
                peak_index=int(pk),
                threshold_index=int(start),
                threshold=float(v[start]),
                peak=float(v[pk]),
                trough=float(v[trough]),
                amplitude=float(amplitude),
                half_width=_width_at(v, v[start] + amplitude / 2.0, start, int(pk), hi)
                / sr
                * 1000.0,
                upstroke=float(dvdt[start : pk + 1].max()),
                downstroke=float(dvdt[pk : trough + 1].min()),
                ahp=float(v[start] - v[trough]),
            )
        )
    return spikes


def _width_at(v: np.ndarray, level: float, start: int, peak: int, end: int) -> float:
    """Width of the spike at *level*, in samples, interpolated on both sides."""
    a = peak
    while a > start and v[a - 1] >= level:
        a -= 1
    b = peak
    while b < end and v[b + 1] >= level:
        b += 1
    rise = float(a)
    if a > 0 and v[a - 1] < level:
        rise = (a - 1) + (level - v[a - 1]) / (v[a] - v[a - 1])
    fall = float(b)
    if b + 1 < v.size and v[b + 1] < level:
        fall = b + (v[b] - level) / (v[b] - v[b + 1])
    return float(fall - rise)
