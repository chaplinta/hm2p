"""Stage 4 — calcium transients with a start, a peak and an end.

A second event detector beside the percentile noise model of
``hm2p.calcium.events``. That detector sets its noise level from percentiles
of the trace itself, so the level a transient has to reach rises with the
activity of the cell and the number of events per cell is close to constant
(``docs/calcium-transients.md``). The rule here refers the threshold to the
frame-to-frame noise of the ROI, which does not depend on activity, counts
the transients of a burst one by one, and measures each of them.

Rule, per ROI:

1. Noise: median absolute deviation of the frame-to-frame differences of
   dF/F, divided by sqrt(2) (as a Gaussian SD). Frames where the
   neuropil-corrected trace is at its floor (FISSA output is exactly 0 in
   part of every recording) and masked frames are left out.
2. Resting level: the most common value of the trace smoothed with a Gaussian
   of one frame (mode of a histogram with bins of a quarter of the noise).
3. A transient is a peak of the smoothed trace that is at least ``k`` noise
   SDs above the resting level and stands out from the trace around it by at
   least ``k`` SDs (peak prominence). Peaks closer than 0.3 s are one
   transient. A transient is not reported if its largest value is on a masked
   frame, or if it rises less than ``k`` SDs above its own base (see 4).
4. Measures, on the unsmoothed trace unless stated:
   base       level just before the rise (median of the three frames ending
              at the lowest point of the smoothed trace in the 3 s before the
              peak, or since the previous peak), not below the resting level
   onset      where the line through the steepest rise between that lowest
              point and the peak meets the base level (sub-frame)
   amplitude  largest value within one frame of the peak, minus base
   half-decay time from the peak until the smoothed trace has come half-way
              back to base (interpolated); for a transient so brief that the
              smoothed trace is at that level already at the peak, the
              unsmoothed trace is followed
   end        first time after the peak that the smoothed trace is down to
              20 % of the amplitude above base, or to within one noise SD of
              base if that is higher; if the next transient starts first, the
              transient is flagged ``cut`` and has no end
   width      full width at half amplitude (half-rise on the unsmoothed
              trace to half-decay)

The threshold ``k`` = 5 was chosen on the stage 4 run of 2026-12-18: the same
rule applied to the mirror image of ``F_raw - 0.7 * Fneu_raw`` gives 5 to 6 %
as many transients as the trace itself in most soma and 2 % in dendrites.

References (parts of the rule; the rule as a whole is this project's):
    Mukamel, Nimmerjahn & Schnitzer 2009. "Automated analysis of cellular
    signals from large-scale calcium imaging data." Neuron 63(6):747-760.
    doi:10.1016/j.neuron.2009.08.009 (noise from frame differences)

    Rupprecht et al. 2021. "A database and deep learning toolbox for
    noise-optimized, generalized spike inference from calcium imaging."
    Nature Neuroscience 24:1324-1337. doi:10.1038/s41593-021-00895-5
    https://github.com/HelmchenLabSoftware/Cascade (noise level from the
    median absolute frame-to-frame difference)

    Dombeck et al. 2010. "Functional imaging of hippocampal place cells at
    cellular resolution during virtual navigation." Nature Neuroscience
    13:1433-1440. doi:10.1038/nn.2648 (false-positive rate from
    negative-going transients, used to choose ``k``)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

THRESHOLD_SD: float = 5.0
SMOOTH_SIGMA_FRAMES: float = 1.0
MIN_SEPARATION_S: float = 0.3
LOOK_BACK_S: float = 3.0
END_FRACTION: float = 0.2
MIN_NOISE_DIFFS: int = 50
MAX_PASSES: int = 5
METHOD = "peak >= k noise SD above rest with prominence >= k SD (hm2p.calcium.transients)"


@dataclass
class Transients:
    """Transients of one ROI. Frame positions are sub-frame floats where stated."""

    peak_frame: np.ndarray  # (n,) int — frame of the largest value
    onset_frame: np.ndarray  # (n,) float — start of the rise (sub-frame)
    end_frame: np.ndarray  # (n,) float — end (sub-frame); NaN if cut
    amplitude: np.ndarray  # (n,) float — peak minus base (dF/F)
    base: np.ndarray  # (n,) float — level before the rise (dF/F)
    half_decay_s: np.ndarray  # (n,) float — peak to half-way back; NaN if cut before
    width_s: np.ndarray  # (n,) float — full width at half amplitude
    rise_s: np.ndarray  # (n,) float — onset to peak
    cut: np.ndarray  # (n,) bool — next transient started before the end
    noise_sd: float  # frame-to-frame noise of the ROI (dF/F)
    resting_level: float  # most common value of the smoothed trace (dF/F)
    threshold: float  # resting_level + k * noise_sd (dF/F)
    mask: np.ndarray  # (n_frames,) bool — True from onset to end


def noise_sd(trace: np.ndarray, ok: np.ndarray | None = None) -> float:
    """Frame-to-frame noise: MAD of the first differences / sqrt(2), as a Gaussian SD.

    Args:
        trace: (n_frames,) dF/F.
        ok: optional (n_frames,) bool — frames to use; a difference counts if
            both of its frames do.

    Returns:
        Noise SD, or NaN with fewer than ``MIN_NOISE_DIFFS`` usable differences.
    """
    x = np.asarray(trace, dtype=np.float64)
    d = np.diff(x)
    if ok is not None:
        k = np.asarray(ok, dtype=bool)
        d = d[k[1:] & k[:-1]]
    d = d[np.isfinite(d)]
    if d.size < MIN_NOISE_DIFFS:
        return float("nan")
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def resting_level(values: np.ndarray, sd: float) -> float:
    """Most common value: mode of a histogram with bins of ``sd / 4``.

    The histogram spans the 1st to 99th percentile and is smoothed over five
    bins. Unlike the median, the mode does not move up when the cell is
    active for a large part of the recording.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    lo, hi = np.percentile(v, [1, 99])
    if not hi > lo:
        return float(lo)
    n = int(np.clip((hi - lo) / max(sd / 4.0, 1e-9), 8, 4000))
    h, edges = np.histogram(v, bins=n, range=(lo, hi))
    h = np.convolve(h, np.ones(5) / 5.0, "same")
    j = int(np.argmax(h))
    return float((edges[j] + edges[j + 1]) / 2.0)


def find_peaks_above_noise(
    smoothed: np.ndarray, centre: float, sd: float, fps: float, k: float = THRESHOLD_SD
) -> np.ndarray:
    """Frames of the peaks at least ``k * sd`` above *centre* with prominence ``k * sd``."""
    thr = k * sd
    peaks, _ = signal.find_peaks(
        smoothed,
        height=centre + thr,
        prominence=thr,
        distance=max(1, round(MIN_SEPARATION_S * fps)),
    )
    return np.asarray(peaks, dtype=np.int64)


def _cross_down(y: np.ndarray, start: int, level: float, stop: int) -> float:
    """First sub-frame position after *start* where y falls to *level*; NaN if none."""
    for j in range(start + 1, stop):
        if y[j] <= level:
            a, b = y[j - 1], y[j]
            return float(j - 1 + (a - level) / (a - b)) if a != b else float(j)
    return float("nan")


def _cross_up(y: np.ndarray, start: int, level: float, stop: int) -> float:
    """Last sub-frame position at or before *stop* where y rises through *level*; NaN if none."""
    for j in range(stop, start, -1):
        if y[j - 1] < level <= y[j]:
            a, b = y[j - 1], y[j]
            return float(j - 1 + (level - a) / (b - a))
    return float("nan")


def _decay_crossing(x: np.ndarray, s: np.ndarray, peak: int, level: float, stop: int) -> float:
    """Sub-frame position after *peak* where the trace has come down to *level*.

    The smoothed trace *s* is followed, because a single noisy frame would end
    the decay early. A transient of one or two frames is lowered by the
    smoothing so far that *s* can be at or below the level already at the
    peak; the unsmoothed trace *x* is followed in that case. The result is
    never before the peak.
    """
    y = s if s[peak] > level else x
    if y[peak] <= level:
        return float(peak)
    return _cross_down(y, peak, level, stop)


def measure_transients(
    trace: np.ndarray, peaks: np.ndarray, sd: float, fps: float, centre: float
) -> dict[str, np.ndarray]:
    """Base, onset, amplitude, half-decay, end and width of each transient.

    Args:
        trace: (n_frames,) dF/F, unsmoothed.
        peaks: (n,) int — peak frames in increasing order (``find_peaks_above_noise``).
        sd: noise SD of the ROI.
        fps: imaging frame rate (Hz).
        centre: resting level of the ROI; the base is not taken below it.

    Returns:
        Dict of (n,) arrays: ``peak_frame`` (int), ``onset_frame``, ``end_frame``
        (frames, sub-frame; end is NaN where ``cut``), ``amplitude``, ``base``
        (dF/F), ``half_decay_s``, ``width_s``, ``rise_s`` (seconds) and ``cut`` (bool).
    """
    x = np.asarray(trace, dtype=np.float64)
    s = ndimage.gaussian_filter1d(x, SMOOTH_SIGMA_FRAMES)
    n_frames = x.size
    back = round(LOOK_BACK_S * fps)
    n = len(peaks)
    out = {
        "peak_frame": np.zeros(n, dtype=np.int64),
        "onset_frame": np.zeros(n),
        "end_frame": np.full(n, np.nan),
        "amplitude": np.zeros(n),
        "base": np.zeros(n),
        "half_decay_s": np.full(n, np.nan),
        "width_s": np.full(n, np.nan),
        "rise_s": np.zeros(n),
        "cut": np.zeros(n, dtype=bool),
    }
    prev_peak = -1
    for i, p in enumerate(peaks):
        p = int(p)
        lo = max(p - back, prev_peak + 1, 0)
        trough = lo + int(np.argmin(s[lo : p + 1])) if p > lo else p
        base = max(float(np.median(x[max(trough - 2, 0) : trough + 1])), centre)
        q = int(np.clip(p, 1, n_frames - 2))
        peak = q - 1 + int(np.argmax(x[q - 1 : q + 2]))
        amp = float(x[peak] - base)
        # onset: tangent through the steepest rise, extended down to the base level
        rise = np.diff(x[trough : peak + 1])
        if rise.size and rise.max() > 0:
            j = trough + int(np.argmax(rise))  # steepest rise is between j and j + 1
            slope = x[j + 1] - x[j]
            onset = (j + 0.5) - ((x[j] + x[j + 1]) / 2.0 - base) / slope
            onset = float(np.clip(onset, trough - 1, j + 1))
        else:
            onset = float(trough)
        nxt = int(peaks[i + 1]) if i + 1 < n else n_frames
        half = base + amp / 2.0
        t_half = _decay_crossing(x, s, peak, half, nxt)
        t_end = _decay_crossing(x, s, peak, base + max(sd, END_FRACTION * amp), nxt)
        t_up = _cross_up(x, trough, half, peak)
        out["peak_frame"][i] = peak
        out["onset_frame"][i] = onset
        out["end_frame"][i] = t_end
        out["amplitude"][i] = amp
        out["base"][i] = base
        out["half_decay_s"][i] = (t_half - peak) / fps
        out["width_s"][i] = (t_half - t_up) / fps
        out["rise_s"][i] = (peak - onset) / fps
        out["cut"][i] = not np.isfinite(t_end)
        prev_peak = p
    return out


def transient_mask(
    onset_frame: np.ndarray, end_frame: np.ndarray, peak_frame: np.ndarray, n_frames: int
) -> np.ndarray:
    """Frames inside a transient: from its onset to its end.

    A transient without an end (``cut``) runs to the onset of the next
    transient, or to its own peak if it is the last one.
    """
    mask = np.zeros(n_frames, dtype=bool)
    n = len(onset_frame)
    for i in range(n):
        a = int(np.floor(onset_frame[i]))
        if np.isfinite(end_frame[i]):
            b = int(np.ceil(end_frame[i]))
        elif i + 1 < n:
            b = int(np.floor(onset_frame[i + 1]))
        else:
            b = int(peak_frame[i]) + 1
        mask[max(a, 0) : max(min(b, n_frames), a + 1)] = True
    return mask


def detect_transients_single(
    dff_trace: np.ndarray,
    fps: float,
    above_floor: np.ndarray | None = None,
    bad_frames: np.ndarray | None = None,
    k: float = THRESHOLD_SD,
) -> Transients:
    """Transients of one ROI (see the module docstring).

    Args:
        dff_trace: (n_frames,) dF/F.
        fps: imaging frame rate (Hz).
        above_floor: optional (n_frames,) bool — frames where the
            neuropil-corrected trace is above its floor; noise and resting
            level are taken from these frames.
        bad_frames: optional (n_frames,) bool — masked frames; left out of the
            noise and resting level, and no transient is reported with its
            peak on one.
        k: threshold in noise SDs.
    """
    x = np.asarray(dff_trace, dtype=np.float64)
    n_frames = x.size
    good = np.ones(n_frames, bool) if bad_frames is None else ~np.asarray(bad_frames, dtype=bool)
    ok = good if above_floor is None else good & np.asarray(above_floor, dtype=bool)
    sd = noise_sd(x, ok)
    empty = measure_transients(x, np.zeros(0, dtype=np.int64), 1.0, fps, 0.0)
    if not np.isfinite(sd) or sd <= 0:
        return Transients(
            **empty,
            noise_sd=float("nan"),
            resting_level=float("nan"),
            threshold=float("nan"),
            mask=np.zeros(n_frames, bool),
        )
    s = ndimage.gaussian_filter1d(x, SMOOTH_SIGMA_FRAMES)
    centre = resting_level(s[ok], sd)
    peaks = find_peaks_above_noise(s, centre, sd, fps, k)
    peaks = peaks[good[peaks]]
    m = measure_transients(x, peaks, sd, fps, centre)
    # A peak is dropped if its largest value is on a masked frame (it can be one
    # frame from the detected peak) or if it rises less than k SDs above its own
    # base (a ripple on a plateau, or the frames after a single dark frame). The
    # others are measured again, because their neighbours have changed.
    for _ in range(MAX_PASSES):
        keep = good[m["peak_frame"]] & (m["amplitude"] >= k * sd)
        if keep.all():
            break
        peaks = peaks[keep]
        m = measure_transients(x, peaks, sd, fps, centre)
    keep = good[m["peak_frame"]] & (m["amplitude"] >= k * sd)
    m = {name: v[keep] for name, v in m.items()}
    return Transients(
        **m,
        noise_sd=sd,
        resting_level=centre,
        threshold=centre + k * sd,
        mask=transient_mask(m["onset_frame"], m["end_frame"], m["peak_frame"], n_frames),
    )


def frame_to_time(frame: np.ndarray, frame_times: np.ndarray) -> np.ndarray:
    """Time of a (sub-frame) frame position, by interpolation of ``frame_times``.

    The result has the convention of ``frame_times`` (in ca.h5: the time each
    frame ends). NaN positions give NaN. No correction is made for where in
    the frame the ROI is scanned.
    """
    ft = np.asarray(frame_times, dtype=np.float64)
    f = np.asarray(frame, dtype=np.float64)
    out = np.full(f.shape, np.nan)
    fin = np.isfinite(f)
    out[fin] = np.interp(f[fin], np.arange(ft.size), ft)
    return out


def detect_transients(
    dff: np.ndarray,
    fps: float,
    frame_times: np.ndarray,
    f_corr: np.ndarray | None = None,
    bad_frames: np.ndarray | None = None,
    k: float = THRESHOLD_SD,
) -> dict[str, np.ndarray]:
    """Transients of every ROI, as the datasets stage 4 writes to ca.h5.

    Args:
        dff: (n_rois, n_frames) dF/F.
        fps: imaging frame rate (Hz).
        frame_times: (n_frames,) or longer — time of each frame (s).
        f_corr: optional (n_rois, n_frames) neuropil-corrected fluorescence;
            frames where it is not above 0 are at the floor.
        bad_frames: optional (n_frames,) bool — masked frames.
        k: threshold in noise SDs.

    Returns:
        ``transients/<name>``: one row per transient, ordered by ROI then time —
        ``roi`` (int32), ``peak_frame`` (int32), ``onset_frame``, ``end_frame``,
        ``onset_time``, ``peak_time``, ``end_time`` (float64), ``amplitude``,
        ``base``, ``half_decay_s``, ``width_s``, ``rise_s`` (float32), ``cut`` (bool).
        ``transients_roi/<name>``: one value per ROI — ``count`` (int32),
        ``noise_sd``, ``resting_level``, ``threshold`` (float32).
        ``transient_masks``: (n_rois, n_frames) bool.
    """
    d = np.asarray(dff)
    if d.ndim != 2:
        raise ValueError("dff must be (n_rois, n_frames)")
    n_rois, n_frames = d.shape
    cols: dict[str, list[np.ndarray]] = {
        name: []
        for name in (
            "roi",
            "peak_frame",
            "onset_frame",
            "end_frame",
            "amplitude",
            "base",
            "half_decay_s",
            "width_s",
            "rise_s",
            "cut",
        )
    }
    per_roi = {name: np.zeros(n_rois) for name in ("noise_sd", "resting_level", "threshold")}
    count = np.zeros(n_rois, dtype=np.int32)
    masks = np.zeros((n_rois, n_frames), dtype=bool)
    for i in range(n_rois):
        t = detect_transients_single(
            d[i], fps, None if f_corr is None else np.asarray(f_corr[i]) > 0, bad_frames, k
        )
        count[i] = t.peak_frame.size
        cols["roi"].append(np.full(t.peak_frame.size, i))
        for name in cols:
            if name != "roi":
                cols[name].append(getattr(t, name))
        per_roi["noise_sd"][i] = t.noise_sd
        per_roi["resting_level"][i] = t.resting_level
        per_roi["threshold"][i] = t.threshold
        masks[i] = t.mask
    table = {name: np.concatenate(v) if v else np.zeros(0) for name, v in cols.items()}
    out: dict[str, np.ndarray] = {
        "transients/roi": table["roi"].astype(np.int32),
        "transients/peak_frame": table["peak_frame"].astype(np.int32),
        "transients/onset_frame": table["onset_frame"].astype(np.float64),
        "transients/end_frame": table["end_frame"].astype(np.float64),
        "transients/onset_time": frame_to_time(table["onset_frame"], frame_times),
        "transients/peak_time": frame_to_time(table["peak_frame"], frame_times),
        "transients/end_time": frame_to_time(table["end_frame"], frame_times),
        "transients/cut": table["cut"].astype(bool),
        "transients_roi/count": count,
        "transient_masks": masks,
    }
    for name in ("amplitude", "base", "half_decay_s", "width_s", "rise_s"):
        out[f"transients/{name}"] = table[name].astype(np.float32)
    for name, v in per_roi.items():
        out[f"transients_roi/{name}"] = v.astype(np.float32)
    return out
