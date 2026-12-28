"""Checks on the calcium event detectors of stage 4.

The analysis uses the transients (``hm2p.calcium.transients``: peaks of at least
five noise SDs, each with a start and an end). Stage 4 also still writes the
events of the percentile noise model of Voigts & Harnett
(``hm2p.calcium.events``; onset at noise probability 0.2, an event is kept if
one frame reaches 0.05). The checks here ask how a detector behaves on each
ROI, without ground truth. They are run on the transients where ``ca.h5`` has
them, and on the percentile events for comparison:

* the level the smoothed trace has to reach, in units of the frame-to-frame
  noise of the ROI (it should not depend on how active the cell is; it is
  fixed for the transients);
* the same detector applied to the mirror image of the trace, with the noise
  model of the trace itself. Downward deflections cannot be calcium events,
  so their count estimates the number of false events (the control of
  Dombeck et al.). It needs a trace with noise on both sides of the baseline,
  so it is run on ``F_raw - 0.7 * Fneu_raw`` and not on the FISSA trace, which
  is non-negative and sits at zero in part of every recording;
* agreement with the CASCADE spike inference in both directions: events
  without inferred spikes, and bursts of inferred spikes outside any event;
* event length, and the delay between the onset frame and the steepest rise.

References:
    Voigts & Harnett 2020. "Somatic and dendritic encoding of spatial
    variables in retrosplenial cortex differs during 2D navigation."
    Neuron 105(2):237-245. doi:10.1016/j.neuron.2019.10.016
    https://github.com/jvoigts/cell_labeling_bhv

    Dombeck et al. 2010. "Functional imaging of hippocampal place cells at
    cellular resolution during virtual navigation." Nature Neuroscience
    13:1433-1440. doi:10.1038/nn.2648 (false-positive rate from
    negative-going transients)

    Rupprecht et al. 2021. "A database and deep learning toolbox for
    noise-optimized, generalized spike inference from calcium imaging."
    Nature Neuroscience 24:1324-1337. doi:10.1038/s41593-021-00895-5
    https://github.com/HelmchenLabSoftware/Cascade
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import ndimage, stats

from hm2p.calcium.dff import compute_baseline
from hm2p.calcium.events import (
    PRC_HIGH,
    PRC_LOW,
    PRC_MEAN,
    PROB_OFFSET,
    SMOOTH_SIGMA,
    events_from_noise_prob,
)
from hm2p.calcium.transients import (
    SMOOTH_SIGMA_FRAMES,
    detect_transients_single,
)
from hm2p.qc.common import encode_u8, fnum, mask_intervals

ROI_TYPE_NAMES = {0: "soma", 1: "dend", 2: "artefact"}
# set in hm2p.calcium.run (detect_events_batch(dff, prob_onset=0.2, alpha=0.05))
ONSET_PROB = 0.2
KEEP_PROB = 0.05
Z_ONSET = float(stats.norm.isf(ONSET_PROB / 2))
Z_KEEP = float(stats.norm.isf(KEEP_PROB / 2))
NEUROPIL_COEFF = 0.7  # plain trace for the mirror control
BURST_MIN_PER_FRAME = 0.05  # expected spikes per frame that start a burst
BURST_MIN_SPIKES = 1.0  # expected spikes in a burst for it to count
EVENT_MIN_SPIKES = 0.5  # an event with fewer expected spikes has "no spikes"
MARGIN_FRAMES = 3  # frames around an event that still count as inside it
LONG_EVENT_S = 10.0
WINDOW_S = 60.0


def intervals(mask: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) of every run of true values."""
    m = np.asarray(mask).astype(bool).ravel()
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def noise_sd(trace: npt.ArrayLike, ok: npt.ArrayLike | None = None) -> float:
    """Frame-to-frame noise of a trace: MAD of its first differences / sqrt(2).

    *ok* marks the frames to use; a difference counts if both of its frames do.
    With a FISSA trace pass the frames where the trace is above zero, because
    differences between two frames at the floor are exactly 0.
    """
    x = np.asarray(trace, dtype=np.float64).ravel()
    d = np.diff(x)
    if ok is not None:
        k = np.asarray(ok).astype(bool).ravel()
        d = d[k[1:] & k[:-1]]
    d = d[np.isfinite(d)]
    if d.size < 20:
        return float("nan")
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def smooth_rectified(trace: npt.ArrayLike, sigma: float = SMOOTH_SIGMA) -> np.ndarray:
    """The trace as the detector sees it: negatives set to 0, then Gaussian-smoothed."""
    x = np.clip(np.asarray(trace, dtype=np.float64).ravel(), 0, None)
    return np.clip(ndimage.gaussian_filter1d(x, sigma=sigma), 0, None)


def detector_levels(trace: npt.ArrayLike) -> dict[str, float]:
    """Noise model of the stage 4 detector for one trace, in the units of the trace.

    ``centre`` is the 40th percentile of the smoothed, rectified trace and
    ``spread`` the distance between its 90th and 10th percentiles. An event
    starts when the smoothed trace rises above ``onset`` and is kept if it
    reaches ``keep``.
    """
    s = smooth_rectified(trace)
    p_lo, p_mid, p_hi = np.percentile(s, [PRC_LOW, PRC_MEAN, PRC_HIGH])
    spread = float(max(p_hi - p_lo, np.finfo(np.float64).eps))
    return {
        "centre": float(p_mid),
        "spread": spread,
        "onset": float(p_mid + Z_ONSET * spread),
        "keep": float(p_mid + Z_KEEP * spread),
    }


def noise_prob_with_model(smoothed: npt.ArrayLike, centre: float, spread: float) -> np.ndarray:
    """Per-frame noise probability of a smoothed trace under a given noise model.

    Same formula as ``hm2p.calcium.events.estimate_noise_probability``; with the
    model of the trace itself (:func:`detector_levels`) the result is the same.
    """
    s = np.maximum(np.asarray(smoothed, dtype=np.float64), centre)
    return np.clip(2.0 * (1.0 - stats.norm.cdf(s, loc=centre, scale=spread)), 0.0, 1.0)


def mirror_counts(trace: npt.ArrayLike, ok: npt.ArrayLike | None = None) -> tuple[int, int]:
    """Events found in a trace and in its mirror image, with one noise model.

    The trace is centred on its median. The stage 4 detector is run on it, and
    again on its mirror image using the noise model of the upright trace.
    Returns the number of events that start on an *ok* frame, upright and
    mirrored.
    """
    x = np.asarray(trace, dtype=np.float64).ravel()
    k = np.ones(x.size, bool) if ok is None else np.asarray(ok).astype(bool).ravel()
    x = x - np.median(x[k]) if k.any() else x
    lv = detector_levels(x)
    out = []
    for y in (x, -x):
        p = noise_prob_with_model(smooth_rectified(y), lv["centre"], lv["spread"])
        res = events_from_noise_prob(
            y, p, prob_onset=ONSET_PROB, prob_offset=PROB_OFFSET, alpha=KEEP_PROB
        )
        out.append(int(k[res.onsets].sum()) if res.onsets.size else 0)
    return out[0], out[1]


def mirror_transient_counts(
    trace: npt.ArrayLike, fps: float, ok: npt.ArrayLike | None = None
) -> tuple[int, int]:
    """Transients found in a trace and in its mirror image about its resting level."""
    x = np.asarray(trace, dtype=np.float64).ravel()
    bad = None if ok is None else ~np.asarray(ok).astype(bool).ravel()
    up = detect_transients_single(x, fps, bad_frames=bad)
    if not np.isfinite(up.resting_level):
        return 0, 0
    down = detect_transients_single(2.0 * up.resting_level - x, fps, bad_frames=bad)
    return int(up.peak_frame.size), int(down.peak_frame.size)


def plain_dff(
    f_raw: npt.ArrayLike,
    f_neu: npt.ArrayLike,
    fps: float,
    coeff: float = NEUROPIL_COEFF,
    dark_level: float = 0.0,
) -> np.ndarray:
    """dF/F of ``F_raw - coeff * Fneu_raw`` with the rolling baseline of stage 4.

    The baseline of the difference is subtracted and the result divided by
    the baseline of ``F_raw`` above the detector's *dark_level*, as stage 4 does
    for the FISSA trace.
    """
    fr = np.atleast_2d(np.asarray(f_raw, dtype=np.float32))
    fn = np.atleast_2d(np.asarray(f_neu, dtype=np.float32))
    plain = fr - coeff * fn
    f0 = compute_baseline(plain, fps=fps)
    den = np.maximum(compute_baseline(fr - np.float32(dark_level), fps=fps), 1e-6)
    return ((plain - f0) / den).astype(np.float64)


def spike_bursts(
    spikes: npt.ArrayLike,
    min_per_frame: float = BURST_MIN_PER_FRAME,
    min_spikes: float = BURST_MIN_SPIKES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs of inferred spiking: start, end and expected spikes of each burst.

    A burst is a run of frames with more than *min_per_frame* expected spikes
    that holds at least *min_spikes* expected spikes in total.
    """
    s = np.nan_to_num(np.asarray(spikes, dtype=np.float64).ravel())
    on, off = intervals(s > min_per_frame)
    tot = np.array([s[a:b].sum() for a, b in zip(on, off, strict=True)], dtype=np.float64)
    keep = tot >= min_spikes
    return on[keep], off[keep], tot[keep]


def rise_delay_frames(trace: npt.ArrayLike, on: int, off: int, back: int) -> int:
    """Frames from an event onset to the steepest rise of the lightly smoothed trace.

    The search runs from *back* frames before the onset to the peak of the event.
    Positive: the detector's onset comes before the rise.
    """
    x = np.asarray(trace, dtype=np.float64).ravel()
    lo = max(on - back, 0)
    hi = min(max(off, on + 1), x.size)
    seg = ndimage.gaussian_filter1d(x[lo:hi], 1)
    peak = (on - lo) + int(np.argmax(seg[on - lo :]))
    d = np.diff(seg[: peak + 1], prepend=seg[0])
    return int(lo + int(np.argmax(d)) - on)


def roi_event_metrics(
    dff: npt.ArrayLike,
    events: npt.ArrayLike,
    fps: float,
    spikes: npt.ArrayLike | None = None,
    plain: npt.ArrayLike | None = None,
    f_corr: npt.ArrayLike | None = None,
    bad: npt.ArrayLike | None = None,
) -> dict:
    """Measures of the stage 4 events of one ROI (see the module docstring).

    Events are counted if their onset is on a frame that is not in *bad*.
    """
    x = np.asarray(dff, dtype=np.float64).ravel()
    T = x.size
    em = np.asarray(events).astype(bool).ravel()
    good = np.ones(T, bool) if bad is None else ~np.asarray(bad).astype(bool).ravel()
    minutes = good.sum() / fps / 60.0
    above_floor = good if f_corr is None else good & (np.asarray(f_corr).ravel() > 0)
    sd = noise_sd(x, above_floor)
    lv = detector_levels(x)
    on, off = intervals(em)
    keep = good[on] if on.size else np.zeros(0, bool)
    on, off = on[keep], off[keep]
    dur = (off - on) / fps
    amp = np.array([x[a:b].max() for a, b in zip(on, off, strict=True)])
    back = max(1, round(fps))
    delay = np.array([rise_delay_frames(x, a, b, back) for a, b in zip(on, off, strict=True)])
    m: dict = {
        "n_events": int(on.size),
        "rate": fnum(on.size / minutes, 3) if minutes > 0 else None,
        "frac_time": fnum(em[good].mean(), 4) if good.any() else None,
        "dur_med_s": fnum(np.median(dur), 2) if on.size else None,
        "dur_max_s": fnum(dur.max(), 2) if on.size else None,
        "n_long": int((dur > LONG_EVENT_S).sum()),
        "amp_med": fnum(np.median(amp), 4) if on.size else None,
        "noise_sd": fnum(sd, 5),
        "zero_frac": None
        if f_corr is None
        else fnum(np.mean(np.asarray(f_corr).ravel()[good] <= 0), 4),
        "thr": fnum(lv["keep"], 4),
        "thr_onset": fnum(lv["onset"], 4),
        "thr_over_sd": fnum(lv["keep"] / sd, 2) if np.isfinite(sd) and sd > 0 else None,
        "amp_over_sd_p10": fnum(np.percentile(amp, 10) / sd, 2)
        if on.size and np.isfinite(sd) and sd > 0
        else None,
        "rise_delay_s": fnum(np.median(delay) / fps, 2) if on.size else None,
    }
    if spikes is not None:
        m.update(spike_agreement(spikes, em, on, off, good, fps))
    if plain is not None:
        pos, neg = mirror_counts(plain, good)
        m.update(mirror_pos=pos, mirror_neg=neg)
    return m


def spike_agreement(
    spikes: npt.ArrayLike,
    mask: np.ndarray,
    on: np.ndarray,
    off: np.ndarray,
    good: np.ndarray,
    fps: float,
) -> dict:
    """Agreement of the events of one ROI with the CASCADE spikes, both ways.

    *mask* marks the frames inside an event, *on* and *off* the first frame and
    the frame after the last of each event, *good* the frames not masked out.
    """
    sp = np.nan_to_num(np.asarray(spikes, dtype=np.float64).ravel())
    minutes = good.sum() / fps / 60.0
    total = float(sp[good].sum())
    inside = ndimage.binary_dilation(mask, iterations=MARGIN_FRAMES) if mask.any() else mask
    per_event = np.array(
        [sp[max(a - MARGIN_FRAMES, 0) : b].sum() for a, b in zip(on, off, strict=True)]
    )
    b_on, b_off, _ = spike_bursts(sp)
    b_keep = good[b_on] if b_on.size else np.zeros(0, bool)
    b_on, b_off = b_on[b_keep], b_off[b_keep]
    missed = sum(1 for a, b in zip(b_on, b_off, strict=True) if not inside[a:b].any())
    return {
        "casc_rate": fnum(total / (minutes * 60.0), 4) if minutes > 0 else None,
        "n_bursts": int(b_on.size),
        "n_bursts_missed": int(missed),
        "bursts_missed": fnum(missed / b_on.size, 3) if b_on.size else None,
        "n_no_spikes": int((per_event < EVENT_MIN_SPIKES).sum()),
        "ev_no_spikes": fnum(np.mean(per_event < EVENT_MIN_SPIKES), 3) if on.size else None,
        "spikes_outside": fnum(1.0 - sp[good & inside].sum() / total, 3) if total > 0 else None,
    }


def transient_bounds(
    onset: npt.ArrayLike, end: npt.ArrayLike, peak: npt.ArrayLike, n_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """First frame and frame after the last of each transient, in time order.

    A transient without an end runs to the onset of the next one, or to its own
    peak if it is the last (as ``hm2p.calcium.transients.transient_mask``).
    """
    a = np.floor(np.asarray(onset, dtype=np.float64))
    e = np.ceil(np.asarray(end, dtype=np.float64))
    nxt = np.append(a[1:], np.asarray(peak, dtype=np.float64)[-1:] + 1)
    b = np.where(np.isfinite(e), e, nxt)
    a = np.maximum(a, 0)
    return a.astype(int), np.maximum(np.minimum(b, n_frames), a + 1).astype(int)


def roi_transient_metrics(
    dff: npt.ArrayLike,
    table: dict[str, np.ndarray],
    noise: float,
    threshold: float,
    rest: float,
    fps: float,
    spikes: npt.ArrayLike | None = None,
    plain: npt.ArrayLike | None = None,
    f_corr: npt.ArrayLike | None = None,
    bad: npt.ArrayLike | None = None,
) -> dict:
    """Measures of the transients of one ROI, with the names of :func:`roi_event_metrics`.

    *table* holds the rows of ``transients/`` in ``ca.h5`` for this ROI, in time
    order; *noise*, *threshold* and *rest* its values in ``transients_roi/``.
    The length of a transient is onset to end, for those that end before the
    next one starts. ``transients/`` has no peaks on masked frames.
    """
    x = np.asarray(dff, dtype=np.float64).ravel()
    T = x.size
    good = np.ones(T, bool) if bad is None else ~np.asarray(bad).astype(bool).ravel()
    minutes = good.sum() / fps / 60.0
    onset = np.asarray(table["onset_frame"], dtype=np.float64)
    end = np.asarray(table["end_frame"], dtype=np.float64)
    amp = np.asarray(table["amplitude"], dtype=np.float64)
    n = onset.size
    on, off = transient_bounds(onset, end, table["peak_frame"], T)
    mask = np.zeros(T, bool)
    for a, b in zip(on, off, strict=True):
        mask[a:b] = True
    length = (end - onset)[np.isfinite(end)] / fps
    back = max(1, round(fps))
    peak = np.asarray(table["peak_frame"]).astype(int)
    delay = np.array(
        [rise_delay_frames(x, a, p + 1, back) for a, p in zip(on, peak, strict=True)], float
    )

    def med(v: np.ndarray, d: int) -> float | None:
        v = np.asarray(v, dtype=np.float64)
        v = v[np.isfinite(v)]
        return fnum(np.median(v), d) if v.size else None

    has_sd = bool(np.isfinite(noise) and noise > 0)
    m: dict = {
        "n_events": int(n),
        "rate": fnum(n / minutes, 3) if minutes > 0 else None,
        "frac_time": fnum(mask[good].mean(), 4) if good.any() else None,
        "dur_med_s": med(length, 2),
        "dur_max_s": fnum(length.max(), 2) if length.size else None,
        "n_long": int((length > LONG_EVENT_S).sum()),
        "cut_frac": fnum(np.mean(~np.isfinite(end)), 3) if n else None,
        "width_med_s": med(table["width_s"], 2),
        "decay_med_s": med(table["half_decay_s"], 2),
        "amp_med": med(amp, 4),
        "noise_sd": fnum(noise, 5),
        "zero_frac": None
        if f_corr is None
        else fnum(np.mean(np.asarray(f_corr).ravel()[good] <= 0), 4),
        "thr": fnum(threshold, 4),
        "thr_onset": fnum(rest, 4),
        "thr_over_sd": fnum((threshold - rest) / noise, 2) if has_sd else None,
        "amp_over_sd_p10": fnum(np.percentile(amp, 10) / noise, 2) if n and has_sd else None,
        "amp_over_sd_med": fnum(np.median(amp) / noise, 2) if n and has_sd else None,
        # steepest rise against the onset itself, which is between frames
        "rise_delay_s": fnum(np.median(on + delay - onset) / fps, 2) if n else None,
    }
    if spikes is not None:
        m.update(spike_agreement(spikes, mask, on, off, good, fps))
    if plain is not None:
        pos, neg = mirror_transient_counts(plain, fps, good)
        m.update(mirror_pos=pos, mirror_neg=neg)
    return m


def example_windows(
    dff: npt.ArrayLike,
    events: npt.ArrayLike,
    fps: float,
    spikes: npt.ArrayLike | None = None,
    plain: npt.ArrayLike | None = None,
    bad: npt.ArrayLike | None = None,
    win_s: float = WINDOW_S,
    onsets: npt.ArrayLike | None = None,
) -> list[dict]:
    """Two stretches of one ROI for the trace viewer, 8-bit encoded.

    ``busiest``: the window with the most event frames. ``outside``: the
    window around the largest peak of the smoothed plain trace (the FISSA
    trace if no plain trace is given) that is not inside an event, which is
    where a missed transient would be. With *onsets* (sub-frame) the events are
    transients: ``smooth`` is the trace that detector reads, and the onsets in
    the window are listed.
    """
    x = np.asarray(dff, dtype=np.float64).ravel()
    T = x.size
    em = np.asarray(events).astype(bool).ravel()
    good = np.ones(T, bool) if bad is None else ~np.asarray(bad).astype(bool).ravel()
    win = int(min(T, round(win_s * fps)))
    smooth = (
        smooth_rectified(x)
        if onsets is None
        else ndimage.gaussian_filter1d(x, SMOOTH_SIGMA_FRAMES)
    )
    busy = np.convolve(em.astype(np.float64), np.ones(win), "valid")
    a1 = int(np.argmax(busy))
    ref = ndimage.gaussian_filter1d(
        np.asarray(plain if plain is not None else x, dtype=np.float64).ravel(), SMOOTH_SIGMA
    )
    away = ~ndimage.binary_dilation(em, iterations=round(fps)) if em.any() else np.ones(T, bool)
    ref = np.where(away & good, ref, -np.inf)
    pk = int(np.argmax(ref))
    a2 = int(np.clip(pk - win // 2, 0, T - win))
    out = []
    for kind, a in (("busiest", a1), ("outside", a2)):
        sl = slice(a, a + win)
        w: dict = {
            "kind": kind,
            "start": a,
            "dff": encode_u8(x[sl]),
            "smooth": encode_u8(smooth[sl]),
            "events": mask_intervals(em[sl]),
        }
        if onsets is not None:
            o = np.asarray(onsets, dtype=np.float64)
            w["onsets"] = [round(float(v - a), 2) for v in o[(o >= a) & (o < a + win)]]
        if plain is not None:
            w["plain"] = encode_u8(np.asarray(plain, dtype=np.float64).ravel()[sl])
        if spikes is not None:
            w["spikes"] = encode_u8(np.nan_to_num(np.asarray(spikes).ravel()[sl]) * fps)
        if not good[sl].all():
            w["masked"] = mask_intervals(~good[sl])
        out.append(w)
    return out


def _pooled(rois: list[dict]) -> dict:
    """Counts added over ROIs, and the rank correlation of events with bursts."""

    def tot(k: str) -> float:
        return float(sum(r[k] for r in rois if r.get(k) is not None))

    def med(k: str) -> float | None:
        v = [r[k] for r in rois if r.get(k) is not None]
        return fnum(np.median(v), 4) if v else None

    n_ev, n_b = tot("n_events"), tot("n_bursts")
    pos = tot("mirror_pos")
    thr = [r["thr_over_sd"] for r in rois if r.get("thr_over_sd") is not None]
    pairs = [(r["n_events"], r["n_bursts"]) for r in rois if r.get("n_bursts") is not None]
    rho = None
    if len(pairs) >= 5 and len({p[0] for p in pairs}) > 1 and len({p[1] for p in pairs}) > 1:
        rho = fnum(stats.spearmanr([p[0] for p in pairs], [p[1] for p in pairs])[0], 3)
    return {
        "n": len(rois),
        "n_events": int(n_ev),
        "rate_med": med("rate"),
        "thr_over_sd_med": med("thr_over_sd"),
        "thr_over_sd_hi": fnum(np.mean(np.array(thr) > 5.0), 3) if thr else None,
        "mirror_ratio": fnum(tot("mirror_neg") / pos, 3) if pos > 0 else None,
        "bursts_missed": fnum(tot("n_bursts_missed") / n_b, 3) if n_b > 0 else None,
        "ev_no_spikes": fnum(tot("n_no_spikes") / n_ev, 3)
        if n_ev > 0 and any(r.get("n_no_spikes") is not None for r in rois)
        else None,
        "long_events": fnum(tot("n_long") / n_ev, 4) if n_ev > 0 else None,
        "rho_events_bursts": rho,
        "rise_delay_s": med("rise_delay_s"),
        "dur_med_s": med("dur_med_s"),
        "decay_med_s": med("decay_med_s"),
        "cut_frac": med("cut_frac"),
        "amp_over_sd_med": med("amp_over_sd_med"),
        "n_missed_half": int(sum((r.get("bursts_missed") or 0) > 0.5 for r in rois)),
    }


TRANSIENT_COLUMNS = (
    "onset_frame", "end_frame", "peak_frame", "amplitude", "width_s", "half_decay_s",
)  # fmt: skip


def summarise_events(
    ca: dict[str, npt.ArrayLike], attrs: dict | None = None, with_traces: bool = True
) -> tuple[dict, dict]:
    """JSON-ready summary of the stage 4 events of one session, and its trace asset.

    With the transient table in *ca* the measures are those of the transients
    (``detector`` is ``"transients"``), and the pooled values of the percentile
    events are under ``percentile``. Without it they are of the percentile events.

    Parameters
    ----------
    ca
        Datasets of ``ca.h5``: ``dff`` and ``event_masks`` (n_rois, T) are
        required; ``spikes``, ``F_raw`` with ``Fneu_raw``, ``F_corr``,
        ``roi_types``, ``roi_keep``, ``bad_imaging_frames``, ``transients/*``
        and ``transients_roi/*`` are used if present.
    attrs
        Root attributes of ``ca.h5``; ``fps_imaging`` is required and
        ``dark_level`` used if present.
    with_traces
        Also return the example windows of every soma and dendrite ROI.

    Returns
    -------
    (summary, asset). Artefact ROIs are not summarised. ``asset["rois"]`` maps
    the ROI index to its windows (:func:`example_windows`).
    """
    attrs = attrs or {}
    fps = float(attrs.get("fps_imaging", 0) or 0)
    if fps <= 0:
        raise ValueError("fps_imaging missing from ca.h5")
    dff = np.asarray(ca["dff"], dtype=np.float64)
    if dff.ndim != 2:
        raise ValueError("dff must be (n_rois, n_frames)")
    n_rois, T = dff.shape
    em = np.asarray(ca["event_masks"]) > 0
    types = np.asarray(ca["roi_types"]).astype(int) if "roi_types" in ca else np.zeros(n_rois, int)
    keep = np.asarray(ca["roi_keep"]).astype(bool) if "roi_keep" in ca else np.ones(n_rois, bool)
    bad = (
        np.asarray(ca["bad_imaging_frames"]).astype(bool)
        if "bad_imaging_frames" in ca
        else np.zeros(T, bool)
    )
    spk = np.asarray(ca["spikes"]) if "spikes" in ca else None
    fcorr = np.asarray(ca["F_corr"]) if "F_corr" in ca else None
    sel = np.flatnonzero(types < 2)
    plain = None
    if "F_raw" in ca and "Fneu_raw" in ca and sel.size:
        plain = plain_dff(
            np.asarray(ca["F_raw"])[sel],
            np.asarray(ca["Fneu_raw"])[sel],
            fps,
            dark_level=float(attrs.get("dark_level", 0.0) or 0.0),
        )
    use_transients = "transients/roi" in ca
    t_roi = np.asarray(ca["transients/roi"]).astype(int) if use_transients else None
    old: list[dict] = []
    rois, windows = [], {}
    for j, i in enumerate(sel):
        sp_i = None if spk is None else spk[i]
        pl_i = None if plain is None else plain[j]
        fc_i = None if fcorr is None else fcorr[i]
        ids = {"i": int(i), "type": ROI_TYPE_NAMES[int(types[i])], "keep": bool(keep[i])}
        m = roi_event_metrics(dff[i], em[i], fps, sp_i, pl_i, fc_i, bad)
        mask, onsets = em[i], None
        if t_roi is not None:
            old.append({**m, **ids})
            rows = t_roi == i
            table = {k: np.asarray(ca[f"transients/{k}"])[rows] for k in TRANSIENT_COLUMNS}
            sd, thr, rest = (
                float(np.asarray(ca[f"transients_roi/{k}"])[i])
                for k in ("noise_sd", "threshold", "resting_level")
            )
            m = roi_transient_metrics(dff[i], table, sd, thr, rest, fps, sp_i, pl_i, fc_i, bad)
            m["n_percentile"] = old[-1]["n_events"]
            onsets = table["onset_frame"]
            a, b = transient_bounds(onsets, table["end_frame"], table["peak_frame"], T)
            mask = np.zeros(T, bool)
            for lo, hi in zip(a, b, strict=True):
                mask[lo:hi] = True
        m.update(ids)
        rois.append(m)
        if with_traces:
            windows[str(int(i))] = example_windows(
                dff[i], mask, fps, sp_i, pl_i, bad, onsets=onsets
            )
    counted = [r for r in rois if r["keep"]]
    summary = {
        "fps": fnum(fps, 4),
        "n_frames": int(T),
        "duration_min": fnum(T / fps / 60.0, 2),
        "masked_frac": fnum(bad.mean(), 4),
        "has": {"spikes": spk is not None, "plain": plain is not None},
        "levels": {"z_onset": fnum(Z_ONSET, 3), "z_keep": fnum(Z_KEEP, 3)},
        "counts": {
            name: int(sum(1 for r in rois if r["type"] == name)) for name in ("soma", "dend")
        },
        "soma": _pooled([r for r in counted if r["type"] == "soma"]),
        "dend": _pooled([r for r in counted if r["type"] == "dend"]),
        "detector": "transients" if use_transients else "percentile",
        "rois": rois,
    }
    if use_transients:
        summary["percentile"] = {
            t: _pooled([r for r in old if r["keep"] and r["type"] == t]) for t in ("soma", "dend")
        }
    return summary, {"fps": fnum(fps, 4), "window_s": WINDOW_S, "rois": windows}


def overview_row(s: dict) -> dict:
    """The numbers shown per session in the cross-session table (counted soma)."""
    p = s["soma"]
    old = (s.get("percentile") or {}).get("soma") or {}
    return {
        "n_soma": p["n"],
        "n_dend": s["dend"]["n"],
        "rate_med": p["rate_med"],
        "thr_over_sd_med": p["thr_over_sd_med"],
        "thr_over_sd_hi": p["thr_over_sd_hi"],
        "mirror_ratio": p["mirror_ratio"],
        "bursts_missed": p["bursts_missed"],
        "ev_no_spikes": p["ev_no_spikes"],
        "long_events": p["long_events"],
        "rho_events_bursts": p["rho_events_bursts"],
        "rise_delay_s": p["rise_delay_s"],
        "dur_med_s": p["dur_med_s"],
        "decay_med_s": p["decay_med_s"],
        "cut_frac": p["cut_frac"],
        "dend_mirror_ratio": s["dend"]["mirror_ratio"],
        "dend_bursts_missed": s["dend"]["bursts_missed"],
        "percentile_bursts_missed": old.get("bursts_missed"),
        "percentile_rho": old.get("rho_events_bursts"),
    }
