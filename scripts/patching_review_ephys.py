"""Patching review: recompute per-cell ephys metrics from the raw WaveSurfer files.

For every cell in ``metadata/patching/cells.csv`` with an ``ephys_id`` this
script reads the raw current-clamp recordings (read-only) and computes three
sets of numbers, so they can be compared cell by cell:

``leg_*``   the legacy definitions (``old-penk-patching/ephys/ephys_intr.m``),
            re-implemented here step for step: 1 kHz 4-pole Butterworth
            (zero-phase), the same windows, the same spike detector.
``port_*``  what ``hm2p.patching`` (the Python port) returns for the same files.
``rev_*``   corrected definitions written for this review (see below).

Review definitions
------------------
Voltage is the raw 20 kHz trace (no low-pass filter) unless stated.

* ``rev_rmp``: median Vm in the 200 ms before the first pulse of the IV file.
* ``rev_rin_hyp``: slope of steady-state deflection against current for the
  hyperpolarising steps of the Passive file (-50 to -10 pA). Baseline is the
  100 ms before each step, steady state is the last 250 ms of the 1 s step.
* ``rev_rin_all``: the same over all steps (-50 to +50 pA) without spikes.
* ``rev_tau``: single-exponential fit to the first 100 ms of the response
  (from 0.5 ms after onset) for the -50, -40 and -30 pA steps; median.
* ``rev_cap``: ``rev_tau / rev_rin_hyp`` in pF.
* ``rev_sag``: 100 * (Vss - Vmin) / (Vbase - Vmin) at -300 pA, mean of 5 steps.
* ``rev_rheo``: first step of the Rheobase file (30 to 220 pA in 10 pA steps)
  with at least one spike.
* Spikes: peaks >= -20 mV with prominence >= 15 mV; threshold where dV/dt
  first reaches 20 V/s before the peak; amplitude peak minus threshold;
  half-width at half amplitude; maximal up- and downstroke; fast AHP as
  threshold minus the minimum in the 10 ms after the peak (or up to the next
  spike). ``rev_ap1_*`` is the first spike of the rheobase sweep, ``rev_ap2_*``
  the second spike of the first rheobase sweep with two spikes (the spike the
  legacy code used).
* F-I: spike count for each 1 s step of the IV file (0 to +900 pA).

The half-width/threshold definitions follow common practice for current-clamp
feature extraction, e.g. Gouwens et al. 2019. "Classification of
electrophysiological and morphological neuron types in the mouse visual
cortex." Nature Neuroscience 22:1182-1195. doi:10.1038/s41593-019-0417-0
(code: https://github.com/AllenInstitute/ipfx). The adaptation index is the
normalised ISI difference from the same source.

Nothing is written outside the repository. Outputs go to
``results/patching_review/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import butter, filtfilt, find_peaks

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DEFAULT_DATA = Path(
    "/Users/tristan/Library/CloudStorage/Dropbox/Neuro/Margrie/hm2p/patching/patching"
)
ELEMENT = {"iv": "element1", "rheobase": "element9", "passive": "element6", "sag": "element5"}

log = logging.getLogger("patching_review_ephys")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _txt(x) -> str:
    a = np.asarray(x)
    v = a.flat[0]
    return v.decode() if isinstance(v, bytes) else str(v)


def protocol_of(name: str) -> str | None:
    n = name.lower()
    for key in ("rheobase", "passive", "sag", "ramp"):
        if key in n:
            return key
    return "iv" if "iv" in n else None


def load_file(fp: Path) -> dict:
    """Read channel 0 of the single sweep in a WaveSurfer file, scaled to mV."""
    proto = protocol_of(fp.name)
    with h5py.File(fp, "r") as f:
        h = f["header"]
        sr = float(np.asarray(h["AcquisitionSampleRate"][()]).flat[0])
        scale = np.asarray(h["AIChannelScales"][()]).ravel()
        coef = np.asarray(h["AIScalingCoefficients"][()])
        sweeps = sorted(k for k in f if k.startswith("sweep"))
        raw = f[sweeps[0]]["analogScans"][0].astype(float)
        c = coef[0]
        v = (c[0] + c[1] * raw + c[2] * raw**2 + c[3] * raw**3) / scale[0]
        clock = np.asarray(h["ClockAtRunStart"][()]).ravel()
        out = {"v": v, "sr": sr, "n_sweeps": len(sweeps), "clock_h": clock[3] + clock[4] / 60}
        if proto in ELEMENT:
            d = h["StimulusLibrary"]["Stimuli"][ELEMENT[proto]]["Delegate"]
            out.update(
                delay=float(_txt(d["Delay"][()])),
                dur=float(_txt(d["PulseDuration"][()])),
                gap=float(_txt(d["DelayBetweenPulses"][()])),
                first=float(_txt(d["FirstPulseAmplitude"][()])),
                step=float(_txt(d["AmplitudeChangePerPulse"][()])),
                n=int(float(_txt(d["PulseCount"][()]))),
            )
            out["amps"] = out["first"] + out["step"] * np.arange(out["n"])
            out["onsets"] = np.round(
                (out["delay"] + np.arange(out["n"]) * (out["dur"] + out["gap"])) * sr
            ).astype(int)
    return out


# --------------------------------------------------------------------------
# Legacy replica (ephys_intr.m)
# --------------------------------------------------------------------------
def lowpass_1k(v: np.ndarray, sr: float) -> np.ndarray:
    b, a = butter(4, 1000 / (sr / 2), btype="low")
    return filtfilt(b, a, v)


def legacy_deconcat(filt: np.ndarray, rec: dict) -> np.ndarray:
    """Columns = sweeps, each starting delay/2 before its pulse (as in MATLAB)."""
    sr = rec["sr"]
    delay = int(round(rec["delay"] * sr))
    period = int(round((rec["dur"] + rec["gap"]) * sr))
    starts = np.arange(delay // 2, len(filt), period)
    cols = []
    for k in range(rec["n"]):
        if k < len(starts) and starts[k] + period <= len(filt):
            cols.append(filt[starts[k] : starts[k] + period])
    return np.array(cols).T


def legacy_spike_times(trace: np.ndarray, factor: float = 0.5) -> np.ndarray:
    """spike_times.m: samples above factor*max, one peak per contiguous run."""
    thr = factor * trace.max()
    idx = np.flatnonzero(trace > thr)
    if idx.size == 0:
        return np.array([], dtype=int)
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, idx.size]
    return np.array([idx[s:e][np.argmax(trace[idx[s:e]])] for s, e in zip(starts, ends, strict=True)])


def _exp_model(x, a, b, tau):
    return a - b * np.exp(-x / tau)


def legacy_metrics(recs: dict) -> dict:
    out: dict = {}
    if "iv" in recs:
        r = recs["iv"]
        d = int(round(r["delay"] * r["sr"]))
        tr = legacy_deconcat(lowpass_1k(r["v"], r["sr"]), r)
        out["leg_rmp"] = round(float(tr[: d // 2].mean()), 1)
        counts = np.array([len(legacy_spike_times(tr[:, k])) for k in range(tr.shape[1])])
        out["leg_maxsp"] = int(counts.max())
    if "rheobase" in recs:
        r = recs["rheobase"]
        tr = legacy_deconcat(lowpass_1k(r["v"], r["sr"]), r)
        counts = np.array([len(legacy_spike_times(tr[:, k])) for k in range(tr.shape[1])])
        hit = np.flatnonzero(counts > 0)
        out["leg_rheo"] = float(r["amps"][hit[0]]) if hit.size else np.nan
    if "passive" in recs:
        r = recs["passive"]
        d = int(round(r["delay"] * r["sr"]))
        tr = legacy_deconcat(lowpass_1k(r["v"], r["sr"]), r)
        amps = r["amps"][: tr.shape[1]]
        dv = tr[2 * d - 1 : 3 * d].mean(axis=0) - tr[:d].mean(axis=0)
        out["leg_rin"] = round(float(np.polyfit(amps, dv, 1)[0] * 1000), 0)
        seg = tr[d // 2 - 1 : d, 0]
        x = np.arange(1, len(seg) + 1, dtype=float)
        try:
            p, _ = curve_fit(_exp_model, x, seg, p0=[seg[0], seg[-1], 0.3], maxfev=20000)
            out["leg_tau"] = float(p[2] / (r["sr"] / 1000))
        except RuntimeError:
            out["leg_tau"] = np.nan
        out["leg_incap"] = out["leg_tau"] / out["leg_rin"] if out["leg_rin"] else np.nan
    if "sag" in recs:
        r = recs["sag"]
        d = int(round(r["delay"] * r["sr"]))
        tr = legacy_deconcat(lowpass_1k(r["v"], r["sr"]), r)
        vrest = tr[: d // 2].mean(axis=0)
        vss = tr[2 * d - 1 : 4 * d].mean(axis=0)
        vmin = tr[d // 2 - 1 : d].min(axis=0)
        out["leg_sag"] = float((100 * (vss - vmin) / (vrest - vmin))[0])
    return out


# --------------------------------------------------------------------------
# Review definitions
# --------------------------------------------------------------------------
def find_spikes(v: np.ndarray, sr: float) -> list[dict]:
    """Detect spikes in a voltage segment and measure their shape."""
    dvdt = np.gradient(v) * sr / 1000.0  # V/s
    peaks, _ = find_peaks(v, height=-20.0, prominence=15.0, distance=int(0.0015 * sr))
    spikes = []
    for i, pk in enumerate(peaks):
        lo = max(pk - int(0.005 * sr), (peaks[i - 1] + 1) if i else 0)
        up = lo + int(np.argmax(dvdt[lo : pk + 1])) if pk > lo else pk
        th = up
        while th > lo and dvdt[th - 1] >= 20.0:
            th -= 1
        if dvdt[th] < 20.0 and th < up:
            th += 1
        hi = min(len(v) - 1, pk + int(0.010 * sr))
        if i + 1 < len(peaks):
            hi = min(hi, peaks[i + 1] - int(0.001 * sr))
        hi = max(hi, pk + 1)
        tr = pk + int(np.argmin(v[pk : hi + 1]))
        v_th, v_pk = v[th], v[pk]
        amp = v_pk - v_th
        half = v_th + amp / 2.0
        a = pk
        while a > th and v[a - 1] >= half:
            a -= 1
        b = pk
        while b < hi and v[b + 1] >= half:
            b += 1
        t_up = (a - 1) + (half - v[a - 1]) / (v[a] - v[a - 1]) if a > 0 and v[a] != v[a - 1] else a
        t_dn = b + (v[b] - half) / (v[b] - v[b + 1]) if b + 1 < len(v) and v[b] != v[b + 1] else b
        spikes.append(
            {
                "peak_idx": int(pk),
                "thr_idx": int(th),
                "threshold": float(v_th),
                "peak": float(v_pk),
                "amplitude": float(amp),
                "halfwidth": float((t_dn - t_up) / sr * 1000.0),
                "upstroke": float(dvdt[th : pk + 1].max()),
                "downstroke": float(dvdt[pk : tr + 1].min()) if tr > pk else np.nan,
                "trough": float(v[tr]),
                "ahp": float(v_th - v[tr]),
            }
        )
    return spikes


def step_segment(rec: dict, k: int, pre: float = 0.125, post: float = 0.125) -> np.ndarray:
    sr = rec["sr"]
    on = rec["onsets"][k]
    return rec["v"][on - int(pre * sr) : on + int((rec["dur"] + post) * sr)]


def spikes_in_step(rec: dict, k: int, v: np.ndarray | None = None) -> list[dict]:
    """Spikes during pulse k (indices relative to pulse onset)."""
    sr = rec["sr"]
    src = rec["v"] if v is None else v
    on = rec["onsets"][k]
    seg = src[on : on + int(rec["dur"] * sr) + int(0.005 * sr)]
    return [s for s in find_spikes(seg, sr) if s["peak_idx"] < int(rec["dur"] * sr)]


def review_metrics(recs: dict) -> tuple[dict, dict]:
    """Corrected metrics plus arrays kept for plotting."""
    m: dict = {}
    arr: dict = {}

    for name, r in recs.items():
        sr = r["sr"]
        m[f"qc_v0_{name}"] = float(np.median(r["v"][int(0.03 * sr) : int(0.24 * sr)]))
        m[f"qc_clock_{name}"] = float(r["clock_h"])

    if "iv" in recs:
        r = recs["iv"]
        sr = r["sr"]
        m["rev_rmp"] = m["qc_v0_iv"]
        m["qc_noise_sd"] = float(np.std(np.diff(r["v"][int(0.03 * sr) : int(0.24 * sr)])) / np.sqrt(2))
        counts, vss, vmin_step = [], [], []
        per_step = []
        for k in range(r["n"]):
            sp = spikes_in_step(r, k)
            per_step.append(sp)
            counts.append(len(sp))
            on = r["onsets"][k]
            base = np.median(r["v"][on - int(0.1 * sr) : on])
            vss.append(float(np.mean(r["v"][on + int(0.75 * sr) : on + int(1.0 * sr)]) - base))
            vmin_step.append(float(r["v"][on : on + int(0.2 * sr)].min() - base))
        counts = np.array(counts)
        amps = r["amps"]
        arr["iv_amps"] = amps.tolist()
        arr["iv_counts"] = counts.tolist()
        arr["iv_vss"] = [round(x, 2) for x in vss]
        m["rev_iv_max_amp"] = float(amps.max())
        m["rev_maxsp"] = int(counts.max())
        m["rev_maxsp_600"] = int(counts[amps <= 600].max())
        m["rev_amp_at_max"] = float(amps[int(np.argmax(counts))])
        m["rev_block"] = int(counts[-1] < 0.8 * counts.max()) if amps.max() >= 900 else np.nan
        for a in (100, 200, 300, 400, 600):
            j = np.flatnonzero(amps == a)
            m[f"rev_fi_{a}"] = int(counts[j[0]]) if j.size else np.nan
        hit = np.flatnonzero((counts > 0) & (amps > 0))
        m["rev_rheo_iv"] = float(amps[hit[0]]) if hit.size else np.nan
        # F-I gain: slope over the four steps from the first spiking step.
        if hit.size and hit[0] + 3 < len(amps):
            sl = slice(hit[0], hit[0] + 4)
            m["rev_fi_gain"] = float(np.polyfit(amps[sl], counts[sl], 1)[0] * 100)  # Hz/100 pA
        else:
            m["rev_fi_gain"] = np.nan
        # Adaptation at the step 100 pA above the first spiking IV step.
        m["rev_adapt"] = np.nan
        m["rev_isi_first"] = np.nan
        m["rev_isi_ratio"] = np.nan
        m["rev_amp_drop"] = np.nan
        if hit.size and hit[0] + 2 < len(amps):
            sp = per_step[hit[0] + 2]
            if len(sp) >= 4:
                t = np.array([s["peak_idx"] for s in sp]) / sr * 1000
                isi = np.diff(t)
                m["rev_adapt"] = float(np.mean((isi[1:] - isi[:-1]) / (isi[1:] + isi[:-1])))
                m["rev_isi_first"] = float(isi[0])
                m["rev_isi_ratio"] = float(isi[-1] / isi[0])
                m["rev_amp_drop"] = float(sp[-1]["amplitude"] / sp[0]["amplitude"])
            m["rev_adapt_amp"] = float(amps[hit[0] + 2])
            m["rev_adapt_n"] = len(sp)
        # Traces for plots: -300 pA, first spiking step + 100 pA, +900 (or max).
        keep = {"hyp": 0, "max": int(np.argmax(counts))}
        if hit.size:
            keep["rheo2"] = min(hit[0] + 2, len(amps) - 1)
        arr["iv_traces"] = {
            key: {"amp": float(amps[k]), "v": np.round(step_segment(r, k)[::10], 2).tolist()}
            for key, k in keep.items()
        }

    if "passive" in recs:
        r = recs["passive"]
        sr = r["sr"]
        amps = r["amps"]
        dv, has_spike, jump = [], [], []
        for k in range(r["n"]):
            on = r["onsets"][k]
            base = np.mean(r["v"][on - int(0.1 * sr) : on])
            dv.append(float(np.mean(r["v"][on + int(0.75 * sr) : on + int(1.0 * sr)]) - base))
            has_spike.append(len(spikes_in_step(r, k)) > 0)
            jump.append(float(np.mean(r["v"][on + 4 : on + 8]) - np.mean(r["v"][on - 20 : on])))
        dv = np.array(dv)
        has_spike = np.array(has_spike)
        hyp = amps < 0
        m["rev_rin_hyp"] = float(np.polyfit(amps[hyp], dv[hyp], 1)[0] * 1000)
        ok = ~has_spike
        m["rev_rin_all"] = float(np.polyfit(amps[ok], dv[ok], 1)[0] * 1000)
        dep = (amps > 0) & ok
        m["rev_rin_dep"] = float(np.polyfit(amps[dep], dv[dep], 1)[0] * 1000) if dep.sum() >= 3 else np.nan
        m["rev_rectif"] = m["rev_rin_dep"] / m["rev_rin_hyp"] if m["rev_rin_hyp"] else np.nan
        m["qc_passive_spiked"] = int(has_spike.any())
        nz = amps != 0
        m["qc_bridge_mohm"] = float(np.median(np.array(jump)[nz] / amps[nz]) * 1000)
        taus = []
        for k in np.flatnonzero(amps <= -30):
            on = r["onsets"][k]
            seg = r["v"][on + int(0.0005 * sr) : on + int(0.1 * sr)]
            x = np.arange(len(seg)) / sr * 1000
            try:
                p, _ = curve_fit(
                    lambda t, vinf, a, tau: vinf + a * np.exp(-t / tau),
                    x,
                    seg,
                    p0=[seg[-1], seg[0] - seg[-1], 15.0],
                    maxfev=20000,
                )
                if 1 < p[2] < 200:
                    taus.append(p[2])
            except RuntimeError:
                pass
        m["rev_tau"] = float(np.median(taus)) if taus else np.nan
        m["rev_cap"] = m["rev_tau"] / m["rev_rin_hyp"] * 1000 if m["rev_rin_hyp"] else np.nan
        arr["passive_amps"] = amps.tolist()
        arr["passive_dv"] = np.round(dv, 2).tolist()
        arr["passive_trace"] = np.round(step_segment(r, 0)[::10], 2).tolist()

    if "sag" in recs:
        r = recs["sag"]
        sr = r["sr"]
        ratios, vmins = [], []
        for k in range(r["n"]):
            on = r["onsets"][k]
            base = np.mean(r["v"][on - int(0.1 * sr) : on])
            seg = lowpass_1k(r["v"][on - int(0.05 * sr) : on + int(1.0 * sr)], sr)[int(0.05 * sr) :]
            vmin = seg[: int(0.3 * sr)].min()
            vss = seg[int(0.75 * sr) :].mean()
            ratios.append(100 * (vss - vmin) / (base - vmin))
            vmins.append(vmin)
        m["rev_sag"] = float(np.mean(ratios))
        m["rev_sag_vmin"] = float(np.mean(vmins))
        arr["sag_trace"] = np.round(step_segment(r, 0)[::10], 2).tolist()

    if "rheobase" in recs:
        r = recs["rheobase"]
        sr = r["sr"]
        per_step = [spikes_in_step(r, k) for k in range(r["n"])]
        counts = np.array([len(s) for s in per_step])
        arr["rheo_amps"] = r["amps"].tolist()
        arr["rheo_counts"] = counts.tolist()
        hit = np.flatnonzero(counts > 0)
        m["rev_rheo"] = float(r["amps"][hit[0]]) if hit.size else np.nan
        m["qc_rheo_floor"] = int(hit.size > 0 and hit[0] == 0)
        if hit.size:
            k1 = hit[0]
            s1 = per_step[k1][0]
            for key in ("threshold", "peak", "amplitude", "halfwidth", "upstroke", "downstroke", "ahp", "trough"):
                m[f"rev_ap1_{key}"] = s1[key]
            m["rev_ap1_updown"] = abs(s1["upstroke"] / s1["downstroke"]) if s1["downstroke"] else np.nan
            m["rev_ap1_latency"] = float(s1["thr_idx"] / sr * 1000)
            on = r["onsets"][k1]
            w0, w1 = on + s1["thr_idx"] - int(0.003 * sr), on + s1["thr_idx"] + int(0.012 * sr)
            arr["ap1_wave"] = np.round(r["v"][w0:w1], 2).tolist()
            arr["rheo_trace"] = {
                "amp": float(r["amps"][k1]),
                "v": np.round(step_segment(r, k1)[::10], 2).tolist(),
            }
            # Same spike measured after the legacy 1 kHz filter.
            filt = lowpass_1k(r["v"], sr)
            f1 = spikes_in_step(r, k1, v=filt)
            if f1:
                m["rev_ap1_halfwidth_1k"] = f1[0]["halfwidth"]
                m["rev_ap1_upstroke_1k"] = f1[0]["upstroke"]
                m["rev_ap1_peak_1k"] = f1[0]["peak"]
        two = np.flatnonzero(counts >= 2)
        if two.size:
            s2 = per_step[two[0]][1]
            for key in ("threshold", "peak", "amplitude", "halfwidth", "upstroke", "ahp", "trough"):
                m[f"rev_ap2_{key}"] = s2[key]
            m["rev_ap2_amp_pA"] = float(r["amps"][two[0]])
            filt = lowpass_1k(r["v"], sr)
            f2 = spikes_in_step(r, two[0], v=filt)
            if len(f2) >= 2:
                for key in ("threshold", "peak", "amplitude", "halfwidth", "upstroke", "ahp", "trough"):
                    m[f"rev_ap2f_{key}"] = f2[1][key]

    v0 = [m[k] for k in m if k.startswith("qc_v0_")]
    m["qc_v0_range"] = float(max(v0) - min(v0)) if v0 else np.nan
    return m, arr


# --------------------------------------------------------------------------
# Python port (hm2p.patching) on the same files
# --------------------------------------------------------------------------
def port_metrics(cell_dir: Path) -> dict:
    from hm2p.patching.protocols import process_all_protocols
    from hm2p.patching.run import _build_ephys_data, _extract_active_features

    logging.getLogger("hm2p").setLevel(logging.CRITICAL)
    try:
        pr = process_all_protocols(cell_dir)
    except Exception as e:  # noqa: BLE001 - report, do not hide
        return {"port_error": repr(e)}
    out = {"port_protocols": ",".join(sorted(pr))}
    if not pr:
        return out
    e = _build_ephys_data(pr)
    p = e.get("passive", {})
    out.update(
        port_rmp=p.get("RMP", np.nan),
        port_rin=p.get("rin", np.nan),
        port_tau=p.get("tau", np.nan),
        port_sag=p.get("sag", np.nan),
        port_rheo=e.get("rheobase", np.nan),
        port_maxsp=e.get("max_spike_rate", np.nan),
    )
    try:
        act = _extract_active_features(pr)
    except Exception as ex:  # noqa: BLE001
        act = None
        out["port_active_error"] = repr(ex)
    if act:
        out.update({f"port_{k}": v for k, v in act.items()})
    return out


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "patching_review")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    cells = pd.read_csv(REPO / "metadata" / "patching" / "cells.csv", encoding="latin-1")
    animals = pd.read_csv(REPO / "metadata" / "patching" / "animals.csv", dtype=str)
    meta = cells.merge(animals, on="animal_id", how="left")

    rows, arrays = [], {}
    for _, c in meta.iterrows():
        if not isinstance(c["ephys_id"], str) or not c["ephys_id"].strip():
            continue
        cdir = args.data_root / "ephys" / c["date_slice"] / c["ephys_id"].strip()
        files = sorted(cdir.glob("*.h5"))
        recs, names = {}, {}
        for fp in files:
            proto = protocol_of(fp.name)
            if proto in ELEMENT:
                recs[proto] = load_file(fp)
                names[proto] = fp.name
        row = {
            "cell_index": int(c["cell_index"]),
            "animal_id": c["animal_id"],
            "cell_type": c["cell_type"],
            "slice_id": c["slice_id"],
            "hemisphere": c["hemisphere"],
            "date_slice": c["date_slice"],
            "ephys_id": c["ephys_id"].strip(),
            "files": ";".join(f.name for f in files),
            "iv_file": names.get("iv", ""),
        }
        row.update(legacy_metrics(recs))
        rev, arr = review_metrics(recs)
        row.update(rev)
        row.update(port_metrics(cdir))
        rows.append(row)
        arrays[str(row["cell_index"])] = arr
        log.info(
            "cell %2d %s %s  rmp %.1f  rin_hyp %.0f (legacy %.0f)  rheo %.0f  maxsp %d",
            row["cell_index"],
            row["cell_type"],
            row["ephys_id"],
            row.get("rev_rmp", np.nan),
            row.get("rev_rin_hyp", np.nan),
            row.get("leg_rin", np.nan),
            row.get("rev_rheo", np.nan),
            row.get("rev_maxsp", -1),
        )

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "ephys_cells.csv", index=False)
    (args.out / "ephys_arrays.json").write_text(json.dumps(arrays))
    log.info("wrote %s (%d cells)", args.out / "ephys_cells.csv", len(df))


if __name__ == "__main__":
    main()
