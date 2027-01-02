"""Properties of every cell body that need no behaviour, for the comparison of the cell types.

One row per counted cell body of the recordings in the analysis, from ``sync.h5`` (local copies
made by build_sync.py) and the Suite2p run whose traces are in it:

  timing and shape of the calcium events (``hm2p.calcium.transients``): half-decay, rise time
      and width (medians over the events that are not cut by the end of a trace); how
      irregular the events are in time (``celltype_stats.interval_cv``, ``near_share`` within
      2 s, ``fano`` of the counts in 10 s bins); share of the frames inside an event; spread
      of the event sizes over their mean
  course of the estimated spike rate in 1 s bins: share of the activity in the most active
      tenth of the bins, rank correlation of the rate with itself 2 s and 10 s later, and the
      rate in the last third of the recording minus that in the first third over the mean
  with the other cell bodies of the recording: rank correlation of the rate with the mean of
      the others (``celltype_stats.coupling``)
  at the switches of the room lights: change of the rate over the 2 s after a switch against
      the 2 s before, over the mean rate, and the share of the switches at which it rose, for
      lights on and lights off (``celltype_stats.switch_response``)
  size of the signal (not comparable between cells in absolute terms, because the background
      correction sets its scale): estimated spike rate, events per minute, event size, noise,
      event size over noise, brightness over the surround
  the ROI in the image: pixels, radius, aspect ratio and compactness of Suite2p

Frames marked bad are left out. The movement of the mouse is not used anywhere.

A second part asks whether these properties together tell the cell type of a mouse that was
left out: a logistic regression on the cells of all other mice gives every cell of the
left-out mouse a score, the scores are averaged per mouse, and the area under the curve over
mice is tested by giving the mice other cell types at random (``N_PERM`` times), for all
properties, for those of timing and course alone, and for the size of the signal and the ROI.

Outputs in results/main-findings/celltype: ``basic-cells.csv`` and ``basic-classifier.csv``.
celltype/compare.py reads the first and tests each property per mouse and over cells. Local.

Usage: PYTHONPATH=src python scripts/main_findings/celltype/basic.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from celltype_stats import (  # noqa: E402
    autocorr_at,
    coupling,
    fano,
    interval_cv,
    near_share,
    switch_response,
    top_share,
)
from roi_groups import read_groups  # noqa: E402

F = ROOT / "results" / "main-findings"
OUT = F / "celltype"
S2P = ROOT / "results" / "stage1" / "full-2026-12-18"
MIN_EVENTS, NEAR_S, COUNT_BIN_S, SWITCH_S = 6, 2.0, 10.0, 2.0
N_PERM = 500
TIMING = (
    "half_decay_s",
    "rise_s",
    "width_s",
    "interval_cv",
    "near_share",
    "fano",
    "duty",
    "size_cv",
    "top_share",
    "ac_2s",
    "ac_10s",
    "drift",
    "coupling",
    "on_size",
    "on_rose",
    "off_size",
    "off_rose",
)
SIZE = ("rate_hz", "events_per_min", "amplitude", "noise_sd", "snr_event", "f_over_neuropil")
SHAPE = ("npix", "radius", "aspect_ratio", "compact")
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "animals.csv", newline=""))
}


def binned(x: np.ndarray, good: np.ndarray, k: int) -> np.ndarray:
    """Mean of each row of ``x`` over consecutive stretches of ``k`` frames; NaN where fewer
    than half the frames of a stretch are good."""
    n = (x.shape[1] // k) * k
    v = np.where(good[None, :n], x[:, :n], np.nan).reshape(x.shape[0], -1, k)
    ok = good[:n].reshape(-1, k).mean(axis=1) >= 0.5
    with np.errstate(invalid="ignore"):
        out = np.nanmean(v, axis=2)
    out[:, ~ok] = np.nan
    return out


def one(rec: dict) -> pd.DataFrame | None:
    e = rec["exp_id"]
    q = e.split("_")
    with h5py.File(
        F / "sync" / f"sub-{q[-1]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "sync.h5"
    ) as h:
        rois = np.flatnonzero(read_groups(h) == "soma")
        if rois.size == 0:
            return None
        t = h["frame_times"][:].astype(float)
        good = ~h["bad_frames"][:].astype(bool)
        light = h["light_on"][:].astype(bool)
        spikes = h["spikes"][rois].astype(float)
        masks = h["transient_masks"][rois] > 0
        raw, npil = h["F_raw"][rois].astype(float), h["Fneu_raw"][rois].astype(float)
        raw_head = h["F_raw"][:3, :2000]
        tr = pd.DataFrame(
            {
                k: h[f"transients/{k}"][:]
                for k in (
                    "roi",
                    "onset_time",
                    "amplitude",
                    "half_decay_s",
                    "rise_s",
                    "width_s",
                    "cut",
                )
            }
        )
        count = h["transients_roi/count"][:][rois]
        noise = h["transients_roi/noise_sd"][:][rois]
        snr = h["roi_qc/snr_event"][:][rois]
    fps = 1.0 / np.median(np.diff(t))
    minutes = t.size / fps / 60.0
    plane = S2P / f"sub-{q[-1]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "suite2p" / "plane0"
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    if not np.allclose(np.load(plane / "F.npy", mmap_mode="r")[:3, :2000], raw_head):
        raise ValueError(f"{e}: the stored Suite2p run is not that of sync.h5")
    k1 = max(1, int(round(fps)))
    rate = binned(spikes, good, k1)  # (rois, seconds)
    keep = np.isfinite(rate).all(axis=0)
    r1 = rate[:, keep]
    third = r1.shape[1] // 3
    mean = r1.mean(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        drift = np.where(mean > 0, (r1[:, -third:].mean(1) - r1[:, :third].mean(1)) / mean, np.nan)
    change = np.flatnonzero(np.diff(light.astype(np.int8)) != 0) + 1
    filled = np.where(good[None, :], spikes, np.nan)
    filled = np.where(np.isfinite(filled), filled, np.nanmean(filled, axis=1, keepdims=True))
    ks = int(round(SWITCH_S * fps))
    on = switch_response(filled, change[light[change]], ks, ks)
    off = switch_response(filled, change[~light[change]], ks, ks)
    edges = np.arange(0.0, t[-1] + COUNT_BIN_S, COUNT_BIN_S)
    rows = []
    for i, roi in enumerate(rois):
        ev = tr[tr.roi == roi]
        whole = ev[ev.cut == 0] if "cut" in ev else ev
        enough = len(ev) >= MIN_EVENTS
        s = stat[roi]
        rows.append(
            dict(
                exp_id=e,
                roi=int(roi),
                half_decay_s=float(whole.half_decay_s.median()) if len(whole) else np.nan,
                rise_s=float(whole.rise_s.median()) if len(whole) else np.nan,
                width_s=float(whole.width_s.median()) if len(whole) else np.nan,
                interval_cv=interval_cv(ev.onset_time, MIN_EVENTS),
                near_share=near_share(ev.onset_time, NEAR_S, MIN_EVENTS),
                fano=fano(np.histogram(ev.onset_time, edges)[0]) if enough else np.nan,
                duty=float(masks[i][good].mean()),
                size_cv=float(ev.amplitude.std() / ev.amplitude.mean()) if enough else np.nan,
                top_share=top_share(r1[i], 0.1),
                ac_2s=autocorr_at(r1[i], 2),
                ac_10s=autocorr_at(r1[i], 10),
                drift=float(drift[i]),
                on_size=float(on[0][i]),
                on_rose=float(on[1][i]),
                off_size=float(off[0][i]),
                off_rose=float(off[1][i]),
                rate_hz=float(spikes[i][good].mean() * fps),
                events_per_min=float(count[i] / minutes),
                amplitude=float(ev.amplitude.median()) if len(ev) else np.nan,
                half_decay_all_s=float(ev.half_decay_s.median()) if len(ev) else np.nan,
                noise_sd=float(noise[i]),
                snr_event=float(snr[i]),
                f_over_neuropil=float(raw[i].mean() / npil[i].mean()),
                npix=float(s["npix"]),
                radius=float(s["radius"]),
                aspect_ratio=float(s["aspect_ratio"]),
                compact=float(s["compact"]),
                n_events=int(len(ev)),
            )
        )
    out = pd.DataFrame(rows)
    out["coupling"] = coupling(r1)
    out["cells_in_recording"] = rois.size
    return out


def mouse_auc(d: pd.DataFrame, cols, label: np.ndarray | None = None) -> float:
    """Area under the curve over mice of a score fitted without the cells of that mouse."""
    y = (d.celltype == "nonpenk").to_numpy() if label is None else label
    x = d[list(cols)].to_numpy(dtype=float)
    score = np.full(len(d), np.nan)
    for a in d.animal.unique():
        test = (d.animal == a).to_numpy()
        if np.unique(y[~test]).size < 2:
            return float("nan")
        med = np.nanmedian(x[~test], axis=0)
        xt, xs = (
            np.where(np.isfinite(x[~test]), x[~test], med),
            np.where(np.isfinite(x[test]), x[test], med),
        )
        mu, sd = xt.mean(axis=0), xt.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        model = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
        model.fit((xt - mu) / sd, y[~test])
        score[test] = model.decision_function((xs - mu) / sd)
    per = (
        pd.DataFrame(dict(animal=d.animal.to_numpy(), s=score, y=y))
        .groupby("animal")
        .agg(s=("s", "mean"), y=("y", "first"))
    )
    return float(roc_auc_score(per.y, per.s))


def main() -> None:
    recs = [
        r
        for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
        if r["exclude"] != "1"
    ]
    d = pd.concat([x for x in (one(r) for r in recs) if x is not None], ignore_index=True)
    d["animal"] = d.exp_id.str.split("_").str[-1]
    d["celltype"] = d.animal.map(AN)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "basic-cells.csv", index=False)
    print(f"{len(d)} cell bodies of {d.animal.nunique()} mice, {d.exp_id.nunique()} recordings")
    rng = np.random.default_rng(20270101)
    mice = d.groupby("animal").celltype.first()
    rows = []
    for name, cols in (
        ("all properties", (*TIMING, *SIZE, *SHAPE)),
        ("timing and course of the activity", TIMING),
        ("size of the signal and the ROI", (*SIZE, *SHAPE)),
    ):
        obs = mouse_auc(d, cols)
        null = []
        for _ in range(N_PERM):
            shuffled = dict(zip(mice.index, rng.permutation(mice.to_numpy()), strict=True))
            null.append(mouse_auc(d, cols, (d.animal.map(shuffled) == "nonpenk").to_numpy()))
        null = np.array(null)
        p = float((1 + (null >= obs).sum()) / (1 + N_PERM))
        rows.append(
            dict(properties=name, n=len(cols), auc=obs, null_median=float(np.nanmedian(null)), p=p)
        )
        print(
            f"{name}: area under the curve over mice {obs:.2f} (shuffled {np.nanmedian(null):.2f}), p = {p:.3f}"
        )
    pd.DataFrame(rows).to_csv(OUT / "basic-classifier.csv", index=False)


if __name__ == "__main__":
    main()
