"""Autocorrelation of the spike rate of every cell body and of the behaviour (timescales, part A).

For each of the recordings in the analysis (``exclude != 1``), from the local ``sync.h5``:

cell bodies   The spike rate estimated by CASCADE (expected spikes per frame) of the counted
    cell bodies. Frames marked bad, and frames without an estimate, are left out. The mean
    response over the light cycle is subtracted (``timescales_stats.subtract_cycle_mean``,
    1 s of phase per bin) and the autocorrelation is computed within unbroken stretches of
    good frames, at lags from one frame to 60 s (``timescales_stats.autocorr``). It is then
    read at lags common to all recordings (``LAGS``, every 0.1 s), because the frame rate
    differs between recordings.
event onsets  The same for the onsets of the calcium events (the number of events that start
    in each frame). An onset has no extent in time, so this autocorrelation holds neither the
    smoothing of CASCADE nor the time course of a single event: what it shows at a lag of
    seconds is how the events are placed in time.
by condition  The same within the frames of one condition: lights on and lights off, still
    (``move_state`` 0) and moving (1 or 2). The stretches of the two conditions of a pair are
    cut to the same lengths first (``timescales_stats.match_runs``), and the mean of the
    condition is subtracted. A lag with fewer than ``MIN_PAIRS`` pairs of frames has no value.
behaviour     Speed of the head and angular head velocity, signed and unsigned, with the same
    steps; heading as the mean cosine of its change over each lag
    (``timescales_stats.circular_autocorr``); and the length of every complete stay in one
    movement state (``timescales_stats.dwell_times``).

Each curve is fitted with an exponential and an offset from 1.5 s (``FIRST_LAG_S``) to 60 s
and to 20 s (Murray et al. 2014; see timescales_stats.py, which also states what the fit can
recover). The fit of one cell is kept in the table but is not a stable estimate below
``MIN_EVENTS_CELL`` calcium events; the time constants that are reported come from the
autocorrelation averaged over cells (timescales/summarise.py). Per recording that average
is fitted here, and marked when the cell bodies have fewer than ``MIN_EVENTS_POOLED`` events
between them.

In 9 of the recordings the sheet has "?" for the periods in which the mouse was held by the
tether (``bad_behav_times``); there those periods are not left out (column ``tether_marked``).

A measure per cell body that needs no fit is kept beside the fits: the autocorrelation summed
over the lags from 1.5 to 10 s (``area_s``; times the 0.1 s between lags, so in seconds), for
the whole recording and for each condition. It is noisy for one cell but has no bias, so its
mean over cells can be compared between conditions and between the cell types. It rises with
the time constant and also with the share of the variance that the slow part holds (which
grows with the rate of events), so a difference in it is not by itself a difference in time
constant.

Outputs in results/main-findings/timescales:
  cells.csv       one row per cell body: fit of its own autocorrelation, of each half of the
                  recording, its autocorrelation at 2 and 10 s, calcium events in good frames
  curves.npz      ``lags`` and the autocorrelation of every cell body (rows as in cells.csv):
                  ``cells``, ``cells_light``, ``cells_dark``, ``cells_still``, ``cells_moving``,
                  ``cells_onsets``;
                  of the behaviour per recording (rows as in recordings.csv): ``speed``,
                  ``ahv``, ``abs_ahv``, ``heading``
  recordings.csv  one row per recording: fits of the behaviour and of the mean over its cells
  dwell.csv       one row per complete stay in a movement state

Local files only; reads nothing from S3 and writes nothing outside its folder.

Usage: PYTHONPATH=src python scripts/main_findings/timescales/autocorrelation.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings" / "egocentric"))
import timescales_stats as ts  # noqa: E402
from compute import load_behaviour, sync_path  # noqa: E402  (egocentric/compute.py)
from roi_groups import read_groups  # noqa: E402
from signals import load_signals  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "timescales"
LAGS = np.round(np.arange(0.0, 60.05, 0.1), 1)  # s
MIN_PAIRS = 200  # pairs of frames a lag needs: about 20 s of recording
RANGES = {"": 60.0, "_20": 20.0}  # suffix of the columns: last lag of the fit (s)
AREA = (LAGS >= ts.FIRST_LAG_S) & (LAGS <= 10.0)  # lags of the measure without a fit
CONDITIONS = ("light", "dark", "still", "moving")
ANIMALS = {
    r["animal_id"]: r for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "animals.csv", newline=""))
}


def curves(x: np.ndarray, runs: np.ndarray, fps: float) -> np.ndarray:
    """Autocorrelation of each row of ``x`` within ``runs``, at ``LAGS``."""
    r, pairs = ts.autocorr(x, runs, int(np.ceil(LAGS[-1] * fps)) + 1)
    return at_lags(r, pairs, fps)


def at_lags(r: np.ndarray, pairs: np.ndarray, fps: float) -> np.ndarray:
    """Curves given per frame of lag, read at ``LAGS``; NaN where a lag has too few pairs."""
    r = np.where(pairs[None, :] >= MIN_PAIRS, np.atleast_2d(r), np.nan)
    lag = np.arange(r.shape[1]) / fps
    out = np.full((r.shape[0], LAGS.size), np.nan)
    for i, row in enumerate(r):
        out[i] = np.interp(LAGS, lag, row, right=np.nan)
    return out


def area(curve: np.ndarray) -> float:
    """Autocorrelation summed over the lags of ``AREA`` (s); NaN if a lag has no value."""
    return float(curve[AREA].sum() * (LAGS[1] - LAGS[0]))


def fits(curve: np.ndarray, name: str) -> dict:
    """Columns of the two fits of one curve: ``tau{name}_s``, ``amp``, ``offset``, ``r2``."""
    out = {}
    for suffix, last in RANGES.items():
        f = ts.fit_exponential(LAGS, curve, ts.FIRST_LAG_S, last)
        out[f"tau{name}{suffix}_s"] = f["tau"]
        out[f"amp{name}{suffix}"] = f["amp"]
        out[f"offset{name}{suffix}"] = f["offset"]
        out[f"r2{name}{suffix}"] = f["r2"]
    return out


def centred(spikes, bad, t, light) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Good frames, phase of the light cycle, and the rate minus its mean over the cycle.

    Frames without an estimate (the ends of the recording) are not good. A cell body with no
    estimate at all is set to zero, which gives it no autocorrelation, and holds no frame back.
    """
    estimated = np.isfinite(spikes).any(axis=1)
    good = ~bad & np.isfinite(spikes[estimated]).all(axis=0)
    phase = ts.cycle_phase(t, light)
    return good, phase, ts.subtract_cycle_mean(np.nan_to_num(spikes), phase, good)


def one(rec: dict) -> dict:
    exp_id = rec["exp_id"]
    animal = exp_id.split("_")[-1]
    b = load_behaviour(exp_id)
    fps, t, light, state = b["fps"], b["t"], b["light"], b["state"]
    with h5py.File(sync_path(exp_id)) as h:
        rois = np.flatnonzero(read_groups(h) == "soma")
        sig = load_signals(h, ROOT, exp_id, rois, onsets=True)
    onsets = sig["onsets"]
    good, phase, x = centred(sig["spikes"], b["bad"], t, light)
    half = np.arange(t.size) < t.size // 2
    moving = np.isin(state, (1, 2))
    light_runs = ts.match_runs(ts.runs_of(good & light), ts.runs_of(good & ~light))
    state_runs = ts.match_runs(ts.runs_of(good & (state == 0)), ts.runs_of(good & moving))
    out = dict(
        cells=curves(x, ts.runs_of(good), fps),
        cells_light=curves(x, light_runs[0], fps),
        cells_dark=curves(x, light_runs[1], fps),
        cells_still=curves(x, state_runs[0], fps),
        cells_moving=curves(x, state_runs[1], fps),
        cells_onsets=curves(ts.subtract_cycle_mean(onsets, phase, good), ts.runs_of(good), fps),
    )
    first = curves(x, ts.runs_of(good & half), fps)
    second = curves(x, ts.runs_of(good & ~half), fps)
    n_events = onsets[:, good].sum(axis=1)
    common = dict(
        exp_id=exp_id,
        animal=animal,
        celltype=ANIMALS[animal]["celltype"],
        gcamp=ANIMALS[animal]["gcamp"],
    )
    out["rows"] = [
        dict(
            **common,
            roi=int(roi),
            n_events=int(n_events[i]),
            enough_events=bool(n_events[i] >= ts.MIN_EVENTS_CELL),
            **fits(out["cells"][i], ""),
            tau_first_half_s=ts.fit_exponential(LAGS, first[i], ts.FIRST_LAG_S, 60.0)["tau"],
            tau_second_half_s=ts.fit_exponential(LAGS, second[i], ts.FIRST_LAG_S, 60.0)["tau"],
            r_2s=float(out["cells"][i][LAGS == 2.0][0]),
            r_10s=float(out["cells"][i][LAGS == 10.0][0]),
            area_s=area(out["cells"][i]),
            **{f"area_{c}_s": area(out[f"cells_{c}"][i]) for c in CONDITIONS},
        )
        for i, roi in enumerate(rois)
    ]

    # ---- behaviour
    known = ~b["bad"] & np.isfinite(b["speed"]) & np.isfinite(b["ahv"])
    beh = np.stack([b["speed"], b["ahv"], np.abs(b["ahv"])])
    beh = curves(ts.subtract_cycle_mean(beh, phase, known), ts.runs_of(known), fps)
    out.update(speed=beh[0], ahv=beh[1], abs_ahv=beh[2])
    faces = ~b["bad"] & np.isfinite(b["heading"])
    out["heading"] = at_lags(
        *ts.circular_autocorr(
            np.deg2rad(np.where(faces, b["heading"], 0.0)),
            ts.runs_of(faces),
            int(np.ceil(LAGS[-1] * fps)) + 1,
        ),
        fps,
    )[0]
    stay_state, stay_s = ts.dwell_times(state, ~b["bad"] & np.isin(state, (0, 1, 2)), t)
    out["dwell"] = pd.DataFrame(dict(exp_id=exp_id, state=stay_state, duration_s=stay_s))
    row = dict(
        **common,
        fps=fps,
        minutes=float(good.sum() / fps / 60.0),
        tether_marked=rec["bad_behav_times"].strip() != "?",
        n_cells=int(rois.size),
        n_events=int(n_events.sum()),
        enough_events=bool(n_events.sum() >= ts.MIN_EVENTS_POOLED),
        seconds_light_matched=float((light_runs[0][:, 1] - light_runs[0][:, 0]).sum() / fps),
        seconds_state_matched=float((state_runs[0][:, 1] - state_runs[0][:, 0]).sum() / fps),
        longest_state_stretch_s=float(
            (state_runs[0][:, 1] - state_runs[0][:, 0]).max(initial=0) / fps
        ),
        **fits(ts.mean_curve(out["cells"]), "_cells"),
    )
    for name in ("speed", "ahv", "abs_ahv", "heading"):
        row.update(fits(out[name], f"_{name}"))
    for k, label in enumerate(("still", "on_the_spot", "travelling")):
        d = stay_s[stay_state == k]
        row[f"stays_{label}"] = int(d.size)
        row[f"stay_median_{label}_s"] = float(np.median(d)) if d.size else np.nan
        row[f"stay_mean_{label}_s"] = float(d.mean()) if d.size else np.nan
    out["recording"] = row
    return out


def main() -> None:
    recs = [
        r
        for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
        if r["exclude"].strip() != "1"
    ]
    done = []
    for r in recs:
        done.append(one(r))
        q = done[-1]["recording"]
        print(
            f"{q['exp_id']}: {q['n_cells']} cell bodies, {q['n_events']} events, "
            f"tau of their mean autocorrelation {q['tau_cells_s']:.2f} s, "
            f"speed {q['tau_speed_s']:.2f} s, heading {q['tau_heading_s']:.2f} s",
            flush=True,
        )
    OUT.mkdir(parents=True, exist_ok=True)
    cells = pd.DataFrame([row for d in done for row in d["rows"]])
    cells.to_csv(OUT / "cells.csv", index=False)
    pd.DataFrame([d["recording"] for d in done]).to_csv(OUT / "recordings.csv", index=False)
    pd.concat([d["dwell"] for d in done], ignore_index=True).to_csv(OUT / "dwell.csv", index=False)
    per_cell = ("cells", "cells_onsets", *(f"cells_{c}" for c in CONDITIONS))
    np.savez_compressed(
        OUT / "curves.npz",
        lags=LAGS,
        **{k: np.vstack([d[k] for d in done]).astype(np.float32) for k in per_cell},
        **{
            k: np.vstack([d[k] for d in done]).astype(np.float32)
            for k in ("speed", "ahv", "abs_ahv", "heading")
        },
    )
    print(
        f"{len(cells)} cell bodies of {cells.animal.nunique()} mice, {len(done)} recordings; "
        f"{int(cells.enough_events.sum())} with {ts.MIN_EVENTS_CELL} events or more"
    )


if __name__ == "__main__":
    main()
