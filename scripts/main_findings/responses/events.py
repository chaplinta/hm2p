"""Calcium events of every ROI by light and by movement: how many, how large and how long.

For every counted cell body, counted dendrite and rejected ROI with cell-like events,
over the good frames with the lights on and off, still and moving (on the spot or travelling),
and light and dark within still and within moving:

  freq       events per minute (onsets)
  freq_big   the same for events of twice the detection threshold or more (10 noise SDs). The
             threshold of the detector is one number per recording, so noise that differs with
             the light changes the count of small events first and that of large ones hardly
  amp        median peak above base (dF/F0)
  area       median integral of dF/F0 above base from onset to end (dF/F0 x s)
  deconv, spikes  median of the deconvolved trace and of the expected spikes summed over an event
             (from 0.2 s before the onset, because CASCADE is smoothed over 0.2 s)
  rise, half_decay, width   medians (s); events cut by the next one are left out, as in
             ``celltype/basic.py``
  near       share of the events within 2 s of the one before (light and dark)
  fano       variance over mean of the counts in 10 s bins (light and dark)
  noise      noise of dF/F0 outside events, from differences of successive frames
  in_*, out_*  mean of each continuous signal inside and outside the detected events

An event belongs to the condition of its onset; those whose peak is in the other light are left
out. Sizes and times need MIN_EVENTS events in the condition. ``rho_*``: rank correlation over
the events of an ROI of event size with half-decay and with width (20 events or more).

The mean course of an event in each signal, aligned on the onset and read at 0.1 s steps, is
taken over the events with no other onset in the 2 s before and the 3 s after, separately for
light and dark. dF/F0 is given above base and divided by the amplitude of the event.

Writes events.csv (a row per ROI) and event-courses.npz to results/main-findings/responses.
Local, about a minute.

Usage: PYTHONPATH=src python scripts/main_findings/responses/events.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from celltype_stats import fano, near_share  # noqa: E402
from recording import OUT, WORKERS, load, recordings  # noqa: E402
from responses_stats import aligned, isolated, noise_sd  # noqa: E402

MIN_EVENTS, MIN_RHO, NEAR_S, BIN_S = 5, 20, 2.0, 10.0
GRID = np.round(np.arange(-1.0, 3.01, 0.1), 2)
CONT = ("dff", "deconv", "spikes")
SIZES = ("amp", "area", "deconv", "spikes", "rise", "half_decay", "width")


def one(rec: dict):
    d = load(rec["exp_id"])
    t, good, light, state, sig, tr = (d[k] for k in ("t", "good", "light", "state", "sig", "tr"))
    n, fps = t.size, d["fps"]
    cond = {
        "all": good,
        "light": good & light,
        "dark": good & ~light,
        "still": good & (state == 0),
        "moving": good & (state > 0),
    }
    for s in ("still", "moving"):
        for c in ("light", "dark"):
            cond[f"{c}_{s}"] = cond[c] & cond[s]
    on = np.clip(np.round(tr.onset_frame).astype(int), 0, n - 1).to_numpy()
    pk = np.clip(tr.peak_frame.astype(int), 0, n - 1).to_numpy()
    nxt = tr.groupby("row").onset_frame.shift(-1).fillna(n - 1)
    end = np.where(np.isfinite(tr.end_frame), tr.end_frame, nxt)
    end = np.clip(np.ceil(end).astype(int), on + 1, n - 1)
    row = tr.row.to_numpy()
    usable = good[on] & good[pk] & (light[on] == light[pk])
    cs = {k: np.cumsum(np.c_[np.zeros(len(sig[k])), sig[k]], axis=1) for k in CONT}
    lead = int(round(0.2 * fps))
    a0 = np.maximum(on - lead, 0)
    tr["area"] = (
        cs["dff"][row, end + 1] - cs["dff"][row, on] - tr.base.to_numpy() * (end + 1 - on)
    ) / fps
    for k in ("deconv", "spikes"):
        tr[k] = cs[k][row, end + 1] - cs[k][row, a0]
    tr["amp"] = tr.amplitude
    tr["big"] = tr.amplitude.to_numpy() >= 10 * d["noise"][row]
    for k, c in (("rise", "rise_s"), ("half_decay", "half_decay_s"), ("width", "width_s")):
        tr[k] = tr[c].where(~tr.cut.astype(bool))
    tr["ok"] = usable
    for c, m in cond.items():
        tr[f"in_{c}"] = usable & m[on]
    minutes = {c: m.sum() / fps / 60 for c, m in cond.items()}
    k = int(round(BIN_S * fps))
    nb = n // k
    of_bin = {c: cond[c][: nb * k].reshape(nb, k).mean(axis=1) >= 0.9 for c in ("light", "dark")}
    counts = sig["onsets"][:, : nb * k].reshape(-1, nb, k).sum(axis=2)
    inside = sig["events"] > 0
    rows, courses = [], {c: {s: [] for s in (*CONT, "n")} for c in ("light", "dark")}
    for i, ident in enumerate(d["ident"].to_dict("records")):
        e = tr[row == i].sort_values("onset_time")
        r = dict(ident, n_events=int(e.ok.sum()))
        for c in cond:
            x = e[e[f"in_{c}"]]
            r[f"n_{c}"] = len(x)
            r[f"freq_{c}"] = len(x) / minutes[c] if minutes[c] > 0.5 else np.nan
            r[f"freq_big_{c}"] = x.big.sum() / minutes[c] if minutes[c] > 0.5 else np.nan
            for s in SIZES:
                v = x[s].dropna()
                r[f"{s}_{c}"] = float(v.median()) if len(v) >= MIN_EVENTS else np.nan
            for s in CONT:
                mi, mo = cond[c] & inside[i], cond[c] & ~inside[i]
                r[f"in_{s}_{c}"] = float(sig[s][i, mi].mean()) if mi.sum() >= 10 else np.nan
                r[f"out_{s}_{c}"] = float(sig[s][i, mo].mean()) if mo.sum() >= 10 else np.nan
        for c in ("light", "dark"):
            x = e[e[f"in_{c}"]]
            r[f"near_{c}"] = near_share(x.onset_time.to_numpy(), NEAR_S)
            r[f"fano_{c}"] = fano(counts[i, of_bin[c]]) if len(x) >= MIN_EVENTS else np.nan
            r[f"noise_{c}"] = noise_sd(sig["dff"][i], cond[c] & ~inside[i])
        x = e[e.ok & ~e.cut.astype(bool)]
        for s in ("half_decay", "width"):
            v = x[["amp", s]].dropna()
            many = len(v) >= MIN_RHO
            r[f"rho_{s}"] = float(spearmanr(v.amp, v[s])[0]) if many else np.nan
        rows.append(r)
        alone = isolated(e.onset_time.to_numpy(), 2.0, GRID[-1])
        for c in ("light", "dark"):
            x = e[alone & e[f"in_{c}"].to_numpy()]
            courses[c]["n"].append(len(x))
            for s in CONT:
                if len(x) == 0:
                    courses[c][s].append(np.full(GRID.size, np.nan))
                    continue
                w = aligned(sig[s][i], t, x.onset_time.to_numpy(), GRID)
                if s == "dff":
                    w = (w - x.base.to_numpy()[:, None]) / x.amp.to_numpy()[:, None]
                courses[c][s].append(np.nanmean(w, axis=0) if np.isfinite(w).any() else w[0])
    out = {f"{c}_{s}": np.asarray(v) for c, q in courses.items() for s, v in q.items()}
    print(rec["exp_id"], len(rows), "ROIs,", int(tr.ok.sum()), "events", flush=True)
    return pd.DataFrame(rows), out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as p:
        res = list(p.map(one, recordings()))
    table = pd.concat([r[0] for r in res], ignore_index=True)
    table.to_csv(OUT / "events.csv", index=False)
    np.savez_compressed(
        OUT / "event-courses.npz",
        grid=GRID,
        **{k: np.concatenate([r[1][k] for r in res]) for k in res[0][1]},
    )
    print(
        table.groupby(["group", "celltype"]).agg(rois=("roi", "size"), events=("n_events", "sum"))
    )
