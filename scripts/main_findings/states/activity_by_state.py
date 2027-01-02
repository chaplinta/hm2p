"""Activity by movement state, light and cell type: per-cell table and transition-triggered averages.

Exploratory (2026-12-19). Inputs: sync.h5 of the run of 2026-12-19 (CASCADE spikes, V&H events,
move_state at imaging rate), metadata/imaging/experiments.csv, metadata/imaging/animals.csv.
Sessions with exclude = 1 are left out. Cells = groups soma and dendrite of roi_groups.py (one ROI per cell).
Frames: not bad_frames, state known.
"""

import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roi_groups import read_groups  # noqa: E402

M = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
OUT = M / "results/main-findings/states"
SYNC = M / "results/main-findings/sync"
STATES = ((0, "still"), (1, "spot"), (2, "travel"))
N_SHIFT = 200
MIN_FRAMES = 300  # about 30 s in a condition before a rate is reported
rng = np.random.default_rng(20261219)

exps = pd.read_csv(M / "metadata/imaging/experiments.csv")
animals = pd.read_csv(M / "metadata/imaging/animals.csv").set_index("animal_id")
exps["animal"] = exps.exp_id.str.split("_").str[-1].astype(int)
exps["celltype"] = exps.animal.map(animals.celltype)
exps = exps[exps.exclude != 1]


def rates(sig: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean of each row of sig over the frames in mask; NaN when the mask is short."""
    n = int(mask.sum())
    return sig[:, mask].mean(axis=1) if n >= MIN_FRAMES else np.full(sig.shape[0], np.nan)


def index(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((a + b) > 0, (a - b) / (a + b), np.nan)


def runs(x: np.ndarray):
    change = np.flatnonzero(np.diff(x) != 0) + 1
    return np.r_[0, change], np.r_[change, len(x)]


cells, sessions, trig = [], [], {}
for _, e in exps.iterrows():
    q = e.exp_id.split("_")
    f = SYNC / f"sub-{q[-1]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "sync.h5"
    with h5py.File(f) as h:
        t = h["frame_times"][:]
        typ = h["roi_types"][:]
        sel = np.isin(read_groups(h), ("soma", "dendrite"))
        spk = h["spikes"][:][sel].astype(np.float64)
        evt = (h["transient_masks"][:][sel] > 0).astype(np.float64)
        dff = h["dff"][:][sel].astype(np.float64)
        state = h["move_state"][:]
        light = h["light_on"][:].astype(bool)
        bad = h["bad_frames"][:].astype(bool)
        head = h["speed_head_smooth_cm_s"][:]
        disp = h["net_displacement_cm"][:]
    fs = 1.0 / np.median(np.diff(t))
    good = ~bad & (state != 255)
    kind = np.where(typ[sel] == 0, "soma", "dend")
    unit = f"{e.animal}-{e.fibre}"
    base = dict(
        exp_id=e.exp_id,
        animal=e.animal,
        celltype=e.celltype,
        fibre=e.fibre,
        unit=unit,
        primary=int(e.primary_exp == 1),
    )
    # --- session behaviour, light against dark
    srow = dict(
        base,
        minutes=good.sum() / fs / 60,
        n_soma=int((kind == "soma").sum()),
        n_dend=int((kind == "dend").sum()),
    )
    for lname, lm in (("all", np.ones(len(t), bool)), ("light", light), ("dark", ~light)):
        g = good & lm
        for code, name in STATES:
            srow[f"frac_{name}_{lname}"] = float(np.mean(state[g] == code)) if g.sum() else np.nan
        srow[f"head_speed_moving_{lname}"] = (
            float(np.nanmedian(head[g & (state != 0)])) if (g & (state != 0)).sum() else np.nan
        )
        srow[f"disp_travel_{lname}"] = (
            float(np.nanmedian(disp[g & (state == 2)])) if (g & (state == 2)).sum() else np.nan
        )
    st, en = runs(state)
    for code, name in STATES:
        d = (en - st)[state[st] == code] / fs
        srow[f"n_runs_{name}"] = len(d)
        srow[f"median_run_s_{name}"] = float(np.median(d)) if len(d) else np.nan
    sessions.append(srow)
    if not sel.any():
        continue
    # --- per cell
    mean_spk, mean_evt = rates(spk, good), rates(evt, good)
    out = {"kind": kind, "spk_mean_hz": mean_spk, "evt_frac": mean_evt}
    r = {}
    for code, name in STATES:
        for lname, lm in (("all", np.ones(len(t), bool)), ("light", light), ("dark", ~light)):
            m = good & (state == code) & lm
            r[name, lname] = rates(spk, m)
            out[f"spk_{name}_{lname}"] = r[name, lname]
            out[f"evt_{name}_{lname}"] = rates(evt, m)
            out[f"dff_{name}_{lname}"] = rates(dff, m)
            out[f"frames_{name}_{lname}"] = np.full(spk.shape[0], int(m.sum()))
    for lname, lm in (("light", light), ("dark", ~light)):
        out[f"spk_{lname}"] = rates(spk, good & lm)
        out[f"evt_{lname}"] = rates(evt, good & lm)
    pairs = (("travel", "still"), ("spot", "still"), ("travel", "spot"))
    for a, b in pairs:
        out[f"idx_{a}_{b}"] = index(r[a, "all"], r[b, "all"])
        for lname in ("light", "dark"):
            out[f"idx_{a}_{b}_{lname}"] = index(r[a, lname], r[b, lname])
    # circular-shift null: the state series is moved against the spikes by at least 30 s
    lo = int(30 * fs)
    null = {p: np.full((N_SHIFT, spk.shape[0]), np.nan) for p in pairs}
    for i, s in enumerate(rng.integers(lo, len(t) - lo, N_SHIFT)):
        st_s = np.roll(state, s)
        g = ~bad & (st_s != 255)
        rr = {name: rates(spk, g & (st_s == code)) for code, name in STATES}
        for a, b in pairs:
            null[a, b][i] = index(rr[a], rr[b])
    for a, b in pairs:
        obs = out[f"idx_{a}_{b}"]
        nl = null[a, b]
        centre = np.nanmean(nl, axis=0)
        p = (1 + np.nansum(np.abs(nl - centre) >= np.abs(obs - centre), axis=0)) / (
            1 + np.sum(np.isfinite(nl), axis=0)
        )
        out[f"p_{a}_{b}"] = np.where(np.isfinite(obs), p, np.nan)
    c = pd.DataFrame(out)
    for k, v in base.items():
        c[k] = v
    c["roi"] = np.flatnonzero(sel)
    cells.append(c)
    # --- transition-triggered soma rate (each cell divided by its session mean, then mean over soma)
    soma = kind == "soma"
    if soma.sum() >= 5:
        ok = soma & (mean_spk > 0)
        pop = np.nanmean(spk[ok] / mean_spk[ok, None], axis=0)
        pop[bad] = np.nan
        pre, post = int(round(4 * fs)), int(round(6 * fs))
        need = int(round(2 * fs))  # at least 2 s in the state before and in the state after
        moving = (state == 1) | (state == 2)
        kinds = {
            "still_to_moving": (state == 0, moving),
            "moving_to_still": (moving, state == 0),
            "still_to_spot": (state == 0, state == 1),
            "still_to_travel": (state == 0, state == 2),
            "spot_to_travel": (state == 1, state == 2),
            "travel_to_spot": (state == 2, state == 1),
        }
        for name, (before, after) in kinds.items():
            idx = [
                i
                for i in range(pre, len(t) - post)
                if after[i]
                and before[i - 1]
                and before[i - need : i].all()
                and after[i : i + need].all()
            ]
            if len(idx) >= 5:
                seg = np.array([pop[i - pre : i + post] for i in idx])
                trig.setdefault(name, []).append(
                    dict(base, n=len(idx), trace=np.nanmean(seg, axis=0), fs=fs)
                )
        # position within a travelling run of 4 s or more: first, middle, last third
        for code, name in ((2, "travel"), (0, "still"), (1, "spot")):
            thirds = []
            for a, b in zip(st, en):
                if state[a] == code and (b - a) >= int(4 * fs):
                    k = (b - a) // 3
                    thirds.append(
                        [
                            np.nanmean(pop[a : a + k]),
                            np.nanmean(pop[a + k : b - k]),
                            np.nanmean(pop[b - k : b]),
                        ]
                    )
            if len(thirds) >= 5:
                srow[f"{name}_first"], srow[f"{name}_mid"], srow[f"{name}_last"] = np.nanmean(
                    np.array(thirds), axis=0
                )
                srow[f"{name}_long_runs"] = len(thirds)

cells = pd.concat(cells, ignore_index=True)
cells.to_csv(OUT / "cells.csv", index=False)
pd.DataFrame(sessions).to_csv(OUT / "sessions.csv", index=False)
rows = []
for name, lst in trig.items():
    for d in lst:
        n = len(d["trace"])
        tt = (np.arange(n) - int(round(4 * d["fs"]))) / d["fs"]
        grid = np.arange(-4, 6, 0.1)
        rows.append(
            dict(
                kind=name,
                exp_id=d["exp_id"],
                unit=d["unit"],
                celltype=d["celltype"],
                fibre=d["fibre"],
                n=d["n"],
                **{f"t{g:+.1f}": v for g, v in zip(grid, np.interp(grid, tt, d["trace"]))},
            )
        )
pd.DataFrame(rows).to_csv(OUT / "triggered.csv", index=False)
print(
    "sessions:",
    len(sessions),
    "| cells:",
    cells.groupby("kind").size().to_dict(),
    "| units with soma:",
    cells[cells.kind == "soma"].unit.nunique(),
)
print({k: len(v) for k, v in trig.items()})
