"""First look: soma activity around route events (junction passes, corridor squares, dead ends, peeks).

Local, read-only. Inputs: camera-rate kinematics of 2026-12-19 (route), sync.h5 of 2026-12-22
(imaging-rate activity with transients). Output: per-recording event-aligned traces in traces.pkl,
per-cell tests of the upcoming arm in cells.csv, and per-cell mean activity in windows around
each kind of event in cell-windows.csv (with what the movement state alone gives).

Two tests of the past, both for counted cell bodies, for the control ROIs (roi_groups.py) and
for behaviour (cosine and sine of head direction, head speed, turning), over all passes and
over the passes with the lights on and off. They draw from their own random generator, so the
other outputs do not depend on them.

from-cells.csv, from-behaviour.csv: the mirror image of the upcoming-arm test. Does activity
differ by the arm the mouse came from, given the junction and the arm it leaves by? Windows:
before the junction (the mouse is still in different arms, so a difference is expected), at the
junction, and 0.5 to 1.5 s, 1 to 2 s and 2 to 3 s after leaving it.

stem-cells.csv, stem-behaviour.csv, stem-info.csv: one step further back. When the mouse leaves
a corner module by its stem, it comes from the dead end on one side or the other. Each such
pass is followed to the next junction. Activity is compared between the two dead ends in the
stem, at the next junction, and 0.5 to 1.5 s and 1.5 to 2.5 s after leaving that junction
straight on, with the mean of each corner (and each choice at the next junction) removed. The
four corners are pooled in two ways: by the turn made out of the dead-end arm (left or right,
frame of the body) and by the side of the room the dead end is on (west or east). The value is
the difference of the mean activity between the two; p is from 1,000 shuffles of the labels
within corners. stem-info.csv gives the number of passes and the time since the dead end.
"""

from __future__ import annotations

import csv
import os
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from hm2p.analysis.cells import counted_cells
from hm2p.maze.route_measures import analyse_session
from hm2p.maze.topology import build_rose_maze

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roi_groups import read_groups  # noqa: E402
from signals import POSITIVE, load_signals  # noqa: E402
from stage_paths import stage_root  # noqa: E402

ROOT = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
OUT = f"{ROOT}/results/main-findings/passes"
SIGNAL = os.environ.get("HM2P_SIGNAL", "spikes")
TAG = "" if SIGNAL == "spikes" else f"-{SIGNAL}"  # suffix of the output files
KIN_KEYS = (
    "frame_times",
    "x_head_mm",
    "y_head_mm",
    "x_body_mm",
    "y_body_mm",
    "x_maze",
    "y_maze",
    "light_on",
    "bad_behav",
    "move_state",
    "hd_deg",
)
TGRID = np.round(np.arange(-3.0, 3.0001, 0.1), 2)
W = 32  # imaging frames either side (about 3.3 s)
CELL_WIN = {  # windows of cell-windows.csv, in seconds from the event
    "-2 to -1 s": (-2.0, -1.0),
    "-0.5 to 0 s": (-0.5, 0.0),
    "0 to 0.5 s": (0.0, 0.5),
    "1 to 2 s": (1.0, 2.0),
    "-0.5 to 0.5 s": (-0.5, 0.5),
    "-1 to 0 s": (-1.0, 0.0),
    "0 to 1 s": (0.0, 1.0),
}
N_PERM = 1000
RNG = np.random.default_rng(20261223)
RNG_FROM = np.random.default_rng(20261231)  # for the two tests of the past
SQUARES = build_rose_maze().cell_list  # (column, row) of each square
BEHAVIOUR = ("cos_hd", "sin_hd", "speed", "turning")


def nearest(ft, times):
    i = np.clip(np.searchsorted(ft, times), 1, len(ft) - 1)
    return np.where(np.abs(ft[i - 1] - times) < np.abs(ft[i] - times), i - 1, i)


def aligned_mean(x, ft, fps, times):
    """Mean over events of x around each time, on TGRID; and the number of events used."""
    times = np.asarray(times, dtype=float)
    times = times[(times >= ft[0]) & (times <= ft[-1])]
    if times.size == 0:
        return np.full(TGRID.size, np.nan), 0
    i = nearest(ft, times)
    ok = (i - W >= 0) & (i + W < len(ft))
    i = i[ok]
    if i.size == 0:
        return np.full(TGRID.size, np.nan), 0
    off = np.arange(-W, W + 1)
    m = np.nanmean(x[i[:, None] + off[None, :]], axis=0)
    return np.interp(TGRID, off / fps, m), int(i.size)


def window_means(rel, ft, t0, t1):
    """(cells, events) mean activity in [t0, t1) of each event; NaN where the window has no frame."""
    a = np.searchsorted(ft, t0)
    b = np.searchsorted(ft, t1)
    cs = np.concatenate([np.zeros((rel.shape[0], 1)), np.nancumsum(rel, axis=1)], axis=1)
    cn = np.concatenate([[0], np.cumsum(np.isfinite(rel[0]))])
    n = cn[b] - cn[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[:, b] - cs[:, a]) / np.maximum(n, 1), np.nan)


def cell_window_rows(rel, pred, ft, times):
    """Per window of CELL_WIN: events used, and per cell the mean over events of rel and pred.

    Events closer than 3 s to either end of the recording are left out. An event counts for a
    window when the window holds at least one usable frame.
    """
    times = np.asarray(times, dtype=float)
    times = times[(times >= ft[0] + 3.0) & (times <= ft[-1] - 3.0)]
    out = {}
    for name, (lo, hi) in CELL_WIN.items():
        if times.size == 0:
            nan = np.full(rel.shape[0], np.nan)
            out[name] = (0, nan, nan)
            continue
        a = window_means(rel, ft, times + lo, times + hi)
        b = window_means(pred, ft, times + lo, times + hi)
        ok = np.isfinite(a[0]) & np.isfinite(b[0])
        if not ok.any():
            nan = np.full(rel.shape[0], np.nan)
            out[name] = (0, nan, nan)
            continue
        out[name] = (int(ok.sum()), a[:, ok].mean(axis=1), b[:, ok].mean(axis=1))
    return out


def signed_test(vals, strata, sign, rng):
    """Per row of vals: mean of the +1 events minus that of the -1 events, strata centred.

    The mean of each stratum is removed first. p is two-sided, from N_PERM shuffles of the signs
    within strata. NaN with fewer than 20 events or fewer than 6 of either sign.
    """
    ok = np.isfinite(vals).all(axis=0)
    v, st, sg = vals[:, ok].copy(), strata[ok], sign[ok]
    nan = np.full(vals.shape[0], np.nan)
    if ok.sum() < 20 or (sg > 0).sum() < 6 or (sg < 0).sum() < 6:
        return nan, nan, int(ok.sum())
    groups = [np.flatnonzero(st == k) for k in np.unique(st)]
    for m in groups:
        v[:, m] -= v[:, m].mean(axis=1, keepdims=True)

    def stat(x):
        return v[:, x > 0].mean(axis=1) - v[:, x < 0].mean(axis=1)

    obs = stat(sg)
    ge = np.ones(v.shape[0])
    for _ in range(N_PERM):
        perm = sg.copy()
        for m in groups:
            perm[m] = sg[rng.permutation(m)]
        ge += np.abs(stat(perm)) >= np.abs(obs)
    return obs, ge / (N_PERM + 1), int(ok.sum())


def stem_sequences(passes):
    """Passes out of a corner module by its stem after a dead end, with the next junction pass.

    One row per sequence dead end, corner junction, stem, next junction: the corner, the dead
    end, the turn out of the dead-end arm (+1 left, -1 right), whether the dead end is on the
    west (+1) or east (-1) side of its corner, and the times.
    """
    passes = passes.reset_index(drop=True)
    rows = []
    for i in range(1, len(passes)):
        a, b = passes.iloc[i - 1], passes.iloc[i]
        if (
            a["role"] == "corner"
            and a["out_is"] == "stem"
            and a["entry"] == "bar"
            and a["choice"] in ("left", "right")
            and b["role"] == "side"
            and b["arm_in"] == a["arm_out"]
            and b["route_index"] == a["route_index"] + 2
            and not a["filled"]
            and not b["filled"]
        ):
            rows.append(
                {
                    "corner": int(a["junction"]),
                    "dead_end": int(a["arm_in"]),
                    "turn": 1 if a["choice"] == "left" else -1,
                    "west": 1
                    if SQUARES[int(a["arm_in"])][0] < SQUARES[int(a["junction"])][0]
                    else -1,
                    "t_dead": float(a["t_in"]),
                    "t_out_corner": float(a["t_out"]),
                    "t_in_next": float(b["t_in"]),
                    "t_out_next": float(b["t_out"]),
                    "next_choice": b["choice"],
                    "light": a["light_in"],
                }
            )
    return pd.DataFrame(rows)


def strata_stat(vals, strata, labels):
    """Sum over strata of the between-group sum of squares of vals (cells, events)."""
    tot = np.zeros(vals.shape[0])
    for s in np.unique(strata):
        m = strata == s
        v, lab = vals[:, m], labels[m]
        mu = np.nanmean(v, axis=1)
        for g in np.unique(lab):
            vg = v[:, lab == g]
            tot += vg.shape[1] * (np.nanmean(vg, axis=1) - mu) ** 2
    return tot


def upcoming_arm_test(vals, strata, labels, rng=RNG):
    """Permutation p per row of vals for a difference by label within strata."""
    keep = np.zeros(len(strata), dtype=bool)
    for s in np.unique(strata):
        m = strata == s
        labs, cnt = np.unique(labels[m], return_counts=True)
        good = labs[cnt >= 4]
        if good.size >= 2:
            keep |= m & np.isin(labels, good)
    ok = keep & np.isfinite(vals).all(axis=0)
    if ok.sum() < 20:
        return np.full(vals.shape[0], np.nan), int(ok.sum())
    v, st, lab = vals[:, ok], strata[ok], labels[ok]
    obs = strata_stat(v, st, lab)
    ge = np.ones(v.shape[0])
    for _ in range(N_PERM):
        perm = lab.copy()
        for s in np.unique(st):
            m = np.flatnonzero(st == s)
            perm[m] = lab[rng.permutation(m)]
        ge += strata_stat(v, st, perm) >= obs
    return ge / (N_PERM + 1), int(ok.sum())


animals = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(f"{ROOT}/metadata/animals.csv", newline=""))
}
sheet = sorted(
    csv.DictReader(open(f"{ROOT}/metadata/experiments.csv", newline="")), key=lambda r: r["exp_id"]
)
traces, cell_rows, window_rows = {}, [], []
past = {
    k: [] for k in ("from-cells", "from-behaviour", "stem-cells", "stem-behaviour", "stem-info")
}
for r in sheet:
    e = r["exp_id"]
    animal = e.split("_")[-1]
    ses = f"ses-{e[:8]}T{e[9:11]}{e[12:14]}{e[15:17]}"
    with h5py.File(stage_root() / "kin-flat" / f"{e}.kinematics.h5") as f:
        kin = {k: f[k][:] for k in KIN_KEYS}
    s = analyse_session(kin)
    with h5py.File(f"{ROOT}/results/main-findings/sync/sub-{animal}/{ses}/sync.h5") as f:
        ft = f["frame_times"][:].astype(float)
        fps = float(f.attrs["fps_imaging"])
        cells = np.flatnonzero(counted_cells(f["roi_types"][:], f["roi_keep"][:]))
        bad = f["bad_frames"][:].astype(bool)
        state = f["move_state"][:]
        speed = f["speed_head_smooth_cm_s"][:].astype(float)
        hd = f["hd_deg"][:].astype(float)
        use_onsets = SIGNAL == "onsets"
        spikes = (
            load_signals(f, ROOT, e, cells, onsets=use_onsets)[SIGNAL]
            if cells.size
            else np.zeros((0, ft.size))
        )
        ahv = f["ahv_deg_s"][:].astype(float)
        control = np.flatnonzero(read_groups(f) == "control")
        control_x = (
            load_signals(f, ROOT, e, control, onsets=use_onsets)[SIGNAL]
            if control.size
            else np.zeros((0, ft.size))
        )
    rec = {
        "exp_id": e,
        "animal": animal,
        "fibre": r["fibre"],
        "exclude": r["exclude"] == "1",
        "celltype": animals.get(animal),
        "n_soma": int(cells.size),
        "fps": fps,
        "events": {},
    }
    if cells.size:
        spikes[:, bad] = np.nan
        mean = np.nanmean(spikes, axis=1)
        if SIGNAL in POSITIVE:
            live = mean > 0
            rel = spikes[live] / mean[live, None]
        else:
            sd = np.nanstd(spikes, axis=1)
            live = sd > 0
            rel = (spikes[live] - mean[live, None]) / sd[live, None]
        cells = cells[live]
        rec["n_soma_used"] = int(live.sum())
    if not cells.size:
        traces[e] = rec
        print(e, "no counted soma with activity", flush=True)
        continue
    codes = [0, 1, 2, 255]
    sidx = np.searchsorted(codes, state)
    smean = np.stack(
        [
            np.nanmean(rel[:, state == c], axis=1)
            if (state == c).any()
            else np.full(rel.shape[0], np.nan)
            for c in codes
        ],
        axis=1,
    )
    smean = np.where(np.isfinite(smean), smean, 1.0)
    pred = smean[:, sidx]
    pred[:, bad] = np.nan
    pop, ppred = np.nanmean(rel, axis=0), np.nanmean(pred, axis=0)
    beh = {
        "speed": np.where(bad, np.nan, speed),
        "travel": np.where(bad, np.nan, (state == 2).astype(float)),
        "still": np.where(bad, np.nan, (state == 0).astype(float)),
    }
    rec["state_mean"] = {str(c): float(np.nanmean(smean[:, k])) for k, c in enumerate(codes)}

    # ---- events (times on the DAQ clock)
    route = s.route.reset_index(drop=True)
    prev_sq, next_sq = route["square"].shift(1), route["square"].shift(-1)
    moved = (route["break_before"] == "") & ~route["filled"].astype(bool)
    inner = moved & ~route["segment_end"].astype(bool)
    p = s.passes[~s.passes["filled"].astype(bool)].reset_index(drop=True)
    corr = route[(route["type"] == "corridor") & inner & (prev_sq != next_sq)]
    dead = route[route["type"] == "dead_end"]
    ev = {
        "junction_in": p["t_in"].to_numpy(),
        "junction_out": p["t_out"].to_numpy(),
        "corridor_in": corr["t_in"].to_numpy(),
        "corridor_out": corr["t_out"].to_numpy(),
        "deadend_in": dead[moved]["t_in"].to_numpy(),
        "deadend_out": dead[inner]["t_out"].to_numpy(),
        "peek": s.peeks["t_in"].to_numpy(),
    }
    for name, m in (
        ("paused", p["paused"].astype(bool)),
        ("moving", ~p["paused"].astype(bool)),
        ("light", p["light_in"] == 1),
        ("dark", p["light_in"] == 0),
        ("left", p["choice"] == "left"),
        ("right", p["choice"] == "right"),
        ("straight", p["choice"] == "straight"),
        ("back", p["choice"] == "back"),
        ("stem", p["entry"] == "stem"),
        ("bar", p["entry"] == "bar"),
        ("withpeek", p["n_peeks"] > 0),
    ):
        ev[f"junction_in/{name}"] = p["t_in"].to_numpy()[m.to_numpy()]
        ev[f"junction_out/{name}"] = p["t_out"].to_numpy()[m.to_numpy()]
    for name, mask in (("light", True), ("dark", False)):
        lo = kin["light_on"].astype(bool)
        cf = corr["frame_in"].to_numpy(dtype=int)
        ev[f"corridor_in/{name}"] = corr["t_in"].to_numpy()[lo[cf] == mask]
    rec["dwell"] = {
        "junction": float(p["dwell_s"].median()) if len(p) else np.nan,
        "corridor": float((corr["t_out"] - corr["t_in"]).median()) if len(corr) else np.nan,
        "deadend": float((dead[inner]["t_out"] - dead[inner]["t_in"]).median())
        if inner[dead.index].any()
        else np.nan,
    }
    for name, times in ev.items():
        act, n = aligned_mean(pop, ft, fps, times)
        d = {"n": n, "act": act, "pred": aligned_mean(ppred, ft, fps, times)[0]}
        for k, x in beh.items():
            d[k] = aligned_mean(x, ft, fps, times)[0]
        rec["events"][name] = d
        for wname, (n_used, a, b) in cell_window_rows(rel, pred, ft, times).items():
            window_rows += [
                {
                    "exp_id": e,
                    "animal": animal,
                    "fibre": r["fibre"],
                    "exclude": r["exclude"],
                    "roi": int(c),
                    "event": name,
                    "window": wname,
                    "n": n_used,
                    "act": round(float(a[k]), 4) if np.isfinite(a[k]) else "",
                    "pred": round(float(b[k]), 4) if np.isfinite(b[k]) else "",
                }
                for k, c in enumerate(cells)
            ]
    traces[e] = rec

    # ---- does activity differ by the arm about to be taken, given the junction and the arm in?
    q = p[p["choice"] != "back"]
    if len(q) >= 20:
        strata = (q["junction"].to_numpy() * 100 + q["arm_in"].to_numpy()).astype(int)
        labels = q["arm_out"].to_numpy().astype(int)
        tin, tout = q["t_in"].to_numpy(), q["t_out"].to_numpy()
        inside = (tin >= ft[0] + 2) & (tout <= ft[-1] - 2)
        strata, labels, tin, tout = strata[inside], labels[inside], tin[inside], tout[inside]
        hdr = np.deg2rad(np.where(bad, np.nan, hd))
        behav = np.stack([np.cos(hdr), np.sin(hdr), np.where(bad, np.nan, speed)])
        wins = {
            "early": (tin - 1.5, tin - 0.5),
            "approach": (tin - 0.5, tin),
            "inside": (tin, np.maximum(tout, tin + 0.11)),
            "after": (tout + 0.5, tout + 1.5),
        }
        res = {}
        for wname, (a, b) in wins.items():
            pc, n_used = upcoming_arm_test(window_means(rel, ft, a, b), strata, labels)
            pb, _ = upcoming_arm_test(window_means(behav, ft, a, b), strata, labels)
            res[wname] = (pc, pb, n_used)
        for k, c in enumerate(cells):
            cell_rows.append(
                {
                    "exp_id": e,
                    "animal": animal,
                    "fibre": r["fibre"],
                    "exclude": r["exclude"],
                    "celltype": animals.get(animal),
                    "roi": int(c),
                    "mean_rate_hz": round(float(mean[live][k] * fps), 4),
                    **{
                        f"p_{w}": (
                            round(float(res[w][0][k]), 4) if np.isfinite(res[w][0][k]) else ""
                        )
                        for w in wins
                    },
                    "n_passes": res["approach"][2],
                }
            )
        rec["behaviour_p"] = {w: [float(x) for x in res[w][1]] for w in wins}

    # ---- the past: activity of cell bodies and control ROIs, and behaviour, in comparable units
    hdr = np.deg2rad(np.where(bad, np.nan, hd))
    behav = np.stack(
        [np.cos(hdr), np.sin(hdr), np.where(bad, np.nan, speed), np.where(bad, np.nan, ahv)]
    )
    control_x[:, bad] = np.nan
    cm = np.nanmean(control_x, axis=1) if control.size else np.zeros(0)
    if SIGNAL in POSITIVE:
        clive = cm > 0
        crel = control_x[clive] / cm[clive, None]
    else:
        csd = np.nanstd(control_x, axis=1) if control.size else np.zeros(0)
        clive = csd > 0
        crel = (control_x[clive] - cm[clive, None]) / csd[clive, None]
    base = {
        "exp_id": e,
        "animal": animal,
        "fibre": r["fibre"],
        "exclude": r["exclude"],
        "celltype": animals.get(animal),
    }
    sources = (
        ("soma", rel, [int(c) for c in cells], "cells"),
        ("control", crel, [int(c) for c in control[clive]], "cells"),
        ("behaviour", behav, list(BEHAVIOUR), "behaviour"),
    )

    def text(v):
        return round(float(v), 4) if np.isfinite(v) else ""

    # ---- 1. the arm the mouse came from, given the junction and the arm it leaves by
    if len(q) >= 20:
        tin, tout = q["t_in"].to_numpy(), q["t_out"].to_numpy()
        inside = (tin >= ft[0] + 2) & (tout <= ft[-1] - 3.5)
        tin, tout = tin[inside], tout[inside]
        strata = (q["junction"].to_numpy() * 100 + q["arm_out"].to_numpy()).astype(int)[inside]
        labels = q["arm_in"].to_numpy().astype(int)[inside]
        lit = q["light_in"].to_numpy(dtype=float)[inside]
        conds = {"all": np.isfinite(tin), "light": lit == 1, "dark": lit == 0}
        wins_from = {
            "before": (tin - 1.5, tin - 0.5),
            "inside": (tin, np.maximum(tout, tin + 0.11)),
            "after": (tout + 0.5, tout + 1.5),
            "one_two": (tout + 1.0, tout + 2.0),
            "two_three": (tout + 2.0, tout + 3.0),
        }
        for group, x, ids, table in sources:
            if not len(ids):
                continue
            res = {}
            for w, (a, b) in wins_from.items():
                vals = window_means(x, ft, a, b)
                for c, m in conds.items():
                    res[w, c] = upcoming_arm_test(vals[:, m], strata[m], labels[m], RNG_FROM)
            for k, name in enumerate(ids):
                past[f"from-{table}"].append(
                    {
                        **base,
                        "group": group,
                        "roi": name,
                        **{f"p_{w}_{c}": text(v[0][k]) for (w, c), v in res.items()},
                        **{f"n_{c}": res["after", c][1] for c in conds},
                    }
                )

    # ---- 2. the dead end visited before leaving a corner module by its stem
    seq = stem_sequences(s.passes)
    if len(seq):
        seq = seq[(seq.t_dead >= ft[0] + 2) & (seq.t_out_next <= ft[-1] - 3)]
    if len(seq) >= 20:
        corner = seq.corner.to_numpy()
        choice = pd.factorize(seq.next_choice)[0]
        straight = (seq.next_choice == "straight").to_numpy()
        lit = seq.light.to_numpy(dtype=float)
        conds = {"all": np.ones(len(seq), bool), "light": lit == 1, "dark": lit == 0}
        maps = {"turn": seq.turn.to_numpy(), "room": seq.west.to_numpy()}
        t0, t1, t2, t3 = (
            seq[k].to_numpy() for k in ("t_dead", "t_out_corner", "t_in_next", "t_out_next")
        )
        everything = np.ones(len(seq), bool)
        wins_stem = {  # window, strata, passes used
            "stem": ((t1, np.maximum(t2, t1 + 0.11)), corner, everything),
            "next": ((t2, np.maximum(t3, t2 + 0.11)), corner * 10 + choice, everything),
            "after": ((t3 + 0.5, t3 + 1.5), corner, straight),
            "later": ((t3 + 1.5, t3 + 2.5), corner, straight),
        }
        for w, ((a, _), _, use) in wins_stem.items():
            past["stem-info"].append(
                {
                    **base,
                    "window": w,
                    "passes": int(use.sum()),
                    "left": int((maps["turn"][use] > 0).sum()),
                    "right": int((maps["turn"][use] < 0).sum()),
                    "west": int((maps["room"][use] > 0).sum()),
                    "east": int((maps["room"][use] < 0).sum()),
                    "s_since_dead_end": round(float(np.median((a - t0)[use])), 2)
                    if use.any()
                    else "",
                }
            )
        for group, x, ids, table in sources:
            if not len(ids):
                continue
            res = {}
            for w, ((a, b), st, use) in wins_stem.items():
                vals = window_means(x, ft, a, b)
                for c, m in conds.items():
                    for name, sign in maps.items():
                        mm = m & use
                        res[w, c, name] = signed_test(vals[:, mm], st[mm], sign[mm], RNG_FROM)
            for k, name in enumerate(ids):
                past[f"stem-{table}"].append(
                    {
                        **base,
                        "group": group,
                        "roi": name,
                        **{f"d_{w}_{c}_{f}": text(v[0][k]) for (w, c, f), v in res.items()},
                        **{f"p_{w}_{c}_{f}": text(v[1][k]) for (w, c, f), v in res.items()},
                    }
                )
    print(
        e,
        "soma",
        rec.get("n_soma_used"),
        "passes",
        len(p),
        "corridor",
        len(corr),
        "dead-end in",
        int(moved[dead.index].sum()),
        "peeks",
        len(s.peeks),
        "fps",
        round(fps, 3),
        flush=True,
    )

with open(f"{OUT}/traces{TAG}.pkl", "wb") as fh:
    pickle.dump({"tgrid": TGRID, "recordings": traces}, fh)
if cell_rows:
    with open(f"{OUT}/cells{TAG}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cell_rows[0].keys()))
        w.writeheader()
        w.writerows(cell_rows)
if window_rows:
    with open(f"{OUT}/cell-windows{TAG}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(window_rows[0].keys()))
        w.writeheader()
        w.writerows(window_rows)
for name, table in past.items():
    if table:
        with open(f"{OUT}/{name}{TAG}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)
print("written", len(traces), "recordings,", len(cell_rows), "cells")
