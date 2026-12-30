"""First look: soma activity around route events (junction passes, corridor squares, dead ends, peeks).

Local, read-only. Inputs: camera-rate kinematics of 2026-12-19 (route), sync.h5 of 2026-12-22
(imaging-rate activity with transients). Output: per-recording event-aligned traces in traces.pkl,
per-cell tests of the upcoming arm in cells.csv, and per-cell mean activity in windows around
each kind of event in cell-windows.csv (with what the movement state alone gives).

The mirror image of the upcoming-arm test is in from-cells.csv: does activity differ by the arm
the mouse came from, given the junction and the arm it leaves by? It is made before the junction
(where the mouse is still in different arms, so a difference is expected), at the junction, and
0.5 to 1.5 s and 1.5 to 2.5 s after leaving, for counted cell bodies and for the control ROIs
(roi_groups.py). from-behaviour.csv has the same test on head direction, head speed and turning.
This test draws from its own random generator, so the other outputs do not depend on it.

Activity of a cell is its CASCADE rate divided by its own mean over the usable frames; the
population trace is the mean over counted soma. With HM2P_SIGNAL set to another signal of
signals.py (dff, deconv, events) that signal is used and the outputs carry its name; dF/F0, which
has no meaningful zero, is put in units of its own standard deviation about its mean. "Predicted" is what the movement state alone
gives: each cell's mean rate in the state of that frame (still, on the spot, travelling, unknown).
"""

from __future__ import annotations

import csv
import os
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np

from hm2p.analysis.cells import counted_cells
from hm2p.maze.route_measures import analyse_session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roi_groups import read_groups  # noqa: E402
from signals import POSITIVE, load_signals  # noqa: E402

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
RNG_FROM = np.random.default_rng(20261231)  # for the test of the arm the mouse came from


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
traces, cell_rows, window_rows, from_rows, from_behaviour = {}, [], [], [], []
for r in sheet:
    e = r["exp_id"]
    animal = e.split("_")[-1]
    ses = f"ses-{e[:8]}T{e[9:11]}{e[12:14]}{e[15:17]}"
    with h5py.File(f"{ROOT}/results/rerun-2026-12-26/kin-flat/{e}.kinematics.h5") as f:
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
        spikes = load_signals(f, ROOT, e, cells)[SIGNAL] if cells.size else np.zeros((0, ft.size))
        ahv = f["ahv_deg_s"][:].astype(float)
        control = np.flatnonzero(read_groups(f) == "control")
        control_x = (
            load_signals(f, ROOT, e, control)[SIGNAL] if control.size else np.zeros((0, ft.size))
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

    # ---- does activity differ by the arm the mouse came from, given the junction and the arm out?
    if len(q) >= 20:
        tin, tout = q["t_in"].to_numpy(), q["t_out"].to_numpy()
        inside = (tin >= ft[0] + 2) & (tout <= ft[-1] - 3)
        tin, tout = tin[inside], tout[inside]
        strata = (q["junction"].to_numpy() * 100 + q["arm_out"].to_numpy()).astype(int)[inside]
        labels = q["arm_in"].to_numpy().astype(int)[inside]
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
        wins_from = {
            "before": (tin - 1.5, tin - 0.5),
            "inside": (tin, np.maximum(tout, tin + 0.11)),
            "after": (tout + 0.5, tout + 1.5),
            "later": (tout + 1.5, tout + 2.5),
        }
        got = {}
        for group, x, ids in (("soma", rel, cells), ("control", crel, control[clive])):
            got[group] = {
                w: upcoming_arm_test(window_means(x, ft, a, b), strata, labels, RNG_FROM)
                if x.shape[0]
                else (np.zeros(0), 0)
                for w, (a, b) in wins_from.items()
            }
            for k, c in enumerate(ids):
                from_rows.append(
                    {
                        "exp_id": e,
                        "animal": animal,
                        "fibre": r["fibre"],
                        "exclude": r["exclude"],
                        "celltype": animals.get(animal),
                        "group": group,
                        "roi": int(c),
                        **{
                            f"p_{w}": (
                                round(float(got[group][w][0][k]), 4)
                                if np.isfinite(got[group][w][0][k])
                                else ""
                            )
                            for w in wins_from
                        },
                        "n_passes": got[group]["after"][1],
                    }
                )
        row = {"exp_id": e, "animal": animal, "exclude": r["exclude"]}
        for w, (a, b) in wins_from.items():
            pb, n_used = upcoming_arm_test(window_means(behav, ft, a, b), strata, labels, RNG_FROM)
            for name, v in zip(("cos_hd", "sin_hd", "speed", "turning"), pb, strict=True):
                row[f"{name}_{w}"] = round(float(v), 4) if np.isfinite(v) else ""
            row["n_passes"] = n_used
        from_behaviour.append(row)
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
for name, table in (("from-cells", from_rows), ("from-behaviour", from_behaviour)):
    if table:
        with open(f"{OUT}/{name}{TAG}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)
print("written", len(traces), "recordings,", len(cell_rows), "cells")
