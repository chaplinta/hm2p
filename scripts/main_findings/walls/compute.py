"""Wall tuning of cells, first look. Local trial, read-only.

For every counted soma and dendrite: is its activity related to where the walls are relative to
the head? Activity = CASCADE rate over the cell's own mean. Behaviour is taken at the camera frame
nearest each imaging frame. Frames used: head in a route square, heading known, mouse on the spot
or travelling, not masked.

Wall variables (rays from the head, as in results/wall-view-2026-12-23): distance to the wall
ahead, which side wall is nearer, direction of the nearest wall, distance to the nearest wall, and
the three together ("view"). For comparison under the same test: heading in the maze (12 bins),
the square, and square x heading quadrant ("placehd").

Statistic: share of the variance of the signal explained by the bins of a variable (eta squared),
against 500 circular shifts of the signal (at least 20 s) within the usable frames. Levels:
  0   the signal as it is
  1a  after taking out the mean for movement (on the spot or travelling x fifths of head speed) x light
  1   level 1a, then also speeding up or slowing down (thirds), turning speed (5 bins) and the angle
      of the head on the body (5 bins), two passes
  2   level 1, then the mean for square x heading quadrant taken out, and for heading in 12 bins
      (a cell with narrow heading tuning would otherwise show up under the direction of the
      nearest wall) (wall variables)
  3   level 1, then the mean for the wall view taken out, and for the distance of the nearest wall
      (heading, square, placehd)
The means are taken out of every shifted copy in the same way, so the test stays valid.
Turning, head angle and acceleration are also tested as variables (levels 0 and 1a).

Egocentric boundary map of hm2p.analysis.egocentric (Alexander et al. 2020, Science Advances
6:eaaz2322, doi:10.1126/sciadv.aaz2322) from the head: mean resultant length with the same null.

Calibration: every test is repeated with the behaviour of another animal's recording.

Usage: PYTHONPATH=src python scripts/main_findings/walls/compute.py [n_workers]
"""

from __future__ import annotations

import csv
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from hm2p.analysis import egocentric as ego
from hm2p.analysis.cells import SOMA
from hm2p.maze.route import fit_maze_affine, frame_squares
from hm2p.maze.topology import build_rose_maze

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roi_groups import read_groups  # noqa: E402

ROOT = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
OUT = f"{ROOT}/results/main-findings/walls"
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
    "speed_head_smooth_cm_s",
)
MAZE = build_rose_maze()
CELLS = np.array(MAZE.cell_list)
WALLS = ego.maze_wall_segments(MAZE)
RAY_ANGLES = np.arange(
    0.0, 360.0, 7.5
)  # even: 0, 15, ... ; odd: the 24 bin centres of the boundary map
K = 500
MIN_SHIFT_S = 20.0
EPS = 1e-3
MISMATCH_STEP = 5  # behaviour of the recording five places on in the list (always another animal)
WALL_VARS = ("ahead", "side", "bearing", "near", "view")
ALLO_VARS = ("hd", "square", "placehd")
SELF_VARS = ("turn", "headbody", "accel")
N_BINS = {
    "ahead": 5,
    "side": 3,
    "bearing": 8,
    "near": 4,
    "hd": 12,
    "square": len(MAZE.cell_list),
    "turn": 5,
    "headbody": 5,
    "accel": 3,
}
SUBSETS = ("all", "along_x", "along_y", "fwd", "rev", "odd", "even", "light", "dark")
W = 5  # camera frames either side for turning speed and acceleration (about 0.15 s)
INDICES = ("ahead", "side", "near")
MIN_INDEX_FRAMES = 20


def nearest(times, t):
    i = np.clip(np.searchsorted(times, t), 1, len(times) - 1)
    return np.where(np.abs(times[i - 1] - t) < np.abs(times[i] - t), i - 1, i)


def compress(codes):
    """Codes renumbered 0..n-1."""
    _, inv = np.unique(codes, return_inverse=True)
    return inv.astype(np.int64)


def indicator(codes, n):
    m = codes.size
    ind = sparse.csr_matrix((np.ones(m), (codes, np.arange(m))), shape=(n, m))
    return ind, np.maximum(np.bincount(codes, minlength=n).astype(float), 1.0)


def load_recording(e, with_cells):
    """Behaviour at the imaging frames of one recording, and the activity of its counted cells."""
    animal = e.split("_")[-1]
    ses = f"ses-{e[:8]}T{e[9:11]}{e[12:14]}{e[15:17]}"
    with h5py.File(f"{ROOT}/results/rerun-2026-12-26/kin-flat/{e}.kinematics.h5") as f:
        kin = {k: f[k][:] for k in KIN_KEYS}
    t = kin["frame_times"].astype(float)
    fit = fit_maze_affine(kin["x_body_mm"], kin["y_body_mm"], kin["x_maze"], kin["y_maze"])
    hx, hy = fit.apply(kin["x_head_mm"], kin["y_head_mm"])
    bx, by = fit.apply(kin["x_body_mm"], kin["y_body_mm"])
    square, _, _ = frame_squares(MAZE, t, hx, hy, bx, by, bad=kin["bad_behav"])
    lin = np.array([[fit.cx[0], fit.cx[1]], [fit.cy[0], fit.cy[1]]])
    heading = ego.heading_in_frame(ego.hd_to_frame_heading(kin["hd_deg"].astype(float)), lin)
    # self-motion at camera rate: turning speed (positive = to the left, as ahv_deg_s), change of head speed, head on body
    hd, sp_cam = kin["hd_deg"].astype(float), kin["speed_head_smooth_cm_s"].astype(float)
    dt = t[2 * W :] - t[: -2 * W]
    turn, accel = np.full(t.size, np.nan), np.full(t.size, np.nan)
    turn[W:-W] = ego.wrap_deg(hd[2 * W :] - hd[: -2 * W]) / dt
    accel[W:-W] = (sp_cam[2 * W :] - sp_cam[: -2 * W]) / dt
    headbody = ego.head_body_angle(
        heading, hx, hy, bx, by
    )  # positive = head turned to the right of the body axis
    out = {"exp_id": e, "animal": animal}
    with h5py.File(
        f"{ROOT}/results/main-findings/sync/sub-{animal}/{ses}/sync.h5"
    ) as f:
        ft = f["frame_times"][:].astype(float)
        out["fps"] = float(f.attrs["fps_imaging"])
        bad = f["bad_frames"][:].astype(bool)
        rt = f["roi_types"][:]
        if with_cells:
            group = read_groups(f)
            rois = np.flatnonzero(group == "soma")
            art = np.flatnonzero((rt == 2) & (group != "same_cell"))
            art = art[f["spikes"][:][art].sum(axis=1) > 0] if art.size else art
            pick = np.random.default_rng(int(e[:8])).permutation(art)[: min(25, rois.size)]
            rois = np.sort(np.concatenate([rois, pick]))
            out["rois"], out["roi_type"] = rois, rt[rois]
            out["spikes"] = (
                f["spikes"][:][rois].astype(float) if rois.size else np.zeros((0, ft.size))
            )
    j = nearest(t, ft)
    cam_ok = np.abs(t[j] - ft) < 0.06
    if with_cells and out["spikes"].size:
        cam_ok &= np.isfinite(out["spikes"]).all(axis=0)
    dom = np.flatnonzero(
        ~bad & cam_ok
    )  # the usable imaging frames, the series the shifts run over
    jj = j[dom]
    out.update(
        dom=dom,
        t=ft[dom],
        square=square[jj],
        heading=heading[jj],
        hx=hx[jj],
        hy=hy[jj],
        state=kin["move_state"][jj],
        speed=sp_cam[jj],
        light=kin["light_on"][jj].astype(bool),
        turn=turn[jj],
        accel=accel[jj],
        headbody=headbody[jj],
    )
    return out


def prepare(b, n, fps, rng):
    """Bins, strata and shift indices for the first n usable frames of a recording's behaviour."""
    sq, hd_all, st, sp, li = (
        b["square"][:n],
        b["heading"][:n],
        b["state"][:n],
        b["speed"][:n],
        b["light"][:n],
    )
    used = (sq >= 0) & np.isfinite(hd_all) & np.isin(st, (1, 2))
    pos = np.flatnonzero(used)
    c = CELLS[sq[pos]]
    px = np.clip(b["hx"][:n][pos], c[:, 0] + EPS, c[:, 0] + 1 - EPS)
    py = np.clip(b["hy"][:n][pos], c[:, 1] + EPS, c[:, 1] + 1 - EPS)
    hdg = hd_all[pos]
    rays = ego.ray_wall_distances(px, py, hdg, WALLS, RAY_ANGLES)
    ahead, right, left = rays[:, 0], rays[:, 12], rays[:, 36]
    near = ego.wall_distance(px, py, WALLS)
    bearing = ego.wrap_deg(RAY_ANGLES[::2][np.nanargmin(rays[:, ::2], axis=1)])
    trav = st[pos] == 2
    fifth = np.zeros(
        pos.size, dtype=np.int64
    )  # fifths of head speed within on the spot and within travelling
    for m in (trav, ~trav):
        if m.sum() > 50:
            fifth[m] = np.digitize(sp[pos][m], np.nanquantile(sp[pos][m], [0.2, 0.4, 0.6, 0.8]))
    acc, trn, hb = b["accel"][:n][pos], b["turn"][:n][pos], b["headbody"][:n][pos]
    qa = np.nanquantile(acc, [1 / 3, 2 / 3])
    quad = np.round(hdg / 90.0).astype(int) % 4
    codes = {
        "ahead": np.digitize(ahead, [0.25, 0.5, 1.0, 2.0]),
        "side": np.where(
            np.abs(left - right) < 0.1, 1, np.where(left < right, 0, 2)
        ),  # 0 left wall nearer, 2 right wall nearer
        "bearing": np.floor(((bearing + 22.5) % 360) / 45.0).astype(
            int
        ),  # 0 ahead, 2 right, 4 behind, 6 left
        "near": np.digitize(near, [0.1, 0.2, 0.3]),
        "hd": np.floor((hdg % 360) / 30.0).astype(int) % 12,
        "square": sq[pos].astype(np.int64),
        "turn": np.where(
            np.isfinite(trn), np.digitize(trn, [-120.0, -30.0, 30.0, 120.0]), 2
        ),  # 0 fast to the right ... 4 fast to the left
        "headbody": np.where(
            np.isfinite(hb), np.digitize(hb, [-30.0, -10.0, 10.0, 30.0]), 2
        ),  # 0 head far to the left ... 4 far to the right
        "accel": np.where(np.isfinite(acc), np.digitize(acc, qa), 1),  # 0 slowing, 2 speeding up
    }
    codes["view"] = compress(codes["ahead"] * 24 + codes["side"] * 8 + codes["bearing"])
    codes["placehd"] = compress(codes["square"] * 4 + quad)
    nb = dict(N_BINS, view=int(codes["view"].max()) + 1, placehd=int(codes["placehd"].max()) + 1)
    g1 = compress((trav.astype(np.int64) * 5 + fifth) * 2 + li[pos])
    P = {
        "n": int(n),
        "pos": pos,
        "codes": codes,
        "nb": nb,
        "ind": {v: indicator(codes[v], nb[v]) for v in codes},
        "g1": g1,
        "g1ind": indicator(g1, int(g1.max()) + 1),
    }
    lo = int(round(MIN_SHIFT_S * fps))
    shifts = np.concatenate([[0], rng.integers(lo, n - lo, size=K, endpoint=True)])
    P["idx"] = ((pos[:, None] - shifts[None, :]) % n).astype(np.int32)
    # subsets and conditions for the indices
    block = np.floor((b["t"][:n][pos] - b["t"][0]) / 120.0).astype(int) % 2
    lp = li[pos]
    P["subsets"] = {
        "all": np.ones(pos.size, bool),
        "along_x": quad % 2 == 0,
        "along_y": quad % 2 == 1,
        "fwd": quad < 2,
        "rev": quad >= 2,
        "odd": block == 1,
        "even": block == 0,
        "light": lp,
        "dark": ~lp,
    }
    P["conds"] = {
        "ahead": (ahead < 0.5, ahead >= 1.0),
        "side": (left < right - 0.1, right < left - 0.1),
        "near": (near < 0.15, near > 0.3),
    }
    # the boundary map of the module needs arrays over the whole series
    x = np.full(n, np.nan)
    y, h = x.copy(), x.copy()
    x[pos], y[pos], h[pos] = px, py, hdg
    rd = np.full((n, 24), np.nan)
    rd[pos] = rays[:, 1::2]
    q = (
        np.nanquantile(sp[pos][trav], [1 / 3, 2 / 3])
        if trav.sum() > 30
        else np.array([np.inf, np.inf])
    )
    move_all = np.where(
        st == 0, 4, np.where(st == 1, 0, np.where(st == 2, 1 + np.digitize(sp, q), 5))
    )
    P["ebc"] = {
        "x": x,
        "y": y,
        "h": h,
        "rays": rd,
        "mask": used,
        "group": compress(move_all * 2 + li),
    }
    P["minutes"] = pos.size / fps / 60.0
    P["occupancy"] = {v: np.bincount(codes[v], minlength=nb[v]) for v in N_BINS}
    return P


def eta2(stack, ind_counts):
    """Share of variance between bins, for every column; and the bin means of the first column."""
    ind, counts = ind_counts
    n = stack.shape[0]
    tot = stack.sum(axis=0)
    sst = (stack * stack).sum(axis=0) - tot * tot / n
    sums = np.asarray(ind @ stack)
    ssb = (sums * sums / counts[:, None]).sum(axis=0) - tot * tot / n
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.where(sst > 0, ssb / sst, np.nan)
    return e, sums[:, 0] / counts


def take_out(stack, g, ind_counts):
    ind, counts = ind_counts
    return stack - (np.asarray(ind @ stack) / counts[:, None])[g]


def summarise(e):
    """Observed value, mean of the null and p of one test."""
    if not np.isfinite(e[0]):
        return np.nan, np.nan, np.nan
    null = e[1:][np.isfinite(e[1:])]
    return float(e[0]), float(null.mean()), float((1 + (null >= e[0]).sum()) / (null.size + 1))


def test_cell(s, P, fps, rng, full):
    """All tests of one cell. s: activity over the usable frames (length P['n'])."""
    res, curves = {}, {}
    st0 = s[P["idx"]]
    if not np.any(st0[:, 0] > 0):
        return None, None
    for v in WALL_VARS + ALLO_VARS + SELF_VARS:
        res[f"{v}_L0"] = summarise(eta2(st0, P["ind"][v])[0])
    var0 = float(st0[:, 0].var())
    st1 = take_out(st0, P["g1"], P["g1ind"])
    del st0
    for v in WALL_VARS + ALLO_VARS + SELF_VARS:
        res[f"{v}_L1a"] = summarise(eta2(st1, P["ind"][v])[0])
    var1a = float(st1[:, 0].var())
    for _ in range(2):
        for v in SELF_VARS:
            st1 = take_out(st1, P["codes"][v], P["ind"][v])
        st1 = take_out(st1, P["g1"], P["g1ind"])
    var1 = float(st1[:, 0].var())
    for v in WALL_VARS + ALLO_VARS:
        e, cur = eta2(st1, P["ind"][v])
        res[f"{v}_L1"] = summarise(e)
        if v in N_BINS:
            curves[v] = cur.astype(np.float32)
    res["var"] = (var0, var1a, var1)
    st2 = take_out(st1, P["codes"]["placehd"], P["ind"]["placehd"])
    st2 = take_out(st2, P["codes"]["hd"], P["ind"]["hd"])
    st2 = take_out(st2, P["codes"]["placehd"], P["ind"]["placehd"])
    for v in WALL_VARS:
        res[f"{v}_L2"] = summarise(eta2(st2, P["ind"][v])[0])
    del st2
    st3 = take_out(st1, P["codes"]["view"], P["ind"]["view"])
    st3 = take_out(st3, P["codes"]["near"], P["ind"]["near"])
    st3 = take_out(st3, P["codes"]["view"], P["ind"]["view"])
    for v in ALLO_VARS:
        res[f"{v}_L3"] = summarise(eta2(st3, P["ind"][v])[0])
    del st3
    r1 = st1[:, 0]
    index = {}
    for name in INDICES:
        a, b = P["conds"][name]
        for sub in SUBSETS:
            m = P["subsets"][sub]
            ma, mb = m & a, m & b
            index[f"{name}_{sub}"] = (
                float(r1[ma].mean() - r1[mb].mean())
                if ma.sum() >= MIN_INDEX_FRAMES and mb.sum() >= MIN_INDEX_FRAMES
                else np.nan
            )
    ebc = {}
    return {"res": res, "index": index, "ebc": ebc}, curves


def run(i):
    t0 = time.time()
    sheet = SHEET
    r = sheet[i]
    e = r["exp_id"]
    rec = load_recording(e, with_cells=True)
    fps = rec["fps"]
    spikes = rec.pop("spikes")[:, rec["dom"]]
    mean = spikes.mean(axis=1) if spikes.size else np.zeros(0)
    live = mean > 0
    rel = spikes[live] / mean[live, None]
    rois, kinds, rate = rec["rois"][live], rec["roi_type"][live], mean[live] * fps
    del spikes
    info = {
        "exp_id": e,
        "animal": rec["animal"],
        "fibre": r["fibre"],
        "exclude": r["exclude"],
        "orientation": r["orientation"],
        "n_cells": int(live.sum()),
        "n_soma": int((kinds == SOMA).sum()),
    }
    rows, curves = [], {}
    if not live.any():
        return info, rows, curves
    rng = np.random.default_rng([20261223, i])
    P = prepare(rec, len(rec["dom"]), fps, rng)
    other = load_recording(sheet[(i + MISMATCH_STEP) % len(sheet)]["exp_id"], with_cells=False)
    n_mm = min(len(rec["dom"]), len(other["dom"]))
    Pm = prepare(other, n_mm, other["fps"], rng)
    info.update(
        usable_min=round(len(rec["dom"]) / fps / 60, 2),
        used_min=round(P["minutes"], 2),
        mismatch_with=other["exp_id"],
        mismatch_used_min=round(Pm["minutes"], 2),
        occupancy={v: P["occupancy"][v].tolist() for v in P["occupancy"]},
    )
    for k in range(rel.shape[0]):
        out, cur = test_cell(rel[k], P, fps, rng, full=False)
        if out is None:
            continue
        mm, _ = test_cell(rel[k][:n_mm], Pm, fps, rng, full=False)
        row = {
            "exp_id": e,
            "animal": rec["animal"],
            "fibre": r["fibre"],
            "exclude": r["exclude"],
            "celltype": ANIMALS.get(rec["animal"]),
            "roi": int(rois[k]),
            "kind": "soma" if kinds[k] == SOMA else "artefact",
            "mean_rate_hz": round(float(rate[k]), 4),
            "used_min": round(P["minutes"], 2),
        }
        var0, var1a, var1 = out["res"].pop("var")
        row["var_movement"], row["var_selfmotion"] = (
            (1 - var1a / var0, 1 - var1 / var0) if var0 > 0 else (np.nan, np.nan)
        )
        for name, (obs, null, p) in out["res"].items():
            row[f"{name}_obs"], row[f"{name}_null"], row[f"{name}_p"] = obs, null, p
        for lev, (ang, dist) in out["ebc"].items():
            row[f"ebc_{lev}_angle"], row[f"ebc_{lev}_dist"] = ang, dist
        row.update({f"idx_{a}": b for a, b in out["index"].items()})
        if mm is not None:
            mm["res"].pop("var")
            for name, (obs, null, p) in mm["res"].items():
                row[f"mm_{name}_p"] = p
        rows.append(row)
        curves[(e, int(rois[k]))] = cur
    print(
        f"{e} cells {len(rows)} (soma {info['n_soma']}) used {P['minutes']:.1f} min, mismatch with {other['exp_id']}, {time.time() - t0:.0f} s",
        flush=True,
    )
    return info, rows, curves


ANIMALS = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(f"{ROOT}/metadata/imaging/animals.csv", newline=""))
}
SHEET = sorted(
    csv.DictReader(open(f"{ROOT}/metadata/imaging/experiments.csv", newline="")), key=lambda r: r["exp_id"]
)

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    only = [int(a) for a in sys.argv[2:]]
    todo = only or list(range(len(SHEET)))
    with Pool(workers) as pool:
        results = pool.map(run, todo, chunksize=1)
    rows = [row for _, rr, _ in results for row in rr]
    curves = {k: v for _, _, cc in results for k, v in cc.items()}
    tag = "" if not only else "-test"
    keys = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(f"{OUT}/cells{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(f"{OUT}/curves{tag}.pkl", "wb") as fh:
        pickle.dump(
            {"recordings": [info for info, _, _ in results], "curves": curves, "n_bins": N_BINS},
            fh,
        )
    print("written", len(rows), "cells of", len(results), "recordings")
