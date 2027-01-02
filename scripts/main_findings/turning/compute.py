"""Tuning of ROIs to the signed turning speed of the head, with the lights on and off.

Question: is an ROI more active when the head turns one way than the other, does the difference
grow with the speed of the turn, is it the same in the two halves of a recording, and is it the
same with the lights on and off? Neurons tuned to angular head velocity were described in mouse
retrosplenial cortex by Keshavarzi et al. 2022 (reference below). Local, read-only.

Turning speed. The change of head direction over ``K`` frames either side of a frame (about
0.4 s), in deg/s (``turning_stats.turning_speed``). Positive is counter-clockwise seen from above,
a turn to the left.

Frames. Not in ``bad_frames``, movement state on the spot or travelling, head in a maze square,
turning speed known.

Statistics. Each is a weighted sum of the activity over frames (``turning_stats``):
  lr_plain   mean activity in left turns minus that in right turns (turning speed beyond
             ``TURN_DEG_S``)
  lr_held    the same with place, heading and movement held: the difference is taken within
             strata of maze square x compass quadrant of the head direction x movement state and
             averaged over the strata with weights n_left n_right / (n_left + n_right)
  slope      least-squares slope of activity on turning speed (limited to +-``CLIP_DEG_S``) within
             the same strata, per 100 deg/s
  fast_slow  mean activity at a speed beyond ``FAST_DEG_S`` either way minus that below
             ``SLOW_DEG_S``, within the strata: more active when turning, whichever way
  by_speed   lr_held and lr_plain within each band of speed (``EDGES``)
  curve      mean activity in each band of signed speed (no strata)

Units. Spikes, deconvolved and events are divided by the mean of the ROI over the frames used, so
a difference of 0.2 is 20 % of its mean rate while moving. dF/F0 is centred and divided by its
standard deviation over the frames used.

Conditions and halves. Each statistic is computed over all frames, with the lights on and with
them off, and in each case for the whole recording and for its two halves: the light cycles are
grouped in blocks of two (one lit, one dark) and the blocks assigned alternately to the halves
(``neighbours/compute.block_halves``), in two phases. A statistic of one half signed by the sign
of the other half has an expectation of zero for an ROI without tuning.

Null. The weights are shifted against the activity within the frames used, circularly, by every
whole number of frames from ``MIN_SHIFT_S`` on (``turning_stats.shift_null``); p values are given
for the whole recording in each condition.

Lag. lr_held of each half of the first phase with the activity taken ``LAGS`` frames after the
turn (negative: before), on the full time axis.

Check of the method: the spike rate shifted by half the frames used goes through the same steps
(``stats-shifted.npz``); its cross-validated values should be zero.

Movement of the image. With ``HM2P_TURN_RESID=1`` every trace is first regressed on the
registration shifts of Suite2p (rigid shift in x and y, their squares and product, correlation
with the reference image, principal components of the non-rigid shifts, at lags of -1, 0 and 1
frame; ``neighbours/brain_movement.py``) and the residual is analysed; the outputs are then
``stats-{signal}-resid.npz``. Depth is not measured in these recordings.

Keshavarzi et al. 2022. "Multisensory coding of angular head velocity in the retrosplenial
cortex." Neuron 110(3):532-543.e9. doi:10.1016/j.neuron.2021.10.031

Outputs in results/main-findings/turning: ``rois.csv`` (one row per ROI), ``recordings.csv``
(frames and stratum weights per recording) and ``stats-{signal}.npz`` with arrays whose first
axis follows the rows of ``rois.csv``:
  stat (rois, conditions, parts, 4)   lr_plain, lr_held, slope, fast_slow
  by_held, by_plain (rois, conditions, parts, bands)
  curve (rois, conditions, parts, 2 x bands)   right turns fastest first, then left turns
  p, null_sd (rois, conditions, 4)   whole recording
  lag (rois, 2, lags)

Usage: PYTHONPATH=src python scripts/main_findings/turning/compute.py [workers]
"""

from __future__ import annotations

import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings" / "neighbours"))
from compute import GAP_S, MAZE, block_halves, sync_path  # noqa: E402
from roi_groups import read_groups  # noqa: E402
from signals import POSITIVE, SIGNALS, load_signals  # noqa: E402
from turning_stats import contrast_weights, shift_null, slope_weights, turning_speed  # noqa: E402

from hm2p.maze.discretize import discretize_position_fast  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "turning"
RESID = os.environ.get("HM2P_TURN_RESID") == "1"
TAG = "-resid" if RESID else ""
K = 2  # frames either side: the turn over about 0.4 s
TURN_DEG_S, CLIP_DEG_S = 40.0, 200.0
SLOW_DEG_S, FAST_DEG_S = 20.0, 80.0
EDGES = (0.0, 20.0, 40.0, 80.0, 120.0, np.inf)  # bands of speed, deg/s
NB = len(EDGES) - 1
CONDS = ("all", "light", "dark")
PARTS = ("full", "p0h0", "p0h1", "p1h0", "p1h1")
STATS = ("lr_plain", "lr_held", "slope", "fast_slow")
MIN_WEIGHT = 25.0  # stratum weight: 50 left and 50 right frames when balanced
MIN_SHIFT_S = 30.0
LAGS = np.arange(-15, 26)  # frames, about -1.5 to +2.5 s
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "animals.csv", newline=""))
}


def frame_weights(w: np.ndarray, strata: np.ndarray, sub: np.ndarray) -> tuple[np.ndarray, list]:
    """Weights of every statistic for the frames flagged ``sub``: (frames, 4 + 4 * NB) and sizes.

    Columns: the four of ``STATS``, lr_held per band, lr_plain per band, then the mean of each
    band of signed speed (right turns fastest first, then left turns slowest first). A column
    stays zero when its comparison rests on less than ``MIN_WEIGHT``.
    """
    n = w.size
    cols = np.zeros((n, 4 + 4 * NB))
    sizes = []
    one = np.where(sub, 0, -1)
    held = np.where(sub, strata, -1)
    mag = np.abs(w)
    turn = np.where(mag > TURN_DEG_S, np.sign(w), 0).astype(int)
    fast = np.where(mag > FAST_DEG_S, 1, np.where(mag < SLOW_DEG_S, -1, 0))
    for j, (lab, st) in enumerate(((turn, one), (turn, held), (None, held), (fast, held))):
        if lab is None:
            c, size = slope_weights(np.where(sub, np.clip(w, -CLIP_DEG_S, CLIP_DEG_S), np.nan), st)
            c, ok = c * 100.0, size > 0
        else:
            c, size = contrast_weights(lab, st)
            ok = size >= MIN_WEIGHT
        sizes.append(size)
        if ok:
            cols[:, j] = c
    band = np.digitize(mag, EDGES[1:-1])
    for b in range(NB):
        lab = np.where(band == b, np.sign(w), 0).astype(int)
        for j, st in ((4 + b, held), (4 + NB + b, one)):
            c, size = contrast_weights(lab, st)
            if size >= MIN_WEIGHT:
                cols[:, j] = c
        for side, sign in ((0, -1), (1, 1)):
            f = sub & (band == b) & (np.sign(w) == sign)
            # right turns: fastest band first; left turns: slowest band first
            j = 4 + 2 * NB + (NB - 1 - b if side == 0 else NB + b)
            if f.sum() >= MIN_WEIGHT:
                cols[f, j] = 1.0 / f.sum()
    return cols, sizes


def normalise(x: np.ndarray, positive: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of ``x`` in the units of the analysis; the offset and scale that were applied."""
    mean = x.mean(axis=1)
    if positive:
        offset, scale = np.zeros_like(mean), np.where(mean > 0, mean, np.nan)
    else:
        sd = x.std(axis=1)
        offset, scale = mean, np.where(sd > 0, sd, np.nan)
    return (x - offset[:, None]) / scale[:, None], offset, scale


def one(rec: dict) -> tuple[pd.DataFrame, dict, dict]:
    e = rec["exp_id"]
    q = e.split("_")
    with h5py.File(sync_path(e)) as h:
        kind = read_groups(h)
        rois = np.flatnonzero(~np.isin(kind, ("", "same_cell")))  # one ROI per cell
        t = h["frame_times"][:].astype(float)
        light = h["light_on"][:].astype(bool)
        bad = h["bad_frames"][:].astype(bool)
        state = h["move_state"][:]
        hd = h["hd_deg"][:].astype(float)
        hx, hy = (h[f"bp_head_midpoint_{a}_maze"][:].astype(float) for a in "xy")
        sig = load_signals(h, ROOT, e, rois)
        raw_head = h["F_raw"][:3, :2000]
    if RESID:
        from brain_movement import S2P, movement_regressors, residualise

        plane = S2P / f"sub-{q[-1]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "suite2p" / "plane0"
        stored = np.load(plane / "F.npy", mmap_mode="r")
        if not np.allclose(stored[:3, :2000], raw_head):
            raise ValueError(f"{e}: the stored registration is not that of sync.h5")
        _, reg = movement_regressors(np.load(plane / "ops.npy", allow_pickle=True).item())
        sig = {k: residualise(v, reg, ~bad)[0] for k, v in sig.items()}
    fps = 1.0 / np.median(np.diff(t))
    w_full = turning_speed(hd, t, K)
    known = np.isfinite(hx) & np.isfinite(hy)
    sq = np.full(t.size, -1, dtype=np.int64)
    sq[known] = discretize_position_fast(hx[known], hy[known], MAZE)
    use = ~bad & np.isin(state, (1, 2)) & np.isfinite(w_full) & (sq >= 0)
    idx = np.flatnonzero(use)
    w = w_full[idx]
    quadrant = (np.floor(((hd[idx] + 45.0) % 360.0) / 90.0)).astype(np.int64) % 4
    strata = sq[idx] * 8 + quadrant * 2 + (state[idx].astype(np.int64) - 1)
    lit = light[idx]
    halves = [block_halves(t, light, p, GAP_S)[idx] for p in (0, 1)]
    subsets = {}
    for cond, m in (("all", np.ones(idx.size, bool)), ("light", lit), ("dark", ~lit)):
        subsets[cond, "full"] = m
        for p in (0, 1):
            for k in (0, 1):
                subsets[cond, f"p{p}h{k}"] = m & (halves[p] == k)
    n_col = 4 + 4 * NB
    weights = np.zeros((idx.size, len(CONDS), len(PARTS), n_col))
    info = dict(exp_id=e, animal=q[-1], fps=fps, frames=int(idx.size))
    for ci, cond in enumerate(CONDS):
        for pi, part in enumerate(PARTS):
            cols, sizes = frame_weights(w, strata, subsets[cond, part])
            weights[:, ci, pi, :] = cols
            if part in ("full", "p0h0"):
                info[f"frames_{cond}_{part}"] = int(subsets[cond, part].sum())
                info[f"weight_plain_{cond}_{part}"] = sizes[0]
                info[f"weight_held_{cond}_{part}"] = sizes[1]
        m = subsets[cond, "full"]
        info[f"left_{cond}"] = int((m & (w > TURN_DEG_S)).sum())
        info[f"right_{cond}"] = int((m & (w < -TURN_DEG_S)).sum())
        info[f"median_speed_{cond}"] = float(np.median(np.abs(w[m])))
    flat = weights.reshape(idx.size, -1)
    defined = flat.any(axis=0)
    min_shift = int(round(MIN_SHIFT_S * fps))
    out = {}
    todo = dict(sig)
    if "spikes" in sig and not RESID:
        todo["shifted"] = np.roll(sig["spikes"][:, idx], idx.size // 2, axis=1)
    for name, full in todo.items():
        x_raw = full if name == "shifted" else full[:, idx]
        x, offset, scale = normalise(x_raw, name in POSITIVE or name == "shifted")
        finite = np.isfinite(x).all(axis=1)
        xs = np.where(finite[:, None], x, 0.0)
        val = xs @ flat
        val[:, ~defined] = np.nan
        val[~finite] = np.nan
        val = val.reshape(len(rois), len(CONDS), len(PARTS), n_col)
        _, p, sd = shift_null(xs, weights[:, :, 0, :4].reshape(idx.size, -1), min_shift)
        p[~finite], sd[~finite] = np.nan, np.nan
        res = dict(
            stat=val[..., :4],
            by_held=val[..., 4 : 4 + NB],
            by_plain=val[..., 4 + NB : 4 + 2 * NB],
            curve=val[..., 4 + 2 * NB :],
            p=p.reshape(len(rois), len(CONDS), 4),
            null_sd=sd.reshape(len(rois), len(CONDS), 4),
        )
        if name != "shifted":
            xf = (full - offset[:, None]) / scale[:, None]
            xf = np.where(np.isfinite(xf), xf, 0.0)
            lag = np.full((len(rois), 2, LAGS.size), np.nan)
            for k in (0, 1):
                c = np.zeros(t.size)
                c[idx] = weights[:, 0, 1 + k, 1]  # all frames, first phase, lr_held
                if c.any():
                    for li, s in enumerate(LAGS):
                        lag[:, k, li] = xf @ np.roll(c, s)
            lag[~finite] = np.nan
            res["lag"] = lag
        out[name] = res
    table = pd.DataFrame(
        dict(
            exp_id=e,
            unit=f"{q[-1]}-{rec['fibre']}",
            animal=q[-1],
            celltype=AN[q[-1]],
            fibre=rec["fibre"],
            roi=rois,
            group=kind[rois],
        )
    )
    return table, info, out


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    recs = [
        r
        for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
        if r["exclude"] != "1"
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            res = list(pool.map(one, recs))
    else:
        res = [one(r) for r in recs]
    if not RESID:
        pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / "rois.csv", index=False)
        pd.DataFrame([r[1] for r in res]).to_csv(OUT / "recordings.csv", index=False)
    names = [s for s in (*SIGNALS, "shifted") if all(s in r[2] for r in res)]
    for s in names:
        keys = res[0][2][s].keys()
        np.savez_compressed(
            OUT / f"stats-{s}{TAG}.npz",
            **{k: np.concatenate([r[2][s][k] for r in res]) for k in keys},
        )
    n = sum(len(r[0]) for r in res)
    print(f"{len(res)} recordings, {n} ROIs, signals {', '.join(names)}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
