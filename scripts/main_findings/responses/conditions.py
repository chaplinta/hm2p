"""Shared activity, its course in time, and activity by syllable, lights on and off, every signal.

Per ROI (cell bodies, dendrites, rejected ROIs with cell-like events) and signal
(CASCADE spikes, dF/F0, deconvolved dF/F0, calcium events), from bins of 1 s:

  pair     median rank correlation with the other cell bodies, dendrites and cell-like ROIs of
           the recording whose centres are at least MIN_PX pixels away, within the lit and
           within the dark bins
  pair_image   the same with movement of the image held constant (``controls.py``; regressed out
           of the ranks): what is shared because the image moves is gone
  pair_cycle   the same with the other ROIs taken one light cycle (about 120 s) later: what two
           ROIs share through the light schedule and slow changes stays, what they share from
           moment to moment is gone
  ac2      rank correlation of the activity with itself 2 s later, pairs of bins in one light
           period
  syllable activity in every keypoint-MoSeq syllable of 1 % of the time or more, and the same
           minus what the movement state and the speed of those frames give (mean of the ROI in
           the same state and speed bin): ``excess``. ``p_syllable``: whether the activity left
           after state and speed differs between syllables, over circular shifts of 20 s or more

Writes conditions.csv (a row per ROI and signal) and syllables-rois.npz to
results/main-findings/responses. Local, about a minute.

Usage: PYTHONPATH=src python scripts/main_findings/responses/conditions.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neighbours"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain_movement import movement_regressors  # noqa: E402
from recording import (  # noqa: E402
    OUT,
    ROOT,
    SIGNALS,
    WORKERS,
    load,
    recordings,
    scale,
)
from responses_stats import bin_means, partial_ranks, ranks_z  # noqa: E402

S2P = ROOT / "results" / "stage1" / "full-2026-12-18"
RERUN = ROOT / "results" / "rerun-2026-12-26"
MIN_PX, MIN_BINS, MIN_USE, MIN_SHIFT_S, MIN_SYL_S = 30.0, 120, 0.01, 20.0, 5.0
SPEED_EDGES = (1.5, 3.0, 5.0, 8.0, 12.0)


def syllable_path(exp_id: str) -> Path:
    q = exp_id.split("_")
    return RERUN / "syllables" / f"sub-{q[4]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "syllables.npz"


def syllables_at(exp_id: str, t: np.ndarray) -> np.ndarray:
    """Syllable of the camera frame nearest to every imaging frame; -1 where there is none."""
    s = np.load(syllable_path(exp_id))["syllable_id"]
    with h5py.File(RERUN / "kin-flat" / f"{exp_id}.kinematics.h5") as h:
        tk = h["frame_times"][:].astype(float)
    mid = t - np.median(np.diff(t)) / 2
    i = np.clip(np.searchsorted(tk, mid), 1, tk.size - 1)
    return s[np.where(mid - tk[i - 1] < tk[i] - mid, i - 1, i)].astype(int)


def used_syllables() -> list[int]:
    """Syllables that hold MIN_USE of the time or more over the 26 recordings of the fit."""
    c = np.zeros(200)
    for r in recordings(excluded=True):
        s = np.load(syllable_path(r["exp_id"]))["syllable_id"]
        c += np.bincount(s[s >= 0].astype(int), minlength=200)
    return [int(k) for k in np.argsort(-c) if c[k] / c.sum() >= MIN_USE]


def far_median(cc: np.ndarray, far: np.ndarray) -> np.ndarray:
    """Median of every row over the ROIs that are far enough away; NaN with fewer than three."""
    cc = np.where(far, cc, np.nan)
    many = np.isfinite(cc).sum(axis=1) >= 3
    v = np.full(len(cc), np.nan)
    v[many] = np.nanmedian(cc[many], axis=1)
    return v


def one(args):
    rec, syl = args
    e = rec["exp_id"]
    d = load(e)
    fps, good, light, state = d["fps"], d["good"], d["light"], d["state"]
    q = e.split("_")
    plane = S2P / f"sub-{q[4]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "suite2p" / "plane0"
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    xy = np.array([stat[i]["med"] for i in d["ident"].roi], dtype=float)
    far = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) >= MIN_PX
    k = int(round(fps))
    nb = good.size // k
    gb = good[: nb * k].reshape(nb, k).mean(axis=1) >= 0.5
    lb = light[: nb * k].reshape(nb, k).mean(axis=1)
    masks = {"light": gb & (lb > 0.99), "dark": gb & (lb < 0.01)}
    _, reg = movement_regressors(np.load(plane / "ops.npy", allow_pickle=True).item())
    rb = reg[: nb * k].reshape(nb, k, -1).mean(axis=1)
    on = np.flatnonzero(light[1:] & ~light[:-1])
    cycle = int(round(np.median(np.diff(on)) / k))  # bins between two switches to light
    period = np.cumsum(np.r_[0, np.abs(np.diff((lb > 0.5).astype(int)))])
    s = syllables_at(e, d["t"])
    sc = np.full(s.shape, -1)
    for j, v in enumerate(syl):
        sc[s == v] = j
    sc[~good] = -1
    cell_of = np.where(
        state == 0, 0, 1 + 5 * (state - 1) + np.digitize(d["speed"], SPEED_EDGES[1:])
    )
    cell_of = np.where(good & np.isfinite(d["speed"]), cell_of, -1)
    n = good.size
    shift = int(MIN_SHIFT_S * fps)
    onehot = np.stack([(sc == j).astype(float) for j in range(len(syl))])
    count = onehot.sum(axis=1)
    enough = count >= MIN_SYL_S * fps
    fo = np.conj(np.fft.rfft(onehot, axis=1))
    rows, cur = [], {}
    for name in SIGNALS:
        x = d["sig"][name]
        r = d["ident"].assign(signal=name)
        b = x[:, : nb * k].reshape(len(x), nb, k).mean(axis=2)
        for c, m in masks.items():
            if m.sum() < MIN_BINS:
                continue
            z = ranks_z(b[:, m])
            r[f"pair_{c}"] = far_median(z @ z.T / m.sum(), far)
            zi = partial_ranks(b[:, m], rb[m])
            r[f"pair_image_{c}"] = far_median(zi @ zi.T / m.sum(), far)
            j = np.flatnonzero(m[:-cycle] & m[cycle:])
            if j.size >= MIN_BINS:
                z1, z2 = ranks_z(b[:, j]), ranks_z(b[:, j + cycle])
                r[f"pair_cycle_{c}"] = far_median(z1 @ z2.T / j.size, far)
            i = np.flatnonzero(m[:-2] & m[2:] & (period[:-2] == period[2:]))
            r[f"ac2_{c}"] = (ranks_z(b[:, i]) * ranks_z(b[:, i + 2])).mean(axis=1)
        z = x / scale(name, x, good)[:, None]
        mean_of, _ = bin_means(z, cell_of, 11)
        expected = np.where(cell_of >= 0, np.nan_to_num(mean_of)[:, np.maximum(cell_of, 0)], 0.0)
        res = np.where(cell_of >= 0, z - expected, 0.0)
        for c, m in (("all", good), ("light", light), ("dark", ~light)):
            code = np.where(m & (cell_of >= 0), sc, -1)
            cur[f"level_{c}_{name}"], _ = bin_means(z, code, len(syl), int(MIN_SYL_S * fps))
            cur[f"excess_{c}_{name}"], _ = bin_means(res, code, len(syl), int(MIN_SYL_S * fps))
        p = np.full(len(x), np.nan)
        for i, row in enumerate(res):
            if not np.isfinite(row).all() or row.std() == 0:
                continue
            g = np.fft.irfft(np.fft.rfft(row)[None] * fo[enough], n, axis=1)
            f = (g**2 / count[enough, None]).sum(axis=0)
            null = f[shift : n - shift : 5]
            p[i] = (1 + (null >= f[0] - 1e-12).sum()) / (1 + null.size)
        r["p_syllable"] = p
        rows.append(r)
    print(e, len(x), "ROIs", flush=True)
    return pd.concat(rows), cur


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    syl = used_syllables()
    with ProcessPoolExecutor(WORKERS) as p:
        res = list(p.map(one, [(r, syl) for r in recordings()]))
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / "conditions.csv", index=False)
    np.savez_compressed(
        OUT / "syllables-rois.npz",
        syllables=np.array(syl),
        **{k: np.concatenate([r[1][k] for r in res]).astype(np.float32) for k in res[0][1]},
    )
    print(len(syl), "syllables")
