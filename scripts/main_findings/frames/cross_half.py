"""Does a preferred head direction measured in one half of the maze hold in the other half?

For every counted cell body the recording is split in time into alternating blocks of two light
cycles (halves t0 and t1) and in space into west and east, or north and south. A preferred
direction is taken from one spatial half in t0 (vector mean of the occupancy-normalised tuning
curve, 30 degree bins, frames at 2.5 cm/s or more). Its fit to the tuning curve of t1 is the
cosine projection sum(r(theta) cos(theta - preferred)) / sum(r), in the same spatial half ("same")
and in the other one ("cross"). A preference in the frame of the room gives cross equal to same;
a preference bound to a place or to the layout of the maze gives cross near zero or below.

Cells are also selected as direction-tuned from t0 alone (vector length of the whole-maze tuning
curve against 100 time shifts), so that the selection is independent of the frames that test it.

Over cells with the bootstrap of cell_level.py (mice, then cells). Spike rate (CASCADE).
Output: results/main-findings/frames/cross-half.csv and a printed summary. Local.
"""

import csv
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import cell_test  # noqa: E402
from roi_groups import read_groups  # noqa: E402

R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])) + "/"
F = R + "results/main-findings/"
N_BINS, N_SHIFTS, MIN_BIN_FRAMES, SPEED_CM_S = 12, 100, 20, 2.5
ANGLE = (np.arange(N_BINS) + 0.5) * 2 * np.pi / N_BINS
rng = np.random.default_rng(7)


def curves(x, hd_bin, frames):
    """Mean of each row of x per head-direction bin over the frames; NaN in thin bins."""
    idx = np.flatnonzero(frames)
    onehot = np.zeros((idx.size, N_BINS))
    onehot[np.arange(idx.size), hd_bin[idx]] = 1
    occ = onehot.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (x[:, idx] @ onehot) / occ
    r[:, occ < MIN_BIN_FRAMES] = np.nan
    return r


def mean_vector(r):
    """Complex mean vector of each tuning curve."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(r * np.exp(1j * ANGLE), 1) / np.nansum(r, 1)


def projection(r, preferred):
    """Cosine projection of each tuning curve on a preferred direction."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(r * np.cos(ANGLE[None, :] - preferred[:, None]), 1) / np.nansum(r, 1)


rows = []
for rec in csv.DictReader(open(R + "metadata/imaging/experiments.csv", newline="")):
    if rec["exclude"] == "1":
        continue
    e = rec["exp_id"]
    q = e.split("_")
    with h5py.File(F + f"sync/sub-{q[4]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}/sync.h5") as h:
        cells = np.flatnonzero(read_groups(h) == "soma")
        if cells.size == 0:
            continue
        bad = h["bad_frames"][:].astype(bool)
        speed = h["speed_cm_s"][:]
        hd = h["hd_deg"][:].astype(float)
        xm, ym = h["x_maze"][:].astype(float), h["y_maze"][:].astype(float)
        light = h["light_on"][:].astype(bool)
        x = h["spikes"][:][cells].astype(float)
    n = len(hd)
    moving = (speed >= SPEED_CM_S) & ~bad & np.isfinite(hd) & np.isfinite(xm) & np.isfinite(ym)
    hd_bin = np.clip((np.nan_to_num(hd) % 360 // 30).astype(int), 0, N_BINS - 1)
    cycle = np.cumsum(np.r_[0, np.abs(np.diff(light.astype(np.int8)))])
    block = (cycle // 2) % 2
    for t0, t1 in ((0, 1), (1, 0)):
        m0 = moving & (block == t0)
        length = np.abs(mean_vector(curves(x, hd_bin, m0)))
        null = np.stack(
            [
                np.abs(mean_vector(curves(np.roll(x, s, axis=1), hd_bin, m0)))
                for s in rng.integers(600, n - 600, N_SHIFTS)
            ]
        )
        p = (1 + (null >= length[None, :]).sum(0)) / (N_SHIFTS + 1)
        for split, (a, b) in {
            "west-east": (xm < 3.5, xm >= 3.5),
            "north-south": (ym < 2.5, ym >= 2.5),
        }.items():
            pa = np.angle(mean_vector(curves(x, hd_bin, m0 & a)))
            pb = np.angle(mean_vector(curves(x, hd_bin, m0 & b)))
            ra = curves(x, hd_bin, moving & a & (block == t1))
            rb = curves(x, hd_bin, moving & b & (block == t1))
            rows.append(
                pd.DataFrame(
                    dict(
                        exp_id=e,
                        animal=q[4],
                        roi=cells,
                        selection_half=t0,
                        split=split,
                        p_selection=p,
                        same=(projection(ra, pa) + projection(rb, pb)) / 2,
                        cross=(projection(rb, pa) + projection(ra, pb)) / 2,
                    )
                )
            )
d = pd.concat(rows, ignore_index=True)
d.to_csv(F + "frames/cross-half.csv", index=False)
d = d.dropna(subset=["same", "cross"])
print(
    "selected at p < 0.05 in the selection half:", round(float((d.p_selection < 0.05).mean()), 3)
)
for split in ("west-east", "north-south"):
    for name, x in (
        ("all cell bodies", d[d.split == split]),
        ("selected, p < 0.05", d[(d.split == split) & (d.p_selection < 0.05)]),
        ("selected, p < 0.02", d[(d.split == split) & (d.p_selection < 0.02)]),
    ):
        same = cell_test(x.same, x.animal, statistic=np.mean)
        cross = cell_test(x.cross, x.animal, statistic=np.mean)
        print(
            f"{split:11s} {name:20s} n {len(x):4d}, {same['n_mice']} mice: same half {same['est']:+.3f} "
            f"({same['lo']:+.3f} to {same['hi']:+.3f}); other half {cross['est']:+.3f} "
            f"({cross['lo']:+.3f} to {cross['hi']:+.3f})"
        )
