"""Average egocentric boundary map of each kind of ROI, printed as tables.

Each level B map is divided by its own mean over the bins it has, so that every ROI has the
same weight, and the maps are averaged over ROIs: over all ROIs of a kind with a map, and over
those that pass both the score and the split-half test. Printed: the profile over bearing (mean
over distance), the profile over distance for walls ahead, to the sides and behind, and the
correlation between the average maps of the kinds. Also the average map of the frames
themselves (how often each bin is occupied).

Usage: PYTHONPATH=src python scripts/main_findings/egocentric/population_maps.py [signal ...]
Output: results/main-findings/egocentric/population_maps.npz
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
OUT = Path(
    os.environ.get("HM2P_EGO_OUT", str(ROOT / "results" / "main-findings" / "egocentric"))
)  # HM2P_EGO_OUT: read another run, for example the run1 subfolder
signals = sys.argv[1:] or ["spikes", "dff", "deconv", "events"]
KINDS = ("soma", "dendrite", "control")
np.set_printoptions(precision=2, suppress=True, linewidth=220)
SECTORS = {"ahead": (-45, 45), "right": (45, 135), "behind": (135, 225), "left": (225, 315)}
store = {}
for signal in signals:
    if not (OUT / f"maps_{signal}.npz").exists():
        continue
    z = np.load(OUT / f"maps_{signal}.npz")
    d = pd.read_csv(OUT / f"rois_{signal}.csv", dtype={"animal": str})
    assert (d.roi.to_numpy() == z["roi"]).all() and (d.exp_id.to_numpy() == z["exp_id"]).all()
    ang, dist = z["angle_centres"], z["dist_centres"]
    maps = z["map_B_all"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = maps / np.nanmean(maps, axis=(1, 2), keepdims=True)
    both = ((d.mrl_B_p < 0.05) & (d.r_half_B_p < 0.05)).to_numpy()
    tested = d.tested.to_numpy() & np.isfinite(rel).any(axis=(1, 2))
    print(f"\n===== {signal} =====")
    print("occupancy: share of frames by distance bin, for walls ahead / right / behind / left")
    occ = z["occ"].sum(axis=0)
    wrapped = (ang + 45.0) % 360.0 - 45.0
    for name, (lo, hi) in SECTORS.items():
        rows = (wrapped >= lo) & (wrapped < hi)
        print(f"  {name:6s}", occ[rows].sum(axis=0) / occ[rows].sum())
    avg = {}
    for kind in KINDS:
        for label, m in (("all", tested), ("passing", tested & both)):
            sel = (d.kind == kind).to_numpy() & m
            if sel.sum() < 5:
                continue
            a = np.nanmean(rel[sel], axis=0)
            avg[(kind, label)] = a
            store[f"{signal}_{kind}_{label}"] = a
            print(
                f"{kind} {label}: n {int(sel.sum())}; average map relative to each ROI's own mean"
            )
            print("  by bearing (deg, 0 ahead, 90 right), mean over distance:")
            print("   ", np.round(wrapped).astype(int))
            print("   ", np.nanmean(a, axis=1))
            for name, (lo, hi) in SECTORS.items():
                rows = (wrapped >= lo) & (wrapped < hi)
                print(
                    f"  {name:6s} by distance (squares {dist[0]:.2f} to {dist[-1]:.2f}):",
                    np.nanmean(a[rows], axis=0),
                )
    names = list(avg)
    print("correlation between average maps (bins present in both):")
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ok = np.isfinite(avg[a]) & np.isfinite(avg[b])
            print(f"  {a} ~ {b}: {np.corrcoef(avg[a][ok], avg[b][ok])[0, 1]:+.2f}")
np.savez_compressed(OUT / "population_maps.npz", **store)
