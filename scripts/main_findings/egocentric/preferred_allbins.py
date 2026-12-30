"""Preferred bearing and distance of the ROIs whose all-bins resultant passes the time shifts.

From the level B maps written by egocentric/compute.py. Preferred bearing: the direction of the
resultant over all bins of the map (negative values set to 0), the quantity tested as ``mrs_B``.
Preferred distance: the distance bin with the largest mean over the bearings within 22.5 deg of
the preferred bearing. The same is computed from the maps of the odd and even light cycles and
of lights on and off, to see whether the preference repeats.

Printed and saved per signal and kind (control ROIs: those with at least 10 calcium events while
moving), for ROIs that pass (``mrs_B_p`` < 0.05) and, as a reference for what the maze geometry
and the binning alone give, for ROIs that do not: shares of preferred bearings ahead, right,
behind and left, the resultant length of the preferred bearings (1 = all the same, 0 = spread
evenly), quartiles of preferred distance, the share of preferences in bins occupied in fewer than
1 % of frames, and the median change of preferred bearing between halves and between lights.

Usage: PYTHONPATH=src python scripts/main_findings/egocentric/preferred_allbins.py
Output: results/main-findings/egocentric/preferred_allbins.csv
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from signals import SIGNALS  # noqa: E402

OUT = Path(
    os.environ.get("HM2P_EGO_OUT", str(ROOT / "results" / "main-findings" / "egocentric"))
)  # HM2P_EGO_OUT: read another run, for example the run1 subfolder
MIN_EVENTS = 10
warnings.filterwarnings("ignore", category=RuntimeWarning)


def wrap(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def prefer(maps: np.ndarray, ang: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Preferred bearing (deg, -180..180) and distance bin of (rois, bearing, distance) maps."""
    w = np.where(np.isfinite(maps), np.clip(maps, 0.0, None), 0.0)
    res = (w.sum(axis=2) * np.exp(1j * np.deg2rad(ang))[None, :]).sum(axis=1)
    bearing = np.degrees(np.angle(res))
    bearing[np.abs(res) == 0] = np.nan
    near = np.abs(wrap(ang[None, :] - bearing[:, None])) <= 22.5  # (rois, bearings)
    prof = np.nanmean(np.where(near[:, :, None], maps, np.nan), axis=1)  # (rois, distance)
    ok = np.isfinite(prof).any(axis=1)
    dbin = np.full(maps.shape[0], -1)
    dbin[ok] = np.nanargmax(prof[ok], axis=1)
    return bearing, dbin


rows = []
for signal in SIGNALS:
    if not (OUT / f"maps_{signal}.npz").exists():
        continue
    z = np.load(OUT / f"maps_{signal}.npz")
    d = pd.read_csv(OUT / f"rois_{signal}.csv", dtype={"animal": str})
    assert (d.roi.to_numpy() == z["roi"]).all() and (d.exp_id.to_numpy() == z["exp_id"]).all()
    ang, dist = z["angle_centres"], z["dist_centres"]
    occ = dict(zip(z["occ_exp_id"], z["occ"], strict=True))
    b, db = prefer(z["map_B_all"].astype(float), ang)
    halves = {
        k: prefer(z[f"map_B_{k}"].astype(float), ang)[0] for k in ("odd", "even", "light", "dark")
    }
    d["bearing"], d["dbin"] = b, db
    d["d_half"] = np.abs(wrap(halves["odd"] - halves["even"]))
    d["d_light"] = np.abs(wrap(halves["light"] - halves["dark"]))
    # share of the frames of the recording in the preferred bin (bearing bin nearest the preference)
    abin = np.argmin(np.abs(wrap(ang[None, :] - b[:, None])), axis=1)
    share = np.full(len(d), np.nan)
    for i in np.flatnonzero((db >= 0) & np.isfinite(b)):
        o = occ[d.exp_id[i]]
        share[i] = o[abin[i], db[i]] / d.n_used[i]
    d["bin_share"] = share
    ok = d.tested & np.isfinite(d.bearing) & (d.events_used >= MIN_EVENTS)
    for kind in ("soma", "dendrite", "control"):
        for label, m in (("passes", d.mrs_B_p < 0.05), ("does not pass", d.mrs_B_p >= 0.05)):
            g = d[ok & (d.kind == kind) & m]
            if len(g) < 5:
                continue
            a = np.deg2rad(g.bearing.to_numpy())
            sector = np.floor(((g.bearing.to_numpy() + 45.0) % 360.0) / 90.0).astype(int)
            per_mouse = g.groupby("animal").bearing.apply(
                lambda x: (
                    float(np.abs(np.exp(1j * np.deg2rad(x.to_numpy())).mean()))
                    if len(x) >= 4
                    else np.nan
                )
            )
            rows.append(
                {
                    "signal": signal,
                    "kind": kind,
                    "rois": label,
                    "n": len(g),
                    "n_mice": g.animal.nunique(),
                    "ahead": (sector == 0).mean(),
                    "right": (sector == 1).mean(),
                    "behind": (sector == 2).mean(),
                    "left": (sector == 3).mean(),
                    "resultant_of_bearings": np.abs(np.exp(1j * a).mean()),
                    "resultant_within_mouse_median": per_mouse.median(),
                    "dist_q25": np.quantile(dist[g.dbin.to_numpy()], 0.25),
                    "dist_median": np.quantile(dist[g.dbin.to_numpy()], 0.5),
                    "dist_q75": np.quantile(dist[g.dbin.to_numpy()], 0.75),
                    "pref_in_rare_bin": (g.bin_share < 0.01).mean(),
                    "change_between_halves_deg": g.d_half.median(),
                    "halves_within_45deg": (g.d_half < 45).mean(),
                    "change_light_dark_deg": g.d_light.median(),
                    "light_dark_within_45deg": (g.d_light < 45).mean(),
                }
            )
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "preferred_allbins.csv", index=False)
with pd.option_context(
    "display.width", 250, "display.float_format", "{:.2f}".format, "display.max_columns", 30
):
    print(tab.to_string(index=False))
