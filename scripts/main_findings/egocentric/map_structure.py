"""Which part of the egocentric boundary map repeats between the halves of a recording.

From the level B maps of the odd and even light cycles written by egocentric/compute.py, the
split-half correlation of every ROI is recomputed over parts of the map:
  near / far          walls closer than one maze square / one square or more away
  sides / ahead-behind  bearings within 45 deg of the left or right / of straight ahead or behind
  symmetric           the map averaged with its left-right mirror image
  antisymmetric       the map minus its mirror image (what distinguishes left from right)
  bearing             the map averaged over distance, one value per bearing
  distance            the map averaged over bearing, one value per distance
As a reference, the same correlations between the odd-cycle map of one ROI and the even-cycle
map of another ROI of the same kind in the same recording (no shared tuning expected unless the
ROIs carry a common signal).

Medians over ROIs with their two-level bootstrap interval (``cell_level.cell_test``). No time-shift
null here: the reference above is the baseline.

Usage: PYTHONPATH=src python scripts/main_findings/egocentric/map_structure.py [n_boot]
Output: results/main-findings/egocentric/map_structure.csv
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
from cell_level import cell_test  # noqa: E402
from signals import SIGNALS  # noqa: E402

OUT = Path(
    os.environ.get("HM2P_EGO_OUT", str(ROOT / "results" / "main-findings" / "egocentric"))
)  # HM2P_EGO_OUT: read another run, for example the run1 subfolder
N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
MIN_EVENTS = 10
MIN_BINS = 8
warnings.filterwarnings("ignore", category=RuntimeWarning)


def row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation of each row of a with the same row of b over the columns finite in both."""
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(axis=1)
    a0, b0 = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
    ma, mb = a0.sum(axis=1) / np.maximum(n, 1), b0.sum(axis=1) / np.maximum(n, 1)
    da, db = np.where(ok, a - ma[:, None], 0.0), np.where(ok, b - mb[:, None], 0.0)
    den = np.sqrt((da * da).sum(axis=1) * (db * db).sum(axis=1))
    return np.where(
        (n >= MIN_BINS) & (den > 0), (da * db).sum(axis=1) / np.where(den > 0, den, 1), np.nan
    )


def parts(m: np.ndarray, ang: np.ndarray, dist: np.ndarray) -> dict[str, np.ndarray]:
    """Parts of (rois, bearing, distance) maps as (rois, values) arrays."""
    wrapped = (ang + 180.0) % 360.0 - 180.0
    side = (np.abs(np.abs(wrapped) - 90.0) < 45.0)[:, None] & np.ones(dist.size, bool)[None, :]
    near = np.ones(ang.size, bool)[:, None] & (dist < 1.0)[None, :]
    mir = m[:, ::-1, :]
    out = {
        "whole map": m,
        "near": np.where(near[None], m, np.nan),
        "far": np.where(~near[None], m, np.nan),
        "sides": np.where(side[None], m, np.nan),
        "ahead-behind": np.where(~side[None], m, np.nan),
        "symmetric": (m + mir) / 2.0,
        "antisymmetric": ((m - mir) / 2.0)[:, : ang.size // 2, :],
        "bearing": np.nanmean(m, axis=2),
        "distance": np.nanmean(m, axis=1),
    }
    return {k: v.reshape(v.shape[0], -1) for k, v in out.items()}


rows = []
for signal in SIGNALS:
    if not (OUT / f"maps_{signal}.npz").exists():
        continue
    z = np.load(OUT / f"maps_{signal}.npz")
    d = pd.read_csv(OUT / f"rois_{signal}.csv", dtype={"animal": str})
    assert (d.roi.to_numpy() == z["roi"]).all() and (d.exp_id.to_numpy() == z["exp_id"]).all()
    ang, dist = z["angle_centres"], z["dist_centres"]
    odd, even = z["map_B_odd"].astype(float), z["map_B_even"].astype(float)
    keep = d.tested.to_numpy() & (d.events_used.to_numpy() >= MIN_EVENTS)
    # partner: the next ROI of the same kind in the same recording (among those kept)
    partner = np.full(len(d), -1)
    for _, g in d[keep].groupby(["exp_id", "kind"]):
        idx = g.index.to_numpy()
        if idx.size >= 2:
            partner[idx] = np.roll(idx, -1)
    po, pe = parts(odd, ang, dist), parts(even, ang, dist)
    for name in po:
        own = row_corr(po[name], pe[name])
        has = partner >= 0
        other = np.full(len(d), np.nan)
        other[has] = (
            row_corr(po[name][has], pe[name][partner[has]])
            + row_corr(pe[name][has], po[name][partner[has]])
        ) / 2.0
        for kind in ("soma", "dendrite", "control"):
            sel = keep & (d.kind == kind).to_numpy()
            a = d.animal[sel].to_numpy()
            r = cell_test(own[sel], a, n_boot=N_BOOT)
            ro = cell_test(other[sel], a, n_boot=N_BOOT)
            rows.append(
                {
                    "signal": signal,
                    "part": name,
                    "kind": kind,
                    "n": r["n_cells"],
                    "n_mice": r["n_mice"],
                    "own_median": r["est"],
                    "own_lo": r["lo"],
                    "own_hi": r["hi"],
                    "other_roi_median": ro["est"],
                    "other_roi_lo": ro["lo"],
                    "other_roi_hi": ro["hi"],
                }
            )
    print(signal, "done", flush=True)
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "map_structure.csv", index=False)
with pd.option_context(
    "display.width", 200, "display.float_format", "{:.3f}".format, "display.max_rows", 200
):
    print(tab.to_string(index=False))
