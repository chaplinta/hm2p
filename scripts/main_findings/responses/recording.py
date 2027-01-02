"""One recording for the scripts of ``responses/``: signals, ROI groups, behaviour, transients.

ROIs: counted cell bodies, counted dendrites and rejected ROIs with cell-like calcium events
(``CELLS``; ``roi_groups.py``). The other rejected ROIs are not read: they are never used as a
control (rule of 1 January 2027; the controls are in ``controls.py``). Signals: CASCADE spikes,
dF/F0, deconvolved dF/F0 and calcium events (``signals.py``). Frames marked bad are left out by
``good``. Input: results/main-findings/sync (build_sync.py) and deconv (deconv/compute.py).
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roi_groups import read_groups  # noqa: E402
from signals import POSITIVE, SIGNALS, load_signals  # noqa: E402

F = ROOT / "results" / "main-findings"
OUT = F / "responses"
CELLS = ("soma", "dendrite", "rejected_cell_like")
WORKERS = 5
TR = (
    "roi",
    "onset_time",
    "onset_frame",
    "peak_frame",
    "end_frame",
    "amplitude",
    "base",
    "half_decay_s",
    "rise_s",
    "width_s",
    "cut",
)


def animals() -> dict[str, dict]:
    with open(ROOT / "metadata/imaging/animals.csv", newline="") as f:
        return {r["animal_id"]: r for r in csv.DictReader(f)}


def recordings(excluded: bool = False) -> list[dict]:
    """The recordings of the analysis, or all 26 with ``excluded``."""
    with open(ROOT / "metadata/imaging/experiments.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return sorted((r for r in rows if excluded or r["exclude"] != "1"), key=lambda r: r["exp_id"])


def sync_path(exp_id: str) -> Path:
    q = exp_id.split("_")
    return F / "sync" / f"sub-{q[4]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "sync.h5"


def load(exp_id: str, groups=CELLS) -> dict:
    """Everything the scripts need from one recording; signals as (rois, frames)."""
    a = exp_id.split("_")[-1]
    info = animals()[a]
    with h5py.File(sync_path(exp_id)) as h:
        group = read_groups(h)
        rois = np.flatnonzero(np.isin(group, groups))
        sig = load_signals(h, ROOT, exp_id, rois, onsets=True)
        if tuple(k for k in sig if k != "onsets") != SIGNALS:
            raise SystemExit(f"{exp_id}: a signal is missing, found {list(sig)}")
        tr = pd.DataFrame({k: h[f"transients/{k}"][:] for k in TR})
        d = {
            "t": h["frame_times"][:].astype(float),
            "fps": float(h.attrs["fps_imaging"]),
            "good": ~h["bad_frames"][:].astype(bool),
            "light": h["light_on"][:].astype(bool),
            "state": h["move_state"][:].astype(int),
            "speed": h["speed_head_smooth_cm_s"][:].astype(float),
            "speed_stage6": h["speed_cm_s"][:].astype(float),
            "ahv": h["ahv_deg_s"][:].astype(float),
            "hd": h["hd_deg"][:].astype(float),
            "x_cm": h["x_mm"][:].astype(float) / 10,
            "y_cm": h["y_mm"][:].astype(float) / 10,
            "xm": h["x_maze"][:].astype(float),
            "ym": h["y_maze"][:].astype(float),
            "noise": h["transients_roi/noise_sd"][:][rois].astype(float),
        }
    row = {int(r): i for i, r in enumerate(rois)}
    tr = tr[tr.roi.isin(row)].assign(row=lambda x: x.roi.map(row)).reset_index(drop=True)
    d["ident"] = pd.DataFrame(
        {
            "exp_id": exp_id,
            "animal": a,
            "celltype": info["celltype"],
            "gcamp": info["gcamp"],
            "roi": rois,
            "group": group[rois],
        }
    )
    d["good"] &= d["state"] != 255
    return d | {"sig": sig, "tr": tr}


def scale(name: str, x: np.ndarray, good: np.ndarray) -> np.ndarray:
    """What a signal is divided by: its own mean, or for dF/F0, which has no zero, its SD."""
    if name in POSITIVE:
        m = x[:, good].mean(axis=1)
        return np.where(m > 0, m, np.nan)
    s = x[:, good].std(axis=1)
    return np.where(s > 0, s, np.nan)
