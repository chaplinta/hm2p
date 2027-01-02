"""Held-out prediction of the encoding model for every cell body, saved per recording.

The full strict model of encoding/cells.py (drift and all groups of regressors; the same
design, folds and ridge strength per recording, ``cells.chosen_alpha``) is fitted without one
fold and predicts that fold, for every fold, for the estimated spike rate (CASCADE) of the
counted cell bodies and of the control ROIs (``roi_groups.py``). encoding/cells.py computes
the same prediction and keeps only its scores; here the prediction is saved. As a check the
share of the variance in 1 s bins that the prediction accounts for is compared with the value
encoding/cells.py stored for the same cell (``ev_full_1`` of ``encoding/cells-rois.csv``).

Output: results/main-findings/population/residuals-<exp_id>.npz, read by
population/structure.py and by the analysis of timescales (branch feat/timescales). The first
five arrays are the agreed format: do not change them without saying so on that branch.

The rows are the frames the model used: not bad, head in a maze square, head direction,
turning speed, speed and movement state known, and not within 5 s of a boundary between two
blocks of two light cycles. They are not contiguous in time.

  observed    (frames, cells) float32  expected spikes per frame of the cell bodies
  predicted   (frames, cells) float32  held-out predicted rate, expected spikes per frame
  frames      (frames,) int            index of each row among the frames of sync.h5
  fold        (frames,) int            fold (0 to 3) in which the frame was predicted
  rois        (cells,) int             ROI index in sync.h5

  control_observed, control_predicted, control_rois    the same for the control ROIs
  onsets      (frames, cells) int8     calcium events of the cell bodies starting in the frame
  t           (frames,) float          time of the frame (s)
  light       (frames,) bool           room lights on
  state       (frames,) int            movement state: 0 still, 1 on the spot, 2 travelling
  xy_px, control_xy_px   (cells, 2)    centre of the ROI in the image (x, y), in pixels
  um_per_px   (2,)                     size of a pixel in x and y (µm), from the scan settings
  fps, n_frames, alpha                 frame rate, frames in sync.h5, ridge strength
  period_s, cycle_start_s              length of the light cycle, time of the first switch on

The size of a pixel is read from ``pixel-size.csv`` beside this script, which holds
``x.pixel.sz`` and ``y.pixel.sz`` of the SciScan settings file of each recording
(``<exp_id>_XYT.ini`` in the raw data), read on 2027-01-01.

A recording whose file exists is not computed again. Local, read-only apart from its own
folder.

Usage: PYTHONPATH=src python scripts/main_findings/population/residuals.py [workers] [exp_id ...]
"""

from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "encoding"))
from pilot import (  # noqa: E402  (sets the thread limits and the module path first)
    ROOT,
    VARIABLES,
    columns,
    design,
    sync_path,
)

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from cells import chosen_alpha  # noqa: E402
from encoding_stats import cv_predict, explained_variance  # noqa: E402
from roi_groups import read_groups  # noqa: E402
from scipy import sparse  # noqa: E402
from shared import centres  # noqa: E402
from signals import event_onsets, load_signals  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "population"
PIXEL_UM = {
    r["exp_id"]: (float(r["x_um"]), float(r["y_um"]))
    for r in csv.DictReader(open(HERE / "pixel-size.csv", newline=""))
}


def one(exp_id: str) -> dict | None:
    """Fit and save one recording; the row of the check table, or None if the file exists."""
    path = OUT / f"residuals-{exp_id}.npz"
    if path.exists():
        return None
    t0 = time.time()
    alpha = chosen_alpha()[(exp_id, "spikes")]  # KeyError if encoding/pilot.py has not run
    x, cols, idx, fold = design(exp_id, "strict")
    x = sparse.csr_matrix(x)[:, columns(cols, VARIABLES["strict"])]
    with h5py.File(sync_path(exp_id)) as h:
        kind = read_groups(h)
        rois = np.flatnonzero(np.isin(kind, ("soma", "control")))
        y = np.maximum(np.nan_to_num(load_signals(h, ROOT, exp_id, rois)["spikes"]), 0.0)
        onsets = event_onsets(h)[rois]
        t = h["frame_times"][:].astype(float)
        light = h["light_on"][:].astype(bool)
        state = h["move_state"][:]
        raw_head = h["F_raw"][:3, :2000]
    y = y[:, idx].T
    soma = kind[rois] == "soma"
    eta, _ = cv_predict(x, y, fold, alpha)
    mu = np.exp(eta)
    xy = centres(exp_id, rois, raw_head)  # raises if the Suite2p run is not that of sync.h5
    fps = float(1.0 / np.median(np.diff(t)))
    on = t[np.flatnonzero(np.diff(light.astype(np.int8)) == 1) + 1]
    if on.size < 2:
        raise ValueError(f"{exp_id}: fewer than two switches to lights on")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        observed=y[:, soma].astype(np.float32),
        predicted=mu[:, soma].astype(np.float32),
        frames=idx,
        fold=fold,
        rois=rois[soma],
        control_observed=y[:, ~soma].astype(np.float32),
        control_predicted=mu[:, ~soma].astype(np.float32),
        control_rois=rois[~soma],
        onsets=onsets[soma][:, idx].T.astype(np.int8),
        t=t[idx],
        light=light[idx],
        state=state[idx],
        xy_px=xy[soma],
        control_xy_px=xy[~soma],
        um_per_px=np.array(PIXEL_UM[exp_id]),
        fps=fps,
        n_frames=t.size,
        alpha=alpha,
        period_s=float(np.median(np.diff(on))),
        cycle_start_s=float(on[0]),
    )
    # ---- check against the values encoding/cells.py stored for the same cells
    stored = pd.read_csv(ROOT / "results" / "main-findings" / "encoding" / "cells-rois.csv")
    stored = stored[
        (stored.exp_id == exp_id) & (stored.signal == "spikes") & (stored.data == "real")
    ].set_index("roi")["ev_full_1"]
    ev = explained_variance(y[:, soma], mu[:, soma], max(1, int(round(fps))))
    diff = np.abs(ev - stored.reindex(rois[soma]).to_numpy())
    info = dict(
        exp_id=exp_id,
        cells=int(soma.sum()),
        control=int((~soma).sum()),
        frames=int(idx.size),
        alpha=alpha,
        fps=round(fps, 3),
        period_s=round(float(np.median(np.diff(on))), 2),
        largest_difference_from_cells_py=float(np.nanmax(diff)) if diff.size else np.nan,
        seconds=round(time.time() - t0, 1),
    )
    print(info, flush=True)
    return info


def run(exp_id: str) -> dict | None:
    try:
        return one(exp_id)
    except Exception as err:  # one recording must not stop the others
        print(f"FAILED {exp_id}: {type(err).__name__}: {err}", flush=True)
        return None


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    exps = tuple(sys.argv[2:]) or tuple(
        r["exp_id"]
        for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
        if r["exclude"] != "1"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        infos = [i for i in pool.map(run, exps) if i is not None]
    if infos:
        check = OUT / "residuals-recordings.csv"
        old = [pd.read_csv(check)] if check.exists() else []
        pd.concat([*old, pd.DataFrame(infos)], ignore_index=True).to_csv(check, index=False)
    done = sum((OUT / f"residuals-{e}.npz").exists() for e in exps)
    print(f"{len(infos)} computed, {done} of {len(exps)} files present", flush=True)


if __name__ == "__main__":
    main()
