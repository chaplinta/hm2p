"""Autocorrelation of what the encoding model leaves of the spike rate (timescales, part B).

Reads, per recording, the file ``results/main-findings/population/residuals-<exp_id>.npz`` of
population/residuals.py (branch feat/population-structure): the estimated spike rate of every
counted cell body and the rate that the full encoding model of encoding/cells.py predicts for
it from the behaviour, on time left out of the fit. Its rows are the frames the model used;
they are not contiguous, so the autocorrelation is computed within stretches of consecutive
frames (``timescales_stats.runs_of_indices``). The cell bodies are matched by ROI index with
those of timescales/autocorrelation.py, and the script stops if the two sets differ.

Per cell body, with the steps of autocorrelation.py (mean response over the light cycle
subtracted; lags common to all recordings):

  observed    autocorrelation of the rate on the frames of the model
  predicted   autocorrelation of the predicted rate: what the behaviour, as the model reads
              it, imposes
  residual    autocorrelation of observed minus predicted. This is the time course of the
              activity that the model does not explain, not an intrinsic timescale of the
              cell: whatever the model lacks stays in it.
  ..._share   the autocovariance of the prediction and of the residual divided by the variance
              of the observed rate, so that the three curves are on one scale
  shared_share  the covariance between the observed rate and the prediction one lag apart
              (mean of the two orders), on the same scale: (observed + predicted - residual)
              / 2, which follows from residual = observed - predicted. This is the part of
              the autocovariance of the rate that it shares with what the behaviour predicts.
              It is the measure to read. The residual alone overstates what is left and the
              prediction alone overstates what is explained, because the error of the fitted
              model is in both: a held-out prediction that varies more than the data support
              adds its own slow autocovariance to the residual.

The prediction is that of the full model, which has a term for slow drift over the recording
beside the behaviour and the lights; at lags of tens of seconds what is shared includes it.

The residual is a difference of rates, and its autocovariance a mean of products: a frame
without activity, where the residual is minus the prediction, enters with that value, and a
model whose prediction follows the behaviour correctly leaves no autocovariance there in
expectation. (Task 5 found that rank correlations of such residuals are not safe, because the
ranks of the silent frames are those of the prediction; no ranks are used here.)

Outputs in results/main-findings/timescales: ``residual-cells.csv`` (one row per cell body:
share of the variance per frame that the prediction accounts for, and the curves summed over
lags of 1.5 to 10 s) and ``curves-residual.npz`` (rows as in residual-cells.csv). Reads the
files of the population folder and ``sync.h5`` only; writes nothing outside its folder.

Usage: PYTHONPATH=src python scripts/main_findings/timescales/residual.py
"""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
from autocorrelation import LAGS, MIN_PAIRS, OUT, ROOT, area, at_lags, sync_path, ts

POP = ROOT / "results" / "main-findings" / "population"
KINDS = ("observed", "predicted", "residual")


def covariance(x: np.ndarray, runs: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Autocovariance of each row of ``x`` within ``runs``, per frame of lag, and the pairs."""
    frames = np.concatenate([np.arange(a, b) for a, b in runs])
    sums, pairs = ts.lagged_products(
        x - x[:, frames].mean(axis=1, keepdims=True), runs, int(np.ceil(LAGS[-1] * fps)) + 1
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums / np.where(pairs >= MIN_PAIRS, pairs, np.nan), pairs


def one(exp_id: str, rois: np.ndarray) -> tuple[pd.DataFrame, dict]:
    z = np.load(POP / f"residuals-{exp_id}.npz")
    if sorted(z["rois"].tolist()) != sorted(rois.tolist()):
        raise ValueError(f"{exp_id}: the cell bodies of the model are not those of cells.csv")
    order = np.array([z["rois"].tolist().index(r) for r in rois.tolist()], dtype=int)
    frames, fps = z["frames"], float(z["fps"])
    with h5py.File(sync_path(exp_id)) as h:
        phase = ts.cycle_phase(h["frame_times"][:].astype(float), h["light_on"][:].astype(bool))
    every = np.ones(frames.size, dtype=bool)
    runs = ts.runs_of_indices(frames)
    x = {
        "observed": z["observed"].T[order].astype(float),
        "predicted": z["predicted"].T[order].astype(float),
    }
    x["residual"] = x["observed"] - x["predicted"]
    cov = {}
    for k in KINDS:
        cov[k], pairs = covariance(ts.subtract_cycle_mean(x[k], phase[frames], every), runs, fps)
    var = cov["observed"][:, :1]
    var = np.where(var > 0, var, np.nan)
    curves = {}
    for k in KINDS:
        own = np.where(cov[k][:, :1] > 0, cov[k][:, :1], np.nan)
        curves[k] = at_lags(cov[k] / own, pairs, fps)
        if k != "observed":
            curves[f"{k}_share"] = at_lags(cov[k] / var, pairs, fps)
    curves["shared_share"] = (
        curves["observed"] + curves["predicted_share"] - curves["residual_share"]
    ) / 2
    rows = pd.DataFrame(
        dict(
            exp_id=exp_id,
            roi=rois,
            variance_explained=1.0 - cov["residual"][:, 0] / var[:, 0],
            seconds=float((runs[:, 1] - runs[:, 0]).sum() / fps),
            longest_stretch_s=float((runs[:, 1] - runs[:, 0]).max() / fps),
            **{f"area_{k}_s": [area(c) for c in v] for k, v in curves.items()},
        )
    )
    return rows, curves


def main() -> None:
    cells = pd.read_csv(OUT / "cells.csv", dtype={"animal": str})
    tables, curves = [], []
    for exp_id, g in cells.groupby("exp_id", sort=False):
        rows, c = one(exp_id, g.roi.to_numpy())
        tables.append(rows.assign(animal=g.animal.to_numpy(), celltype=g.celltype.to_numpy()))
        curves.append(c)
        print(
            f"{exp_id}: {len(rows)} cell bodies, {rows.seconds.iloc[0] / 60:.1f} min in "
            f"stretches of up to {rows.longest_stretch_s.iloc[0]:.0f} s",
            flush=True,
        )
    table = pd.concat(tables, ignore_index=True)
    if not (table[["exp_id", "roi"]].to_numpy() == cells[["exp_id", "roi"]].to_numpy()).all():
        raise ValueError("rows are not in the order of cells.csv")
    table.to_csv(OUT / "residual-cells.csv", index=False)
    np.savez_compressed(
        OUT / "curves-residual.npz",
        lags=LAGS,
        **{k: np.vstack([c[k] for c in curves]).astype(np.float32) for k in curves[0]},
    )
    print(f"{len(table)} cell bodies of {table.animal.nunique()} mice")


if __name__ == "__main__":
    main()
