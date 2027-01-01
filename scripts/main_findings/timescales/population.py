"""Autocorrelation of the first three population components (timescales, part B).

population/structure.py (branch feat/population-structure) wrote, for every recording with
three or more counted cell bodies, the first three eigenvectors of the correlation matrix of
the cell bodies in bins of about 1 s (``components-<exp_id>.npz``): ``loadings_total`` for the
rate and ``loadings_residual`` for what the encoding model leaves of it. Here the time course
of each component is formed at the resolution of the frames and its autocorrelation is
computed with the steps of timescales/autocorrelation.py:

  total     the rate of every cell body (mean response over the light cycle subtracted,
            divided by its standard deviation over the good frames) times ``loadings_total``,
            on all good frames
  residual  observed minus held-out predicted rate (timescales/residual.py), standardised in
            the same way, times ``loadings_residual``, on the frames of the model

The loadings come from ranks in 1 s bins and are applied here to rates per frame, so a
component is a weighted sum of the cells with the weights of task 5, not the principal
component of the frame-by-frame rates. For the residual, task 5 took its loadings from the
ranks of the rate with the ranks of the prediction regressed out, because the ranks of rate
minus prediction give a spurious correlation between cells. Here those loadings weight the
difference of the rates itself: an autocovariance is a mean of products of one series with
itself, and no ranks enter it. The time courses that task 5 stored (``course_*``) are not
used: their 1 s bins are not contiguous in time, and the autocorrelation here is computed
from frames within unbroken stretches only. The cell bodies are matched by ROI index, and
the script stops if those of a component file are not those of cells.csv.

Outputs in results/main-findings/timescales: ``population-components.csv`` (one row per
recording, kind and component: share of the variance of the binned series that the component
holds, the two fits, the autocorrelation summed over lags of 1.5 to 10 s) and
``curves-population.npz`` (``curves``, rows as in the table). Reads the population folder and
``sync.h5`` only; writes nothing outside its folder.

Usage: PYTHONPATH=src python scripts/main_findings/timescales/population.py
"""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
from autocorrelation import LAGS, OUT, area, at_lags, centred, curves, fits, sync_path, ts
from residual import POP, covariance


def standardised(x: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Each row minus its mean and over its standard deviation, both over ``frames``."""
    mean = x[:, frames].mean(axis=1, keepdims=True)
    sd = x[:, frames].std(axis=1, keepdims=True)
    return (x - mean) / np.where(sd > 0, sd, np.inf)


def one(exp_id: str, cell_rois: np.ndarray) -> tuple[list[dict], np.ndarray]:
    c = np.load(POP / f"components-{exp_id}.npz")
    rois = c["rois"]
    if sorted(rois.tolist()) != sorted(cell_rois.tolist()):
        raise ValueError(f"{exp_id}: the cell bodies of the components are not those of cells.csv")
    with h5py.File(sync_path(exp_id)) as h:
        spikes = h["spikes"][:][rois].astype(float)
        bad = h["bad_frames"][:].astype(bool)
        t = h["frame_times"][:].astype(float)
        light = h["light_on"][:].astype(bool)
        fps = float(h.attrs["fps_imaging"])
    good, phase, x = centred(spikes, bad, t, light)
    total = curves(c["loadings_total"].T @ standardised(x, good), ts.runs_of(good), fps)

    z = np.load(POP / f"residuals-{exp_id}.npz")
    order = np.array([z["rois"].tolist().index(r) for r in rois.tolist()], dtype=int)
    frames = z["frames"]
    every = np.ones(frames.size, dtype=bool)
    left = (z["observed"] - z["predicted"]).T[order].astype(float)
    left = standardised(ts.subtract_cycle_mean(left, phase[frames], every), every)
    cov, pairs = covariance(c["loadings_residual"].T @ left, ts.runs_of_indices(frames), fps)
    residual = at_lags(cov / np.where(cov[:, :1] > 0, cov[:, :1], np.nan), pairs, fps)

    rows, out = [], []
    for kind, cur in (("total", total), ("residual", residual)):
        eig = c[f"eigenvalues_{kind}"]
        for k in range(3):
            rows.append(
                dict(
                    exp_id=exp_id,
                    kind=kind,
                    component=k + 1,
                    n_cells=int(rois.size),
                    variance_share=float(eig[k] / eig.sum()),
                    **fits(cur[k], ""),
                    area_s=area(cur[k]),
                )
            )
            out.append(cur[k])
    return rows, np.array(out)


def main() -> None:
    cells = pd.read_csv(OUT / "cells.csv", dtype={"animal": str})
    rows, cur = [], []
    for exp_id, g in cells.groupby("exp_id", sort=False):
        if not (POP / f"components-{exp_id}.npz").exists():
            print(f"{exp_id}: no components ({len(g)} cell bodies)", flush=True)
            continue
        r, c = one(exp_id, g.roi.to_numpy())
        for row in r:
            row.update(animal=g.animal.iloc[0], celltype=g.celltype.iloc[0])
        rows += r
        cur.append(c)
        print(
            f"{exp_id}: {len(g)} cell bodies, first component tau "
            f"{r[0]['tau_s']:.2f} s (rate), {r[3]['tau_s']:.2f} s (residual)",
            flush=True,
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "population-components.csv", index=False)
    np.savez_compressed(
        OUT / "curves-population.npz", lags=LAGS, curves=np.vstack(cur).astype(np.float32)
    )
    print(f"{table.exp_id.nunique()} recordings of {table.animal.nunique()} mice")


if __name__ == "__main__":
    main()
