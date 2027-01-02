"""Deconvolved traces for every ROI of every recording.

dF/F0 (after the FISSA correction) is deconvolved with a non-negative first-order decay model
(hm2p.calcium.deconv; Friedrich et al. 2017, "Fast online deconvolution of calcium imaging
data", PLoS Computational Biology 13(3): e1005423, doi:10.1371/journal.pcbi.1005423). No
sparsity penalty, as in Suite2p, whose own deconvolution is switched off in this pipeline.

One decay time constant is used for all ROIs: TAU_S, the median over the counted cell bodies of
the recordings in use of the decay measured from their calcium events (roi_qc/decay_tau_s).
Frames without a dF/F0 value are set to zero before the fit and to NaN after it.

Output: results/main-findings/deconv/{exp_id}.npy, float32, ROIs x frames, in the row order of
sync.h5. Local; nothing is written to the synchronised files.
"""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from hm2p.calcium.deconv import decay_factor, deconvolve_ar1

R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])) + "/"
F = R + "results/main-findings/"
TAU_S = 0.4  # set from median_tau() of the recordings in use on 2026-12-30


def path_of(exp_id):
    q = exp_id.split("_")
    return F + f"sync/sub-{q[4]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}/sync.h5"


def median_tau(rows):
    """Median decay time constant of the counted cell bodies of the recordings in use."""
    taus = []
    for r in rows:
        if r["exclude"] == "1":
            continue
        with h5py.File(path_of(r["exp_id"])) as h:
            cell = (h["roi_types"][:] == 0) & h["roi_keep"][:].astype(bool)
            taus.append(h["roi_qc/decay_tau_s"][:][cell])
    taus = np.concatenate(taus)
    return float(np.median(taus[np.isfinite(taus)]))


def one(exp_id):
    with h5py.File(path_of(exp_id)) as h:
        dff = h["dff"][:].astype(float)
        g = decay_factor(TAU_S, float(h.attrs["fps_imaging"]))
    missing = ~np.isfinite(dff)
    out = np.stack([deconvolve_ar1(row, g)[1] for row in np.where(missing, 0.0, dff)])
    out[missing] = np.nan
    np.save(F + f"deconv/{exp_id}.npy", out.astype(np.float32))
    return exp_id, out.shape, int(missing.sum()), float(np.nanmean(out > 0))


if __name__ == "__main__":
    rows = list(csv.DictReader(open(R + "metadata/imaging/experiments.csv", newline="")))
    print("median decay time constant of counted cell bodies:", round(median_tau(rows), 3), "s")
    print("used:", TAU_S, "s")
    os.makedirs(F + "deconv", exist_ok=True)
    with ProcessPoolExecutor(2) as p:
        for e, shape, n_missing, share in p.map(one, [r["exp_id"] for r in rows]):
            print(
                e,
                shape,
                "frames without dF/F0:",
                n_missing,
                "share of frames above zero:",
                round(share, 3),
            )
