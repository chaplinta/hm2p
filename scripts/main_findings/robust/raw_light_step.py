"""Per ROI: step of the raw fluorescence between lights on and off while the mouse is still.

For each counted cell body, counted dendrite and ROI labelled artefact, and for the neuropil
around it (Suite2p's surround trace), the mean of the raw trace with the lights on minus off, as a
share of its mean above the dark level of the detector. Still frames only, so that movement does
not enter. No neuropil correction, no baseline, no event detection: a step here is a change of the
light collected, whatever its origin (activity of labelled processes, or room light reaching the
detector). Output: results/main-findings/robust/raw-step.csv. Local.
"""

import csv
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from hm2p.calcium.qc import flag_roi_qc

R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])) + "/"
F = R + "results/main-findings/"
MIN_FRAMES = 300
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(R + "metadata/animals.csv", newline=""))
}
rows = []
for r in csv.DictReader(open(R + "metadata/experiments.csv", newline="")):
    if r["exclude"] == "1":
        continue
    e = r["exp_id"]
    q = e.split("_")
    with h5py.File(F + f"sync/sub-{q[4]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}/sync.h5") as h:
        ty, keep = h["roi_types"][:], h["roi_keep"][:].astype(bool)
        light = h["light_on"][:].astype(bool)
        good = ~h["bad_frames"][:].astype(bool)
        still = (h["move_state"][:] == 0) & good
        dark_level = float(h.attrs["dark_level"])
        raw, neuropil = h["F_raw"][:].astype(float), h["Fneu_raw"][:].astype(float)
        qc = {
            "roi_qc/" + k: h["roi_qc/" + k][:]
            for k in (
                "snr_event",
                "decay_tau_s",
                "fneu_dff_corr",
                "bleach_slope",
                "active_fraction",
            )
        }
    kind = np.where(
        (ty == 0) & keep,
        "soma",
        np.where((ty == 1) & keep, "dendrite", np.where(ty == 2, "artefact", "")),
    )
    on, off = light & still, ~light & still
    if min(on.sum(), off.sum()) <= MIN_FRAMES:
        continue
    d = pd.DataFrame(
        dict(
            exp_id=e,
            unit=f"{q[4]}-{r['fibre']}",
            animal=q[4],
            celltype=AN[q[4]],
            fibre=r["fibre"],
            kind=kind,
            roi=np.arange(len(ty)),
            active=~flag_roi_qc(qc, bleach_max_loss=-np.inf),
        )
    )
    for name, x in (("raw", raw), ("neuropil", neuropil)):
        level = x[:, good].mean(1) - dark_level
        d[f"{name}_level"] = level
        d[f"{name}_step"] = (x[:, on].mean(1) - x[:, off].mean(1)) / np.where(
            level > 0, level, np.nan
        )
    rows.append(d[d.kind != ""])
out = pd.concat(rows, ignore_index=True)
out.to_csv(F + "robust/raw-step.csv", index=False)
print(out.groupby(["celltype", "kind"])[["raw_step", "neuropil_step"]].median().round(4))
