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
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roi_groups import read_groups  # noqa: E402

R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])) + "/"
F = R + "results/main-findings/"
MIN_FRAMES = 300
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(R + "metadata/imaging/animals.csv", newline=""))
}
rows = []
for r in csv.DictReader(open(R + "metadata/imaging/experiments.csv", newline="")):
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
        group = read_groups(h)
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
            group=group,
        )
    )
    for name, x in (("raw", raw), ("neuropil", neuropil)):
        level = x[:, good].mean(1) - dark_level
        d[f"{name}_level"] = level
        d[f"{name}_step"] = (x[:, on].mean(1) - x[:, off].mean(1)) / np.where(
            level > 0, level, np.nan
        )
    rows.append(d[(d.kind != "") & (d.group != "same_cell")])  # one ROI per cell
out = pd.concat(rows, ignore_index=True)
out.to_csv(F + "robust/raw-step.csv", index=False)
print(out.groupby(["celltype", "kind"])[["raw_step", "neuropil_step"]].median().round(4))
