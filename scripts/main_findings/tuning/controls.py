"""Share of ROIs passing the stage 6 tests: counted somas, counted dendrites, ROIs labelled artefact.

``kind`` is the label of the classifier. ``group`` is the group of roi_groups.py: rejected ROIs
with cell-like calcium events or with no event at all are not part of the control.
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
from stage_paths import stage_root  # noqa: E402

R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])) + "/"
rows = []
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(R + "metadata/animals.csv", newline=""))
}
for r in csv.DictReader(open(R + "metadata/experiments.csv", newline="")):
    if r["exclude"] == "1":
        continue
    q = r["exp_id"].split("_")
    rel = f"sub-{q[4]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}"
    with h5py.File(R + f"results/main-findings/sync/{rel}/sync.h5") as s:
        group = read_groups(s)
    with h5py.File(stage_root() / "analysis" / rel / "analysis.h5") as h:
        t, k = h["roi_types"][:], h["roi_keep"][:].astype(bool)
        assert len(t) == len(group)
        d = dict(
            exp=r["exp_id"],
            unit=q[4] + "-" + r["fibre"],
            celltype=AN[q[4]],
            fibre=r["fibre"],
            roi=np.arange(len(t)),
            kind=np.where(
                (t == 0) & k,
                "soma",
                np.where((t == 1) & k, "dendrite", np.where(t == 2, "artefact", "left out")),
            ),
            group=np.where(group == "", "left out", group),
        )
        for s in ("spikes", "events", "dff"):
            for v in ("hd", "place"):
                for c in ("all", "light", "dark"):
                    d[f"{s}_{v}_{c}"] = h[f"{s}/{v}/{c}/p_value"][:]
        d["mvl"] = h["spikes/hd/all/mvl"][:]
        d["info"] = h["spikes/place/all/spatial_info"][:]
        d["rate"] = np.nanmean(h["spikes/hd/all/tuning_curves"][:], axis=1)
    rows.append(pd.DataFrame(d))
t = pd.concat(rows)
t.to_csv(R + "results/main-findings/tuning/pvalues.csv", index=False)
live = t[(t.rate > 0)]
print(live.groupby("kind").size().to_dict())
print(live.groupby("group").size().to_dict())
live = live.assign(kind=live.group.replace({"control": "artefact"}))  # the control alone below
cols = [c for c in t.columns if c.split("_")[0] in ("spikes", "events", "dff")]
print(
    (live.groupby("kind")[cols].agg(lambda x: 100 * (x.dropna() < 0.05).mean()))
    .round(1)
    .T.to_string()
)
# paired over units: soma share against artefact share in the same unit
from scipy.stats import wilcoxon

n = live[live.kind == "soma"].groupby("unit").size()
u = n[n >= 5].index
for c in ("spikes_hd_all", "spikes_place_all", "events_hd_all", "events_place_all"):
    a = (
        live[live.unit.isin(u) & live[c].notna()]
        .assign(p=lambda x: x[c] < 0.05)
        .groupby(["unit", "kind"])
        .p.mean()
        .unstack()
    )
    print(
        c,
        "median over units",
        a[["soma", "dendrite", "artefact"]].median().round(3).to_dict(),
        "soma>artefact",
        int((a.soma > a.artefact).sum()),
        "/",
        len(a),
        "p",
        round(wilcoxon(a.soma, a.artefact).pvalue, 4),
    )
