"""Activity with the room lights on and off and with movement.

Counted somas, and as a control the rejected ROIs of the group "control" (roi_groups.py: not
cell-like, with at least one calcium event). The keys of the control keep the name "artefact".

Per unit (animal under one fibre): mean activity around the switching of the lights. Per ROI:
mean activity with the lights on and off (over all frames, and over the frames still and the
frames moving), and while still and while moving (on the spot or travelling), written to
states/light-move-cells.csv. Each ROI is divided by its own mean over the
usable frames. The contrasts are tested at the level of the ROI: mean over ROIs in one condition
divided by the mean in the other, with a bootstrap that resamples mice and then ROIs within each
mouse (cell_level.py; Saravanan et al. 2020, Neurons, Behavior, Data analysis, and Theory 3(5),
PMID 33644783, preprint doi:10.1101/819334). The values per unit are kept for the charts and for
the paired comparison of somas with control ROIs.
"""

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import ratio_test  # noqa: E402
from roi_groups import read_groups  # noqa: E402

MIN_FRAMES = 300  # about 30 s in a condition before a mean is reported

R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])) + "/"
F = R + "results/main-findings/"
G = np.round(np.arange(-20, 40.01, 0.5), 2)
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(R + "metadata/animals.csv", newline=""))
}


def one(r):
    e = r["exp_id"]
    q = e.split("_")
    with h5py.File(F + f"sync/sub-{q[4]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}/sync.h5") as h:
        t, li, bad, ty, k, st = (
            h["frame_times"][:],
            h["light_on"][:].astype(bool),
            h["bad_frames"][:].astype(bool),
            h["roi_types"][:],
            h["roi_keep"][:].astype(bool),
            h["move_state"][:],
        )
        S = h["spikes"][:]
        M = h["transient_masks"][:]
        group = read_groups(h)
    out = dict(unit=q[4] + " " + r["fibre"], type=AN[q[4]])
    rows = []
    still, moving = (st == 0) & ~bad, np.isin(st, (1, 2)) & ~bad
    conditions = dict(
        light=li & ~bad,
        dark=~li & ~bad,
        still=still,
        move=moving,
        light_still=li & still,
        dark_still=~li & still,
        light_move=li & moving,
        dark_move=~li & moving,
    )
    for nm, sel in (("soma", (ty == 0) & k), ("artefact", group == "control")):
        for sg, X in (("rate", S), ("events", M)):
            X = X[sel].astype(float)
            m = X[:, ~bad].mean(1) if len(X) else np.zeros(0)
            X = X[m > 0] / m[m > 0, None]
            means = {
                c: X[:, f].mean(1) if f.sum() > MIN_FRAMES else np.full(len(X), np.nan)
                for c, f in conditions.items()
            }
            rows += [
                dict(
                    exp_id=e,
                    unit=out["unit"],
                    animal=q[4],
                    type=out["type"],
                    kind=nm,
                    signal=sg,
                    roi=int(i),
                    **{c: float(v[j]) for c, v in means.items()},
                )
                for j, i in enumerate(np.flatnonzero(sel)[m > 0])
            ]
            if len(X) < 3:
                continue
            pop = X.mean(0)
            pop[bad] = np.nan
            sw = np.flatnonzero(np.diff(li.astype(int))) + 1
            for d, w in (("off", sw[~li[sw]]), ("on", sw[li[sw]])):
                seg = []
                for i in w:
                    x = t - t[i]
                    a = np.searchsorted(x, -20.3)
                    b = np.searchsorted(x, 40.3)
                    if a <= 0 or b >= len(t):
                        continue
                    g = np.digitize(x[a:b], G - 0.25) - 1
                    o = (g >= 0) & (g < len(G)) & np.isfinite(pop[a:b])
                    c = np.bincount(g[o], minlength=len(G))
                    seg.append(
                        np.where(
                            c > 0,
                            np.bincount(g[o], weights=pop[a:b][o], minlength=len(G))
                            / np.maximum(c, 1),
                            np.nan,
                        )
                    )
                if len(seg) >= 5:
                    out[f"{nm}_{sg}_{d}"] = np.nanmean(seg, axis=0)
            L, D = X[:, li & ~bad].mean(1), X[:, ~li & ~bad].mean(1)
            out[f"{nm}_{sg}_ratio"] = (
                float(np.median(L) / np.median(D)) if np.median(D) > 0 else None
            )
            out[f"{nm}_{sg}_ratios"] = [float(np.mean(L)), float(np.mean(D))]
            still = [
                X[:, (st == 0) & ~bad & l].mean() if ((st == 0) & ~bad & l).sum() > 300 else np.nan
                for l in (li, ~li)
            ]
            mov = [
                X[:, np.isin(st, (1, 2)) & ~bad & l].mean()
                if (np.isin(st, (1, 2)) & ~bad & l).sum() > 300
                else np.nan
                for l in (li, ~li)
            ]
            out[f"{nm}_{sg}_still"] = still
            out[f"{nm}_{sg}_move"] = mov
    return out, rows


if __name__ == "__main__":
    ex = [
        r
        for r in csv.DictReader(open(R + "metadata/experiments.csv", newline=""))
        if r["exclude"] != "1"
    ]
    with ProcessPoolExecutor(3) as p:
        both = list(p.map(one, ex))
    res = [o for o, _ in both]
    cells = pd.DataFrame([row for _, rows in both for row in rows])
    cells.to_csv(F + "states/light-move-cells.csv", index=False)
    U = sorted({r["unit"] for r in res})
    D = {"t": G.tolist(), "units": [], "cells": {}}
    for u in U:
        rs = [r for r in res if r["unit"] == u]
        d = dict(unit=u, type=rs[0]["type"])
        for k in {k for r in rs for k in r if k.startswith(("soma", "artefact"))}:
            v = np.nanmean(
                np.array([np.array(r[k], float) for r in rs if k in r and r[k] is not None]),
                axis=0,
            )
            d[k] = [None if not np.isfinite(x) else round(float(x), 3) for x in np.atleast_1d(v)]
        D["units"].append(d)
    for nm in ("soma", "artefact"):
        for sg in ("rate", "events"):
            x = cells[(cells.kind == nm) & (cells.signal == sg)]
            for name, a, b in (
                ("light", "light", "dark"),
                ("move", "move", "still"),
                ("light_still", "light_still", "dark_still"),
                ("light_move", "light_move", "dark_move"),
            ):
                t = ratio_test(x[a], x[b], x.animal)
                D["cells"][f"{nm}_{sg}_{name}"] = t
                print(
                    nm,
                    sg,
                    name,
                    f"ratio of means {t['est']:.2f} ({t['lo']:.2f} to {t['hi']:.2f})",
                    f"p {t['p']:.4f}",
                    f"{t['n_cells']} ROIs, {t['n_mice']} mice",
                )
    json.dump(D, open(F + "data/lightswitch.json", "w"), allow_nan=False)
