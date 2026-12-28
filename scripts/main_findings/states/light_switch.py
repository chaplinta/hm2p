"""Mean activity around the switching of the room lights: counted somas, and ROIs labelled artefact as a control. Unit = animal under one fibre."""

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])) + "/"
F = R + "results/main-findings-2026-12-28/"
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
    out = dict(unit=q[4] + " " + r["fibre"], type=AN[q[4]])
    for nm, sel in (("soma", (ty == 0) & k), ("artefact", ty == 2)):
        for sg, X in (("rate", S), ("events", M)):
            X = X[sel].astype(float)
            m = X[:, ~bad].mean(1) if len(X) else np.zeros(0)
            X = X[m > 0] / m[m > 0, None]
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
    return out


if __name__ == "__main__":
    ex = [
        r
        for r in csv.DictReader(open(R + "metadata/experiments.csv", newline=""))
        if r["exclude"] != "1"
    ]
    with ProcessPoolExecutor(3) as p:
        res = list(p.map(one, ex))
    U = sorted({r["unit"] for r in res})
    D = {"t": G.tolist(), "units": []}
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
    json.dump(D, open(F + "data/lightswitch.json", "w"), allow_nan=False)
    from scipy.stats import wilcoxon

    for nm in ("soma", "artefact"):
        for sg in ("rate", "events"):
            for c in ("ratios", "still", "move"):
                v = np.array(
                    [d[f"{nm}_{sg}_{c}"] for d in D["units"] if f"{nm}_{sg}_{c}" in d], float
                )
                v = v[np.isfinite(v).all(1) & (v > 0).all(1)]
                ra = v[:, 0] / v[:, 1]
                print(
                    nm,
                    sg,
                    c,
                    "light/dark median ratio",
                    round(np.median(ra), 2),
                    f"{(ra > 1).sum()}/{len(ra)}",
                    "p",
                    round(wilcoxon(np.log(ra)).pvalue, 4),
                )
