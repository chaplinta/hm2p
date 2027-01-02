"""Light against dark with event counts matched, scored per held-out event so that cells can be pooled.

The split-half version (light_dark_matched.py) leaves about 4 events per map, too few to say anything. Here every
detected event (V&H onset) of a counted ROI while travelling is predicted from a map built from other events of the
same cell: how much more likely is the event's maze square (or head-direction bin) under that map than under where the
mouse simply spent its time? Score in bits per event; 0 = the map knows nothing.
  within: map from the same condition's events in OTHER light cycles (leave one cycle out).
  across: map from the same number of events of the other condition.
Matching: per cell the richer condition is thinned at random to the other's event count (20 draws). Maps are shrunk
towards "no tuning" (kappa = 0.5 pseudo-events per bin). Null: event trains shifted in time (10 shifts >= 30 s).
Unit = animal under one fibre; exact Wilcoxon over units. Exploratory.
"""

import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roi_groups import read_groups  # noqa: E402

M = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
OUT = M / "results/main-findings/tuning"
SYNC = M / "results/main-findings/sync"
K, KAPPA, NNULL = 20, 0.5, 10
rng = np.random.default_rng(7)
exps = pd.read_csv(M / "metadata/imaging/experiments.csv")
exps = exps[exps.exclude != 1]
rows = []


def rho(train_bins, occ, nb):
    n = len(train_bins)
    r = (np.bincount(train_bins, minlength=nb) + KAPPA) / (n * occ / occ.sum() + KAPPA)
    r[occ == 0] = 1.0
    return r


def score(eb, ec, el, occ_cyc, cyc_light, nb, match):
    out = np.zeros(
        8
    )  # sums then counts: within L, within D, across (L events from D map), across (D events from L map)
    iL, iD = np.flatnonzero(el), np.flatnonzero(~el)
    n = min(len(iL), len(iD))
    if n < 4:
        return None
    occ = {True: occ_cyc[cyc_light].sum(0), False: occ_cyc[~cyc_light].sum(0)}
    for _ in range(K if match else 1):
        cL, cD = (
            (rng.choice(iL, n, replace=False), rng.choice(iD, n, replace=False))
            if match
            else (iL, iD)
        )
        for X, mine, other, kw, kc in ((True, cL, cD, 0, 2), (False, cD, cL, 1, 3)):
            for c in np.unique(ec[mine]):
                test = mine[ec[mine] == c]
                tr = mine[ec[mine] != c]
                nw = len(tr)
                if nw < 3:
                    continue
                ot = occ_cyc[c]
                rw = rho(eb[tr], occ[X] - ot, nb)
                out[kw] += np.log2(rw[eb[test]] / ((rw * ot).sum() / ot.sum())).sum()
                out[kw + 4] += len(test)
                rc = rho(eb[rng.choice(other, min(nw, len(other)), replace=False)], occ[not X], nb)
                out[kc] += np.log2(rc[eb[test]] / ((rc * ot).sum() / ot.sum())).sum()
                out[kc + 4] += len(test)
    return out


for _, e in exps.iterrows():
    q = e.exp_id.split("_")
    with h5py.File(SYNC / f"sub-{q[-1]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "sync.h5") as h:
        typ = h["roi_types"][:]
        sel = np.flatnonzero(np.isin(read_groups(h), ("soma", "dendrite")))
        t = h["frame_times"][:]
        hd, xm, ym, st, bad, light = (
            h[k][:] for k in ("hd_deg", "x_maze", "y_maze", "move_state", "bad_frames", "light_on")
        )
        tr = h["transients/roi"][:], h["transients/onset_frame"][:]
    fps = 1 / np.median(np.diff(t))
    n = len(t)
    light = light.astype(bool)
    T = ~bad.astype(bool) & np.isfinite(hd) & np.isfinite(xm) & np.isfinite(ym) & (st == 2)
    cyc = np.cumsum(np.r_[0, np.abs(np.diff(light.astype(np.int8)))])
    ncyc = cyc.max() + 1
    cyc_light = np.array([light[cyc == c][0] for c in range(ncyc)])
    B = {
        "square": (
            np.clip(np.floor(np.nan_to_num(xm)).astype(int), 0, 9) * 10
            + np.clip(np.floor(np.nan_to_num(ym)).astype(int), 0, 9),
            100,
        ),
        "hd": (np.clip((np.nan_to_num(hd) % 360 // 30).astype(int), 0, 11), 12),
    }
    OC = {
        k: np.stack([np.bincount(b[T & (cyc == c)], minlength=nb) for c in range(ncyc)]).astype(
            float
        )
        for k, (b, nb) in B.items()
    }
    for j, i in enumerate(sel):
        on = np.unique(tr[1][tr[0] == i].astype(int))
        on = on[(on >= 0) & (on < n)]
        for kind, (b, nb) in B.items():
            a = on[T[on]]
            r = dict(
                exp_id=e.exp_id,
                unit=f"{q[-1]}-{e.fibre}",
                fibre=e.fibre,
                roi=int(i),
                type="soma" if typ[i] == 0 else "dend",
                kind=kind,
                ev_light=int(light[a].sum()),
                ev_dark=int((~light[a]).sum()),
            )
            for lab, match in (("m", True), ("u", False)):
                s = score(b[a], cyc[a], light[a], OC[kind], cyc_light, nb, match)
                if s is not None:
                    r.update(
                        {
                            f"{lab}_{nm}": v
                            for nm, v in zip(
                                ("sWL", "sWD", "sCL", "sCD", "nWL", "nWD", "nCL", "nCD"), s
                            )
                        }
                    )
            nul = np.zeros(8)
            for sft in rng.integers(int(30 * fps), n - int(30 * fps), NNULL):
                a2 = (on + sft) % n
                a2 = a2[T[a2]]
                s = score(b[a2], cyc[a2], light[a2], OC[kind], cyc_light, nb, True)
                if s is not None:
                    nul += s
            r.update(
                {
                    f"null_{nm}": v
                    for nm, v in zip(("sWL", "sWD", "sCL", "sCD", "nWL", "nWD", "nCL", "nCD"), nul)
                }
            )
            rows.append(r)
    print(e.exp_id, "done", flush=True)
pd.DataFrame(rows).to_csv(OUT / "light-dark-events.csv", index=False)
