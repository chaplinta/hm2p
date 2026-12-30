"""Collect the remaining tables for the page.

Shares of tuned ROIs per unit, activity by movement state, junction traces, overview counts.

Somas against control ROIs is a paired Wilcoxon test over units (animal under one fibre). Results
in which a cell is its own control (light against dark, one movement state against another,
activity against what the movement state gives, share of cells against chance) are tested over
cells with a bootstrap that resamples mice and then cells within each mouse (cell_level.py;
Saravanan et al. 2020, Neurons, Behavior, Data analysis, and Theory 3(5), PMID 33644783,
preprint doi:10.1101/819334).
"""

import collections
import json
import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cell_level import (  # noqa: E402
    animal_of,
    cell_test,
    mean_difference_test,
    ratio_test,
    share_test,
)

warnings.filterwarnings("ignore")
R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[2])) + "/"
F = R + "results/main-findings/"
o = {}


def bh(p, q=0.05):
    p = np.sort(p[np.isfinite(p)])
    k = np.flatnonzero(p <= q * np.arange(1, len(p) + 1) / len(p))
    return int(k[-1] + 1) if len(k) else 0


t = pd.read_csv(F + "tuning/pvalues.csv")
t = t[t.rate > 0]
o["n_group"] = t.groupby("group").size().to_dict()
# the control is the rejected ROIs of the group "control" (roi_groups.py); the other rejected
# ROIs are left out
t = t[t.group.isin(["soma", "dendrite", "control"])]
t["kind"] = t.group.replace({"control": "artefact"})
t["unit"] = t.unit.str.replace("-", " ")
n = t[t.kind == "soma"].groupby("unit").size()
U = n[n >= 5].index
ty = t.groupby("unit").celltype.first()
sh = {}
for s in ("events", "spikes", "dff"):
    for v in ("hd", "place"):
        for c in ("all", "light", "dark"):
            k = f"{s}_{v}_{c}"
            a = (
                t[t[k].notna()]
                .assign(p=lambda x: x[k] < 0.05)
                .groupby(["unit", "kind"])
                .p.mean()
                .unstack()
                .reindex(U)
            )
            g = t[t[k].notna()].assign(p=lambda x: x[k] < 0.05).groupby("kind").p.mean()
            S = t[t.kind == "soma"][k].to_numpy(float)
            sh[k] = dict(
                units=[
                    dict(
                        unit=u,
                        type=ty[u],
                        n=int(n[u]),
                        soma=round(float(a.soma[u]), 4),
                        control=round(float(a.artefact[u]), 4),
                        dend=None
                        if not np.isfinite(a.dendrite[u])
                        else round(float(a.dendrite[u]), 4),
                    )
                    for u in U
                ],
                soma=float(g.soma),
                control=float(g.artefact),
                dend=float(g.dendrite),
                higher=int((a.soma > a.artefact).sum()),
                p=float(wilcoxon(a.soma, a.artefact).pvalue),
                bh=bh(S),
                n=int(np.isfinite(S).sum()),
            )
o["shares"] = sh
o["n_kind"] = t.groupby("kind").size().to_dict()
for s in ("events", "spikes"):
    for v in ("hd", "place"):
        A = sh[f"{s}_{v}_light"]["units"]
        B = sh[f"{s}_{v}_dark"]["units"]
        x = np.array([p["soma"] for p in A])
        y = np.array([p["soma"] for p in B])
        # share of cell bodies tuned with the lights on minus off, over cells tested in both
        c = t[(t.kind == "soma") & t[f"{s}_{v}_light"].notna() & t[f"{s}_{v}_dark"].notna()]
        a, b = c[f"{s}_{v}_light"] < 0.05, c[f"{s}_{v}_dark"] < 0.05
        o[f"ld_share_{s}_{v}"] = dict(
            light=float(a.mean()),
            dark=float(b.mean()),
            higher_light=int((x > y).sum()),
            n_units=len(x),
            **mean_difference_test(a, b, animal_of(c.unit)),
        )
        print(s, v, o[f"ld_share_{s}_{v}"])
st = pd.read_csv(F + "states/cells.csv")
st["unit"] = st.unit.str.replace("-", " ")
out = {}
for kd in ("soma", "dend"):
    x = st[(st.kind == kd)].copy()
    x = x[x.spk_mean_hz > 0]
    for sg, m in (("spk", "spk_mean_hz"), ("evt", None)):
        x[m or "em"] = x[m] if m else (x.evt_light * 0 + x.evt_frac)
        base = x[m] if m else x.evt_frac
        for q in ("still", "spot", "travel"):
            for l in ("all", "light", "dark"):
                x[f"r_{sg}_{q}_{l}"] = x[f"{sg}_{q}_{l}"] / base.where(base > 0)
    nn = x.groupby("unit").size()
    UU = nn[nn >= 5].index
    cols = [q for q in x if q.startswith("r_")]
    md = x.groupby("unit")[cols].median().reindex(UU)
    rows = [
        dict(
            unit=u,
            type=x[x.unit == u].celltype.iloc[0],
            n=int(nn[u]),
            **{
                q[2:]: (None if not np.isfinite(md.loc[u, q]) else round(float(md.loc[u, q]), 3))
                for q in cols
            },
        )
        for u in UU
    ]
    mouse = animal_of(x.unit)
    tests = {
        sg: {
            f"{a}_{b}": ratio_test(x[f"r_{sg}_{a}_all"], x[f"r_{sg}_{b}_all"], mouse)
            for a, b in (("travel", "still"), ("spot", "still"), ("travel", "spot"))
        }
        for sg in ("spk", "evt")
    }
    out[kd] = dict(
        units=rows,
        n=len(x),
        tests=tests,
        up=float(((x.p_travel_still < 0.025) & (x.idx_travel_still > 0)).mean()),
        down=float(((x.p_travel_still < 0.025) & (x.idx_travel_still < 0)).mean()),
        up05=float(((x.p_travel_still < 0.05) & (x.idx_travel_still > 0)).mean()),
        down05=float(((x.p_travel_still < 0.05) & (x.idx_travel_still < 0)).mean()),
    )
    print(
        kd,
        {
            q: (round(v, 4) if isinstance(v, float) else v)
            for q, v in out[kd].items()
            if q not in ("units", "tests")
        },
    )
    for sg, d in tests.items():
        for q, r in d.items():
            print(
                f"  {sg} {q}: ratio of means {r['est']:.2f} ({r['lo']:.2f} to "
                f"{r['hi']:.2f}), p {r['p']:.4f}, {r['n_cells']} ROIs, {r['n_mice']} mice"
            )
o["states"] = out
d = pickle.load(open(F + "passes/traces.pkl", "rb"))
T, RR = np.asarray(d["tgrid"]), d["recordings"]
use = [r for r in RR.values() if not r["exclude"] and r.get("n_soma_used", 0) >= 3]
print(list(use[0]["events"]), list(use[0]["events"]["junction_in"]))
ev = {}
for e in (
    "junction_in",
    "corridor_in",
    "deadend_in",
    "junction_out",
    "junction_in/left",
    "junction_in/right",
    "junction_out/left",
    "junction_out/right",
):
    acc = collections.defaultdict(list)
    N = 0
    for r in use:
        q = r["events"].get(e)
        if q and q["n"] >= 10:
            acc[r["animal"] + " " + r["fibre"]].append(q)
            N += q["n"]
    if acc:
        keys = [
            k
            for k in next(iter(acc.values()))[0]
            if isinstance(next(iter(acc.values()))[0][k], np.ndarray)
        ]
        ev[e] = dict(
            n=int(N),
            units=len(acc),
            **{
                k: [
                    None if not np.isfinite(v) else round(float(v), 3)
                    for v in np.nanmedian(
                        [np.nanmean([q[k] for q in v], axis=0) for v in acc.values()], axis=0
                    )
                ]
                for k in keys
            },
        )
# activity in the half second after the crossing against what the movement state alone gives
cw = pd.read_csv(F + "passes/cell-windows.csv")
cw = cw[(cw.exclude == 0) & (cw.window == "0 to 0.5 s") & (cw.n >= 10)]
pt = {}
for e in ("junction_in", "junction_out", "corridor_in", "deadend_in"):
    q = cw[cw.event == e]
    pt[e] = cell_test(q.act - q.pred, q.animal.astype(str))
    print(e, {k: round(v, 4) for k, v in pt[e].items()})
o["passes"] = dict(t=T.tolist(), ev=ev, tests=pt)
print({k: (v["n"], v["units"], [q for q in v if q not in ("n", "units")]) for k, v in ev.items()})
c = pd.read_csv(F + "passes/cells.csv")
c = c[c.exclude == 0]
c["unit"] = c.animal.astype(str) + " " + c.fibre
arm = {}
for k in ("early", "approach", "inside", "after"):
    p = c["p_" + k]
    g = c[p.notna()].assign(s=lambda x: x["p_" + k] < 0.05).groupby("unit").s.agg(["mean", "size"])
    g = g[g["size"] >= 5]["mean"]
    ok = p.notna()
    arm[k] = dict(
        share=float((p.dropna() < 0.05).mean()),
        n=int(p.notna().sum()),
        units=[round(float(v), 3) for v in g],
        above=int((g > 0.05).sum()),
        test=share_test(p[ok] < 0.05, c.animal[ok].astype(str), 0.05),
    )
o["arm"] = arm
print(arm)
J = json.load(open(F + "data/cells.json"))["recs"]
o["overview"] = dict(recs=[{k: v for k, v in r.items() if k != "path"} for r in J])
json.dump(o, open(F + "data/extra.json", "w"), allow_nan=False)
