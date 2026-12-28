"""Collect the remaining tables for the page: shares of tuned ROIs per unit, activity by movement state, junction traces, overview counts."""

import collections
import json
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[2])) + "/"
F = R + "results/main-findings-2026-12-28/"
o = {}


def bh(p, q=0.05):
    p = np.sort(p[np.isfinite(p)])
    k = np.flatnonzero(p <= q * np.arange(1, len(p) + 1) / len(p))
    return int(k[-1] + 1) if len(k) else 0


t = pd.read_csv(F + "tuning/pvalues.csv")
t = t[t.rate > 0]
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
        o[f"ld_share_{s}_{v}"] = dict(
            light=float(np.median(x)),
            dark=float(np.median(y)),
            higher_light=int((x > y).sum()),
            p=float(wilcoxon(x, y).pvalue),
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
    w = lambda a, b: float(wilcoxon(md[a], md[b]).pvalue)  # noqa: E731
    out[kd] = dict(
        units=rows,
        n=len(x),
        p_ts=w("r_spk_travel_all", "r_spk_still_all"),
        p_ps=w("r_spk_spot_all", "r_spk_still_all"),
        p_tp=w("r_spk_travel_all", "r_spk_spot_all"),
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
            if q != "units"
        },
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
o["passes"] = dict(t=T.tolist(), ev=ev)
print({k: (v["n"], v["units"], [q for q in v if q not in ("n", "units")]) for k, v in ev.items()})
c = pd.read_csv(F + "passes/cells.csv")
c = c[c.exclude == 0]
c["unit"] = c.animal.astype(str) + " " + c.fibre
arm = {}
for k in ("early", "approach", "inside", "after"):
    p = c["p_" + k]
    g = c[p.notna()].assign(s=lambda x: x["p_" + k] < 0.05).groupby("unit").s.agg(["mean", "size"])
    g = g[g["size"] >= 5]["mean"]
    arm[k] = dict(
        share=float((p.dropna() < 0.05).mean()),
        n=int(p.notna().sum()),
        units=[round(float(v), 3) for v in g],
        above=int((g > 0.05).sum()),
        p=float(wilcoxon(g - 0.05).pvalue),
    )
o["arm"] = arm
print(arm)
J = json.load(open(F + "data/cells.json"))["recs"]
o["overview"] = dict(recs=[{k: v for k, v in r.items() if k != "path"} for r in J])
json.dump(o, open(F + "data/extra.json", "w"), allow_nan=False)
