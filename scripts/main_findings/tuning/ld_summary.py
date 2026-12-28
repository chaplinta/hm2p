"""Events matched in number: bits per held-out event with a map from the same and from the other light condition. Pooled per unit (soma and dendrites)."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

F = (
    os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
    + "/results/main-findings-2026-12-28/"
)
d = pd.read_csv(F + "tuning/light-dark-events.csv")
o = {}
for kind in ("square", "hd"):
    for ty in ("all", "soma"):
        x = d[(d.kind == kind) & ((d.type == "soma") if ty == "soma" else True)]
        x = x[x.m_nWL.notna()]
        g = x.groupby("unit")[[q for q in x if q.startswith(("m_", "null_"))]].sum()
        g = g[(g.m_nWL >= 30) & (g.m_nWD >= 30)]
        v = {
            k: g[f"m_s{k}"] / g[f"m_n{k}"] - g[f"null_s{k}"] / g[f"null_n{k}"]
            for k in ("WL", "WD", "CL", "CD")
        }
        tot = {
            k: float(
                x[f"m_s{k}"].sum() / x[f"m_n{k}"].sum()
                - x[f"null_s{k}"].sum() / x[f"null_n{k}"].sum()
            )
            for k in v
        }
        w, cr = (v["WL"] + v["WD"]) / 2, (v["CL"] + v["CD"]) / 2
        r = dict(
            kind=kind,
            rois=int(len(x)),
            units=len(g),
            pooled=tot,
            light=[round(float(a), 4) for a in v["WL"]],
            dark=[round(float(a), 4) for a in v["WD"]],
            within=[round(float(a), 4) for a in w],
            across=[round(float(a), 4) for a in cr],
            names=list(g.index),
            p_ld=float(wilcoxon(v["WL"], v["WD"]).pvalue),
            p_wc=float(wilcoxon(w, cr).pvalue),
            events=int(x[["ev_light", "ev_dark"]].sum().sum()),
        )
        o[f"{kind}_{ty}"] = r
        print(
            kind,
            ty,
            "ROIs",
            r["rois"],
            "units",
            r["units"],
            "pooled bits/event",
            {k: round(a, 3) for k, a in tot.items()},
            "light vs dark p",
            round(r["p_ld"], 3),
            "own vs other p",
            round(r["p_wc"], 3),
            "median light",
            round(np.median(v["WL"]), 3),
            "dark",
            round(np.median(v["WD"]), 3),
        )
json.dump(o, open(F + "data/lightdark.json", "w"))
