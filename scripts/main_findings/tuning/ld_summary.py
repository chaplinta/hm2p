"""Events matched in number: bits per held-out event, map from the same or the other light.

The score is pooled over the events of all ROIs (soma and dendrites, or soma alone). Lights on
against off, and a map from the same against the other light, are tested with a bootstrap that
resamples mice and then ROIs within each mouse (cell_level.py; Saravanan et al. 2020, Neurons,
Behavior, Data analysis, and Theory 3(5), PMID 33644783, preprint doi:10.1101/819334). The
values pooled per unit (animal under one fibre, 30 or more events per condition) are kept for
the chart.
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import (  # noqa: E402
    BITS_COLUMNS,
    animal_of,
    bits_light_minus_dark,
    bits_own_minus_other,
    cell_test,
)

F = (
    os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
    + "/results/main-findings/"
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
        bits, mouse = x[BITS_COLUMNS].to_numpy(float), animal_of(x.unit)
        ld = cell_test(bits, mouse, statistic=bits_light_minus_dark)
        wc = cell_test(bits, mouse, statistic=bits_own_minus_other)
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
            ld=ld,
            wc=wc,
            p_ld=ld["p"],
            p_wc=wc["p"],
            light_higher=int((v["WL"] > v["WD"]).sum()),
            within_higher=int((w > cr).sum()),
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
            "light minus dark",
            {k: round(a, 4) for k, a in ld.items()},
            f"light higher in {r['light_higher']}/{len(g)} units",
            "own minus other light",
            {k: round(a, 4) for k, a in wc.items()},
            f"own higher in {r['within_higher']}/{len(g)} units",
        )
json.dump(o, open(F + "data/lightdark.json", "w"))
