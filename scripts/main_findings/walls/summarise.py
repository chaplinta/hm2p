"""Shares of ROIs passing the wall tests: counted somas, ROIs labelled artefact (control), and somas against another animal's behaviour. Unit = animal under one fibre, 5+ somas."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

F = (
    os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
    + "/results/main-findings/"
)
c = pd.read_csv(F + "walls/cells.csv", dtype={"animal": str})
c = c[c.exclude != 1]
# of the rejected ROIs that compute.py sampled, the control is the group "control" (roi_groups.py)
g = pd.read_csv(F + "tuning/pvalues.csv", usecols=["exp", "roi", "group"]).rename(
    columns={"exp": "exp_id"}
)
c = c.merge(g, on=["exp_id", "roi"], how="left")
c = c[(c.kind == "soma") | (c.group == "control")]
c["unit"] = c.animal + " " + c.fibre
print(len(c), c.groupby("kind").size().to_dict(), "recordings", c.exp_id.nunique())
n = c[c.kind == "soma"].groupby("unit").size()
U = n[n >= 5].index
print(len(U), "units")
LAB = {
    "ahead": "Distance to the wall ahead",
    "side": "Which side the nearer wall is on",
    "bearing": "Direction of the nearest wall",
    "near": "Distance to the nearest wall",
    "view": "The three together",
    "hd": "Head direction",
    "square": "Square of the maze",
    "placehd": "Square and head direction",
}
out = []
for lv, name in (
    ("L1", "speed, turning and light removed"),
    ("L2", "place and head direction also removed"),
    ("L3", "wall view also removed"),
):
    for k, lab in LAB.items():
        col = f"{k}_{lv}_p"
        if col not in c or c[col].notna().sum() == 0:
            continue
        S = lambda d, q: d.assign(s=d[q] < 0.05)[d[q].notna()].groupby("unit").s.mean().reindex(U)  # noqa: E731
        so, ar = S(c[c.kind == "soma"], col), S(c[c.kind == "artefact"], col)
        mmc = "mm_" + col
        mm = S(c[c.kind == "soma"], mmc) if mmc in c and c[mmc].notna().any() else None
        ok = so.notna() & ar.notna()
        ps = lambda kd, q: float((c[(c.kind == kd) & c[q].notna()][q] < 0.05).mean())  # noqa: E731
        r = dict(
            key=k,
            level=lv,
            level_name=name,
            label=lab,
            soma=ps("soma", col),
            control=ps("artefact", col),
            other=ps("soma", mmc) if mm is not None else None,
            n_soma=int(c[c.kind == "soma"][col].notna().sum()),
            n_control=int(c[c.kind == "artefact"][col].notna().sum()),
            n_higher=int((so[ok] > ar[ok]).sum()),
            n_units=int(ok.sum()),
            p=float(wilcoxon(so[ok], ar[ok]).pvalue),
            units=[
                dict(
                    unit=u,
                    type=c[c.unit == u].celltype.iloc[0],
                    soma=round(float(so[u]), 3),
                    control=round(float(ar[u]), 3),
                )
                for u in U
                if ok[u]
            ],
        )
        exs = (c[f"{k}_{lv}_obs"] - c[f"{k}_{lv}_null"]) * 100
        r["excess_soma"] = float(exs[c.kind == "soma"].median())
        r["excess_control"] = float(exs[c.kind == "artefact"].median())
        out.append(r)
        print(
            f"{lv} {k:8s} soma {100 * r['soma']:5.1f} control {100 * r['control']:5.1f} other animal {100 * (r['other'] or np.nan):5.1f} | units soma higher {r['n_higher']}/{r['n_units']} p {r['p']:.4f} | excess variance % soma {r['excess_soma']:+.3f} control {r['excess_control']:+.3f}"
        )
json.dump(dict(rows=out, n_rec=int(c.exp_id.nunique())), open(F + "data/walls.json", "w"))
