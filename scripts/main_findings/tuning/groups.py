"""Penk+ against Penk-CamKII+ (and fibre): exact stratified permutation on unit values. Unit = animal under one fibre with 5 or more counted somas."""

import json
import os
import warnings
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
F = (
    os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
    + "/results/main-findings-2026-12-28/"
)
D = json.load(open(F + "data/cells.json"))
c = pd.DataFrame(
    [{k: v for k, v in x.items() if k not in ("map", "hd", "ev", "top")} for x in D["cells"]]
)
c["unit"] = c.animal + " " + c.fibre
for g in ("events", "spikes"):
    for v in ("hd", "place"):
        for i, k in enumerate(("all", "light", "dark")):
            c[f"{g}_{v}_{k}"] = c.p.map(lambda p: p[f"{g}_{v}"][i]).astype(float)
for i, k in enumerate(("all", "light", "dark")):
    c["mvl_" + k] = c.mvl.map(lambda p: p[i]).astype(float)
st = pd.read_csv(F + "states/cells.csv")
st = st[st.kind == "soma"].rename(columns={"exp_id": "exp"})
m0 = st.spk_mean_hz.where(st.spk_mean_hz > 0)
for s in ("still", "spot", "travel"):
    st["rel_" + s] = st[f"spk_{s}_all"] / m0
st["light_idx"] = (st.spk_light - st.spk_dark) / (st.spk_light + st.spk_dark)
st["ev_light_idx"] = (st.evt_light - st.evt_dark) / (st.evt_light + st.evt_dark)
c = c.merge(
    st[
        [
            "exp",
            "roi",
            "rel_still",
            "rel_spot",
            "rel_travel",
            "light_idx",
            "ev_light_idx",
            "p_travel_still",
            "idx_travel_still",
        ]
    ],
    on=["exp", "roi"],
    how="left",
)
M = [
    ("ev_per_min", "Calcium events per minute", "med"),
    ("amp", "Event height (dF/F)", "med"),
    ("decay", "Event half-decay (s)", "med"),
    ("width", "Event width (s)", "med"),
    ("rel_still", "Activity while still, relative to the cell's mean", "med"),
    ("rel_spot", "Activity while moving on the spot", "med"),
    ("rel_travel", "Activity while travelling", "med"),
    ("light_idx", "Effect of light, spike rate (light - dark) / sum", "med"),
    ("ev_light_idx", "Effect of light, time in calcium events", "med"),
    ("events_hd_all", "Cells tuned to head direction (share, p < 0.05)", "sig"),
    ("events_hd_light", "... lights on", "sig"),
    ("events_hd_dark", "... lights off", "sig"),
    ("mvl_all", "Head-direction tuning strength (mean vector length)", "med"),
    ("events_place_all", "Cells tuned to place (share, p < 0.05)", "sig"),
    ("events_place_light", "... lights on", "sig"),
    ("events_place_dark", "... lights off", "sig"),
]


def strat(v, group, strata, a):
    parts = []
    for s in sorted(set(strata)):
        m = (strata == s) & np.isfinite(v)
        x, g = v[m], group[m] == a
        if g.sum() and (~g).sum():
            parts.append((rankdata(x) / (len(x) + 1), g, x))
    if not parts:
        return None, None
    stat = lambda sel: sum(r[i].sum() - len(i) * r.mean() for (r, _, _), i in zip(parts, sel))  # noqa: E731
    obs = stat([np.flatnonzero(g) for _, g, _ in parts])
    null = np.array(
        [
            stat([np.array(q) for q in sel])
            for sel in product(*[combinations(range(len(r)), int(g.sum())) for r, g, _ in parts])
        ]
    )
    d = np.concatenate([[np.sign(p - q) for p in x[g] for q in x[~g]] for _, g, x in parts])
    return float(d.mean()), float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


n = c.groupby("unit").size()
units = n[n >= 5].index
info = c.groupby("unit")[["type", "fibre", "animal"]].first().loc[units]
rows = []
for k, lab, how in M:
    v = (
        (
            c.groupby("unit")[k].median()
            if how == "med"
            else c[c[k].notna()].assign(s=lambda x: x[k] < 0.05).groupby("unit").s.mean()
        )
        .reindex(units)
        .to_numpy(float)
    )
    d, p = strat(v, info.type.to_numpy(), info.fibre.to_numpy(), "nonpenk")
    df, pf = strat(v, info.fibre.to_numpy(), info.type.to_numpy(), "TFB")
    rows.append(
        dict(
            key=k,
            label=lab,
            share=how == "sig",
            values=[None if not np.isfinite(x) else round(float(x), 4) for x in v],
            delta=d,
            p=p,
            delta_fibre=df,
            p_fibre=pf,
            n_perm=None,
        )
    )
out = dict(
    units=[dict(unit=u, type=info.type[u], fibre=info.fibre[u], n=int(n[u])) for u in units],
    rows=rows,
)
json.dump(out, open(F + "data/groups.json", "w"), allow_nan=False)
print(len(units), info.groupby(["type", "fibre"]).size().to_dict())
med = lambda r, t: np.nanmedian(
    [np.nan if x is None else x for x, u in zip(r["values"], out["units"]) if u["type"] == t]
)  # noqa: E731
for r in rows:
    print(
        f"{r['label'][:58]:58s} penk {med(r, 'penk'):.3f} non {med(r, 'nonpenk'):.3f} delta {r['delta']:+.2f} p {r['p']:.3f} | fibre {r['delta_fibre']:+.2f} p {r['p_fibre']:.3f}"
    )
