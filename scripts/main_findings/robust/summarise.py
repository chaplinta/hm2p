"""Summary of robust/compute.py: does each main finding hold for every activity signal?

Writes results/main-findings/data/robust.json for the page and prints the same numbers.

Tests over cells use the bootstrap of cell_level.py (mice, then cells within each mouse;
Saravanan et al. 2020, Neurons, Behavior, Data analysis, and Theory 3(5), PMID 33644783, preprint
doi:10.1101/819334). Comparisons of cell bodies with control ROIs per mouse use the Wilcoxon
signed-rank test over units (animal under one fibre, five or more ROIs of each kind). The two
cell types are compared within fibre type with an exact permutation test (mouse_level.py).

For spikes, deconvolved and events an effect is the ratio of mean activity in two conditions,
each ROI divided by its own mean. dF/F0 has no meaningful zero, so its effect is the mean over
ROIs of the difference between the two conditions in units of the ROI's own standard deviation.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import cell_test, mean_difference_test, ratio_test, share_test  # noqa: E402
from mouse_level import stratified_permutation  # noqa: E402
from signals import POSITIVE, SIGNALS  # noqa: E402

F = (
    os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
    + "/results/main-findings/"
)
MIN_UNIT = 5
act = pd.read_csv(F + "robust/activity.csv", dtype={"animal": str})
maps = pd.read_csv(F + "robust/maps.csv", dtype={"animal": str})
tun = pd.read_csv(F + "robust/tuning.csv", dtype={"animal": str})
SIG = [s for s in SIGNALS if s in set(act.signal)]
CONTRASTS = {
    "move": ("move", "still"),
    "light": ("light", "dark"),
    "light_still": ("light_still", "dark_still"),
    "light_move": ("light_move", "dark_move"),
    "travel_spot": ("travel", "spot"),
}


def kinds(d):
    """Row masks of the ROI groups."""
    art = d.kind == "artefact"
    return {
        "soma": d.kind == "soma",
        "dendrite": d.kind == "dendrite",
        "control": art,
        "control_active": art & d.active,
        "control_inactive": art & ~d.active,
    }


def num(v):
    """A float for JSON; None when it is not finite."""
    return float(v) if np.isfinite(v) else None


def rnd(d):
    return {k: (round(float(v), 5) if isinstance(v, float) else v) for k, v in d.items()}


def effect(x, a, b, signal):
    """Effect of condition a against b over the ROIs of x."""
    if signal in POSITIVE:
        return dict(ratio_test(x[a], x[b], x.animal), measure="ratio")
    z = (x[a] - x[b]) / x.sd.where(x.sd > 0)
    return dict(cell_test(z, x.animal, statistic=np.mean), measure="sd")


def unit_effect(x, a, b, signal):
    """The same effect per unit: log ratio of means, or mean difference in SD units."""
    x = x[x[a].notna() & x[b].notna()]
    g = x.groupby("unit")
    n = g.size()
    if signal in POSITIVE:
        v = np.log(g[a].mean() / g[b].mean())
    else:
        v = ((x[a] - x[b]) / x.sd.where(x.sd > 0)).groupby(x.unit).mean()
    return v[n >= MIN_UNIT].replace([np.inf, -np.inf], np.nan).dropna()


def paired(u, v):
    """Wilcoxon signed-rank over the units that have both values."""
    both = pd.concat([u, v], axis=1, keys=["a", "b"]).dropna()
    if len(both) < 6 or np.allclose(both.a, both.b):
        return dict(higher=int((both.a > both.b).sum()), n=len(both), p=None)
    return dict(
        higher=int((both.a > both.b).sum()),
        n=len(both),
        p=float(wilcoxon(both.a, both.b).pvalue),
    )


out = {"signals": SIG}

# ---------------------------------------------------------------- activity
A = {}
for c, (a, b) in CONTRASTS.items():
    A[c] = {}
    for s in SIG:
        x = act[act.signal == s]
        k = kinds(x)
        A[c][s] = {name: rnd(effect(x[m], a, b, s)) for name, m in k.items()}
        us = unit_effect(x[k["soma"]], a, b, s)
        A[c][s]["soma_vs_control"] = paired(us, unit_effect(x[k["control"]], a, b, s))
        A[c][s]["soma_vs_control_active"] = paired(
            us, unit_effect(x[k["control_active"]], a, b, s)
        )
        r = A[c][s]
        print(
            f"{c:11s} {s:7s} "
            + " | ".join(
                f"{n} {r[n]['est']:.2f} ({r[n]['lo']:.2f} to {r[n]['hi']:.2f})"
                for n in ("soma", "dendrite", "control", "control_active", "control_inactive")
            )
            + f" | per mouse soma>control {r['soma_vs_control']['higher']}/{r['soma_vs_control']['n']}"
            f" p {r['soma_vs_control']['p']}, >active control "
            f"{r['soma_vs_control_active']['higher']}/{r['soma_vs_control_active']['n']} p {r['soma_vs_control_active']['p']}",
            flush=True,
        )
out["activity"] = A

# ---------------------------------------------------------------- share of tuned ROIs
pv = pd.read_csv(F + "tuning/pvalues.csv").rename(columns={"exp": "exp_id"})
pv = pv[pv.rate > 0].drop(columns=["kind", "unit", "celltype", "fibre"])
t = tun.merge(pv, on=["exp_id", "roi"], how="inner")
T = {}
for var in ("hd", "place"):
    for cond in ("all", "light", "dark"):
        key = f"{var}_{cond}"
        T[key] = {}
        for s in SIG:
            col = f"{s}_{var}_{cond}"
            x = t[t[col].notna()]
            hit = x[col] < 0.05
            k = kinds(x)
            T[key][s] = {name: rnd(share_test(hit[m], x.animal[m], 0.05)) for name, m in k.items()}
            per = hit.groupby([x.unit, x.kind]).mean().unstack()
            n_soma = x[k["soma"]].groupby("unit").size()
            per = per.loc[n_soma[n_soma >= MIN_UNIT].index]
            T[key][s]["soma_vs_control"] = paired(per.soma, per.artefact)
            act_c = hit[k["control_active"]].groupby(x.unit[k["control_active"]]).mean()
            T[key][s]["soma_vs_control_active"] = paired(per.soma, act_c)
            r = T[key][s]
            print(
                f"tuned {key:11s} {s:7s} "
                + " | ".join(
                    f"{n} {100 * r[n]['est']:.1f} % of {r[n]['n_cells']}"
                    for n in ("soma", "dendrite", "control", "control_active", "control_inactive")
                )
                + f" | per mouse soma>control {r['soma_vs_control']['higher']}/{r['soma_vs_control']['n']}"
                f" p {r['soma_vs_control']['p']}, >active {r['soma_vs_control_active']['higher']}/"
                f"{r['soma_vs_control_active']['n']} p {r['soma_vs_control_active']['p']}",
                flush=True,
            )
out["tuned"] = T

# ---------------------------------------------------------------- tuning with event counts held fixed
M = {"thin": {}, "bins": {}, "ld": {}}
edges, labels = [0, 10, 20, 40, np.inf], ["under 10", "10 to 19", "20 to 39", "40 or more"]
t["count_bin"] = pd.cut(t.n_moving, edges, right=False, labels=labels)
for var in ("hd", "place"):
    col = f"thin_{var}"
    x = t[t[col].notna()]
    k = kinds(x)
    M["thin"][var] = {
        n: rnd(share_test(x[col][k[n]], x.animal[k[n]], 0.05))
        for n in ("soma", "dendrite", "control")
    }
    both = x[k["soma"] | k["control"]]
    v = np.column_stack([both[col], both.kind == "soma"])
    M["thin"][var]["soma_minus_control"] = rnd(
        cell_test(
            v,
            both.animal,
            statistic=lambda q: q[q[:, 1] == 1, 0].mean() - q[q[:, 1] == 0, 0].mean(),
        )
    )
    hit = t[f"events_{var}_all"] < 0.05
    ok = t[f"events_{var}_all"].notna()
    M["bins"][var] = {
        name: [
            dict(
                bin=lab,
                share=num(hit[ok & m & (t.count_bin == lab)].mean()),
                n=int((ok & m & (t.count_bin == lab)).sum()),
            )
            for lab in labels
        ]
        for name, m in (("soma", t.kind == "soma"), ("control", t.kind == "artefact"))
    }
    x = t[(t.kind == "soma") & t[f"ld_{var}_light"].notna()]
    M["ld"][var] = dict(
        light=float(x[f"ld_{var}_light"].mean()),
        dark=float(x[f"ld_{var}_dark"].mean()),
        events=float(x.n_ld.median()),
        light_test=rnd(share_test(x[f"ld_{var}_light"], x.animal, 0.05)),
        dark_test=rnd(share_test(x[f"ld_{var}_dark"], x.animal, 0.05)),
        **rnd(mean_difference_test(x[f"ld_{var}_light"], x[f"ld_{var}_dark"], x.animal)),
    )
    print(
        "matched",
        var,
        "thin",
        M["thin"][var],
        "\n  by count",
        M["bins"][var],
        "\n  light/dark",
        M["ld"][var],
        flush=True,
    )
out["matched"] = M

# ---------------------------------------------------------------- maps within and across light
P = {}
for var in ("square", "hd"):
    P[var] = {}
    for s in SIG:
        x = maps[
            (maps.signal == s) & (maps["var"] == var) & maps.within.notna() & maps.across.notna()
        ]
        k = kinds(x)
        k["counted"] = k["soma"] | k["dendrite"]
        P[var][s] = {}
        for name in ("soma", "dendrite", "counted", "control_active", "control"):
            q = x[k[name]]
            d = q.within - q.across
            n = q.groupby("unit").size()
            um = d.groupby(q.unit).median()[n >= MIN_UNIT]
            P[var][s][name] = dict(
                within=float(q.within.median()),
                across=float(q.across.median()),
                units_higher=int((um > 0).sum()),
                n_units=len(um),
                mean_within=float(q.within.mean()),
                mean_across=float(q.across.mean()),
                mean=rnd(cell_test(d, q.animal, statistic=np.mean)),
                **rnd(cell_test(d, q.animal)),
            )
        r = P[var][s]
        print(
            f"maps {var:6s} {s:7s} "
            + " | ".join(
                f"{n} within {r[n]['within']:.3f} across {r[n]['across']:.3f} median diff {r[n]['est']:.3f} "
                f"({r[n]['lo']:.3f} to {r[n]['hi']:.3f}), mean diff {r[n]['mean']['est']:.3f} "
                f"({r[n]['mean']['lo']:.3f} to {r[n]['mean']['hi']:.3f}) n {r[n]['n_cells']} mice {r[n]['units_higher']}/{r[n]['n_units']}"
                for n in ("soma", "counted", "control_active")
            ),
            flush=True,
        )
out["maps"] = P

# ---------------------------------------------------------------- cell types: effect of light
C = {}
info = act.groupby("unit")[["celltype", "fibre", "animal"]].first()
for s in SIG:
    x = act[act.signal == s]
    k = kinds(x)
    soma = unit_effect(x[k["soma"]], "light", "dark", s)
    ctl = unit_effect(x[k["control"]], "light", "dark", s).reindex(soma.index)
    ty, fb = info.celltype[soma.index].to_numpy(), info.fibre[soma.index].to_numpy()
    twice = info.animal[soma.index].duplicated(keep=False).to_numpy()
    C[s] = dict(units=list(soma.index), type=list(ty), twice=[bool(v) for v in twice])
    for name, v in (("soma", soma), ("control", ctl), ("relative", soma - ctl)):
        v = v.to_numpy(float)
        r = stratified_permutation(v, ty, fb, "nonpenk")
        once = [
            stratified_permutation(np.delete(v, i), np.delete(ty, i), np.delete(fb, i), "nonpenk")[
                "p"
            ]
            for i in np.flatnonzero(twice)
        ]
        C[s][name] = dict(
            values=[None if not np.isfinite(q) else round(float(q), 4) for q in v],
            penk=float(np.nanmedian(v[ty == "penk"])),
            nonpenk=float(np.nanmedian(v[ty == "nonpenk"])),
            p_once=[round(float(q), 4) for q in once],
            **r,
        )
    print(
        f"cell types, light, {s:7s} "
        + " | ".join(
            f"{n}: penk {C[s][n]['penk']:.3f} non {C[s][n]['nonpenk']:.3f} delta {C[s][n]['delta']:+.2f} "
            f"p {C[s][n]['p']:.3f} (one unit of the twice-recorded mouse left out: {C[s][n]['p_once']})"
            for n in ("soma", "control", "relative")
        ),
        flush=True,
    )
out["celltype_light"] = C

# ---------------------------------------------------------------- cell types: the other measures
K = {}
for name in ("move", "light", "hd_all", "place_all", "hd_dark", "place_dark"):
    K[name] = {}
    for s in SIG:
        if name in CONTRASTS:
            x = act[(act.signal == s) & (act.kind == "soma")]
            v = unit_effect(x, *CONTRASTS[name], s)
        else:
            col = f"{s}_{name}"
            x = t[(t.kind == "soma") & t[col].notna()]
            n = x.groupby("unit").size()
            v = (x[col] < 0.05).groupby(x.unit).mean()[n >= MIN_UNIT]
        ty, fb = info.celltype[v.index].to_numpy(), info.fibre[v.index].to_numpy()
        v = v.to_numpy(float)
        K[name][s] = dict(
            penk=float(np.nanmedian(v[ty == "penk"])),
            nonpenk=float(np.nanmedian(v[ty == "nonpenk"])),
            **stratified_permutation(v, ty, fb, "nonpenk"),
        )
    print(
        f"cell types, {name:10s} "
        + " | ".join(
            f"{s}: penk {K[name][s]['penk']:.3f} non {K[name][s]['nonpenk']:.3f} "
            f"delta {K[name][s]['delta']:+.2f} p {K[name][s]['p']:.3f}"
            for s in SIG
        ),
        flush=True,
    )
out["celltype"] = K
# ---------------------------------------------------------------- raw fluorescence step with the lights
raw = pd.read_csv(F + "robust/raw-step.csv", dtype={"animal": str})
RW = {}
for col in ("raw_step", "neuropil_step"):
    RW[col] = {}
    for name, m in kinds(raw).items():
        q = raw[m & raw[col].notna()]
        n = q.groupby("unit").size()
        v = q.groupby("unit")[col].median()[n >= MIN_UNIT]
        ty, fb = info.celltype[v.index].to_numpy(), info.fibre[v.index].to_numpy()
        v = v.to_numpy(float)
        RW[col][name] = dict(
            penk=float(np.median(v[ty == "penk"])),
            nonpenk=float(np.median(v[ty == "nonpenk"])),
            **stratified_permutation(v, ty, fb, "nonpenk"),
        )
    print(
        f"raw step with the lights, {col}: "
        + " | ".join(
            f"{n}: penk {100 * r['penk']:.1f} % non {100 * r['nonpenk']:.1f} % delta {r['delta']:+.2f} p {r['p']:.3f}"
            for n, r in RW[col].items()
        ),
        flush=True,
    )
out["raw_step"] = RW

# ---------------------------------------------------------------- next turn, each signal
ARM = {}
for s in SIG:
    c = pd.read_csv(
        F + f"passes/cells{'' if s == 'spikes' else '-' + s}.csv", dtype={"animal": str}
    )
    c = c[c.exclude == 0]
    ARM[s] = {}
    for w in ("early", "approach", "inside", "after"):
        q = c[c[f"p_{w}"].notna()]
        ARM[s][w] = rnd(share_test(q[f"p_{w}"] < 0.05, q.animal, 0.05))
    print(
        f"next turn {s:7s} "
        + " | ".join(
            f"{w} {100 * r['est']:.1f} % ({100 * r['lo']:.1f} to {100 * r['hi']:.1f})"
            for w, r in ARM[s].items()
        ),
        flush=True,
    )
out["arm"] = ARM
json.dump(out, open(F + "data/robust.json", "w"), allow_nan=False)
print("written data/robust.json")
