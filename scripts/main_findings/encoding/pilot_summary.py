"""Summary of the encoding model (encoding/pilot.py), for the pilot or for every recording.

For each signal, design and group of ROIs: the gain of the full model over drift alone, and for
every group of regressors what it adds when it comes last (``unique``) and, in the first design,
what it explains on its own (``alone``); all in bits per unit of activity on held-out frames.

A value is set against the same quantity for activity shifted in time: an ROI "passes" when its
value is above the 95th percentile of the shifted values of its group of ROIs, pooled over the
recordings (5 % expected when nothing is encoded). The share that passes is given over ROIs with
the bootstrap of cell_level.py (mice, then ROIs within each mouse).

Cell types (run on every recording): for cell bodies, the share that passes and the mean value,
Penk-negative CamKII+ against Penk+, per mouse (one value per mouse under one fibre type,
permutation within fibre type; mouse_level.py) and over cells (mice and then cells resampled
within each type; cell_level.group_difference_test).

Also: whether the turning curve of the model points the way of the left-against-right difference
of turning/compute.py in the same cell bodies.

Writes results/main-findings/encoding/{name}-summary.csv, {name}-celltype.csv and
{name}-per-roi.csv (one row per ROI, signal and design, with the pass flags) and prints tables.

Usage: PYTHONPATH=src python scripts/main_findings/encoding/pilot_summary.py [pilot | all]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from cell_level import group_difference_test, share_test  # noqa: E402
from mouse_level import stratified_permutation  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "encoding"
NAME = sys.argv[1] if len(sys.argv) > 1 else "pilot"
ORDER = ("turn", "heading", "place", "conj", "walls", "speed", "light")
LABEL = {
    "full": "all together",
    "turn": "turning speed",
    "heading": "heading",
    "place": "place",
    "conj": "place x heading",
    "walls": "walls around the head",
    "speed": "speed and movement",
    "light": "lights",
}
MIN_UNIT, N_BOOT = 5, 2000


def column(v: str) -> str:
    return "gain_full" if v == "full" else f"unique_{v}"


d = pd.read_csv(OUT / f"{NAME}-rois.csv", dtype={"animal": str})
d = d[d.activity > 0]
d["unit"] = d.animal + "-" + d.fibre
keys = ["exp_id", "roi", "signal", "design"]
real = d[d.data == "real"].copy()
shifted = d[d.data == "shifted"]
rows = []
for (signal, design, group), x in real.groupby(["signal", "design", "group"]):
    sh = shifted[
        (shifted.signal == signal) & (shifted.design == design) & (shifted.group == group)
    ]
    pick = (real.signal == signal) & (real.design == design) & (real.group == group)
    for v in ("full", *ORDER):
        col = column(v)
        if col not in x or x[col].notna().sum() == 0:
            continue
        thr = sh[col].quantile(0.95)
        real.loc[pick, f"pass_{v}"] = (x[col] > thr).astype(float).where(x[col].notna())
        ok = x[col].notna()
        flag = x[col][ok] > thr
        t = (
            share_test(flag, x.animal[ok], 0.05, n_boot=N_BOOT)
            if x.animal[ok].nunique() > 1
            else dict(est=float(flag.mean()), lo=np.nan, hi=np.nan, p=np.nan)
        )
        per = flag.groupby(x.unit[ok]).agg(["mean", "size"])
        per = per[per["size"] >= MIN_UNIT]
        alone = x.get(f"alone_{v}")
        rows.append(
            dict(
                signal=signal,
                design=design,
                group=group,
                variable=v,
                n=int(ok.sum()),
                n_mice=int(x.animal[ok].nunique()),
                median=float(x[col].median()),
                q25=float(x[col].quantile(0.25)),
                q75=float(x[col].quantile(0.75)),
                share=t["est"],
                lo=t["lo"],
                hi=t["hi"],
                p=t["p"],
                units_above=int((per["mean"] > 0.05).sum()),
                n_units=len(per),
                shifted_median=float(sh[col].median()),
                shifted_95=float(thr),
                alone_median=float(alone.median())
                if alone is not None and alone.notna().any()
                else np.nan,
            )
        )
s = pd.DataFrame(rows)
s.to_csv(OUT / f"{NAME}-summary.csv", index=False)
passes = [c for c in real.columns if c.startswith("pass_")]
uniques = ["gain_full"] + [c for c in real.columns if c.startswith("unique_")]
real[
    [*keys, "animal", "unit", "celltype", "fibre", "group", "activity", *uniques, *passes]
].to_csv(OUT / f"{NAME}-per-roi.csv", index=False)

for signal in ("spikes", "events"):
    for design in ("square", "strict"):
        x = s[(s.signal == signal) & (s.design == design)]
        if x.empty:
            continue
        print(f"\n===== {signal}, design {design}: held-out frames; share above shifted activity")
        for v in ("full", *ORDER):
            a = x[(x.variable == v) & (x.group == "soma")]
            c = x[(x.variable == v) & (x.group == "control")]
            if a.empty or c.empty:
                continue
            a, c = a.iloc[0], c.iloc[0]
            alone = "" if not np.isfinite(a.alone_median) else f", alone {a.alone_median:+.3f}"
            print(
                f"  {LABEL[v]:22s} cell bodies {100 * a.share:4.1f} % ({100 * a.lo:.0f} to {100 * a.hi:.0f}) "
                f"units {a.units_above}/{a.n_units}, median {a['median']:+.3f} bits{alone} | control "
                f"{100 * c.share:4.1f} % ({100 * c.lo:.0f} to {100 * c.hi:.0f}), median {c['median']:+.3f}"
            )
print(
    f"\ncell bodies {int(s[s.group == 'soma'].n.max())}, control ROIs {int(s[s.group == 'control'].n.max())}"
)

# ---- cell types, cell bodies
ct = []
soma = real[real.group == "soma"]
if soma.groupby("celltype").animal.nunique().min() >= 2:
    for (signal, design), x in soma.groupby(["signal", "design"]):
        for v in ("full", *ORDER):
            for kind, col in (("share", f"pass_{v}"), ("bits", column(v))):
                if col not in x or x[col].notna().sum() == 0:
                    continue
                q = x[x[col].notna()]
                c = group_difference_test(q[col], q.animal, q.celltype, "nonpenk", n_boot=N_BOOT)
                per = (
                    q.groupby(["unit", "celltype", "fibre"])[col]
                    .agg(["mean", "size"])
                    .reset_index()
                )
                per = per[per["size"] >= MIN_UNIT]
                m = stratified_permutation(per["mean"], per.celltype, per.fibre, "nonpenk")
                means = q.groupby("celltype")[col].mean()
                ct.append(
                    dict(
                        signal=signal,
                        design=design,
                        variable=v,
                        kind=kind,
                        penk=float(means["penk"]),
                        nonpenk=float(means["nonpenk"]),
                        diff=c["est"],
                        lo=c["lo"],
                        hi=c["hi"],
                        p_cell=c["p"],
                        p_mouse=m["p"],
                        delta_mouse=m["delta"],
                        n_penk=c["n_cells"][1],
                        n_nonpenk=c["n_cells"][0],
                        n_units=m["n"],
                    )
                )
    ctd = pd.DataFrame(ct)
    ctd.to_csv(OUT / f"{NAME}-celltype.csv", index=False)
    for signal in ("spikes", "events"):
        x = ctd[(ctd.signal == signal) & (ctd.design == "strict")]
        print(f"\n===== cell types, {signal}, strict design (Penk+ | Penk-negative CamKII+)")
        for v in ("full", *ORDER):
            a = x[(x.variable == v) & (x.kind == "share")].iloc[0]
            b = x[(x.variable == v) & (x.kind == "bits")].iloc[0]
            print(
                f"  {LABEL[v]:22s} passes {100 * a.penk:4.1f} % | {100 * a.nonpenk:4.1f} %  p cells {a.p_cell:.3f}, "
                f"mice {a.p_mouse:.3f};  mean bits {b.penk:+.3f} | {b.nonpenk:+.3f}  p cells {b.p_cell:.3f}, mice {b.p_mouse:.3f}"
            )
else:
    print("\ntoo few mice per cell type for a comparison; per recording, strict design, events:")
    x = soma[(soma.signal == "events") & (soma.design == "strict")]
    for (e, ty, fb), r in x.groupby(["exp_id", "celltype", "fibre"]):
        print(
            f"  {e[-7:]} {ty:8s} {fb} n {len(r):2d}  "
            + "  ".join(f"{v} {100 * r[f'pass_{v}'].mean():3.0f} %" for v in ORDER)
        )

# ---- what the cells that pass the binned tuning tests of stage 6 follow in the model
pv = pd.read_csv(ROOT / "results" / "main-findings" / "tuning" / "pvalues.csv").rename(
    columns={"exp": "exp_id"}
)
x = soma[(soma.signal == "events") & (soma.design == "strict")].merge(
    pv[["exp_id", "roi", "events_hd_all", "events_place_all"]], on=["exp_id", "roi"], how="left"
)
print(
    "\n===== cell bodies by the binned tests of stage 6 (events): share that passes, strict design"
)
for name, m in (
    ("tuned to head direction", x.events_hd_all < 0.05),
    ("not tuned to head direction", x.events_hd_all >= 0.05),
    ("tuned to place", x.events_place_all < 0.05),
    ("not tuned to place", x.events_place_all >= 0.05),
):
    print(
        f"  {name:28s} n {int(m.sum()):3d}  "
        + "  ".join(f"{v} {100 * x.loc[m, f'pass_{v}'].mean():3.0f} %" for v in ORDER)
    )

# ---- the turning curve of the model against the earlier left-against-right difference
turn = pd.read_csv(
    ROOT / "results" / "main-findings" / "turning" / "per-roi.csv", dtype={"animal": str}
)
print(
    "\n===== direction of the turning preference: model against turning/compute.py (cell bodies)"
)
have = set(real.exp_id)
for signal in ("spikes", "events"):
    asym = []
    for f in sorted(OUT.glob(f"coef-*-{signal}-strict.npz")):
        e = f.name[len("coef-") : -len(f"-{signal}-strict.npz")]
        if e not in have:
            continue
        z = np.load(f, allow_pickle=True)
        w = z["coef"][z["cols_turn"]]  # (7 bumps from fast right to fast left, rois)
        asym.append(
            pd.DataFrame(dict(exp_id=e, roi=z["rois"], model=w[4:].mean(0) - w[:3].mean(0)))
        )
    a = pd.concat(asym).merge(turn[turn.signal == signal], on=["exp_id", "roi"])
    a = a[(a.group == "soma") & a.lr_held.notna()]
    tuned = a[a.p_lr_held < 0.05]
    rho = a[["model", "lr_held"]].corr(method="spearman").iloc[0, 1]
    print(
        f"  {signal}: same direction in {100 * (np.sign(a.model) == np.sign(a.lr_held)).mean():.0f} % of "
        f"{len(a)} cell bodies, and in {100 * (np.sign(tuned.model) == np.sign(tuned.lr_held)).mean():.0f} % of the "
        f"{len(tuned)} with p < 0.05 there; rank correlation {rho:.2f}"
    )
