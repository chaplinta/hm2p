"""Summary of encoding/cells.py: the encoding model of every cell body, how much of the activity
it accounts for, and the light test.

A cell passes a test at p < 0.05 of the signed-rank test over its blocks of held-out time.
Shares of cells are given with the bootstrap of cell_level.py (mice, then cells within each
mouse) against 5 %.

check       the shares at p < 0.05 when the model of a recording is fitted to the activity of
            another mouse: 5 % or fewer expected for ``beh`` and for every group but the
            lights, which the two mice share
passes      share of cells in which all regressors together, the behaviour beyond the lights,
            and each group coming last improve the held-out prediction
explained   share of the deviance and of the variance of held-out activity that the model
            accounts for, over cells
light       each group within the frames with the lights on and within those with them off,
            the difference between the two, and whether a separate curve for the lit frames
            improves the prediction
cell types  Penk-negative CamKII+ against Penk+ on the above, over cells
            (cell_level.group_difference_test) and with one value per mouse (permutation of the
            cell type over mice, mouse_level.py; fibre type is not used). celltype/compare.py
            makes the comparison that is on the page.

Writes results/main-findings/encoding/cells-summary.csv and cells-celltype.csv; prints tables.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from cell_level import cell_test, group_difference_test, mean_difference_test, share_test  # noqa: E402
from mouse_level import stratified_permutation  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "encoding"
ORDER = ("turn", "heading", "place", "conj", "walls", "speed", "light")
TESTED = ORDER[:-1]
LABEL = {
    "full": "all together",
    "beh": "behaviour beyond lights",
    "turn": "turning speed",
    "heading": "heading",
    "place": "place",
    "conj": "place x heading",
    "walls": "walls around the head",
    "speed": "speed and movement",
    "light": "lights",
}
BINS = ("0", "1", "5", "30")
MIN_UNIT, N_BOOT = 5, 2000
rows: list[dict] = []
ct: list[dict] = []

d = pd.read_csv(OUT / "cells-rois.csv", dtype={"animal": str})
d["unit"] = d.animal + "-" + d.fibre


def units_above(flag: pd.Series, unit: pd.Series, threshold: float = 0.05) -> tuple[int, int]:
    g = flag.groupby(unit.to_numpy()).agg(["mean", "size"])
    g = g[g["size"] >= MIN_UNIT]
    return int((g["mean"] > threshold).sum()), len(g)


def share(x: pd.DataFrame, col: str, signal: str, measure: str, **extra) -> dict:
    """Share of cells with p < 0.05 in ``col``, with interval, units and the median of ``bits``."""
    q = x[x[col].notna()]
    t = share_test(q[col] < 0.05, q.animal, 0.05, n_boot=N_BOOT)
    up, n_units = units_above(q[col] < 0.05, q.unit)
    r = dict(
        signal=signal,
        measure=measure,
        est=t["est"],
        lo=t["lo"],
        hi=t["hi"],
        p=t["p"],
        n=t["n_cells"],
        n_mice=t["n_mice"],
        units_above=up,
        n_units=n_units,
        **extra,
    )
    rows.append(r)
    return r


def celltype(x: pd.DataFrame, col: str, signal: str, measure: str, flag: bool) -> None:
    q = x[x[col].notna()].copy()
    q["v"] = (q[col] < 0.05).astype(float) if flag else q[col]
    c = group_difference_test(q.v, q.animal, q.celltype, "nonpenk", n_boot=N_BOOT)
    per = q.groupby(["animal", "celltype"]).v.agg(["mean", "size"]).reset_index()
    per = per[per["size"] >= MIN_UNIT]
    m = stratified_permutation(per["mean"], per.celltype, np.zeros(len(per), dtype=int), "nonpenk")
    means = q.groupby("celltype").v.mean()
    ct.append(
        dict(
            signal=signal,
            measure=measure,
            kind="share" if flag else "mean",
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


def txt(r: dict) -> str:
    return (
        f"{100 * r['est']:4.1f} % ({100 * r['lo']:.0f} to {100 * r['hi']:.0f}) "
        f"units {r['units_above']}/{r['n_units']}"
    )


for signal in ("spikes", "events"):
    real = d[(d.signal == signal) & (d.data == "real")]
    moved = d[(d.signal == signal) & (d.data == "other")]
    print(
        f"\n==================== {signal}: {len(real)} cell bodies of {real.animal.nunique()} mice"
    )
    # ---- check of the test
    print(
        f"check, activity of another mouse ({len(moved)} cells): share at p < 0.05 (5 % or fewer expected)"
    )
    out = []
    for v in ("beh", *TESTED):
        r = share(moved, f"p_{v}", signal, f"check_{v}")
        out.append(
            f"{LABEL[v]} {100 * r['est']:.1f} % ({100 * r['lo']:.0f} to {100 * r['hi']:.0f})"
        )
    print("  " + "; ".join(out))
    for v in ("light", "full"):
        share(moved, f"p_{v}", signal, f"check_{v}")
    print(
        f"  the two mice share the light schedule: lights {100 * (moved.p_light < 0.05).mean():.0f} %, "
        f"all together {100 * (moved.p_full < 0.05).mean():.0f} %"
    )
    # ---- what passes
    print("cells in which the held-out prediction improves, p < 0.05 over blocks of held-out time")
    for v in ("full", "beh", *ORDER):
        col = "gain_full" if v == "full" else "gain_beh" if v == "beh" else f"unique_{v}"
        r = share(real, f"p_{v}", signal, f"pass_{v}", median_bits=float(real[col].median()))
        print(f"  {LABEL[v]:24s} {txt(r)}  median {real[col].median():+.3f} bits")
        celltype(real, f"p_{v}", signal, f"pass_{v}", True)
    # ---- how much is accounted for
    print("held-out activity accounted for, median over cells (25th to 75th percentile)")
    q = real.dev_full.quantile([0.25, 0.5, 0.75])
    print(
        f"  deviance, all regressors {100 * q[0.5]:.1f} % ({100 * q[0.25]:.1f} to {100 * q[0.75]:.1f}); "
        f"drift alone {100 * real.dev_drift.median():.1f} %"
    )
    rows.append(
        dict(signal=signal, measure="dev_full", est=q[0.5], lo=q[0.25], hi=q[0.75], n=len(real))
    )
    for b in BINS:
        q = real[f"ev_full_{b}"].quantile([0.25, 0.5, 0.75, 0.9])
        t = cell_test(real[f"ev_full_{b}"], real.animal, statistic=np.median, n_boot=N_BOOT)
        rows.append(
            dict(
                signal=signal,
                measure=f"ev_full_{b}",
                est=q[0.5],
                lo=q[0.25],
                hi=q[0.75],
                ci_lo=t["lo"],
                ci_hi=t["hi"],
                top_tenth=q[0.9],
                drift=float(real[f"ev_drift_{b}"].median()),
                n=len(real),
            )
        )
        name = "single frames" if b == "0" else f"averaged over {b} s"
        print(
            f"  variance, {name:20s} {100 * q[0.5]:5.1f} % ({100 * q[0.25]:.1f} to {100 * q[0.75]:.1f}); "
            f"best tenth of cells above {100 * q[0.9]:.0f} %; drift alone {100 * real[f'ev_drift_{b}'].median():.1f} %"
        )
        celltype(real, f"ev_full_{b}", signal, f"ev_full_{b}", False)
    passed = real[real.p_beh < 0.05]
    print(
        f"  cells that pass for behaviour (n {len(passed)}): variance over 5 s "
        f"{100 * passed.ev_full_5.median():.1f} %, over 30 s {100 * passed.ev_full_30.median():.1f} %"
    )
    # ---- light test
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = real.activity_light.sum() / real.activity_dark.sum()
    print(f"light test (activity with the lights on is {ratio:.2f} times that with them off)")
    print(
        "  passes within the lit frames | within the dark frames | difference in bits (light - dark) | separate curve for the lit frames"
    )
    for v in ("full", *TESTED):
        a = share(real, f"p_{v}_light", signal, f"light_{v}")
        b = share(real, f"p_{v}_dark", signal, f"dark_{v}")
        col = "gain_full" if v == "full" else f"unique_{v}"
        both = real[real[f"{col}_light"].notna() & real[f"{col}_dark"].notna()]
        t = mean_difference_test(
            both[f"{col}_light"], both[f"{col}_dark"], both.animal, n_boot=N_BOOT
        )
        rows.append(
            dict(
                signal=signal,
                measure=f"light_minus_dark_bits_{v}",
                **{k: t[k] for k in ("est", "lo", "hi", "p")},
                n=t["n_cells"],
            )
        )
        f = mean_difference_test(
            (both[f"p_{v}_light"] < 0.05).astype(float),
            (both[f"p_{v}_dark"] < 0.05).astype(float),
            both.animal,
            n_boot=N_BOOT,
        )
        rows.append(
            dict(
                signal=signal,
                measure=f"light_minus_dark_share_{v}",
                **{k: f[k] for k in ("est", "lo", "hi", "p")},
                n=f["n_cells"],
            )
        )
        line = (
            f"  {LABEL[v]:24s} {100 * a['est']:4.1f} % ({100 * a['lo']:.0f}-{100 * a['hi']:.0f}) | "
            f"{100 * b['est']:4.1f} % ({100 * b['lo']:.0f}-{100 * b['hi']:.0f}) | "
            f"{t['est']:+.3f} ({t['lo']:+.3f} to {t['hi']:+.3f}) p {t['p']:.3f}"
        )
        celltype(real, f"p_{v}_dark", signal, f"dark_{v}", True)
        if v != "full":
            c = share(
                real,
                f"p_inter_{v}",
                signal,
                f"inter_{v}",
                median_bits=float(real[f"inter_{v}"].median()),
            )
            line += f" | {txt(c)}, median {real[f'inter_{v}'].median():+.4f} bits"
            celltype(real, f"p_inter_{v}", signal, f"inter_{v}", True)
        print(line)

pd.DataFrame(rows).to_csv(OUT / "cells-summary.csv", index=False)
c = pd.DataFrame(ct)
c.to_csv(OUT / "cells-celltype.csv", index=False)
print(
    "\n==================== cell types (Penk+ | Penk-negative CamKII+); rows with p < 0.1 in either test"
)
show = c[(c.p_cell < 0.1) | (c.p_mouse < 0.1)]
for r in show.itertuples():
    k = 100 if r.kind == "share" else 1
    print(
        f"  {r.signal:6s} {r.measure:22s} {k * r.penk:7.2f} | {k * r.nonpenk:7.2f}   over cells p {r.p_cell:.3f}, "
        f"per mouse p {r.p_mouse:.3f} (n {int(r.n_units)})"
    )
print(
    f"  {len(c)} comparisons: {int((c.p_mouse < 0.05).sum())} at p < 0.05 per mouse, "
    f"{int((c.p_cell < 0.05).sum())} over cells, {int(((c.p_mouse < 0.05) & (c.p_cell < 0.05)).sum())} in both"
)
