"""Summary of encoding/shared.py: other cells as a predictor, and shapes that the cells share.

Part 1, over the cell bodies that have enough other cells: the share of held-out variance and
deviance accounted for by the behaviour, by the other cells and by both; the share of cells in
which the other cells add to the behaviour and the behaviour adds to the other cells (p < 0.05
in the signed-rank test over blocks of held-out time, with the check on the cell bodies of
another mouse); and the two cell types on these measures.

Part 2: held-out gain of a model with K shared shapes against the separate model of each cell,
and what the first shapes are made of (share of each group of regressors in a shape).

Shares of cells and differences come with the bootstrap of cell_level.py (mice, then cells).
Writes results/main-findings/encoding/shared-summary.csv and shared-celltype.csv; prints tables.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from cell_level import group_difference_test, mean_difference_test, share_test  # noqa: E402
from mouse_level import stratified_permutation  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "encoding"
BINS = ("0", "1", "5", "30")
GROUPS = ("turn", "heading", "place", "conj", "walls", "speed", "light")
MIN_UNIT, N_BOOT = 5, 2000
rows: list[dict] = []
ct: list[dict] = []

d = pd.read_csv(OUT / "shared-rois.csv", dtype={"animal": str})
d["unit"] = d.animal + "-" + d.fibre
rank = pd.read_csv(OUT / "shared-rank.csv", dtype={"animal": str})


def share(x: pd.DataFrame, col: str, signal: str, measure: str) -> dict:
    q = x[x[col].notna()]
    t = share_test(q[col] < 0.05, q.animal, 0.05, n_boot=N_BOOT)
    g = (q[col] < 0.05).groupby(q.unit.to_numpy()).agg(["mean", "size"])
    g = g[g["size"] >= MIN_UNIT]
    r = dict(
        signal=signal,
        measure=measure,
        est=t["est"],
        lo=t["lo"],
        hi=t["hi"],
        n=t["n_cells"],
        n_mice=t["n_mice"],
        units_above=int((g["mean"] > 0.05).sum()),
        n_units=len(g),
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
            n_penk=c["n_cells"][1],
            n_nonpenk=c["n_cells"][0],
            n_units=m["n"],
        )
    )


for signal in ("spikes", "events"):
    real = d[(d.signal == signal) & (d.data == "real") & d.gain_both.notna()]
    moved = d[(d.signal == signal) & (d.data == "other") & d.gain_both.notna()]
    everyone = d[(d.signal == signal) & (d.data == "real")]
    print(
        f"\n==================== {signal}: {len(real)} of {len(everyone)} cell bodies have other cells "
        f"to predict from ({real.animal.nunique()} mice; other cells per cell median {real.n_peers.median():.0f})"
    )
    out = []
    for name, label in (
        ("peer_unique", "other cells beyond behaviour"),
        ("beh_unique", "behaviour beyond other cells"),
    ):
        r = share(moved, f"p_{name}", signal, f"check_{name}")
        out.append(f"{label} {100 * r['est']:.1f} % ({100 * r['lo']:.0f} to {100 * r['hi']:.0f})")
    print("check, cell bodies of another mouse (the light schedule is shared): " + "; ".join(out))
    print("cells at p < 0.05 over blocks of held-out time")
    for name, label in (
        ("beh", "behaviour"),
        ("peer", "other cells"),
        ("peer_unique", "other cells beyond behaviour"),
        ("beh_unique", "behaviour beyond other cells"),
    ):
        r = share(real, f"p_{name}", signal, f"pass_{name}")
        print(
            f"  {label:30s} {100 * r['est']:4.1f} % ({100 * r['lo']:.0f} to {100 * r['hi']:.0f}) "
            f"units {r['units_above']}/{r['n_units']}  median {real[f'gain_{name}'].median():+.3f} bits"
        )
    print("held-out activity accounted for, median over cells (25th to 75th percentile)")
    for b in ("dev", *BINS):
        cols = {n: (f"dev_{n}" if b == "dev" else f"ev_{n}_{b}") for n in ("beh", "peer", "both")}
        q = {n: real[c].quantile([0.25, 0.5, 0.75]) for n, c in cols.items()}
        t = mean_difference_test(real[cols["both"]], real[cols["beh"]], real.animal, n_boot=N_BOOT)
        top = real[cols["both"]].quantile(0.9)
        name = "deviance" if b == "dev" else "variance, frames" if b == "0" else f"variance, {b} s"
        for n in cols:
            rows.append(
                dict(
                    signal=signal,
                    measure=f"{cols[n]}",
                    est=q[n][0.5],
                    lo=q[n][0.25],
                    hi=q[n][0.75],
                    n=len(real),
                )
            )
        rows.append(
            dict(
                signal=signal,
                measure=f"{cols['both']}_minus_beh",
                est=t["est"],
                lo=t["lo"],
                hi=t["hi"],
                n=t["n_cells"],
            )
        )
        print(
            f"  {name:17s} behaviour {100 * q['beh'][0.5]:5.1f} % | other cells {100 * q['peer'][0.5]:5.1f} % | "
            f"both {100 * q['both'][0.5]:5.1f} % ({100 * q['both'][0.25]:.1f} to {100 * q['both'][0.75]:.1f}); "
            f"mean gain of both over behaviour {100 * t['est']:+.1f} points ({100 * t['lo']:+.1f} to {100 * t['hi']:+.1f}); "
            f"best tenth above {100 * top:.0f} %"
        )
    for col, name, flag in (
        ("p_peer_unique", "pass_peer_unique", True),
        ("gain_peer_unique", "gain_peer_unique", False),
        ("ev_peer_5", "ev_peer_5", False),
        ("ev_both_5", "ev_both_5", False),
        ("ev_both_30", "ev_both_30", False),
    ):
        celltype(real, col, signal, name, flag)
    # ---- shared shapes
    k = rank[rank.signal == signal].merge(
        everyone[["exp_id", "roi", "gain_beh", "ev_beh_5", "animal"]].rename(
            columns={"animal": "mouse"}
        ),
        on=["exp_id", "roi"],
    )
    k = k[k.gain.notna() & k.gain_beh.notna()]
    print(
        f"shared shapes: held-out gain over drift alone, bits per unit of activity ({k.roi.size // k['rank'].nunique()} cells)"
    )
    print(
        f"  separate model per cell: median {k[k['rank'] == k['rank'].min()].gain_beh.median():+.3f}"
    )
    for r_, g in k.groupby("rank"):
        t = mean_difference_test(g.gain, g.gain_beh, g.mouse, n_boot=N_BOOT)
        rows.append(
            dict(
                signal=signal,
                measure=f"rank_{r_}_minus_cell",
                est=t["est"],
                lo=t["lo"],
                hi=t["hi"],
                n=t["n_cells"],
                median=float(g.gain.median()),
                better=float((g.gain > g.gain_beh).mean()),
            )
        )
        print(
            f"  {r_:2d} shared shapes: median {g.gain.median():+.3f}; mean difference from the separate model "
            f"{t['est']:+.3f} ({t['lo']:+.3f} to {t['hi']:+.3f}); better in {100 * (g.gain > g.gain_beh).mean():.0f} % of cells; "
            f"variance over 5 s {100 * g.ev_5.median():.1f} % (separate {100 * g.ev_beh_5.median():.1f} %)"
        )
    z = np.load(OUT / f"shared-shapes-{signal}.npz")
    sv = z["singular_values"] ** 2
    print(
        "  what the first shapes are made of (share of the shape in each group of regressors); "
        f"the first five hold {100 * sv[:5].sum() / sv.sum():.0f} % of the coefficients of all cells"
    )
    for i in range(5):
        u = z["shapes"][:, i]
        part = {g: float((u[z[f"cols_{g}"]] ** 2).sum()) for g in GROUPS}
        print(
            f"    shape {i + 1} ({100 * sv[i] / sv.sum():4.1f} %): "
            + ", ".join(
                f"{g} {100 * v:.0f} %" for g, v in sorted(part.items(), key=lambda kv: -kv[1])[:4]
            )
        )

pd.DataFrame(rows).to_csv(OUT / "shared-summary.csv", index=False)
c = pd.DataFrame(ct)
c.to_csv(OUT / "shared-celltype.csv", index=False)
print("\n==================== cell types (Penk+ | Penk-negative CamKII+)")
for r in c.itertuples():
    s = 100 if r.kind == "share" or r.measure.startswith("ev_") else 1
    print(
        f"  {r.signal:6s} {r.measure:18s} {s * r.penk:7.2f} | {s * r.nonpenk:7.2f}   over cells p {r.p_cell:.3f}, "
        f"per mouse p {r.p_mouse:.3f} (n {int(r.n_units)})"
    )
