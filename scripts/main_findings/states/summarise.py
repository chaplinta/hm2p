"""Summaries of activity_by_state.py: state, light, cell type.

Unit = animal under one fibre (5 or more cells). One movement state against another and light
against dark are within-cell contrasts: mean over cells in one condition divided by the mean in
the other (each cell divided by its own mean), with a bootstrap that resamples mice and then
cells within each mouse (cell_level.py; Saravanan et al. 2020,
Neurons, Behavior, Data analysis, and Theory 3(5), PMID 33644783, preprint doi:10.1101/819334).
Cell type within fibre (and fibre within cell type): exact stratified permutation test on the
unit medians. Behaviour, which has one value per recording, is compared across units with the
exact Wilcoxon signed-rank test. Exploratory; no correction applied.
"""

import os
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import animal_of, cell_test, ratio_test  # noqa: E402

OUT = Path(
    (
        os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
        + "/results/main-findings/states"
    )
)
cells = pd.read_csv(OUT / "cells.csv")
ses = pd.read_csv(OUT / "sessions.csv")
MIN_CELLS = 5
pd.set_option("display.width", 250)


def stratified(v, group, strata, a):
    parts = []
    for s in sorted(set(strata)):
        m = (strata == s) & ~np.isnan(v)
        x, g = v[m], (group[m] == a)
        if g.sum() == 0 or (~g).sum() == 0:
            continue
        parts.append((rankdata(x) / (len(x) + 1), g))
    if not parts:
        return np.nan, np.nan
    stat = lambda sel: sum(r[i].sum() - len(i) * r.mean() for (r, _), i in zip(parts, sel))  # noqa: E731
    obs = stat([np.flatnonzero(g) for _, g in parts])
    null = np.array(
        [
            stat([np.array(c) for c in sel])
            for sel in product(*[combinations(range(len(r)), int(g.sum())) for r, g in parts])
        ]
    )
    cd = [np.mean([np.sign(p_ - q_) for p_ in r[g] for q_ in r[~g]]) for r, g in parts]
    return float(np.mean(np.abs(null) >= abs(obs) - 1e-12)), float(np.mean(cd))


def paired(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 6 or np.allclose(a[m], b[m]):
        return np.nan
    return float(wilcoxon(a[m], b[m], mode="exact" if m.sum() <= 25 else "auto").pvalue)


def ratio_text(r):
    """A cell-level ratio of means as text: estimate, interval, p, counts."""
    return (
        f"{r['est']:.2f} times ({r['lo']:.2f} to {r['hi']:.2f}), p={r['p']:.4f}, "
        f"{r['n_cells']} cells of {r['n_mice']} mice"
    )


def index_text(r):
    """A cell-level median index or difference as text: estimate, interval, p, counts."""
    return (
        f"{r['est']:+.3f} ({r['lo']:+.3f} to {r['hi']:+.3f}), p={r['p']:.4f}, "
        f"{r['n_cells']} cells of {r['n_mice']} mice"
    )


for sig in ("spk", "evt"):
    mean = cells["spk_mean_hz"] if sig == "spk" else cells["evt_frac"]
    cells[f"{sig}_mean"] = mean
    for s in ("still", "spot", "travel"):
        for l in ("all", "light", "dark"):
            cells[f"n{sig}_{s}_{l}"] = np.where(mean > 0, cells[f"{sig}_{s}_{l}"] / mean, np.nan)
    cells[f"{sig}_light_idx"] = (cells[f"{sig}_light"] - cells[f"{sig}_dark"]) / (
        cells[f"{sig}_light"] + cells[f"{sig}_dark"]
    )
    for s in ("still", "spot", "travel"):
        a, b = cells[f"{sig}_{s}_light"], cells[f"{sig}_{s}_dark"]
        cells[f"{sig}_light_idx_{s}"] = np.where((a + b) > 0, (a - b) / (a + b), np.nan)
for a, b in (("travel", "still"), ("spot", "still"), ("travel", "spot")):
    cells[f"up_{a}_{b}"] = ((cells[f"p_{a}_{b}"] < 0.05) & (cells[f"idx_{a}_{b}"] > 0)).where(
        cells[f"p_{a}_{b}"].notna()
    )
    cells[f"down_{a}_{b}"] = ((cells[f"p_{a}_{b}"] < 0.05) & (cells[f"idx_{a}_{b}"] < 0)).where(
        cells[f"p_{a}_{b}"].notna()
    )
    cells[f"didx_{a}_{b}_light_minus_dark"] = (
        cells[f"idx_{a}_{b}_light"] - cells[f"idx_{a}_{b}_dark"]
    )

for kind in ("soma", "dend"):
    c = cells[cells.kind == kind]
    every, mouse = c, animal_of(c.unit)  # all cells of this kind, for the cell-level tests
    n = c.groupby("unit").size()
    units = n[n >= MIN_CELLS].index
    c = c[c.unit.isin(units)]
    info = c.groupby("unit")[["celltype", "fibre"]].first()
    print(
        f"\n================ {kind}: {len(c)} cells, {len(units)} units ({info.groupby(['celltype', 'fibre']).size().to_dict()})"
    )
    med = c.groupby("unit").median(numeric_only=True)
    frac = c.groupby("unit")[[k for k in c.columns if k.startswith(("up_", "down_"))]].mean()

    print(
        "\n-- Q1 rate in each state, as a ratio to the cell's own mean (median over units of the unit median; then all cells pooled)"
    )
    for sig, label in (("spk", "CASCADE spikes"), ("evt", "share of frames inside a V&H event")):
        v = {s: med[f"n{sig}_{s}_all"].to_numpy() for s in ("still", "spot", "travel")}
        print(
            f"  {label}: still {np.nanmedian(v['still']):.2f}, on the spot {np.nanmedian(v['spot']):.2f}, travelling {np.nanmedian(v['travel']):.2f}"
            f" | pooled cells: {c[f'n{sig}_still_all'].median():.2f}, {c[f'n{sig}_spot_all'].median():.2f}, {c[f'n{sig}_travel_all'].median():.2f}"
        )
        for a, b in (("travel", "still"), ("spot", "still"), ("travel", "spot")):
            r = ratio_test(every[f"n{sig}_{a}_all"], every[f"n{sig}_{b}_all"], mouse)
            print(
                f"     {a} vs {b}, all cells: {ratio_text(r)}"
                f" | units with {a}>{b}: {int(np.sum(v[a] > v[b]))}/{int(np.sum(np.isfinite(v[a] - v[b])))}"
            )
    print("  single cells (circular-shift test, p < 0.05; 2.5 % expected each way by chance):")
    for a, b in (("travel", "still"), ("spot", "still"), ("travel", "spot")):
        ok = c[f"p_{a}_{b}"].notna()
        print(
            f"     {a} vs {b}: {100 * c.loc[ok, f'up_{a}_{b}'].mean():.0f} % higher in {a}, {100 * c.loc[ok, f'down_{a}_{b}'].mean():.0f} % higher in {b} (n={int(ok.sum())}); median index {c[f'idx_{a}_{b}'].median():+.2f}"
        )
    best = c[["nspk_still_all", "nspk_spot_all", "nspk_travel_all"]].dropna()
    print(
        "     state with the highest rate, share of cells:",
        (best.idxmax(axis=1).str.split("_").str[1].value_counts(normalize=True) * 100)
        .round(0)
        .to_dict(),
    )

    print("\n-- Q2 light against dark")
    for sig in ("spk", "evt"):
        li = med[f"{sig}_light_idx"].to_numpy()
        own = np.where(every[f"{sig}_mean"] > 0, every[f"{sig}_mean"], np.nan)
        r = ratio_test(every[f"{sig}_light"] / own, every[f"{sig}_dark"] / own, mouse)
        print(
            f"  {sig}: light against dark, all cells {ratio_text(r)}"
            f" | unit medians of the light index positive in {int(np.sum(li > 0))}/{int(np.isfinite(li).sum())}"
        )
        for s in ("still", "spot", "travel"):
            r = ratio_test(every[f"n{sig}_{s}_light"], every[f"n{sig}_{s}_dark"], mouse)
            print(f"     within {s}: {ratio_text(r)}")
    for a, b in (("travel", "still"), ("spot", "still"), ("travel", "spot")):
        x, y = med[f"idx_{a}_{b}_light"].to_numpy(), med[f"idx_{a}_{b}_dark"].to_numpy()
        r = cell_test(every[f"didx_{a}_{b}_light_minus_dark"], mouse)
        print(
            f"  {a} vs {b} index, unit medians in light {np.nanmedian(x):+.2f}, in dark {np.nanmedian(y):+.2f};"
            f" light minus dark, median cell {index_text(r)}"
        )

    print(
        "\n-- Q3 cell type within fibre, and fibre within cell type (unit medians; effect = Cliff's delta, + = non-Penk or TFB larger)"
    )
    t, f = info.celltype.reindex(med.index).to_numpy(), info.fibre.reindex(med.index).to_numpy()
    rows = []
    table = pd.concat([med, frac.add_prefix("share_")], axis=1)
    keys = [
        "nspk_still_all",
        "nspk_spot_all",
        "nspk_travel_all",
        "idx_travel_still",
        "idx_spot_still",
        "idx_travel_spot",
        "nevt_still_all",
        "nevt_spot_all",
        "nevt_travel_all",
        "share_up_travel_still",
        "share_up_spot_still",
        "share_up_travel_spot",
        "share_down_travel_spot",
        "spk_light_idx",
        "spk_light_idx_still",
        "spk_light_idx_spot",
        "spk_light_idx_travel",
        "didx_travel_still_light_minus_dark",
        "didx_travel_spot_light_minus_dark",
        "spk_mean_hz",
    ]
    for k in keys:
        v = table[k].to_numpy(float)
        pc, ec = stratified(v, t, f, "nonpenk")
        pf, ef = stratified(v, f, t, "TFB")
        g = {
            f"{tt}_{ff}": np.nanmedian(v[(t == tt) & (f == ff)])
            if ((t == tt) & (f == ff)).any()
            else np.nan
            for tt in ("penk", "nonpenk")
            for ff in ("SFB", "TFB")
        }
        rows.append(
            dict(
                measure=k,
                **{a: round(b, 3) for a, b in g.items()},
                celltype_effect=round(ec, 2),
                celltype_p=round(pc, 3),
                fibre_effect=round(ef, 2),
                fibre_p=round(pf, 3),
            )
        )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"tests-{kind}.csv", index=False)
    print(d.to_string(index=False))
    table.join(info).to_csv(OUT / f"unit-medians-{kind}.csv")

print("\n================ behaviour, light against dark (sessions averaged within unit)")
u = ses.groupby("unit").mean(numeric_only=True)
for s in ("still", "spot", "travel"):
    a, b = u[f"frac_{s}_light"].to_numpy(), u[f"frac_{s}_dark"].to_numpy()
    print(
        f"  share of time {s}: light {np.median(a):.3f}, dark {np.median(b):.3f} (paired p={paired(a, b):.3f}, higher in light in {int(np.sum(a > b))}/{len(a)})"
    )
for k in ("head_speed_moving", "disp_travel"):
    a, b = u[f"{k}_light"].to_numpy(), u[f"{k}_dark"].to_numpy()
    print(
        f"  {k}: light {np.nanmedian(a):.2f}, dark {np.nanmedian(b):.2f} (paired p={paired(a, b):.3f})"
    )
print(
    "\n================ within long runs (4 s or more), soma rate over session mean: first third, middle, last third (median over sessions)"
)
for s in ("still", "spot", "travel"):
    x = ses[[f"{s}_first", f"{s}_mid", f"{s}_last"]].dropna()
    print(
        f"  {s}: {x.median().round(2).tolist()} (sessions {len(x)}; first vs last p={paired(x.iloc[:, 0].to_numpy(), x.iloc[:, 2].to_numpy()):.3f})"
    )
print(
    "\nruns per session (median):",
    {
        s: (int(ses[f"n_runs_{s}"].median()), round(ses[f"median_run_s_{s}"].median(), 1))
        for s in ("still", "spot", "travel")
    },
)
