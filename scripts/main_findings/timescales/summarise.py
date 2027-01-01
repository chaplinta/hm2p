"""Time constants of the cell bodies and of the behaviour, with their tests (timescales).

Reads the tables and curves of timescales/autocorrelation.py. One cell body has too few
calcium events for a time constant of its own (timescales_stats.py), so every time constant
of the cells is that of the autocorrelation averaged over cells, each cell with the same
weight, fitted from 1.5 s. Its interval and p value come from the bootstrap over mice and
then cells (``cell_level.cell_test``), with the fit repeated on every resample.

cell bodies    all mice; without the mouse with GCaMP8f (1115816) and that mouse alone; fitted
               from 1.0, 2.0 and 3.0 s as a check that the first lag is beyond the smoothing
               of CASCADE (the time constant should not depend on it); per mouse; and the
               value of the mean autocorrelation at ``AT_LAGS``, which needs no fit
event onsets   the same fits for the autocorrelation of the onsets of the calcium events,
               which holds no smoothing and nothing of the time course of one event
behaviour      median over recordings of the time constant of speed, angular head velocity
               and heading, of their autocorrelation at ``AT_LAGS``, and of the median stay in
               each movement state
across mice    rank correlation over mice (five cell bodies or more) of the summed
               autocorrelation of the cell bodies with that of speed and of heading
cells against behaviour   per recording with ``MIN_EVENTS_POOLED`` events or more: log of the
               time constant of the mean over its cells over that of the behaviour; median
               over recordings, bootstrap over mice and then recordings
conditions     lights on against off (lags to 20 s and to 45 s) and still against moving
               (lags to 10 s), from stretches of equal lengths: log ratio of the two time
               constants, bootstrap over mice and then cells
cell types     Penk-negative CamKII+ minus Penk+, log of the time constant: bootstrap over the
               mice of each type and then cells, and every way of giving the cell types to the
               mice (``timescales_stats.group_curve_test``); one value per mouse, exact
               permutation (``mouse_level.stratified_permutation``); and over the cells with
               enough events for a fit of their own (``cell_level.group_difference_test``),
               if both types have two mice with such cells
without a fit  the autocorrelation of each cell summed over lags of 1.5 to 10 s (``area_s``
               of cells.csv), which exists for every cell: its mean over cells; lights on
               minus off and still minus moving, paired (``cell_level.mean_difference_test``);
               and the cell types (``cell_level.group_difference_test`` with
               ``group_shuffle_check``, and one value per mouse with five cells or more). It
               follows the time constant and the share of the variance in the slow part alike
model          (when timescales/residual.py has run) time constant of the mean
               autocorrelation of the rate on the frames of the encoding model, of the rate
               the model predicts and of the residual; residual against observed as for the
               conditions; the share of the autocovariance of the observed rate that it has
               in common with the prediction (``shared``), summed over lags of 1.5 to 10 s and
               at single lags, as the ratio of the means over cells; and the same ratio for
               the autocovariance of the residual and of the prediction, which both hold the
               error of the model (timescales/residual.py)
population     (when timescales/population.py has run) for each of the first three
               components of the rate and of what the model leaves: time constant of the mean
               autocorrelation over recordings and its value at single lags (bootstrap over
               mice, then recordings); and the first component against the mean over the
               single cell bodies of the same recording
single cells   how many have ``MIN_EVENTS_CELL`` events; rank correlation of the time constant
               of a cell between the two halves of its recording; rank correlation of its
               autocorrelation at 2 and 10 s with ``ac_2s`` and ``ac_10s`` of celltype/basic.py

Outputs in results/main-findings/timescales: ``summary.csv`` (one row per result) and
``mice.csv`` (one row per mouse). Local.

Usage: PYTHONPATH=src python scripts/main_findings/timescales/summarise.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
import timescales_stats as ts  # noqa: E402
from cell_level import (  # noqa: E402
    cell_test,
    group_difference_test,
    group_shuffle_check,
    mean_difference_test,
    ratio_of_means,
    ratio_test,
)
from mouse_level import stratified_permutation  # noqa: E402

F = ROOT / "results" / "main-findings"
OUT = F / "timescales"
N_BOOT = 2000
FIRST = ts.FIRST_LAG_S
GCAMP8 = "8f"
AT_LAGS = (1.5, 3.0, 5.0, 10.0, 20.0, 60.0)  # s

cells = pd.read_csv(OUT / "cells.csv", dtype={"animal": str})
recs = pd.read_csv(OUT / "recordings.csv", dtype={"animal": str})
z = np.load(OUT / "curves.npz")
lags = z["lags"].astype(float)
animals = cells.animal.to_numpy()
rows: list[dict] = []


def add(measure: str, **values) -> dict:
    rows.append(dict(measure=measure, **values))
    return rows[-1]


def tau(curve, last: float, first: float = FIRST) -> float:
    return ts.fit_exponential(lags, curve, first, last)["tau"]


def window(last: float, first: float = FIRST) -> np.ndarray:
    return (lags >= first) & (lags <= last)


def tau_of_rows(last: float):
    """Statistic for the bootstrap: time constant of the mean of the resampled rows."""
    lag = lags[window(last)]
    return lambda v: ts.fit_exponential(lag, v.mean(axis=0), FIRST, last)["tau"]


def log_ratio_of_rows(last: float):
    """Statistic for two conditions side by side in the columns: log of tau(a) / tau(b)."""
    lag = lags[window(last)]
    n = lag.size

    def stat(v: np.ndarray) -> float:
        m = v.mean(axis=0)
        a = ts.fit_exponential(lag, m[:n], FIRST, last)["tau"]
        b = ts.fit_exponential(lag, m[n:], FIRST, last)["tau"]
        return float(np.log(a / b))

    return stat


def tested(values, clusters, statistic) -> dict:
    """``cell_test``; no numbers when fewer than two mice have a value."""
    try:
        return cell_test(values, clusters, statistic, n_boot=N_BOOT)
    except ValueError:
        return dict(est=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n_cells=0, n_mice=0)


def over_recordings(v: np.ndarray) -> dict:
    """Median over recordings with its bootstrap (mice, then recordings)."""
    return tested(v, recs.animal.to_numpy(), np.median)


def counts(mask: np.ndarray) -> dict:
    return dict(
        n_cells=int(mask.sum()),
        n_mice=int(cells.animal[mask].nunique()),
        n_recordings=int(cells.exp_id[mask].nunique()),
    )


# ---- cell bodies: time constant of the mean autocorrelation
all_cells = z["cells"].astype(float)
has = np.isfinite(all_cells[:, window(60.0)]).all(axis=1)
seven = (cells.gcamp != GCAMP8).to_numpy()
for suffix, last in (("", 60.0), ("_20", 20.0)):
    w = window(last)
    for name, mask in (("", has), ("_gcamp7f", has & seven)):
        r = cell_test(all_cells[mask][:, w], animals[mask], tau_of_rows(last), n_boot=N_BOOT)
        f = ts.fit_exponential(lags, ts.mean_curve(all_cells[mask]), FIRST, last)
        add(
            f"tau_cells{suffix}{name}",
            est=r["est"],
            lo=r["lo"],
            hi=r["hi"],
            amp=f["amp"],
            offset=f["offset"],
            r2=f["r2"],
            test="bootstrap over mice, then cells",
            **counts(mask),
        )
    eight = has & ~seven
    add(
        f"tau_cells{suffix}_gcamp8f",
        est=tau(ts.mean_curve(all_cells[eight]), last),
        **counts(eight),
    )
    for first in (1.0, 2.0, 3.0):
        add(
            f"tau_cells{suffix}_from_{first:g}s",
            est=tau(ts.mean_curve(all_cells[has]), last, first),
            **counts(has),
        )

for at in AT_LAGS:
    r = cell_test(all_cells[:, lags == at][:, 0], animals, np.mean, n_boot=N_BOOT)
    add(
        f"r_cells_{at:g}s",
        est=r["est"],
        lo=r["lo"],
        hi=r["hi"],
        n_cells=r["n_cells"],
        n_mice=r["n_mice"],
        test="mean over cells; bootstrap over mice, then cells",
    )

# ---- onsets of the calcium events: no smoothing, nothing of the course of one event
onsets = z["cells_onsets"].astype(float)
has_onsets = np.isfinite(onsets[:, window(60.0)]).all(axis=1)
for suffix, last in (("", 60.0), ("_20", 20.0)):
    r = cell_test(
        onsets[has_onsets][:, window(last)], animals[has_onsets], tau_of_rows(last), n_boot=N_BOOT
    )
    f = ts.fit_exponential(lags, ts.mean_curve(onsets[has_onsets]), FIRST, last)
    add(
        f"tau_onsets{suffix}",
        est=r["est"],
        lo=r["lo"],
        hi=r["hi"],
        amp=f["amp"],
        offset=f["offset"],
        r2=f["r2"],
        test="bootstrap over mice, then cells",
        **counts(has_onsets),
    )
    for first in (1.0, 2.0, 3.0):
        add(
            f"tau_onsets{suffix}_from_{first:g}s",
            est=tau(ts.mean_curve(onsets[has_onsets]), last, first),
            **counts(has_onsets),
        )

# ---- per mouse
mice = []
for a, g in cells.groupby("animal"):
    i = g.index.to_numpy()
    row = dict(
        animal=a,
        celltype=g.celltype.iloc[0],
        gcamp=g.gcamp.iloc[0],
        n_cells=len(g),
        n_events=int(g.n_events.sum()),
        enough_events=bool(g.n_events.sum() >= ts.MIN_EVENTS_POOLED),
        tau_s=tau(ts.mean_curve(all_cells[i]), 60.0),
        tau_20_s=tau(ts.mean_curve(all_cells[i]), 20.0),
    )
    for key, last in (("light", 20.0), ("dark", 20.0), ("still", 10.0), ("moving", 10.0)):
        row[f"tau_{key}_s"] = tau(ts.mean_curve(z[f"cells_{key}"][i].astype(float)), last)
    mice.append(row)
mice = pd.DataFrame(mice)
mice.to_csv(OUT / "mice.csv", index=False)

# ---- behaviour, per recording
rec_animals = recs.animal.to_numpy()
for name in ("speed", "ahv", "abs_ahv", "heading"):
    for suffix in ("", "_20"):
        v = recs[f"tau_{name}{suffix}_s"].to_numpy()
        r = over_recordings(v)
        add(
            f"tau_{name}{suffix}",
            est=r["est"],
            lo=r["lo"],
            hi=r["hi"],
            min=float(np.nanmin(v)),
            max=float(np.nanmax(v)),
            r2=float(np.nanmedian(recs[f"r2_{name}{suffix}"])),
            n_recordings=int(np.isfinite(v).sum()),
            n_mice=r["n_mice"],
            test="median over recordings; bootstrap over mice, then recordings",
        )
    for at in (0.5, *AT_LAGS):  # 0.5 s as well: the behaviour is not smoothed by CASCADE
        v = z[name].astype(float)[:, lags == at][:, 0]
        r = over_recordings(v)
        add(
            f"r_{name}_{at:g}s",
            est=r["est"],
            lo=r["lo"],
            hi=r["hi"],
            min=float(np.nanmin(v)),
            max=float(np.nanmax(v)),
            n_recordings=int(np.isfinite(v).sum()),
            n_mice=r["n_mice"],
            test="median over recordings; bootstrap over mice, then recordings",
        )
for label in ("still", "on_the_spot", "travelling"):
    v = recs[f"stay_median_{label}_s"].to_numpy()
    r = over_recordings(v)
    add(
        f"stay_median_{label}",
        est=r["est"],
        lo=r["lo"],
        hi=r["hi"],
        min=float(np.nanmin(v)),
        max=float(np.nanmax(v)),
        mean=float(np.nanmedian(recs[f"stay_mean_{label}_s"])),
        n_recordings=int(np.isfinite(v).sum()),
        n_mice=r["n_mice"],
        test="median over recordings; bootstrap over mice, then recordings",
    )

# ---- cell bodies against behaviour, per recording with enough events
enough = recs[recs.enough_events]
for name in ("speed", "abs_ahv", "heading"):
    d = np.log(enough.tau_cells_s / enough[f"tau_{name}_s"]).to_numpy()
    ok = np.isfinite(d)
    r = tested(d[ok], enough.animal.to_numpy()[ok], np.median)
    per = pd.Series(d[ok]).groupby(enough.animal.to_numpy()[ok]).median()
    add(
        f"tau_cells_over_{name}",
        est=float(np.exp(r["est"])),
        lo=float(np.exp(r["lo"])),
        hi=float(np.exp(r["hi"])),
        p=r["p"],
        n_recordings=int(ok.sum()),
        n_mice=r["n_mice"],
        mice_above=int((per > 0).sum()),
        test="median log ratio over recordings against 0; bootstrap over mice, then recordings",
    )

# ---- across mice: summed autocorrelation (1.5 to 10 s) of the cell bodies and of the behaviour
summed = (lags >= FIRST) & (lags <= 10.0)
per_mouse = cells.groupby("animal").area_s.agg(["mean", "size"])
per_mouse = per_mouse[per_mouse["size"] >= 5]
for name in ("speed", "heading"):
    beh = pd.Series(z[name].astype(float)[:, summed].sum(axis=1) * 0.1).groupby(rec_animals).mean()
    both = pd.concat([per_mouse["mean"], beh.rename("behaviour")], axis=1).dropna()
    sr = spearmanr(both["mean"], both["behaviour"])
    add(
        f"mice_area_cells_with_{name}",
        est=float(sr.statistic),
        p=float(sr.pvalue),
        n_mice=len(both),
        test="Spearman rank correlation over mice of the autocorrelation summed over lags of "
        f"1.5 to 10 s: mean over the cell bodies of a mouse against {name} (mean over its "
        "recordings)",
    )


# ---- conditions, from stretches of equal lengths
def two_curves(name, ca, cb, last: float, label: str, clusters=None) -> None:
    """Log ratio of the time constants of two sets of curves of the same units (a over b).

    The units are the cell bodies, or recordings when ``clusters`` gives the mouse of each.
    """
    of_cells = clusters is None
    cl = animals if of_cells else np.asarray(clusters)
    w = window(last)
    va, vb = np.asarray(ca, dtype=float)[:, w], np.asarray(cb, dtype=float)[:, w]
    ok = np.isfinite(va).all(axis=1) & np.isfinite(vb).all(axis=1)
    r = tested(np.hstack([va[ok], vb[ok]]), cl[ok], log_ratio_of_rows(last))
    lag = lags[w]
    per = [
        (
            ts.fit_exponential(lag, va[ok & (cl == m)].mean(axis=0), FIRST, last)["tau"],
            ts.fit_exponential(lag, vb[ok & (cl == m)].mean(axis=0), FIRST, last)["tau"],
        )
        for m in sorted(set(cl[ok].tolist()))
    ]
    per = np.array([p for p in per if np.isfinite(p).all()])
    add(
        name,
        est=float(np.exp(r["est"])),
        lo=float(np.exp(r["lo"])),
        hi=float(np.exp(r["hi"])),
        p=r["p"],
        tau_a=ts.fit_exponential(lag, va[ok].mean(axis=0), FIRST, last)["tau"],
        tau_b=ts.fit_exponential(lag, vb[ok].mean(axis=0), FIRST, last)["tau"],
        mice_above=int((per[:, 0] > per[:, 1]).sum()) if per.size else 0,
        mice_with_both=int(len(per)),
        test=f"log ratio of the time constants ({label}) against 0, lags to {last:g} s; "
        f"bootstrap over mice, then {'cells' if of_cells else 'recordings'}",
        **(
            counts(ok)
            if of_cells
            else dict(n_recordings=int(ok.sum()), n_mice=len(set(cl[ok].tolist())))
        ),
    )


def condition(name: str, a: str, b: str, last: float) -> None:
    two_curves(name, z[f"cells_{a}"], z[f"cells_{b}"], last, f"{a} over {b}")


condition("tau_light_over_dark_20", "light", "dark", 20.0)
condition("tau_light_over_dark_45", "light", "dark", 45.0)
condition("tau_still_over_moving_10", "still", "moving", 10.0)

# ---- cell types: Penk-negative CamKII+ minus Penk+
for suffix, last in (("", 60.0), ("_20", 20.0)):
    w = window(last)
    lag = lags[w]

    def log_tau(curve, lag=lag, last=last) -> float:
        return float(np.log(ts.fit_exponential(lag, curve, FIRST, last)["tau"]))

    for name, mask in (("", has), ("_gcamp7f", has & seven)):
        g = ts.group_curve_test(
            all_cells[mask][:, w],
            animals[mask],
            cells.celltype.to_numpy()[mask],
            "nonpenk",
            log_tau,
            n_boot=N_BOOT,
        )
        m = mice[mice.enough_events & (mice.gcamp != GCAMP8 if name else True)]
        m = m[np.isfinite(m[f"tau{suffix}_s"])]
        pm = stratified_permutation(
            np.log(m[f"tau{suffix}_s"]), m.celltype, np.zeros(len(m), dtype=int), "nonpenk"
        )
        add(
            f"celltype_tau{suffix}{name}",
            est=float(np.exp(g["est"])),
            lo=float(np.exp(g["lo"])),
            hi=float(np.exp(g["hi"])),
            p=g["p"],
            p_shuffle=g["p_shuffle"],
            n_shuffles=g["n_shuffles"],
            p_mouse=pm["p"],
            delta_mouse=pm["delta"],
            mice_per_mouse_test=pm["n"],
            tau_nonpenk=float(np.exp(g["value"][0])),
            tau_penk=float(np.exp(g["value"][1])),
            n_cells_nonpenk=g["n_cells"][0],
            n_cells_penk=g["n_cells"][1],
            n_mice_nonpenk=g["n_mice"][0],
            n_mice_penk=g["n_mice"][1],
            test="ratio of the time constants, Penk-negative CamKII+ over Penk+; bootstrap over "
            "the mice of each type, then cells; cell types shuffled over mice; per mouse",
        )
own = cells[cells.enough_events & np.isfinite(cells.tau_s)]
try:
    c = group_difference_test(
        np.log(own.tau_s), own.animal, own.celltype, "nonpenk", n_boot=N_BOOT
    )
    k = group_shuffle_check(np.log(own.tau_s), own.animal, own.celltype, "nonpenk", n_boot=1000)
    add(
        "celltype_tau_single_cells",
        est=float(np.exp(c["est"])),
        lo=float(np.exp(c["lo"])),
        hi=float(np.exp(c["hi"])),
        p=c["p"],
        p_shuffle=k["p_shuffle"],
        n_cells_nonpenk=c["n_cells"][0],
        n_cells_penk=c["n_cells"][1],
        n_mice_nonpenk=c["n_mice"][0],
        n_mice_penk=c["n_mice"][1],
        test="ratio of the geometric means of the time constants of single cells",
    )
except ValueError:
    add(
        "celltype_tau_single_cells",
        n_cells=len(own),
        n_mice=int(own.animal.nunique()),
        test=f"not made: fewer than two mice per cell type have a cell body with "
        f"{ts.MIN_EVENTS_CELL} events",
    )

# ---- the measure without a fit: autocorrelation summed over lags of 1.5 to 10 s, per cell
r = cell_test(cells.area_s.to_numpy(), animals, np.mean, n_boot=N_BOOT)
add(
    "area_cells",
    est=r["est"],
    lo=r["lo"],
    hi=r["hi"],
    p=r["p"],
    n_cells=r["n_cells"],
    n_mice=r["n_mice"],
    test="mean over cells against 0; bootstrap over mice, then cells",
)
for name, a, b in (
    ("light_minus_dark", "light", "dark"),
    ("still_minus_moving", "still", "moving"),
):
    va, vb = cells[f"area_{a}_s"].to_numpy(), cells[f"area_{b}_s"].to_numpy()
    ok = np.isfinite(va) & np.isfinite(vb)
    r = mean_difference_test(va[ok], vb[ok], animals[ok], n_boot=N_BOOT)
    per = pd.Series(va[ok] - vb[ok]).groupby(animals[ok]).mean()
    add(
        f"area_{name}",
        est=r["est"],
        lo=r["lo"],
        hi=r["hi"],
        p=r["p"],
        mean_a=float(va[ok].mean()),
        mean_b=float(vb[ok].mean()),
        mice_above=int((per > 0).sum()),
        test=f"mean over cells of {a} minus {b} against 0; bootstrap over mice, then cells",
        **counts(ok),
    )
for name, part in (("", cells), ("_gcamp7f", cells[cells.gcamp != GCAMP8])):
    part = part[np.isfinite(part.area_s)]
    c = group_difference_test(part.area_s, part.animal, part.celltype, "nonpenk", n_boot=N_BOOT)
    k = group_shuffle_check(part.area_s, part.animal, part.celltype, "nonpenk", n_boot=1000)
    per = part.groupby(["animal", "celltype"]).area_s.agg(["mean", "size"]).reset_index()
    per = per[per["size"] >= 5]
    pm = stratified_permutation(
        per["mean"], per.celltype, np.zeros(len(per), dtype=int), "nonpenk"
    )
    add(
        f"celltype_area{name}",
        est=c["est"],
        lo=c["lo"],
        hi=c["hi"],
        p=c["p"],
        p_shuffle=k["p_shuffle"],
        false_positive=k["false_positive"],
        n_shuffles=k["n_shuffles"],
        p_mouse=pm["p"],
        delta_mouse=pm["delta"],
        mice_per_mouse_test=pm["n"],
        mean_nonpenk=float(part.area_s[part.celltype == "nonpenk"].mean()),
        mean_penk=float(part.area_s[part.celltype == "penk"].mean()),
        n_cells_nonpenk=c["n_cells"][0],
        n_cells_penk=c["n_cells"][1],
        n_mice_nonpenk=c["n_mice"][0],
        n_mice_penk=c["n_mice"][1],
        test="difference of the means over cells, Penk-negative CamKII+ minus Penk+; bootstrap "
        "over the mice of each type, then cells; cell types shuffled over mice; per mouse",
    )

# ---- what the encoding model leaves (timescales/residual.py)
if (OUT / "curves-residual.npz").exists():
    zr = np.load(OUT / "curves-residual.npz")
    res = pd.read_csv(OUT / "residual-cells.csv", dtype={"animal": str})
    if not (res[["exp_id", "roi"]].to_numpy() == cells[["exp_id", "roi"]].to_numpy()).all():
        raise ValueError("residual-cells.csv is not in the order of cells.csv")
    for kind in ("observed", "predicted", "residual"):
        c = zr[kind].astype(float)
        for suffix, last in (("", 60.0), ("_20", 20.0)):
            ok = np.isfinite(c[:, window(last)]).all(axis=1)
            r = cell_test(c[ok][:, window(last)], animals[ok], tau_of_rows(last), n_boot=N_BOOT)
            f = ts.fit_exponential(lags, ts.mean_curve(c[ok]), FIRST, last)
            add(
                f"tau_model_{kind}{suffix}",
                est=r["est"],
                lo=r["lo"],
                hi=r["hi"],
                amp=f["amp"],
                offset=f["offset"],
                r2=f["r2"],
                test="bootstrap over mice, then cells",
                **counts(ok),
            )
    for last in (20.0, 60.0):
        two_curves(
            f"tau_residual_over_observed_{last:g}",
            zr["residual"],
            zr["observed"],
            last,
            "residual over observed",
        )
    for kind in ("residual", "predicted"):
        va, vb = res[f"area_{kind}_share_s"].to_numpy(), res.area_observed_s.to_numpy()
        ok = np.isfinite(va) & np.isfinite(vb)
        r = ratio_test(va[ok], vb[ok], animals[ok], n_boot=N_BOOT)
        per = pd.DataFrame(dict(a=va[ok], b=vb[ok])).groupby(animals[ok]).mean()
        add(
            f"share_of_area_{kind}",
            est=r["est"],
            lo=r["lo"],
            hi=r["hi"],
            p=r["p"],
            mice_above=int((per.a > per.b).sum()),
            test=f"autocovariance of the {kind} rate over that of the observed rate, both summed "
            "over lags of 1.5 to 10 s: ratio of the means over cells against 1; bootstrap over "
            "mice, then cells",
            **counts(ok),
        )
    va, vb = res.area_shared_share_s.to_numpy(), res.area_observed_s.to_numpy()
    ok = np.isfinite(va) & np.isfinite(vb)
    r = cell_test(
        np.column_stack([va[ok], vb[ok]]), animals[ok], ratio_of_means, 0.0, n_boot=N_BOOT
    )
    per = pd.DataFrame(dict(a=va[ok], b=vb[ok])).groupby(animals[ok]).mean()
    add(
        "share_of_area_shared",
        est=r["est"],
        lo=r["lo"],
        hi=r["hi"],
        p=r["p"],
        mice_above=int((per.a > 0).sum()),
        mouse_min=float((per.a / per.b).min()),
        mouse_max=float((per.a / per.b).max()),
        test="covariance of the observed rate with the held-out prediction over the "
        "autocovariance of the observed rate, both summed over lags of 1.5 to 10 s: ratio of "
        "the means over cells against 0; bootstrap over mice, then cells",
        **counts(ok),
    )
    for at in (1.5, 3.0, 5.0, 10.0, 20.0, 60.0):
        v = np.column_stack(
            [zr[k].astype(float)[:, lags == at][:, 0] for k in ("shared_share", "observed")]
        )
        ok = np.isfinite(v).all(axis=1)
        r = cell_test(v[ok], animals[ok], ratio_of_means, 0.0, n_boot=N_BOOT)
        add(
            f"share_shared_{at:g}s",
            est=r["est"],
            lo=r["lo"],
            hi=r["hi"],
            p=r["p"],
            test="covariance of the observed rate with the held-out prediction at that lag over "
            "the autocovariance of the observed rate: ratio of the means over cells against 0; "
            "bootstrap over mice, then cells",
            **counts(ok),
        )
    for at in (1.5, 5.0, 10.0):
        for kind in ("observed", "residual_share", "predicted_share"):
            r = cell_test(
                zr[kind].astype(float)[:, lags == at][:, 0], animals, np.mean, n_boot=N_BOOT
            )
            add(
                f"r_model_{kind}_{at:g}s",
                est=r["est"],
                lo=r["lo"],
                hi=r["hi"],
                n_cells=r["n_cells"],
                n_mice=r["n_mice"],
                test="mean over cells; bootstrap over mice, then cells",
            )
    r = cell_test(res.variance_explained.to_numpy(), animals, np.mean, n_boot=N_BOOT)
    add(
        "model_variance_explained",
        est=r["est"],
        lo=r["lo"],
        hi=r["hi"],
        n_cells=r["n_cells"],
        n_mice=r["n_mice"],
        test="share of the variance of the rate per frame that the held-out prediction accounts "
        "for: mean over cells; bootstrap over mice, then cells",
    )

# ---- population components (timescales/population.py)
if (OUT / "curves-population.npz").exists():
    pcs = pd.read_csv(OUT / "population-components.csv", dtype={"animal": str})
    zc = np.load(OUT / "curves-population.npz")["curves"].astype(float)
    for kind in ("total", "residual"):
        for k in (1, 2, 3):
            m = ((pcs.kind == kind) & (pcs.component == k)).to_numpy()
            c, cl = zc[m], pcs.animal.to_numpy()[m]
            for suffix, last in (("", 60.0), ("_20", 20.0)):
                ok = np.isfinite(c[:, window(last)]).all(axis=1)
                r = tested(c[ok][:, window(last)], cl[ok], tau_of_rows(last))
                f = ts.fit_exponential(lags, ts.mean_curve(c[ok]), FIRST, last)
                add(
                    f"tau_population_{kind}_{k}{suffix}",
                    est=r["est"],
                    lo=r["lo"],
                    hi=r["hi"],
                    amp=f["amp"],
                    offset=f["offset"],
                    r2=f["r2"],
                    variance_share=float(pcs.variance_share[m].median()),
                    n_recordings=int(ok.sum()),
                    n_mice=len(set(cl[ok].tolist())),
                    test="bootstrap over mice, then recordings",
                )
            for at in (1.5, 5.0, 10.0, 60.0):
                r = tested(c[:, lags == at][:, 0], cl, np.mean)
                add(
                    f"r_population_{kind}_{k}_{at:g}s",
                    est=r["est"],
                    lo=r["lo"],
                    hi=r["hi"],
                    n_recordings=r["n_cells"],
                    n_mice=r["n_mice"],
                    test="mean over recordings; bootstrap over mice, then recordings",
                )
    # the first component of the rate against the single cell bodies of the same recording
    first = pcs[(pcs.kind == "total") & (pcs.component == 1)]
    single = np.array(
        [ts.mean_curve(all_cells[(cells.exp_id == e).to_numpy()]) for e in first.exp_id]
    )
    own = zc[first.index.to_numpy()]
    for last in (20.0, 60.0):
        two_curves(
            f"tau_population_over_cells_{last:g}",
            own,
            single,
            last,
            "first component over the mean of the single cell bodies",
            clusters=first.animal.to_numpy(),
        )
    step = lags[1] - lags[0]
    d = (own - single)[:, (lags >= FIRST) & (lags <= 10.0)].sum(axis=1) * step
    r = tested(d, first.animal.to_numpy(), np.mean)
    add(
        "area_population_minus_cells",
        est=r["est"],
        lo=r["lo"],
        hi=r["hi"],
        p=r["p"],
        mean_a=float(own[:, (lags >= FIRST) & (lags <= 10.0)].sum(axis=1).mean() * step),
        mean_b=float(single[:, (lags >= FIRST) & (lags <= 10.0)].sum(axis=1).mean() * step),
        mice_above=int((pd.Series(d).groupby(first.animal.to_numpy()).mean() > 0).sum()),
        n_recordings=r["n_cells"],
        n_mice=r["n_mice"],
        test="autocorrelation summed over lags of 1.5 to 10 s, first component minus the mean "
        "over the single cell bodies of the recording, against 0; bootstrap over mice, then "
        "recordings",
    )

# ---- single cells
add(
    "single_cells_enough_events",
    est=float(cells.enough_events.mean()),
    n_cells=len(cells),
    n_with=int(cells.enough_events.sum()),
    median_events=float(cells.n_events.median()),
    max_events=int(cells.n_events.max()),
    fitted=int(np.isfinite(cells.tau_s).sum()),
)
for name, part in (("all", cells), ("100_events", cells[cells.n_events >= 100])):
    both = part[np.isfinite(part.tau_first_half_s) & np.isfinite(part.tau_second_half_s)]
    if len(both) >= 5:
        s = spearmanr(both.tau_first_half_s, both.tau_second_half_s)
        add(
            f"single_cells_halves_{name}",
            est=float(s.statistic),
            p=float(s.pvalue),
            n_cells=len(both),
            of_cells=len(part),
            test="Spearman rank correlation of the time constant of a cell between the two "
            "halves of its recording",
        )
basic = F / "celltype" / "basic-cells.csv"
if basic.exists():
    x = cells.merge(pd.read_csv(basic)[["exp_id", "roi", "ac_2s", "ac_10s"]], on=["exp_id", "roi"])
    for mine, theirs in (("r_2s", "ac_2s"), ("r_10s", "ac_10s")):
        v = x[np.isfinite(x[mine]) & np.isfinite(x[theirs])]
        s = spearmanr(v[mine], v[theirs])
        add(
            f"agreement_{theirs}",
            est=float(s.statistic),
            n_cells=len(v),
            test=f"Spearman rank correlation of the autocorrelation at that lag with {theirs} of "
            "celltype/basic.py",
        )

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "summary.csv", index=False)
with pd.option_context("display.width", 200, "display.max_columns", 12, "display.max_rows", 200):
    print(summary[["measure", "est", "lo", "hi", "p", "n_cells", "n_mice", "n_recordings"]])
