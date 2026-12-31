"""Summary over ROIs of turning/compute.py: tuning to the signed turning speed of the head.

For each activity signal and each group of ROIs (roi_groups.py; the control is the rejected ROIs
with calcium events that are not cell-like):

share      share of ROIs with p < 0.05 against time shifts, for each statistic of compute.py
           (5 % expected by chance), over all frames and with the lights on and off
held_out   the left-minus-right difference of one half of the recording, signed by the direction
           the ROI preferred in the other half, mean of the two halves and two phases. Zero is
           expected for an ROI without a preference. Over all frames, lights on, lights off, and
           lights on minus off; the preferred direction always comes from all frames of the
           other half
by_speed   the same within each band of turning speed
curve      mean activity in each band of signed speed, arranged from fast turns against the
           preferred direction to fast turns in it (direction from the other half)
repeat     rank correlation over the ROIs of a recording between the differences of the two
           halves, and between lights on and lights off; median over recordings
lag        the held-out difference with the activity taken before or after the turn
celltype   held-out difference of cell bodies, Penk-negative CamKII+ against Penk+: one value per
           mouse, permutation of the cell type over mice (mouse_level.py; fibre type is not
           used), and over cells with mice and then cells resampled within each cell type
           (cell_level.group_difference_test)

Over ROIs, intervals and p values come from the bootstrap of cell_level.py (mice, then ROIs
within each mouse). Writes results/main-findings/turning/summary.csv, per-roi.csv (the held-out
difference and the p value of each ROI, for celltype/compare.py) and prints tables. Local.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from cell_level import cell_test, group_difference_test, share_test  # noqa: E402
from mouse_level import stratified_permutation  # noqa: E402
from turning_stats import cross_validated, rank_corr  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "turning"
BASE = ("spikes", "dff", "deconv", "events")
SIGNALS = (*BASE, *(f"{s}-resid" for s in BASE), "shifted")  # resid: image movement removed
GROUPS = ("soma", "dendrite", "control", "rejected_cell_like", "rejected_no_event")
CONDS = ("all", "light", "dark")
STATS = ("lr_plain", "lr_held", "slope", "fast_slow")
BANDS = ("0-20", "20-40", "40-80", "80-120", "120+")
HALVES = ((1, 2), (3, 4))  # parts of compute.py: the two halves of each phase
LAGS = np.arange(-15, 26)
DETAIL = ("soma", "control", "rejected_no_event")  # groups with the tables by speed
N_MAIN, N_FAST = 5000, 1000
MIN_UNIT = 5
rows: list[dict] = []


def held_out(val: np.ndarray, pref: np.ndarray) -> np.ndarray:
    """Value of each half signed by the preference of the other half; mean over halves, phases.

    ``val`` is (rois, parts) or (rois, parts, k), ``pref`` (rois, parts).
    """
    out = []
    for a, b in HALVES:
        for this, other in ((a, b), (b, a)):
            s = np.sign(pref[:, other])
            s = np.where(s == 0, np.nan, s)
            out.append(val[:, this] * (s if val.ndim == 2 else s[:, None]))
    return np.nanmean(np.array(out), axis=0)


def aligned_curve(curve: np.ndarray, pref: np.ndarray) -> np.ndarray:
    """Curve of each half ordered from against to with the preference of the other half."""
    out = []
    for a, b in HALVES:
        for this, other in ((a, b), (b, a)):
            s = np.sign(pref[:, other])
            c = np.where((s > 0)[:, None], curve[:, this], curve[:, this][:, ::-1])
            out.append(np.where((s == 0)[:, None] | np.isnan(s)[:, None], np.nan, c))
    return np.nanmean(np.array(out), axis=0)


def add(signal, group, measure, cond, band, t, **extra) -> None:
    rows.append(
        dict(
            signal=signal,
            group=group,
            measure=measure,
            cond=cond,
            band=band,
            est=t["est"],
            lo=t["lo"],
            hi=t["hi"],
            p=t["p"],
            n=t["n_cells"],
            n_mice=t["n_mice"],
            **extra,
        )
    )


def units_above(values: np.ndarray, unit: pd.Series, threshold: float) -> tuple[int, int]:
    """Units (mouse under one fibre) with five or more ROIs whose mean is above ``threshold``."""
    v = pd.Series(values, index=unit.to_numpy())
    v = v[np.isfinite(v)]
    g = v.groupby(level=0)
    means = g.mean()[g.size() >= MIN_UNIT]
    return int((means > threshold).sum()), len(means)


def mean_test(values, animals, n_boot=N_FAST) -> dict:
    """Mean over ROIs with its bootstrap interval; NaN when fewer than two mice have a value."""
    values, animals = np.asarray(values, dtype=float), np.asarray(animals)
    ok = np.isfinite(values)
    if np.unique(animals[ok]).size < 2:
        nan = float("nan")
        return dict(est=nan, lo=nan, hi=nan, p=nan, n_cells=int(ok.sum()), n_mice=0)
    return cell_test(values, animals, statistic=np.mean, n_boot=n_boot)


meta = pd.read_csv(OUT / "rois.csv", dtype={"animal": str})
per_roi: list[pd.DataFrame] = []
with np.errstate(invalid="ignore"), warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)  # means over halves that are all NaN
    for signal in SIGNALS:
        path = OUT / f"stats-{signal}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        stat, p, by_held, curve = z["stat"], z["p"], z["by_held"], z["curve"]
        pref = stat[:, 0, :, 1]  # all frames, lr_held, per part
        m_cond = {c: held_out(stat[:, i, :, 1], pref) for i, c in enumerate(CONDS)}
        m_plain = held_out(stat[:, 0, :, 0], stat[:, 0, :, 0])
        m_slope = held_out(stat[:, 0, :, 2], stat[:, 0, :, 2])
        b_cond = {c: held_out(by_held[:, i], pref) for i, c in enumerate(CONDS)}
        cur = {c: aligned_curve(curve[:, i], pref) for i, c in enumerate(CONDS)}
        cross_ld = cross_validated(stat[:, 1, 0, 1], stat[:, 2, 0, 1])
        if signal in BASE:
            per_roi.append(
                meta[["exp_id", "animal", "roi", "group"]].assign(
                    signal=signal,
                    lr_held=stat[:, 0, 0, 1],
                    p_lr_held=p[:, 0, 1],
                    held_out_all=m_cond["all"],
                    held_out_light=m_cond["light"],
                    held_out_dark=m_cond["dark"],
                )
            )
        for group in GROUPS if signal in BASE else DETAIL[:2]:
            g = (meta.group == group).to_numpy()
            if g.sum() < 20:
                continue
            an, unit = meta.animal[g].to_numpy(), meta.unit[g]
            # ---- shares with p < 0.05
            for ci, cond in enumerate(CONDS):
                for si, name in enumerate(STATS):
                    q = p[g, ci, si]
                    ok = np.isfinite(q)
                    if ok.sum() < 20 or np.unique(an[ok]).size < 2:
                        continue
                    t = share_test(q[ok] < 0.05, an[ok], 0.05, n_boot=N_FAST)
                    up, n_units = units_above((q < 0.05).astype(float)[ok], unit[ok], 0.05)
                    add(signal, group, f"share_{name}", cond, "", t, units_up=up, n_units=n_units)
            # ---- held-out differences
            for cond in CONDS:
                v = m_cond[cond][g]
                up, n_units = units_above(v, unit, 0.0)
                add(
                    signal,
                    group,
                    "held_out",
                    cond,
                    "",
                    mean_test(v, an, N_MAIN),
                    units_up=up,
                    n_units=n_units,
                )
                if group not in DETAIL:
                    continue
                for bi, band in enumerate(BANDS):
                    add(signal, group, "by_speed", cond, band, mean_test(b_cond[cond][g, bi], an))
                if group in DETAIL[:2]:
                    for k in range(curve.shape[-1]):
                        t = mean_test(cur[cond][g, k], an, 300)
                        add(signal, group, "curve", cond, str(k), t)
            d = m_cond["light"][g] - m_cond["dark"][g]
            up, n_units = units_above(d, unit, 0.0)
            add(
                signal,
                group,
                "held_out",
                "light-dark",
                "",
                mean_test(d, an, N_MAIN),
                units_up=up,
                n_units=n_units,
            )
            for bi, band in enumerate(BANDS if group in DETAIL else ()):
                d = b_cond["light"][g, bi] - b_cond["dark"][g, bi]
                add(signal, group, "by_speed", "light-dark", band, mean_test(d, an))
            add(signal, group, "held_out_plain", "all", "", mean_test(m_plain[g], an))
            add(signal, group, "held_out_slope", "all", "", mean_test(m_slope[g], an))
            add(signal, group, "light_against_dark", "all", "", mean_test(cross_ld[g], an))
            add(signal, group, "fast_slow", "all", "", mean_test(stat[g, 0, 0, 3], an))
            # ---- repeatability over the ROIs of a recording
            for name, pairs in (
                ("repeat_halves", [(stat[:, 0, a, 1], stat[:, 0, b, 1]) for a, b in HALVES]),
                ("repeat_light_dark", [(stat[:, 1, 0, 1], stat[:, 2, 0, 1])]),
            ):
                rho = []
                for e in meta.exp_id[g].unique():
                    m = g & (meta.exp_id == e).to_numpy()
                    r = [rank_corr(a[m], b[m]) for a, b in pairs]
                    if np.isfinite(r).any():
                        rho.append(np.nanmean(r))
                rho = np.array(rho)
                rows.append(
                    dict(
                        signal=signal,
                        group=group,
                        measure=name,
                        cond="all",
                        band="",
                        est=float(np.median(rho)) if rho.size else np.nan,
                        n=int(rho.size),
                        units_up=int((rho > 0).sum()),
                        n_units=int(rho.size),
                    )
                )
            # ---- time course
            if "lag" in z.files:
                lag = z["lag"][g]
                i0 = int(np.flatnonzero(LAGS == 0)[0])
                s0, s1 = np.sign(lag[:, 0, i0]), np.sign(lag[:, 1, i0])
                prof = (s0[:, None] * lag[:, 1] + s1[:, None] * lag[:, 0]) / 2
                for li, lag_frames in enumerate(LAGS):
                    rows.append(
                        dict(
                            signal=signal,
                            group=group,
                            measure="lag",
                            cond="all",
                            band=str(int(lag_frames)),
                            est=float(np.nanmean(prof[:, li])),
                            n=int(np.isfinite(prof[:, li]).sum()),
                        )
                    )
        # ---- cell types, cell bodies
        g = (meta.group == "soma").to_numpy()
        for name, v in (
            ("held_out", m_cond["all"]),
            ("share_lr_held", (p[:, 0, 1] < 0.05).astype(float)),
        ):
            x = pd.DataFrame(
                dict(v=v[g], unit=meta.unit[g], animal=meta.animal[g], celltype=meta.celltype[g])
            )
            x["fibre"] = meta.fibre[g].to_numpy()
            x = x[np.isfinite(x.v)]
            per = x.groupby(["animal", "celltype"]).v.agg(["mean", "size"]).reset_index()
            per = per[per["size"] >= MIN_UNIT]
            t = stratified_permutation(
                per["mean"], per.celltype, np.zeros(len(per), dtype=int), "nonpenk"
            )
            c = group_difference_test(x.v, x.animal, x.celltype, "nonpenk", n_boot=N_FAST)
            means = x.groupby("celltype").v.mean()
            rows.append(
                dict(
                    signal=signal,
                    group="soma",
                    measure=f"celltype_{name}",
                    cond="all",
                    band="",
                    est=c["est"],
                    lo=c["lo"],
                    hi=c["hi"],
                    p=c["p"],
                    n=int(len(x)),
                    penk=float(means.get("penk", np.nan)),
                    nonpenk=float(means.get("nonpenk", np.nan)),
                    p_mouse=t["p"],
                    delta_mouse=t["delta"],
                    n_units=t["n"],
                )
            )
out = pd.DataFrame(rows)
out.to_csv(OUT / "summary.csv", index=False)
pd.concat(per_roi, ignore_index=True).to_csv(OUT / "per-roi.csv", index=False)


def cell(x) -> str:
    return f"{x.est:6.3f} ({x.lo:.3f} to {x.hi:.3f})"


for signal in SIGNALS:
    s = out[out.signal == signal]
    if s.empty:
        continue
    print(f"\n==================== {signal}")
    print("share of ROIs with p < 0.05 (5 % by chance); units above 5 %")
    for name in STATS:
        for cond in CONDS:
            x = s[(s.measure == f"share_{name}") & (s.cond == cond)]
            print(
                f"  {name:9s} {cond:5s} "
                + " | ".join(
                    f"{r.group[:9]:9s} {100 * r.est:4.1f} % ({100 * r.lo:.0f}-{100 * r.hi:.0f}) "
                    f"{int(r.units_up)}/{int(r.n_units)} n {int(r.n)}"
                    for r in x.itertuples()
                )
            )
    print("held-out left-minus-right difference (0 expected without a preference)")
    for cond in (*CONDS, "light-dark"):
        x = s[(s.measure == "held_out") & (s.cond == cond)]
        print(
            f"  {cond:10s} "
            + " | ".join(
                f"{r.group[:9]:9s} {cell(r)} p {r.p:.4f} units>0 {int(r.units_up)}/{int(r.n_units)}"
                for r in x.itertuples()
            )
        )
    for name in ("held_out_plain", "held_out_slope", "light_against_dark", "fast_slow"):
        x = s[s.measure == name]
        print(
            f"  {name:18s} "
            + " | ".join(f"{r.group[:9]:9s} {cell(r)} p {r.p:.3f}" for r in x.itertuples())
        )
    print("by band of turning speed (deg/s): held-out difference")
    for cond in (*CONDS, "light-dark"):
        for group in ("soma", "control", "rejected_no_event"):
            x = s[(s.measure == "by_speed") & (s.cond == cond) & (s.group == group)]
            if len(x):
                print(
                    f"  {cond:10s} {group[:9]:9s} "
                    + "  ".join(f"{r.band}: {cell(r)}" for r in x.itertuples())
                )
    print("curve: against the preferred direction, fast to slow | with it, slow to fast")
    for cond in CONDS:
        for group in ("soma", "control"):
            x = s[(s.measure == "curve") & (s.cond == cond) & (s.group == group)]
            if len(x):
                print(f"  {cond:5s} {group:8s} " + " ".join(f"{v:5.2f}" for v in x.est))
    for name in ("repeat_halves", "repeat_light_dark"):
        x = s[s.measure == name]
        print(
            f"  {name:18s} "
            + " | ".join(
                f"{r.group[:9]:9s} {r.est:5.2f} positive in {int(r.units_up)}/{int(r.n_units)}"
                for r in x.itertuples()
            )
        )
    for group in ("soma", "control", "rejected_no_event"):
        x = s[(s.measure == "lag") & (s.group == group)]
        if len(x) and x.est.notna().any():
            v = x.est.to_numpy()
            print(
                f"  lag {group[:9]:9s} peak at {LAGS[int(np.nanargmax(v))] / 9.77:+.1f} s; "
                + " ".join(f"{LAGS[i] / 9.77:+.1f}:{v[i]:.3f}" for i in range(0, LAGS.size, 4))
            )
    for r in s[s.measure.str.startswith("celltype")].itertuples():
        print(
            f"  {r.measure:22s} Penk+ {r.penk:.3f}, Penk-CamKII+ {r.nonpenk:.3f}; over cells "
            f"{cell(r)} p {r.p:.3f}; per mouse p {r.p_mouse:.3f} (n {int(r.n_units)})"
        )
