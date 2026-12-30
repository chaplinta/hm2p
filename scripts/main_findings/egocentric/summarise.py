"""Summary of the egocentric boundary maps written by egocentric/compute.py.

For each activity signal and each kind of ROI (counted cell bodies, counted dendrites, ROIs the
classifier rejected = control): shares of ROIs passing each test, medians of each measure,
with 95 % intervals from the two-level bootstrap of ``cell_level.py`` (mice, then ROIs within a
mouse), and per-mouse comparisons of cell bodies with control ROIs (Wilcoxon signed-rank over
mice with at least five of each).

Also: cell bodies against control ROIs matched for the number of calcium events, the shares
obtained with another animal's behaviour (calibration), how alike the maps of different ROIs of
one recording are (map of one ROI in the odd light cycles against the map of another ROI in the
even cycles), lights on against off, what a square x head direction model predicts, and the
spread of preferred bearing and distance.

Usage: PYTHONPATH=src python scripts/main_findings/egocentric/summarise.py [n_boot]
Output: results/main-findings/egocentric/summary.json, headline.csv, per_mouse.csv,
similarity.csv, preferred.csv
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from cell_level import cell_test, mean_difference_test, share_test  # noqa: E402
from signals import SIGNALS  # noqa: E402

OUT = Path(
    os.environ.get("HM2P_EGO_OUT", str(ROOT / "results" / "main-findings" / "egocentric"))
)  # HM2P_EGO_OUT: read another run, for example the run1 subfolder
N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
ALPHA = 0.05
KINDS = ("soma", "dendrite", "control")
MIN_PER_MOUSE = 5
MIN_EVENTS = 10
warnings.filterwarnings("ignore", category=RuntimeWarning)

# tests: name -> column of p values (share with p < 0.05)
TESTS = {
    "mrl_A": "mrl_A_p",
    "mrl_B": "mrl_B_p",
    "mrl_B2": "mrl_B2_p",
    "mrs_A": "mrs_A_p",
    "mrs_B": "mrs_B_p",
    "mrs_B2": "mrs_B2_p",
    "mrs_C": "mrs_C_p",
    "mrs_light_B": "mrs_light_B_p",
    "mrs_dark_B": "mrs_dark_B_p",
    "half_A": "r_half_A_p",
    "half_B": "r_half_B_p",
    "half_B2": "r_half_B2_p",
    "half_C": "r_half_C_p",
    "mrl_C": "mrl_C_p",
    "side_B2": "r_side_B2_p",
    "axis_B2": "r_axis_B2_p",
    "sense_B2": "r_sense_B2_p",
    "mirror_B2": "r_mirror_B2_p",
    "mrl_light_B": "mrl_light_B_p",
    "mrl_dark_B": "mrl_dark_B_p",
    "half_light_B": "r_half_light_B_p",
    "half_dark_B": "r_half_dark_B_p",
    "ld_B": "r_ld_B_p",
    "cross_B": "r_cross_B_p",
    "side_B": "r_side_B_p",
    "axis_B": "r_axis_B_p",
    "sense_B": "r_sense_B_p",
    "mirror_B": "r_mirror_B_p",
}
# medians: name -> column
VALUES = {
    "mrl_B": "mrl_B_obs",
    "mrl_B_z": "mrl_B_z",
    "mrs_B": "mrs_B_obs",
    "mrs_B_z": "mrs_B_z",
    "half_A": "r_half_A_obs",
    "half_B": "r_half_B_obs",
    "half_B2": "r_half_B2_obs",
    "side_B2": "r_side_B2_obs",
    "sense_B2": "r_sense_B2_obs",
    "mirror_B2": "r_mirror_B2_obs",
    "half_C": "r_half_C_obs",
    "pred_B": "r_pred_B",
    "half_minus_pred_B": "half_minus_pred",
    "half_light_B": "r_half_light_B_obs",
    "half_dark_B": "r_half_dark_B_obs",
    "within_B": "r_within_B_obs",
    "cross_B": "r_cross_B_obs",
    "within_minus_cross_B": "within_minus_cross",
    "side_B": "r_side_B_obs",
    "axis_B": "r_axis_B_obs",
    "sense_B": "r_sense_B_obs",
    "mirror_B": "r_mirror_B_obs",
    "sense_minus_mirror_B": "sense_minus_mirror",
}


def wrap(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def load(signal: str) -> pd.DataFrame | None:
    p = OUT / f"rois_{signal}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype={"animal": str})
    d = d[d.tested].reset_index(drop=True)
    # A comparison of two maps needs activity in both sets of frames. Without it the level A
    # value is missing; the values after a fit are then set to missing too (the residual of a
    # set of frames without activity is the fit alone, or at level C rounding error).
    for m in (
        "r_half",
        "r_half_light",
        "r_half_dark",
        "r_within",
        "r_cross",
        "r_ld",
        "r_side",
        "r_axis",
        "r_sense",
        "r_mirror",
    ):
        for lev in ("B", "B2", "C"):
            if f"{m}_{lev}_obs" in d:
                none = d[f"{m}_A_obs" if f"{m}_A_obs" in d else "r_half_A_obs"].isna()
                d.loc[none, [f"{m}_{lev}_obs", f"{m}_{lev}_p"]] = np.nan
    d["mrl_B_z"] = (d.mrl_B_obs - d.mrl_B_null) / d.mrl_B_sd
    d["mrs_B_z"] = (d.mrs_B_obs - d.mrs_B_null) / d.mrs_B_sd
    d["half_minus_pred"] = d.r_half_B_obs - d.r_pred_B
    d["within_minus_cross"] = d.r_within_B_obs - d.r_cross_B_obs
    d["sense_minus_mirror"] = d.r_sense_B_obs - d.r_mirror_B_obs
    # stability criteria in the style used for egocentric boundary cells: score above the 99th
    # percentile of the shifts, preferred bearing of the two halves within 45 deg of each other,
    # preferred distance of each half within 50 % of that of the whole recording
    dang = np.abs(wrap(d.pref_angle_B_odd - d.pref_angle_B_even))
    dd = (
        np.maximum(
            np.abs(d.pref_dist_B_odd - d.pref_dist_B), np.abs(d.pref_dist_B_even - d.pref_dist_B)
        )
        / d.pref_dist_B
    )
    d["strict"] = (d.mrl_B_p <= 0.01) & (dang < 45.0) & (dd < 0.5)
    d["both"] = (d.mrl_B_p < ALPHA) & (d.r_half_B_p < ALPHA)
    d["dangle_ld"] = np.abs(wrap(d.pref_angle_B_light - d.pref_angle_B_dark))
    return d


def boot(values, animals, share_null=None):
    """Estimate and interval; a share when ``share_null`` is given, else a median."""
    v = np.asarray(values, dtype=float)
    a = np.asarray(animals)
    ok = np.isfinite(v)
    if ok.sum() < 5 or len(set(a[ok])) < 2:
        return None
    if share_null is not None:
        r = share_test(v[ok], a[ok], null_value=share_null, n_boot=N_BOOT)
    else:
        r = cell_test(v[ok], a[ok], n_boot=N_BOOT)
    return {k: (float(r[k]) if k in ("est", "lo", "hi", "p") else int(r[k])) for k in r}


def flags(d: pd.DataFrame, col: str) -> np.ndarray:
    """1/0 for p < 0.05, NaN where the test has no value."""
    if col in ("strict", "both"):
        return d[col].to_numpy(dtype=float)
    p = d[col].to_numpy(dtype=float)
    return np.where(np.isfinite(p), (p < ALPHA).astype(float), np.nan)


def per_mouse(d: pd.DataFrame, col_fn, kinds=("soma", "control")) -> pd.DataFrame:
    """Mean of a per-ROI value by mouse and kind, mice with enough ROIs of every kind."""
    rows = {}
    for k in kinds:
        g = d[d.kind == k]
        v = pd.Series(col_fn(g), index=g.animal.to_numpy())
        v = v[np.isfinite(v)]
        n = v.groupby(level=0).size()
        rows[k] = v.groupby(level=0).mean()[n >= MIN_PER_MOUSE]
    return pd.DataFrame(rows).dropna()


def mouse_test(tab: pd.DataFrame) -> dict:
    a, b = tab.iloc[:, 0].to_numpy(), tab.iloc[:, 1].to_numpy()
    if len(tab) < 5 or np.all(a == b):
        return {"n_mice": int(len(tab)), "n_higher": int((a > b).sum()), "p": None}
    return {
        "n_mice": int(len(tab)),
        "n_higher": int((a > b).sum()),
        "n_lower": int((a < b).sum()),
        "median_first": float(np.median(a)),
        "median_second": float(np.median(b)),
        "p": float(wilcoxon(a, b).pvalue),
    }


def match_controls(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers of cell bodies and of control ROIs of the same recording with a similar
    number of calcium events while moving (within a factor of 1.5), each control used once."""
    so_idx, co_idx = [], []
    for _, g in d.groupby("exp_id"):
        so, co = g[g.kind == "soma"], g[g.kind == "control"]
        avail = dict(zip(co.index, np.log1p(co.events_used), strict=True))
        for i, ev in sorted(
            zip(so.index, np.log1p(so.events_used), strict=True), key=lambda x: -x[1]
        ):
            if not avail:
                break
            j = min(avail, key=lambda c: abs(avail[c] - ev))
            if abs(avail[j] - ev) <= np.log(1.5):
                so_idx.append(i)
                co_idx.append(j)
                del avail[j]
    return np.array(so_idx, dtype=int), np.array(co_idx, dtype=int)


def similarity(signal: str, d: pd.DataFrame) -> pd.DataFrame:
    """How alike the maps of different ROIs of one recording are.

    For every pair of ROIs of a recording: correlation of the level B map of one in the odd light
    cycles with the map of the other in the even cycles (mean of the two orders). The same
    number for one ROI with itself is its split-half reliability. One row per recording: means
    over pairs by kind, for all ROIs with a map and for those with at least ``MIN_EVENTS``
    events while moving.
    """
    z = np.load(OUT / f"maps_{signal}.npz")
    key = pd.MultiIndex.from_arrays([z["exp_id"], z["roi"]])
    ev = pd.Series(d.events_used.to_numpy(), index=pd.MultiIndex.from_arrays([d.exp_id, d.roi]))
    rows = []
    exps = list(np.unique(z["exp_id"]))

    def zs(x):
        x = x - x.mean(axis=1, keepdims=True)
        sd = np.sqrt((x * x).sum(axis=1, keepdims=True))
        return np.where(sd > 0, x / np.where(sd > 0, sd, 1), np.nan)

    def maps_of(e):
        sel = np.flatnonzero(z["exp_id"] == e)
        return (
            sel,
            z["map_B_odd"][sel].reshape(sel.size, -1).astype(float),
            z["map_B_even"][sel].reshape(sel.size, -1).astype(float),
        )

    for i_e, e in enumerate(exps):
        sel, odd_all, even_all = maps_of(e)
        kind = z["kind"][sel]
        events = ev.reindex(key[sel]).to_numpy()
        ok_bins = np.isfinite(odd_all).all(axis=0) & np.isfinite(even_all).all(axis=0)
        odd, even = odd_all[:, ok_bins], even_all[:, ok_bins]
        c = zs(odd) @ zs(even).T
        c = (c + c.T) / 2.0
        diag = np.diag(c).copy()
        np.fill_diagonal(c, np.nan)
        # the same between the ROIs of this recording and those of another animal's recording:
        # what two unrelated maps give (they share the maze and the binning, nothing else)
        j_e = (i_e + 5) % len(exps)
        assert exps[j_e].split("_")[-1] != e.split("_")[-1]
        sel_o, odd_o, even_o = maps_of(exps[j_e])
        kind_o = z["kind"][sel_o]
        events_o = ev.reindex(key[sel_o]).to_numpy()
        both = ok_bins & np.isfinite(odd_o).all(axis=0) & np.isfinite(even_o).all(axis=0)
        c_o = (
            zs(odd_all[:, both]) @ zs(even_o[:, both]).T
            + zs(even_all[:, both]) @ zs(odd_o[:, both]).T
        ) / 2.0
        for label, keep in (("all", np.isfinite(events)), ("active", events >= MIN_EVENTS)):
            row = {"signal": signal, "exp_id": e, "animal": e.split("_")[-1], "rois": label}
            for k in KINDS:
                m = keep & (kind == k)
                row[f"n_{k}"] = int(m.sum())
                row[f"within_{k}"] = float(np.nanmean(diag[m])) if m.sum() >= 3 else np.nan
            for a, b in (
                ("soma", "soma"),
                ("soma", "control"),
                ("control", "control"),
                ("soma", "dendrite"),
                ("dendrite", "dendrite"),
            ):
                ma, mb = keep & (kind == a), keep & (kind == b)
                ok = ma.sum() >= 3 and mb.sum() >= 3
                row[f"between_{a}_{b}"] = float(np.nanmean(c[np.ix_(ma, mb)])) if ok else np.nan
                row[f"rms_{a}_{b}"] = (
                    float(np.sqrt(np.nanmean(c[np.ix_(ma, mb)] ** 2))) if ok else np.nan
                )
                keep_o = np.isfinite(events_o) if label == "all" else events_o >= MIN_EVENTS
                mo = keep_o & (kind_o == b)
                ok_o = ma.sum() >= 3 and mo.sum() >= 3
                row[f"rms_other_{a}_{b}"] = (
                    float(np.sqrt(np.nanmean(c_o[np.ix_(ma, mo)] ** 2))) if ok_o else np.nan
                )
            rows.append(row)
    return pd.DataFrame(rows)


def preferred(signal: str, d: pd.DataFrame) -> list[dict]:
    """Spread of preferred bearing and distance (level B) by kind and by whether the map passes."""
    rows = []
    for k in KINDS:
        for label, m in (
            ("passes both", d.both),
            ("passes neither", (d.mrl_B_p >= ALPHA) & (d.r_half_B_p >= ALPHA)),
        ):
            g = d[(d.kind == k) & m & np.isfinite(d.pref_angle_B)]
            if len(g) < 5:
                continue
            a = np.deg2rad(g.pref_angle_B.to_numpy())
            sector = np.floor(((g.pref_angle_B.to_numpy() + 45.0) % 360.0) / 90.0).astype(int)
            row = {
                "signal": signal,
                "kind": k,
                "rois": label,
                "n": int(len(g)),
                "n_mice": int(g.animal.nunique()),
                "ahead": float((sector == 0).mean()),
                "right": float((sector == 1).mean()),
                "behind": float((sector == 2).mean()),
                "left": float((sector == 3).mean()),
                "resultant_of_bearings": float(np.abs(np.exp(1j * a).mean())),
                "mean_bearing": float(np.degrees(np.angle(np.exp(1j * a).mean()))),
                "dist_q25": float(g.pref_dist_B.quantile(0.25)),
                "dist_median": float(g.pref_dist_B.median()),
                "dist_q75": float(g.pref_dist_B.quantile(0.75)),
                "dist_under_half_square": float((g.pref_dist_B < 0.5).mean()),
                "median_change_light_dark_deg": float(g.dangle_ld.median()),
            }
            rows.append(row)
    return rows


def main() -> None:
    summary: dict = {"n_boot": N_BOOT, "signals": {}}
    head_rows, mouse_rows, sim_all, pref_all = [], [], [], []
    rec = pd.read_csv(OUT / "recordings.csv", dtype={"animal": str})
    summary["recordings"] = {
        "n": int(len(rec)),
        "n_mice": int(rec.animal.nunique()),
        "used_min_median": float(rec.used_min.median()),
        "placehd_r2_median": float(rec.placehd_r2.median()),
        "placehd_r2_range": [float(rec.placehd_r2.min()), float(rec.placehd_r2.max())],
        "k": int(rec.k.iloc[0]),
    }
    print(json.dumps(summary["recordings"]))
    for signal in SIGNALS:
        d = load(signal)
        if d is None:
            print(f"{signal}: no table")
            continue
        s: dict = {
            "n": {},
            "tests": {},
            "values": {},
            "other_animal": {},
            "mice": {},
            "matched": {},
        }
        for k in KINDS:
            g = d[d.kind == k]
            s["n"][k] = {
                "rois": int(len(g)),
                "mice": int(g.animal.nunique()),
                "events_used_median": float(g.events_used.median()),
                "events_at_least_10": int((g.events_used >= MIN_EVENTS).sum()),
            }
        tests = dict(TESTS, strict="strict", both="both")
        for name, col in tests.items():
            s["tests"][name] = {}
            for k in KINDS:
                g = d[d.kind == k]
                s["tests"][name][k] = boot(flags(g, col), g.animal, share_null=ALPHA)
                ga = g[g.events_used >= MIN_EVENTS]
                s["tests"][name][k + "_active"] = boot(flags(ga, col), ga.animal, share_null=ALPHA)
            # other animal's behaviour: calibration of the test
            mm = "mm_" + col
            if mm in d:
                for k in ("soma", "dendrite"):
                    g = d[d.kind == k]
                    s["other_animal"].setdefault(name, {})[k] = boot(
                        flags(g, mm), g.animal, share_null=ALPHA
                    )
            # mice: cell bodies against control ROIs
            for label, dd in (("all", d), ("active", d[d.events_used >= MIN_EVENTS])):
                tab = per_mouse(dd, lambda g, c=col: flags(g, c))
                s["mice"].setdefault(name, {})[label] = mouse_test(tab)
                if label == "all":
                    for animal, r in tab.iterrows():
                        mouse_rows.append(
                            {
                                "signal": signal,
                                "measure": "share " + name,
                                "animal": animal,
                                "soma": r.soma,
                                "control": r.control,
                            }
                        )
        for name, col in VALUES.items():
            s["values"][name] = {}
            for k in KINDS:
                g = d[d.kind == k]
                s["values"][name][k] = boot(g[col], g.animal)
                ga = g[g.events_used >= MIN_EVENTS]
                s["values"][name][k + "_active"] = boot(ga[col], ga.animal)
            tab = per_mouse(d, lambda g, c=col: g[c].to_numpy(dtype=float))
            s["mice"]["value " + name] = {"all": mouse_test(tab)}
            for animal, r in tab.iterrows():
                mouse_rows.append(
                    {
                        "signal": signal,
                        "measure": "mean " + name,
                        "animal": animal,
                        "soma": r.soma,
                        "control": r.control,
                    }
                )
        for name in ("half_B", "mrl_B"):
            col = "mm_r_half_B_obs" if name == "half_B" else "mm_mrl_B_obs"
            for k in ("soma", "dendrite"):
                g = d[d.kind == k]
                s["other_animal"].setdefault("value " + name, {})[k] = boot(g[col], g.animal)
        # cell bodies against control ROIs with a similar number of events
        si, ci = match_controls(d)
        s["matched"]["n_pairs"] = int(si.size)
        s["matched"]["n_mice"] = int(d.animal[si].nunique()) if si.size else 0
        if si.size >= 10:
            s["matched"]["events_soma_median"] = float(d.events_used[si].median())
            s["matched"]["events_control_median"] = float(d.events_used[ci].median())
            an = d.animal[si].to_numpy()
            for name, col in (
                ("mrl_B", "mrl_B_p"),
                ("mrs_B", "mrs_B_p"),
                ("half_B", "r_half_B_p"),
                ("half_B2", "r_half_B2_p"),
                ("half_C", "r_half_C_p"),
                ("both", "both"),
                ("strict", "strict"),
                ("side_B", "r_side_B_p"),
                ("sense_B", "r_sense_B_p"),
            ):
                fs, fc = flags(d.loc[si], col), flags(d.loc[ci], col)
                r = mean_difference_test(fs, fc, an, n_boot=N_BOOT)
                s["matched"][name] = {
                    "soma": float(np.nanmean(fs)),
                    "control": float(np.nanmean(fc)),
                    "difference": {k: float(r[k]) for k in ("est", "lo", "hi", "p")},
                }
            for name, col in (
                ("half_B", "r_half_B_obs"),
                ("half_B2", "r_half_B2_obs"),
                ("half_C", "r_half_C_obs"),
                ("mrl_B_z", "mrl_B_z"),
                ("mrs_B_z", "mrs_B_z"),
            ):
                vs, vc = d.loc[si, col].to_numpy(), d.loc[ci, col].to_numpy()
                r = cell_test(vs - vc, an, n_boot=N_BOOT)
                s["matched"]["value " + name] = {
                    "soma_median": float(np.nanmedian(vs)),
                    "control_median": float(np.nanmedian(vc)),
                    "median_difference": {k: float(r[k]) for k in ("est", "lo", "hi", "p")},
                }
        sim = similarity(signal, d)
        sim_all.append(sim)
        s["similarity"] = {}
        for label in ("all", "active"):
            g = sim[sim.rois == label]
            cols = [c for c in g.columns if c.startswith(("within_", "between_", "rms_"))]
            by_mouse = g.groupby("animal")[cols].mean()
            s["similarity"][label] = {
                c: {
                    "median_over_mice": float(by_mouse[c].median()),
                    "n_mice": int(by_mouse[c].notna().sum()),
                }
                for c in cols
            }
            ok = by_mouse[["within_soma", "between_soma_soma", "between_soma_control"]].dropna()
            s["similarity"][label]["mice_within_above_between_soma_soma"] = [
                int((ok.within_soma > ok.between_soma_soma).sum()),
                int(len(ok)),
            ]
            s["similarity"][label]["mice_soma_soma_above_soma_control"] = [
                int((ok.between_soma_soma > ok.between_soma_control).sum()),
                int(len(ok)),
            ]
        pref = preferred(signal, d)
        pref_all += pref
        s["preferred"] = pref
        s["light_dark"] = {
            k: {
                "median_change_of_bearing_deg_passing": float(
                    d[(d.kind == k) & d.both].dangle_ld.median()
                ),
                "n_passing": int(((d.kind == k) & d.both).sum()),
            }
            for k in KINDS
        }
        summary["signals"][signal] = s

        def fmt(r, pct=False):
            if r is None:
                return "n/a"
            f = 100.0 if pct else 1.0
            return (
                f"{f * r['est']:.1f} ({f * r['lo']:.1f} to {f * r['hi']:.1f})"
                if pct
                else f"{r['est']:.3f} ({r['lo']:.3f} to {r['hi']:.3f})"
            )

        for name, label, pct in (
            ("mrl_B", "share passing: score against time shifts", True),
            ("mrs_B", "share passing: all-bins score against time shifts", True),
            ("half_B", "share passing: map repeats between halves", True),
            ("half_B2", "share passing: map repeats, posture and drift also removed", True),
            ("both", "share passing both", True),
            ("strict", "share passing strict criteria", True),
            ("half_C", "share passing: repeats after square x head direction removed", True),
        ):
            row = {"measure": label, "signal": signal}
            for k in KINDS:
                row[k] = fmt(s["tests"][name][k], pct=True)
            row["control, 10+ events"] = fmt(s["tests"][name]["control_active"], pct=True)
            for k in ("soma", "dendrite"):
                oa = s["other_animal"].get(name, {}).get(k)
                row[f"{k}, other animal"] = fmt(oa, pct=True) if oa else ""
            mt = s["mice"][name]["all"]
            row["mice soma > control"] = f"{mt['n_higher']}/{mt['n_mice']}" + (
                f" (p {mt['p']:.3f})" if mt.get("p") is not None else ""
            )
            ma = s["mice"][name]["active"]
            row["mice soma > control, 10+ events"] = f"{ma['n_higher']}/{ma['n_mice']}" + (
                f" (p {ma['p']:.3f})" if ma.get("p") is not None else ""
            )
            if name in s["matched"]:
                mm = s["matched"][name]
                row["matched soma / control"] = (
                    f"{100 * mm['soma']:.1f} / {100 * mm['control']:.1f} (diff {100 * mm['difference']['est']:+.1f}, {100 * mm['difference']['lo']:+.1f} to {100 * mm['difference']['hi']:+.1f})"
                )
            head_rows.append(row)
        for name, label in (
            ("mrl_B", "median score (mean resultant length)"),
            ("mrl_B_z", "median score, SD above the shifts"),
            ("mrs_B_z", "median all-bins score, SD above the shifts"),
            ("half_B", "median split-half correlation"),
            ("half_B2", "median split-half correlation, posture and drift also removed"),
            ("half_C", "median split-half correlation after square x head direction"),
            ("pred_B", "median correlation with the map predicted from square x head direction"),
        ):
            row = {"measure": label, "signal": signal}
            for k in KINDS:
                row[k] = fmt(s["values"][name][k])
            row["control, 10+ events"] = fmt(s["values"][name]["control_active"])
            if name in ("half_B", "mrl_B"):
                for k in ("soma", "dendrite"):
                    row[f"{k}, other animal"] = fmt(s["other_animal"]["value " + name][k])
            mt = s["mice"]["value " + name]["all"]
            row["mice soma > control"] = f"{mt['n_higher']}/{mt['n_mice']}" + (
                f" (p {mt['p']:.3f})" if mt.get("p") is not None else ""
            )
            if "value " + name in s["matched"]:
                mm = s["matched"]["value " + name]
                row["matched soma / control"] = (
                    f"{mm['soma_median']:.3f} / {mm['control_median']:.3f} (diff {mm['median_difference']['est']:+.3f}, {mm['median_difference']['lo']:+.3f} to {mm['median_difference']['hi']:+.3f})"
                )
            head_rows.append(row)
        print(f"{signal}: done, n {s['n']}", flush=True)
    head = pd.DataFrame(head_rows)
    head.to_csv(OUT / "headline.csv", index=False)
    pd.DataFrame(mouse_rows).to_csv(OUT / "per_mouse.csv", index=False)
    if sim_all:
        pd.concat(sim_all).to_csv(OUT / "similarity.csv", index=False)
    pd.DataFrame(pref_all).to_csv(OUT / "preferred.csv", index=False)
    with open(OUT / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with pd.option_context(
        "display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60
    ):
        print(head.to_string(index=False))


if __name__ == "__main__":
    main()
