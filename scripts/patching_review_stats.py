"""Patching review: Penk+ against Penk- statistics for ephys and morphology.

Reads ``results/patching_review/ephys_cells.csv`` and ``morph_cells.csv``
(written by ``patching_review_ephys.py`` and ``patching_review_morph.py``) and
writes ``results/patching_review/stats.json``.

Design of the data set
----------------------
Six mice. Four gave only Penk+ cells, one gave only Penk- cells and one
(CAA-1117044) gave both. Cell type is therefore almost fully confounded with
mouse, recording day and age. Three comparisons are reported for each metric:

``all``       every cell, Mann-Whitney U. Cells are not independent (several
              per mouse), so this p-value is descriptive.
``within``    Penk+ against Penk- inside CAA-1117044 only (same mouse, same
              day). Exact Mann-Whitney U. This is the only comparison free of
              the mouse confound. With 3 against 6 cells the smallest possible
              two-sided p is 2/84 = 0.024 (3 against 3: 0.1).
``same type`` the same cell type compared between mice (Penk+ of the mixed
              mouse against Penk+ of the other four; Penk- of the mixed mouse
              against Penk- of CAA-1116873). If mice differed for reasons other
              than cell type, these would differ too.

One multivariate test uses a whole list of ephys metrics at once: a
nearest-centroid score is fitted on the five single-type mice and applied,
unchanged, to the nine cells of the mixed mouse. The test asks whether the
score ranks the mixed mouse's Penk+ cells above its Penk- cells (exact
permutation of the 84 possible labellings).

The fit does not see the mixed mouse, but the metric list was not blind to it:
the 20 metrics in ``EPHYS`` were fixed after a first comparison of the 36
metrics in ``EPHYS_FIRST_LOOK``, which included the mixed mouse. The test is
therefore repeated with those 36 and with the 14 ephys metrics of the 2022
MATLAB analysis, which were chosen without reference to this test.

All tests are non-parametric. Effect size is Cliff's delta.

References
----------
Mann & Whitney 1947. "On a test of whether one of two random variables is
stochastically larger than the other." Annals of Mathematical Statistics
18(1):50-60. doi:10.1214/aoms/1177730491
Cliff 1993. "Dominance statistics: ordinal analyses to answer ordinal
questions." Psychological Bulletin 114(3):494-509.
doi:10.1037/0033-2909.114.3.494
Benjamini & Hochberg 1995. "Controlling the false discovery rate: a practical
and powerful approach to multiple testing." Journal of the Royal Statistical
Society B 57(1):289-300. doi:10.1111/j.2517-6161.1995.tb02031.x
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path(
    "/Users/tristan/Library/CloudStorage/Dropbox/Neuro/Margrie/hm2p/patching/patching"
)
MIXED = "CAA-1117044"
NEG_ONLY = "CAA-1116873"
POS, NEG = "penkpos", "penkneg"

#: Ephys metrics compared between cell types (review definitions), with label,
#: unit and family. Not pre-registered: picked from ``EPHYS_FIRST_LOOK`` to
#: drop near-duplicates, after a first comparison of all of them had been seen.
EPHYS = [
    ("rev_rmp", "Resting potential", "mV", "passive"),
    ("rev_rin_hyp", "Input resistance (hyperpolarising steps)", "MΩ", "passive"),
    ("rev_tau", "Membrane time constant", "ms", "passive"),
    ("rev_cap", "Capacitance (tau / Rin)", "pF", "passive"),
    ("rev_sag", "Sag at -300 pA", "%", "passive"),
    ("rev_rheo", "Rheobase (10 pA steps)", "pA", "firing"),
    ("rev_maxsp", "Maximum spikes in a 1 s step", "spikes", "firing"),
    ("rev_fi_gain", "F-I gain above first spiking step", "Hz / 100 pA", "firing"),
    ("rev_fi_200", "Spikes at +200 pA", "spikes", "firing"),
    ("rev_fi_300", "Spikes at +300 pA", "spikes", "firing"),
    ("rev_isi_first", "First inter-spike interval (first spiking step + 100 pA)", "ms", "firing"),
    ("rev_adapt", "Adaptation index (first spiking step + 100 pA)", "", "firing"),
    ("rev_ap1_latency", "Latency to first spike at rheobase", "ms", "firing"),
    ("rev_ap1_threshold", "Spike threshold", "mV", "spike shape"),
    ("rev_ap1_peak", "Spike peak", "mV", "spike shape"),
    ("rev_ap1_amplitude", "Spike amplitude", "mV", "spike shape"),
    ("rev_ap1_halfwidth", "Spike half-width", "ms", "spike shape"),
    ("rev_ap1_upstroke", "Maximum upstroke", "V/s", "spike shape"),
    ("rev_ap1_downstroke", "Maximum downstroke", "V/s", "spike shape"),
    ("rev_ap1_ahp", "Fast after-hyperpolarisation", "mV", "spike shape"),
]

#: Every review metric in the first comparison, before the list was shortened.
EPHYS_FIRST_LOOK = [
    "rev_rmp", "rev_rin_hyp", "rev_rin_all", "rev_rectif", "rev_tau", "rev_cap",
    "rev_sag", "rev_sag_vmin", "rev_rheo", "rev_rheo_iv", "rev_maxsp", "rev_maxsp_600",
    "rev_amp_at_max", "rev_fi_100", "rev_fi_200", "rev_fi_300", "rev_fi_400", "rev_fi_600",
    "rev_fi_gain", "rev_adapt", "rev_isi_first", "rev_isi_ratio", "rev_amp_drop",
    "rev_ap1_threshold", "rev_ap1_peak", "rev_ap1_amplitude", "rev_ap1_halfwidth",
    "rev_ap1_upstroke", "rev_ap1_downstroke", "rev_ap1_updown", "rev_ap1_ahp",
    "rev_ap1_latency", "rev_ap2_halfwidth", "rev_ap2_ahp", "rev_ap2_threshold",
    "rev_ap2_amp_pA",
]

#: Legacy (2022 MATLAB) ephys columns, recomputed exactly by the replica.
EPHYS_LEGACY = [
    ("leg_rmp", "RMP (legacy)", "mV"),
    ("leg_rheo", "Rheobase (legacy)", "pA"),
    ("leg_rin", "Rin (legacy)", "MΩ"),
    ("leg_tau", "tau (legacy)", "ms"),
    ("leg_incap", "tau / Rin (legacy)", "nF"),
    ("leg_sag", "Sag (legacy)", "%"),
    ("leg_maxsp", "Max spikes (legacy)", "spikes"),
]

MORPH_SUFFIX = {
    "len": ("total length", "µm"),
    "max_plen": ("maximum path length", "µm"),
    "bpoints": ("branch points", "count"),
    "mpeucl": ("Euclidean / path distance", ""),
    "maxbo": ("maximum branch order", ""),
    "mblen": ("mean branch length", "µm"),
    "mplen": ("mean path length", "µm"),
    "mbo": ("mean branch order", ""),
    "width": ("width (x extent)", "µm"),
    "height": ("height (y extent)", "µm"),
    "depth": ("depth (z extent)", "µm"),
    "shlpeakcr": ("Sholl peak crossings", "count"),
    "shlpeakcrdist": ("Sholl peak position", "µm"),
}

#: Morphology measures added for the review.
MORPH_REVIEW = [
    ("rev_z_extent", "Imaged z range of the dendrites", "µm", "imaging"),
    ("rev_z_below", "z range on the slice-surface side of the soma", "µm", "imaging"),
    ("rev_z_above", "z range on the stack-start side of the soma", "µm", "imaging"),
    ("depth_pial", "Soma distance to pia", "µm", "position"),
    ("rev_api_len_slab", "Apical length within 12 µm of the soma plane", "µm", "slab"),
    ("rev_bas_len_slab", "Basal length within 12 µm of the soma plane", "µm", "slab"),
    ("rev_len_slab", "Total length within 12 µm of the soma plane", "µm", "slab"),
    ("rev_api_bp_slab", "Apical branch points within the slab", "count", "slab"),
    ("rev_bas_bp_slab", "Basal branch points within the slab", "count", "slab"),
    ("rev_api_radial_xy_slab", "Apical reach in the slab (xy)", "µm", "slab"),
    ("rev_bas_radial_xy_slab", "Basal reach in the slab (xy)", "µm", "slab"),
    ("ml_bas_ntrees", "Number of basal dendrites", "count", "whole tree"),
    ("ml_api_width", "Apical width (x extent)", "µm", "whole tree"),
    ("ml_api_height", "Apical height (y extent)", "µm", "whole tree"),
    ("ml_bas_width", "Basal width (x extent)", "µm", "whole tree"),
    ("ml_bas_height", "Basal height (y extent)", "µm", "whole tree"),
]

#: Slice chart of the Penk results page: metric, button text.
PAGE_PANELS = [
    ("rev_maxsp", "Max spikes"),
    ("rev_isi_first", "First ISI"),
    ("rev_ap1_threshold", "Threshold"),
    ("rev_ap1_halfwidth", "Half-width"),
    ("rev_rin_hyp", "Input resistance"),
]
PAGE_DATA = REPO / "docs" / "figures" / "penk" / "data" / "patching_review.json"

log = logging.getLogger("patching_review_stats")


# --------------------------------------------------------------------------
def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b). +1 means every a is larger than every b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    d = a[:, None] - b[None, :]
    return float((np.sign(d)).mean())


def mwu(a: np.ndarray, b: np.ndarray, exact: bool = False) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    if exact:
        return exact_rank_p(a, b)
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def exact_rank_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided exact permutation p for the rank-sum statistic (ties allowed)."""
    from scipy.stats import rankdata

    x = np.r_[a, b]
    r = rankdata(x)
    n, na = len(x), len(a)
    obs = r[:na].sum()
    mid = na * (n + 1) / 2
    sums = np.array([r[list(c)].sum() for c in itertools.combinations(range(n), na)])
    return float(np.mean(np.abs(sums - mid) >= abs(obs - mid) - 1e-9))


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN kept)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if ok.size == 0:
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    adj = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out[order] = np.minimum(adj, 1.0)
    return out


def compare(df: pd.DataFrame, col: str) -> dict:
    """All comparisons for one metric."""

    def g(mask):
        return df.loc[mask, col].dropna().to_numpy(float)

    pos, neg = g(df.cell_type == POS), g(df.cell_type == NEG)
    mix = df.animal_id == MIXED
    wp, wn = g(mix & (df.cell_type == POS)), g(mix & (df.cell_type == NEG))
    op, on = g(~mix & (df.cell_type == POS)), g(~mix & (df.cell_type == NEG))
    out = {
        "n_pos": len(pos),
        "n_neg": len(neg),
        "med_pos": float(np.median(pos)) if len(pos) else np.nan,
        "med_neg": float(np.median(neg)) if len(neg) else np.nan,
        "iqr_pos": [float(x) for x in np.percentile(pos, [25, 75])] if len(pos) else [np.nan] * 2,
        "iqr_neg": [float(x) for x in np.percentile(neg, [25, 75])] if len(neg) else [np.nan] * 2,
        "delta_all": cliffs_delta(pos, neg),
        "p_all": mwu(pos, neg),
        "n_w_pos": len(wp),
        "n_w_neg": len(wn),
        "med_w_pos": float(np.median(wp)) if len(wp) else np.nan,
        "med_w_neg": float(np.median(wn)) if len(wn) else np.nan,
        "delta_within": cliffs_delta(wp, wn),
        "p_within": mwu(wp, wn, exact=True),
        "delta_between": cliffs_delta(op, on),
        "delta_pos_mice": cliffs_delta(wp, op),
        "p_pos_mice": mwu(wp, op),
        "delta_neg_mice": cliffs_delta(wn, on),
        "p_neg_mice": mwu(wn, on),
    }
    # Differences among the single-type Penk+ mice (animal effect within a type).
    groups = [x.dropna().to_numpy(float) for _, x in df[~mix & (df.cell_type == POS)].groupby("animal_id")[col]]
    groups = [x for x in groups if len(x) >= 2]
    try:
        out["p_kw_pos_mice"] = float(kruskal(*groups).pvalue) if len(groups) >= 3 else np.nan
    except ValueError:
        out["p_kw_pos_mice"] = np.nan
    return out


def table(df: pd.DataFrame, cols: list[tuple]) -> list[dict]:
    rows = []
    for c in cols:
        if c[0] not in df.columns:
            continue
        r = {"metric": c[0], "label": c[1], "unit": c[2], "family": c[3] if len(c) > 3 else ""}
        r.update(compare(df, c[0]))
        rows.append(r)
    q = bh(np.array([r["p_all"] for r in rows]))
    for r, qq in zip(rows, q, strict=True):
        r["q_all"] = float(qq)
    return rows


def held_out_score(df: pd.DataFrame, cols: list[str]) -> dict:
    """Nearest-centroid score fitted on single-type mice, tested in the mixed mouse."""
    train = df[df.animal_id != MIXED]
    test = df[df.animal_id == MIXED]
    mu, sd = train[cols].mean(), train[cols].std(ddof=1)
    med = train[cols].median()
    z_train = ((train[cols].fillna(med) - mu) / sd).to_numpy()
    z_test = ((test[cols].fillna(med) - mu) / sd).to_numpy()
    is_pos = (train.cell_type == POS).to_numpy()
    w = z_train[is_pos].mean(axis=0) - z_train[~is_pos].mean(axis=0)
    w = w / np.linalg.norm(w)
    s_train, s_test = z_train @ w, z_test @ w
    y = (test.cell_type == POS).to_numpy()
    n, k = len(y), int(y.sum())

    def auc(mask):
        return (cliffs_delta(s_test[mask], s_test[~mask]) + 1) / 2

    obs = auc(y)
    aucs = []
    for combo in itertools.combinations(range(n), k):
        m = np.zeros(n, bool)
        m[list(combo)] = True
        aucs.append(auc(m))
    aucs = np.array(aucs)
    return {
        "features": cols,
        "weights": [float(x) for x in w],
        "auc": float(obs),
        "p_one_sided": float(np.mean(aucs >= obs - 1e-12)),
        "p_two_sided": float(np.mean(np.abs(aucs - 0.5) >= abs(obs - 0.5) - 1e-12)),
        "n_labellings": int(len(aucs)),
        "test": [
            {"cell_index": int(c), "cell_type": t, "score": float(s)}
            for c, t, s in zip(test.cell_index, test.cell_type, s_test, strict=True)
        ],
        "train": [
            {"cell_index": int(c), "cell_type": t, "animal_id": a, "score": float(s)}
            for c, t, a, s in zip(train.cell_index, train.cell_type, train.animal_id, s_train, strict=True)
        ],
    }


def page_data(df: pd.DataFrame, rows: list[dict]) -> dict:
    """Cells and statistics for the slice chart of ``build_penk_report_html.py``."""
    group = {POS: "penk", NEG: "nonpenk"}
    by = {r["metric"]: r for r in rows}
    panels = {}
    for col, short in PAGE_PANELS:
        r = by[col]
        panels[col] = {
            "short": short,
            "label": r["label"] + (f" ({r['unit']})" if r["unit"] else ""),
            "n": {"penk": r["n_pos"], "nonpenk": r["n_neg"]},
            "median": {"penk": r["med_pos"], "nonpenk": r["med_neg"]},
            "delta_all": r["delta_all"],
            "delta_within": r["delta_within"],
            "p_within": r["p_within"],
        }
    cells = [
        {
            "cell_index": int(c.cell_index),
            "animal_id": c.animal_id,
            "celltype": group[c.cell_type],
            **{k: (float(c[k]) if np.isfinite(c[k]) else None) for k, _ in PAGE_PANELS},
        }
        for _, c in df.iterrows()
    ]
    return {"mixed_mouse": MIXED, "panels": panels, "cells": cells}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, default=REPO / "results" / "patching_review")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    e = pd.read_csv(args.dir / "ephys_cells.csv")
    m = pd.read_csv(args.dir / "morph_cells.csv")
    animals = pd.read_csv(REPO / "metadata" / "patching" / "animals.csv", dtype=str)
    age = {
        r.animal_id: (pd.to_datetime(r.date_slice, format="%y%m%d") - pd.to_datetime(r.dob, format="%y%m%d")).days
        for r in animals.itertuples()
    }
    e["age_days"] = e.animal_id.map(age)

    # Recording-quality flag: depolarised at rest or drifting between protocols.
    e["qc_fail"] = ((e.rev_rmp > -60) | (e.qc_v0_range > 8)).astype(int)
    e["qc_reason"] = ""
    e.loc[e.rev_rmp > -60, "qc_reason"] += "RMP above -60 mV; "
    e.loc[e.qc_v0_range > 8, "qc_reason"] += "Vm differs by more than 8 mV between protocols; "
    e.to_csv(args.dir / "ephys_cells.csv", index=False)

    ecols = [c[0] for c in EPHYS]
    out: dict = {
        "ephys": table(e, EPHYS),
        "ephys_qc_pass": table(e[e.qc_fail == 0], EPHYS),
        "ephys_legacy": table(e, EPHYS_LEGACY),
        "held_out": held_out_score(e, ecols),
        "held_out_qc_pass": held_out_score(e[e.qc_fail == 0], ecols),
        "qc_fail_cells": e.loc[e.qc_fail == 1, ["cell_index", "cell_type", "animal_id", "qc_reason"]].to_dict("records"),
        "age_days": age,
    }
    # Held-out score without resting potential (a health indicator as well as a property).
    out["held_out_no_rmp"] = held_out_score(e, [c for c in ecols if c != "rev_rmp"])

    # The same test with metric lists that were not picked for this comparison.
    legacy = pd.read_csv(args.data_root / "analysis" / "metrics.csv")
    lcols = [c for c in legacy.columns if c.startswith("ephys_")]
    el = e.merge(legacy[["cell_index", *lcols]], on="cell_index", validate="one_to_one")
    ok = el.qc_fail == 0
    out["held_out_matlab"] = held_out_score(el, lcols)
    out["held_out_matlab_qc_pass"] = held_out_score(el[ok], lcols)
    out["held_out_first_look"] = held_out_score(el, EPHYS_FIRST_LOOK)
    out["held_out_first_look_qc_pass"] = held_out_score(el[ok], EPHYS_FIRST_LOOK)

    # Relation of each ephys metric to resting potential, within cell type.
    rel = []
    for col, label, *_ in EPHYS[1:]:
        r = {"metric": col, "label": label}
        for t in (POS, NEG):
            s = e[e.cell_type == t][["rev_rmp", col]].dropna()
            rr = spearmanr(s.rev_rmp, s[col])
            r[f"rho_{t}"], r[f"p_{t}"] = float(rr.statistic), float(rr.pvalue)
        rel.append(r)
    out["ephys_vs_rmp"] = rel

    # Morphology: legacy table (as stored by MATLAB) and review measures.
    legacy_cols = []
    for key, name in (("api", "Apical"), ("bas", "Basal")):
        for s, (lab, unit) in MORPH_SUFFIX.items():
            legacy_cols.append((f"ml_{key}_{s}", f"{name} {lab}", unit, name.lower()))
    legacy_cols.append(("ml_bas_ntrees", "Number of basal dendrites", "count", "basal"))
    out["morph_legacy"] = table(m, legacy_cols)
    out["morph_review"] = table(m, MORPH_REVIEW)
    for key in ("morph_legacy", "morph_review"):
        for r in out[key]:
            rr = spearmanr(m.rev_z_extent, m[r["metric"]], nan_policy="omit")
            r["rho_z"], r["p_z"] = float(rr.statistic), float(rr.pvalue)
    # Cells with a comparable imaged range (both groups overlap from 60 um up).
    sub = m[m.rev_z_extent >= 60]
    out["morph_legacy_z60"] = table(sub, legacy_cols)
    out["morph_n_z60"] = {t: int((sub.cell_type == t).sum()) for t in (POS, NEG)}

    # Python port against MATLAB on the same trees.
    port = []
    for key in ("api", "bas"):
        for s in MORPH_SUFFIX:
            a, b = m[f"port_{key}_{s}"], m[f"ml_{key}_{s}"]
            rel_d = ((a - b) / b.replace(0, np.nan)).abs()
            port.append(
                {
                    "metric": f"{key}_{s}",
                    "median_port": float(a.median()),
                    "median_matlab": float(b.median()),
                    "median_rel_diff_pct": float(rel_d.median() * 100),
                    "max_rel_diff_pct": float(rel_d.max() * 100),
                    "rho": float(spearmanr(a, b).statistic),
                    "n_equal": int(np.isclose(a, b, rtol=1e-3).sum()),
                    "n": int(len(a)),
                }
            )
    out["morph_port_vs_matlab"] = port

    (args.dir / "stats.json").write_text(json.dumps(out, indent=1, default=float))
    log.info("wrote %s", args.dir / "stats.json")
    PAGE_DATA.parent.mkdir(parents=True, exist_ok=True)
    PAGE_DATA.write_text(json.dumps(page_data(e, out["ephys"]), default=float))

    def show(rows, title):
        log.info("\n== %s ==", title)
        log.info("%-34s %7s %7s %6s %7s %7s | %6s %7s | %6s %6s %6s", "metric", "med+", "med-", "delta", "p", "q", "d_in", "p_in", "d_btw", "d_++", "d_--")
        for r in rows:
            log.info(
                "%-34s %7.2f %7.2f %6.2f %7.4f %7.4f | %6.2f %7.4f | %6.2f %6.2f %6.2f",
                r["metric"][:34], r["med_pos"], r["med_neg"], r["delta_all"], r["p_all"], r["q_all"],
                r["delta_within"], r["p_within"], r["delta_between"], r["delta_pos_mice"], r["delta_neg_mice"],
            )

    show(out["ephys"], "ephys, review definitions, all cells")
    show(out["ephys_qc_pass"], "ephys, cells passing recording QC")
    show(out["ephys_legacy"], "ephys, legacy definitions")
    for k in (k for k in out if k.startswith("held_out")):
        h = out[k]
        log.info("%s: AUC %.3f, one-sided p %.4f, two-sided p %.4f (%d labellings)", k, h["auc"], h["p_one_sided"], h["p_two_sided"], h["n_labellings"])
    log.info("QC fail: %s", out["qc_fail_cells"])
    show(out["morph_review"], "morphology, review measures")
    show([r for r in out["morph_legacy"] if r["p_all"] < 0.1], "morphology, legacy metrics with p < 0.1")
    show([r for r in out["morph_legacy_z60"] if r["p_all"] < 0.1], f"morphology legacy, z range >= 60 um {out['morph_n_z60']}, p < 0.1")


if __name__ == "__main__":
    main()
