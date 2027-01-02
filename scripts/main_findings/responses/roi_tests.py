"""Tests over ROIs of everything ``responses/`` measures, and the effect of light by cell type.

Unit: the ROI. Every estimate is a mean, a ratio of means or a share over ROIs, with a bootstrap
that draws mice and then ROIs within each mouse (``responses_stats.py``). ``cells`` are the
counted cell bodies, counted dendrites and rejected ROIs with cell-like calcium events together;
each kind is tested on its own too. Rejected ROIs are never a control; the controls are those of
``controls.py`` (section ``controls``). Every measure that can be made from a continuous trace is
tested in all four signals.

Contrasts, for every measure:

  light          lights on against off: ratio of the means over ROIs (1: no difference) for what
                 has a zero, otherwise the mean difference
  movement       moving against still, likewise
  level          against the value expected without an effect (0, or the share expected by chance)
  type           Penk+ minus Penk-negative CamKII+, mice of each type resampled; p_shuffle from
                 every other way of giving the cell types to the mice (``cells`` only)
  light x type   the difference lights on minus off of every ROI, compared between the types
  move x type    the same for moving minus still

Besides the tables of this folder it reads those of robust/ (activity, maps, tuning), tuning/
(p values) and turning/, which hold all ROI groups and all four signals already; their main
results are given here for all cells together, as the sections named "earlier ...".

q: Benjamini-Hochberg over the contrasts of one kind in the group ``cells``.

Writes tests.csv to results/main-findings/responses. Local, about a minute.

Usage: PYTHONPATH=src python scripts/main_findings/responses/roi_tests.py
"""

from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from recording import CELLS, OUT, SIGNALS, F  # noqa: E402
from responses_stats import bh, group_test, mean_test, ratio_test, type_test  # noqa: E402

KEY = ["exp_id", "roi"]
MIN_ROIS, MIN_MICE, MIN_TYPE = 20, 5, 3
POSITIVE = ("spikes", "deconv", "events")


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(name, dtype={"animal": str}, low_memory=False)


def subsets(d: pd.DataFrame):
    yield "cells", d[d.group.isin(CELLS)]
    for g in CELLS:
        yield g, d[d.group == g]


def enough(d: pd.DataFrame) -> bool:
    """Whether both cell types have MIN_TYPE mice or more."""
    n = d.groupby("celltype").animal.nunique()
    return min(n.get("penk", 0), n.get("nonpenk", 0)) >= MIN_TYPE


def tests_of(job: dict) -> list[dict]:
    """All contrasts of one measure. ``job``: names, a table with the columns a, b (two
    conditions), v (a single value), and how to test them."""
    warnings.filterwarnings("ignore")
    d, out = job["d"], []
    head = {k: job[k] for k in ("section", "measure", "signal")}
    typed = job.get("typed", True)
    for g, x in subsets(d):
        rows = []
        shuffles = 1000 if g == "cells" else 0  # the slow check for all ROIs together only
        if "a" in x:
            y = x[np.isfinite(x.a) & np.isfinite(x.b)]
            if len(y) >= MIN_ROIS and y.animal.nunique() >= MIN_MICE:
                if job.get("ratio"):
                    rows.append((job["contrast"], ratio_test(y.a, y.b, y.animal), "ratio"))
                else:
                    rows.append((job["contrast"], mean_test(y.a - y.b, y.animal), "difference"))
                rows[-1][1].update(a=float(y.a.mean()), b=float(y.b.mean()))
                if typed and enough(y):
                    r = type_test(y.a - y.b, y.animal, y.celltype, n_boot_shuffle=shuffles)
                    rows.append((job["contrast"] + " x type", r, "difference"))
        if "v" in x:
            y = x[np.isfinite(x.v)]
            if len(y) >= MIN_ROIS and y.animal.nunique() >= MIN_MICE:
                if "null" in job:
                    rows.append(("level", mean_test(y.v, y.animal, job["null"]), "mean"))
                if typed and enough(y):
                    rows.append(
                        (
                            "type",
                            type_test(y.v, y.animal, y.celltype, n_boot_shuffle=shuffles),
                            "difference",
                        )
                    )
        for c, r, e in rows:
            out.append(dict(head, group=g, contrast=c, effect=e, **r))
    if job.get("kinds"):  # cell bodies against the other two kinds
        col = "v" if "v" in d else None
        v = d[col] if col else d.a - d.b
        y = d.assign(v=v)
        y = y[np.isfinite(y.v)]
        pairs = (
            ("soma - dendrite", y.group == "soma", y.group == "dendrite"),
            ("soma - cell-like", y.group == "soma", y.group == "rejected_cell_like"),
        )
        for c, p, q in pairs:
            if min(p.sum(), q.sum()) < MIN_ROIS:
                continue
            r = group_test(y.v[p], y.animal[p], y.v[q], y.animal[q])
            name = c if col else f"{job['contrast']}: {c}"
            out.append(dict(head, group="between", contrast=name, effect="difference", **r))
    return out


def job(section, measure, signal, d, **how) -> dict:
    keep = ["animal", "celltype", "group", *[c for c in ("a", "b", "v") if c in d]]
    return dict(section=section, measure=measure, signal=signal, d=d[keep].copy(), **how)


def pair(d, a, b, by=None) -> pd.DataFrame:
    """Columns a and b, each divided by ``by`` (default: the mean of the two)."""
    m = (d[a] + d[b]) / 2 if by is None else by
    m = m.where(m > 0)
    return d.assign(a=d[a] / m, b=d[b] / m)


def raw(d, a, b) -> pd.DataFrame:
    return d.assign(a=d[a], b=d[b])


def jobs() -> list[dict]:
    J: list[dict] = []
    act = read(F / "robust" / "activity.csv")
    act = act[act.group.isin(CELLS)]
    # ---------------------------------------------------------------- calcium events
    e = read(OUT / "events.csv")
    e5 = e[e.n_events >= 5]
    k = e5[e5.gcamp != "8f"]  # kinetics without the mouse with GCaMP8f
    sec = "events"
    for m in ("freq", "freq_big"):
        one = e5.assign(v=e5[f"{m}_all"])
        J.append(job(sec, m, "events", one, kinds=True))
        for c, a, b in (
            ("light", "light", "dark"),
            ("movement", "moving", "still"),
            ("light, still", "light_still", "dark_still"),
            ("light, moving", "light_moving", "dark_moving"),
        ):
            d = pair(e5, f"{m}_{a}", f"{m}_{b}", e5[f"{m}_all"])
            J.append(job(sec, m, "events", d, ratio=True, contrast=c, kinds=c in ("light",)))
    size = {"amp": "dff", "area": "dff", "deconv": "deconv", "spikes": "spikes"}
    for m, s in size.items():
        for c, a, b in (("light", "light", "dark"), ("movement", "moving", "still")):
            d = pair(e5, f"{m}_{a}", f"{m}_{b}")
            lab = m if s == "dff" else "sum over the event"
            J.append(job(sec, lab, s, d, ratio=True, contrast=c, kinds=c == "light"))
    for m in ("rise", "half_decay", "width"):
        J.append(job(sec, m, "dff", k.assign(v=k[f"{m}_all"]), kinds=True))
        for c, a, b in (("light", "light", "dark"), ("movement", "moving", "still")):
            J.append(job(sec, m, "dff", pair(k, f"{m}_{a}", f"{m}_{b}"), ratio=True, contrast=c))
    for m in ("near", "fano"):
        J.append(job(sec, m, "events", raw(e5, f"{m}_light", f"{m}_dark"), contrast="light"))
        v = (e5[f"{m}_light"] + e5[f"{m}_dark"]) / 2
        J.append(job(sec, m, "events", e5.assign(v=v), kinds=True))
    J.append(
        job(
            sec, "noise", "dff", pair(e, "noise_light", "noise_dark"), ratio=True, contrast="light"
        )
    )
    for m in ("half_decay", "width"):
        J.append(job(sec, f"rho_{m}", "dff", k.assign(v=k[f"rho_{m}"]), null=0.0))
    for s in ("spikes", "deconv"):
        for w in ("in", "out"):
            for c, a, b in (("light", "light", "dark"), ("movement", "moving", "still")):
                d = pair(e5, f"{w}_{s}_{a}", f"{w}_{s}_{b}")
                lab = "level inside events" if w == "in" else "level outside events"
                J.append(job(sec, lab, s, d, ratio=True, contrast=c))
    sd = act[act.signal == "dff"][[*KEY, "sd"]]
    x = e5.merge(sd, on=KEY)
    for w, lab in (("in", "level inside events"), ("out", "level outside events")):
        for c, a, b in (("light", "light", "dark"), ("movement", "moving", "still")):
            d = x.assign(a=x[f"{w}_dff_{a}"] / x.sd, b=x[f"{w}_dff_{b}"] / x.sd)
            J.append(job(sec, lab, "dff", d, contrast=c))
    # ---------------------------------------------------------------- speed and movement
    sp = read(OUT / "speed.csv")
    sec = "speed"
    for s in SIGNALS:
        d = sp[sp.signal == s]
        for m in ("rho_speed", "rho_speed_given_ahv", "rho_ahv", "rho_ahv_given_speed"):
            J.append(job(sec, m, s, d.assign(v=d[m]), null=0.0, kinds=True))
            p = d[m.replace("rho", "p")]
            up = np.where(p.notna(), (p < 0.05) & (d[m] > 0), np.nan)
            dn = np.where(p.notna(), (p < 0.05) & (d[m] < 0), np.nan)
            J.append(job(sec, f"share up, {m}", s, d.assign(v=up), null=0.025, kinds=True))
            J.append(job(sec, f"share down, {m}", s, d.assign(v=dn), null=0.025))
        J.append(
            job(sec, "rho_speed", s, raw(d, "rho_speed_light", "rho_speed_dark"), contrast="light")
        )
        ratio = s in POSITIVE
        J.append(
            job(
                sec,
                "matched movement",
                s,
                raw(d, "fast_all", "early_rest_all"),
                ratio=ratio,
                contrast="movement",
                kinds=True,
            )
        )
        q = d.assign(a=d.fast_light - d.early_rest_light, b=d.fast_dark - d.early_rest_dark)
        J.append(job(sec, "matched movement", s, q, contrast="light"))
        for ev in ("start", "stop"):
            J.append(
                job(
                    sec,
                    f"{ev} of movement",
                    s,
                    d.assign(v=d[f"{ev}_change_all"]),
                    null=0.0,
                    kinds=True,
                )
            )
            J.append(
                job(
                    sec,
                    f"{ev} of movement",
                    s,
                    raw(d, f"{ev}_change_light", f"{ev}_change_dark"),
                    contrast="light",
                )
            )
        for h in ("any", "still", "moving", "begins"):
            for w in ("on", "off"):
                J.append(
                    job(
                        sec,
                        f"switch {w}, {h}",
                        s,
                        d.assign(v=d[f"switch_{w}_{h}"]),
                        null=0.0,
                        kinds=h == "still",
                    )
                )
    # ---------------------------------------------------------------- tuning
    tu = read(OUT / "tuning.csv")
    p3 = read(F / "tuning" / "pvalues.csv").rename(columns={"exp": "exp_id"})
    p4 = read(F / "robust" / "tuning.csv")
    sec = "tuning"
    for s in SIGNALS:
        src = p4 if s == "deconv" else p3
        cols = {
            f"{s}_{v}_{c}": f"p_{v}_{c}" for v in ("hd", "place") for c in ("all", "light", "dark")
        }
        d = tu[tu.signal == s].merge(src[[*KEY, *cols]].rename(columns=cols), on=KEY, how="left")
        for v, strong in (("hd", "mvl_x"), ("place", "info_x")):
            f = {
                c: np.where(d[f"p_{v}_{c}"].notna(), d[f"p_{v}_{c}"] < 0.05, np.nan)
                for c in ("all", "light", "dark")
            }
            J.append(job(sec, f"share tuned, {v}", s, d.assign(v=f["all"]), null=0.05, kinds=True))
            J.append(
                job(
                    sec,
                    f"share tuned, {v}",
                    s,
                    d.assign(a=f["light"], b=f["dark"]),
                    contrast="light",
                )
            )
            J.append(job(sec, strong, s, d.assign(v=d[f"{strong}_all"]), null=0.0, kinds=True))
            J.append(
                job(sec, strong, s, raw(d, f"{strong}_light", f"{strong}_dark"), contrast="light")
            )
            on = d[d[f"p_{v}_all"] < 0.05]
            J.append(
                job(
                    sec,
                    f"{strong}, tuned ROIs",
                    s,
                    raw(on, f"{strong}_light", f"{strong}_dark"),
                    contrast="light",
                )
            )
            for m in ("width",) if v == "hd" else ("field", "fields", "sparsity"):
                J.append(job(sec, f"{m}, tuned ROIs", s, on.assign(v=on[f"{m}_all"]), kinds=True))
                J.append(
                    job(
                        sec,
                        f"{m}, tuned ROIs",
                        s,
                        raw(on, f"{m}_light", f"{m}_dark"),
                        contrast="light",
                    )
                )
            if v == "hd":
                J.append(
                    job(
                        sec,
                        "pd_across - pd_within, tuned ROIs",
                        s,
                        on.assign(v=on.pd_across - on.pd_within),
                        null=0.0,
                    )
                )
                J.append(
                    job(sec, "pd_within, tuned ROIs", s, on.assign(v=on.pd_within), null=90.0)
                )
                J.append(
                    job(sec, "pd_across, tuned ROIs", s, on.assign(v=on.pd_across), null=90.0)
                )
        both = np.where(
            d.p_hd_all.notna() & d.p_place_all.notna(),
            (d.p_hd_all < 0.05) & (d.p_place_all < 0.05),
            np.nan,
        )
        J.append(job(sec, "share tuned to both", s, d.assign(v=both), null=0.0025))
        if s == "events":
            for m in ("mvl_x", "info_x"):
                J.append(
                    job(
                        sec,
                        f"{m}, equal events",
                        s,
                        raw(d, f"thin_{m}_light", f"thin_{m}_dark"),
                        contrast="light",
                    )
                )
    # ---------------------------------------------------------------- shared activity, course
    co = read(OUT / "conditions.csv")
    sec = "conditions"
    for s in SIGNALS:
        d = co[co.signal == s]
        for m in ("pair", "ac2"):
            J.append(
                job(
                    sec,
                    m,
                    s,
                    d.assign(v=(d[f"{m}_light"] + d[f"{m}_dark"]) / 2),
                    null=0.0,
                    kinds=True,
                )
            )
            J.append(job(sec, m, s, raw(d, f"{m}_light", f"{m}_dark"), contrast="light"))
        for m in ("pair_image", "pair_cycle"):
            v = (d[f"{m}_light"] + d[f"{m}_dark"]) / 2
            J.append(job("controls", m, s, d.assign(v=v), null=0.0, typed=False))
            J.append(job("controls", m, s, raw(d, f"{m}_light", f"{m}_dark"), contrast="light"))
        f = np.where(d.p_syllable.notna(), d.p_syllable < 0.05, np.nan)
        J.append(job(sec, "share, syllable", s, d.assign(v=f), null=0.05, kinds=True))
    # ---------------------------------------------------------------- controls
    ct = read(OUT / "controls.csv")
    sec = "controls"
    for s in SIGNALS:
        d = ct[ct.signal == s]
        J.append(
            job(
                sec,
                "variance that goes with image movement",
                s,
                d.assign(v=d.r2),
                typed=False,
                null=0.0,
            )
        )
        for v in ("hd", "place"):
            f = {
                k: np.where(d[f"{k}_p_{v}"].notna(), d[f"{k}_p_{v}"] < 0.05, np.nan)
                for k in ("own", "image", "other")
            }
            for k in f:
                J.append(
                    job(sec, f"share tuned, {v}: {k}", s, d.assign(v=f[k]), null=0.05, typed=False)
                )
            J.append(
                job(
                    sec,
                    f"share tuned, {v}",
                    s,
                    d.assign(a=f["own"], b=f["other"]),
                    contrast="own - other mouse",
                    typed=False,
                )
            )
            J.append(
                job(
                    sec,
                    f"share tuned, {v}",
                    s,
                    d.assign(a=f["image"], b=f["other"]),
                    contrast="image movement out - other mouse",
                    typed=False,
                )
            )
        for k in ("own", "image", "other"):
            J.append(
                job(
                    sec,
                    f"rho_speed: {k}",
                    s,
                    d.assign(v=d[f"{k}_rho_speed"]),
                    null=0.0,
                    typed=False,
                )
            )
            p = d[f"{k}_p_speed"]
            J.append(
                job(
                    sec,
                    f"share tuned, speed: {k}",
                    s,
                    d.assign(v=np.where(p.notna(), p < 0.05, np.nan)),
                    null=0.05,
                    typed=False,
                )
            )
            J.append(
                job(
                    sec,
                    f"moving against still: {k}",
                    s,
                    raw(d, f"{k}_moving", f"{k}_still"),
                    ratio=s in POSITIVE,
                    contrast="movement",
                    typed=False,
                )
            )
            if k != "other":  # the light schedule is the same in all mice
                for m, a, b in (
                    ("lights on against off", "light", "dark"),
                    ("lights on against off, still", "light_still", "dark_still"),
                ):
                    J.append(
                        job(
                            sec,
                            f"{m}: {k}",
                            s,
                            raw(d, f"{k}_{a}", f"{k}_{b}"),
                            ratio=s in POSITIVE,
                            contrast="light",
                            typed=False,
                        )
                    )
    ce = read(OUT / "controls-events.csv")
    for k in ("up", "down"):
        J.append(
            job(
                sec,
                f"events per minute, {k}ward",
                "events",
                ce.assign(v=ce[f"{k}_all"]),
                null=0.0,
                typed=False,
            )
        )
        for c, a, b in (("light", "light", "dark"), ("movement", "moving", "still")):
            J.append(
                job(
                    sec,
                    f"events per minute, {k}ward",
                    "events",
                    raw(ce, f"{k}_{a}", f"{k}_{b}"),
                    ratio=True,
                    contrast=c,
                    typed=False,
                )
            )
    J.append(
        job(
            sec,
            "downward events for one upward",
            "events",
            ce.assign(a=ce.down_all, b=ce.up_all),
            ratio=True,
            contrast="down / up",
            typed=False,
        )
    )
    for w in ("on", "off"):
        for x in ("raw", "ring", "dff"):
            for k in ("first", "later"):
                J.append(
                    job(
                        sec,
                        f"switch {w}, {x}, {k}",
                        "dff",
                        ce.assign(v=ce[f"{w}_{x}_{k}"]),
                        null=0.0,
                        typed=False,
                    )
                )
    # ---------------------------------------------------------------- earlier analyses, all cells
    sec = "earlier activity"
    for s in SIGNALS:
        d = act[act.signal == s]
        z = (
            d
            if s in POSITIVE
            else d.assign(
                **{
                    c: d[c] / d.sd
                    for c in (
                        "light",
                        "dark",
                        "still",
                        "move",
                        "spot",
                        "travel",
                        "light_still",
                        "dark_still",
                        "light_move",
                        "dark_move",
                    )
                }
            )
        )
        for m, a, b, c in (
            ("lights on against off", "light", "dark", "light"),
            ("moving against still", "move", "still", "movement"),
            ("travelling against on the spot", "travel", "spot", "movement"),
            ("lights on against off, still", "light_still", "dark_still", "light"),
            ("lights on against off, moving", "light_move", "dark_move", "light"),
        ):
            J.append(job(sec, m, s, raw(z, a, b), ratio=s in POSITIVE, contrast=c, kinds=True))
        q = z.assign(a=z.light_move - z.light_still, b=z.dark_move - z.dark_still)
        J.append(job(sec, "moving minus still", s, q, contrast="light"))
    mp = read(F / "robust" / "maps.csv")
    for s in SIGNALS:
        for v in ("square", "hd"):
            d = mp[(mp.signal == s) & (mp["var"] == v) & mp.group.isin(CELLS)]
            J.append(
                job(
                    "earlier maps",
                    f"same light minus other light, {v}",
                    s,
                    d.assign(v=d.within - d.across),
                    null=0.0,
                )
            )
            J.append(job("earlier maps", f"same light, {v}", s, d.assign(v=d.within), null=0.0))
    tn = read(F / "turning" / "per-roi.csv")
    tn["celltype"] = tn.animal.map(act.drop_duplicates("animal").set_index("animal").celltype)
    for s in SIGNALS:
        d = tn[tn.signal == s]
        f = np.where(d.p_lr_held.notna(), d.p_lr_held < 0.05, np.nan)
        J.append(
            job(
                "earlier turning",
                "share, left against right",
                s,
                d.assign(v=f),
                null=0.05,
                kinds=True,
            )
        )
        J.append(
            job(
                "earlier turning",
                "left against right, held-out half",
                s,
                raw(d, "held_out_light", "held_out_dark"),
                contrast="light",
            )
        )
        J.append(
            job(
                "earlier turning",
                "left against right, held-out half",
                s,
                d.assign(v=d.held_out_all),
                null=0.0,
            )
        )
    return J


if __name__ == "__main__":
    J = jobs()
    with ProcessPoolExecutor(7) as p:
        rows = [r for rs in p.map(tests_of, J, chunksize=4) for r in rs]
    t = pd.DataFrame(rows)
    t["family"] = np.where(t.contrast.str.contains(" x type"), "x type", t.contrast)
    t["q"] = np.nan
    for _, i in t[t.group == "cells"].groupby("family").groups.items():
        t.loc[i, "q"] = bh(t.loc[i, "p"])
    for c in ("n_rois", "n_mice"):
        t[c] = t[c].astype(str)
    t.to_csv(OUT / "tests.csv", index=False)
    print(len(J), "measures,", len(t), "tests")
