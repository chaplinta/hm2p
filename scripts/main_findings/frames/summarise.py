"""Summaries of the reference-frame analysis (``compute.py``) over cells and mice.

Reads the tables of ``results/main-findings/frames`` and writes ``summary.csv`` (one row per
result) and ``summary.log``. Every result over ROIs uses the two-level bootstrap of
``cell_level.cell_test`` (mice, then ROIs within a mouse) on the mean. A score is reported after
subtracting the mean of the ROI's own time-shifted scores (the leave-one-location-out
correlation has a small negative expectation without tuning). The conditions ``travel`` and
``resid`` have no shifted scores of their own and take the mean of the condition ``all``.

Usage: ``summarise.py [n_boot]`` (default 2000).
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import cell_test  # noqa: E402

ROOT = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
OUT = Path(ROOT) / "results" / "main-findings" / "frames" / os.environ.get("HM2P_FRAMES_TAG", "")
N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
FRAMES = ("room", "maze", "body", "turn3", "route", "route3")
SIGNALS = ("spikes", "dff", "deconv", "events", "onsets")
KINDS = ("soma", "dendrite", "control")
ROWS: list[dict] = []


def boot(values, animals, statistic=np.mean, null_value=0.0) -> dict:
    """``cell_test`` with NaN-safe handling of too few mice."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v) if v.ndim == 1 else np.isfinite(v).all(axis=1)
    if ok.sum() < 5 or pd.unique(np.asarray(animals)[ok]).size < 2:
        return {
            "est": np.nan,
            "lo": np.nan,
            "hi": np.nan,
            "p": np.nan,
            "n_cells": int(ok.sum()),
            "n_mice": 0,
        }
    return cell_test(v, animals, statistic=statistic, null_value=null_value, n_boot=N_BOOT)


def mice(values, animals) -> tuple[int, int]:
    """Mice with a positive mean, and mice with a value."""
    m = pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(animals)).mean().dropna()
    return int((m > 0).sum()), int(m.size)


def add(
    analysis: str, signal: str, kind: str, what: str, cond: str, values, animals, **kw
) -> dict:
    r = boot(values, animals, **kw)
    pos, tot = mice(values, animals) if np.asarray(values).ndim == 1 else (np.nan, np.nan)
    row = {"analysis": analysis, "signal": signal, "kind": kind, "what": what, "cond": cond, **r}
    row.update(mice_pos=pos, mice_total=tot)
    ROWS.append(row)
    return row


def spearman(v: np.ndarray) -> float:
    return float(stats.spearmanr(v[:, 0], v[:, 1]).statistic)


def cell_minus_control(v: np.ndarray) -> float:
    """Mean of column 0 over the rows flagged in column 1 minus the mean over the others."""
    a, b = v[v[:, 1] == 1, 0], v[v[:, 1] == 0, 0]
    return float(a.mean() - b.mean()) if a.size and b.size else np.nan


def fmt(r: dict) -> str:
    return (
        f"{r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] p={r['p']:.3g} "
        f"n={r['n_cells']} mice={r['n_mice']} pos={r['mice_pos']}/{r['mice_total']}"
    )


log = open(OUT / "summary.log", "w")


def say(*a) -> None:
    print(*a)
    print(*a, file=log, flush=True)


sc = pd.read_csv(OUT / "scores.csv", dtype={"animal": str})
sc = sc[sc["kind"].isin(KINDS)].copy()
base = sc[sc["cond"] == "all"].set_index(["exp_id", "roi", "signal"])
for f in FRAMES:
    own = sc[f"{f}_null"]
    idx = pd.MultiIndex.from_frame(sc[["exp_id", "roi", "signal"]])
    borrowed = base[f"{f}_null"].reindex(idx).to_numpy()
    sc[f"{f}_c"] = sc[f] - np.where(np.isfinite(own), own, borrowed)
sc["scr_c"] = sc["scr_mean"] - np.where(
    np.isfinite(sc["maze_null"]),
    sc["maze_null"],
    base["maze_null"]
    .reindex(pd.MultiIndex.from_frame(sc[["exp_id", "roi", "signal"]]))
    .to_numpy(),
)
celltype = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(f"{ROOT}/metadata/imaging/animals.csv", newline=""))
}
beh = pd.read_csv(OUT / "behaviour.csv", dtype={"animal": str})
say(f"recordings {len(beh)}, mice {beh['animal'].nunique()}, n_boot {N_BOOT}")
say(sc[sc["cond"] == "all"].groupby(["signal", "kind"]).size().unstack().to_string())

# ---------------------------------------------------------------- behaviour
say("\n== behaviour per recording (median, min, max)")
for c in (
    "n_target",
    "n_squares",
    "n_squares_two_facings",
    "n_bins",
    "n_passes",
    "share_away",
    "share_left_of_turns",
    "share_turning",
    "speed_towards",
    "speed_away",
    "speed_left",
    "speed_right",
    "v_room_maze",
    "v_room_body",
    "v_maze_body",
    "hd_map_R",
    "hd_map_offset_deg",
    "ahv_dhd_spearman",
):
    say(f"{c:24s} {beh[c].median():9.3f} {beh[c].min():9.3f} {beh[c].max():9.3f}")
ct = pd.read_csv(OUT / "cross.csv")
ct["family"] = ct["indicator"].str.split("/").str[0]
cols = [c for c in ct.columns if c not in ("exp_id", "animal", "cond", "indicator", "family")]
say("\n== cross-talk from the behaviour alone: score of a signal that follows one frame exactly")
say("median over recordings (rows: the frame the signal follows; columns: the frame scored)")
say(
    ct[ct["cond"] == "all"]
    .groupby(["exp_id", "family"])[cols]
    .mean()
    .groupby("family")
    .median()
    .round(2)
    .to_string()
)
say("min and max over recordings")
g = ct[ct["cond"] == "all"].groupby(["exp_id", "family"])[cols].mean().groupby("family")
say(g.min().round(2).to_string())
say(g.max().round(2).to_string())

# ---------------------------------------------------------------- headline scores
say("\n== score minus shift mean, mean over ROIs [95 % interval], condition all")
for s in SIGNALS:
    for k in KINDS:
        d = sc[(sc["signal"] == s) & (sc["kind"] == k) & (sc["cond"] == "all")]
        for f in (*FRAMES, "scr"):
            r = add("score", s, k, f, "all", d[f"{f}_c"], d["animal"])
            say(f"{s:7s} {k:9s} {f:7s} {fmt(r)}")
say("\n== cell bodies minus control ROIs (mean difference, mice resampled with their ROIs)")
for s in SIGNALS:
    d = sc[(sc["signal"] == s) & (sc["cond"] == "all") & sc["kind"].isin(("soma", "control"))]
    for f in FRAMES:
        v = np.column_stack([d[f"{f}_c"], (d["kind"] == "soma").astype(float)])
        r = add(
            "soma_minus_control",
            s,
            "soma-control",
            f,
            "all",
            v,
            d["animal"],
            statistic=cell_minus_control,
        )
        per = d.groupby(["animal", "kind"])[f"{f}_c"].mean().unstack().dropna()
        r["mice_pos"], r["mice_total"] = int((per["soma"] > per["control"]).sum()), len(per)
        say(f"{s:7s} {f:7s} {fmt(r)}")

say("\n== differences between frames within an ROI (score minus shift mean)")
PAIRS = (("room", "maze"), ("room", "body"), ("maze", "body"), ("maze", "scr"), ("route", "body"))
for s in SIGNALS:
    for k in KINDS:
        d = sc[(sc["signal"] == s) & (sc["kind"] == k) & (sc["cond"] == "all")]
        for a, b in PAIRS:
            r = add("difference", s, k, f"{a}-{b}", "all", d[f"{a}_c"] - d[f"{b}_c"], d["animal"])
            say(f"{s:7s} {k:9s} {a}-{b:6s} {fmt(r)}")

say("\n== share of ROIs with p < 0.05 against their own shifts (5 % expected), and best frame")
for s in SIGNALS:
    for k in KINDS:
        d = sc[(sc["signal"] == s) & (sc["kind"] == k) & (sc["cond"] == "all")]
        txt = []
        for f in FRAMES:
            ok = d[f"{f}_p"].notna()
            r = add(
                "share_p05",
                s,
                k,
                f,
                "all",
                (d.loc[ok, f"{f}_p"] < 0.05).astype(float),
                d.loc[ok, "animal"],
                null_value=0.05,
            )
            txt.append(f"{f} {r['est']:.3f} [{r['lo']:.3f},{r['hi']:.3f}]")
        three = d[["room_c", "maze_c", "body_c"]].dropna()
        best = three.to_numpy().argmax(axis=1)
        share = [float((best == i).mean()) for i in range(3)]
        for i, f in enumerate(("room", "maze", "body")):
            ROWS.append(
                {
                    "analysis": "best_frame_share",
                    "signal": s,
                    "kind": k,
                    "what": f,
                    "cond": "all",
                    "est": share[i],
                    "n_cells": len(three),
                }
            )
        say(
            f"{s:7s} {k:9s} "
            + "; ".join(txt)
            + f" | best room/maze/body {share[0]:.2f}/{share[1]:.2f}/{share[2]:.2f}"
        )

# ---------------------------------------------------------------- population-level shift null
say("\n== mean raw score over ROIs against the same mean for each time shift (100 shifts)")
nulls = {e: np.load(OUT / "null" / f"{e}.npz") for e in beh["exp_id"]}
for s in SIGNALS:
    for k in KINDS:
        for cond in ("all", "light", "dark"):
            d = sc[(sc["signal"] == s) & (sc["kind"] == k) & (sc["cond"] == cond)]
            null = {}
            for f in FRAMES:
                parts = []
                for e, z in nulls.items():
                    if f"{s}/{cond}/{f}" in z:
                        parts.append(z[f"{s}/{cond}/{f}"][:, z["kind"] == k])
                null[f] = np.concatenate(parts, axis=1)
            txt = []
            for f in FRAMES:
                o, nm = float(d[f].mean()), np.nanmean(null[f], axis=1)
                zv = (o - nm.mean()) / nm.std()
                p = (1 + (nm >= o).sum()) / (1 + nm.size)
                ROWS.append(
                    {
                        "analysis": "population_shift",
                        "signal": s,
                        "kind": k,
                        "what": f,
                        "cond": cond,
                        "est": o - nm.mean(),
                        "lo": np.quantile(nm, 0.025) - nm.mean(),
                        "hi": np.quantile(nm, 0.975) - nm.mean(),
                        "p": p,
                        "z": zv,
                        "n_cells": len(d),
                    }
                )
                txt.append(f"{f} {o - nm.mean():+.3f} z={zv:+.1f}")
            if cond == "all":
                # share of ROIs whose best frame is room, maze or body when the activity is shifted
                st = np.stack(
                    [null[f] - np.nanmean(null[f], axis=0) for f in ("room", "maze", "body")]
                )
                okc = np.isfinite(st).all(axis=0)
                b = np.where(okc, st.argmax(axis=0), -1)
                sh = [(b == i).sum() / okc.sum() for i in range(3)]
                txt.append(f"| best under shifts {sh[0]:.2f}/{sh[1]:.2f}/{sh[2]:.2f}")
            say(f"{s:7s} {k:9s} {cond:5s} " + "  ".join(txt))

# ---------------------------------------------------------------- lights on against off
say("\n== lights on and off: score minus shift mean, and the difference on - off within an ROI")
wide = sc.pivot_table(
    index=["exp_id", "animal", "roi", "kind", "signal"],
    columns="cond",
    values=[f"{f}_c" for f in FRAMES],
).reset_index()
wide.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in wide.columns]
for s in SIGNALS:
    for k in KINDS:
        d = wide[(wide["signal"] == s) & (wide["kind"] == k)]
        for f in FRAMES:
            on = add("score", s, k, f, "light", d[f"{f}_c_light"], d["animal"])
            off = add("score", s, k, f, "dark", d[f"{f}_c_dark"], d["animal"])
            r = add(
                "light_minus_dark",
                s,
                k,
                f,
                "light-dark",
                d[f"{f}_c_light"] - d[f"{f}_c_dark"],
                d["animal"],
            )
            say(
                f"{s:7s} {k:9s} {f:7s} on {on['est']:+.3f} [{on['lo']:+.3f},{on['hi']:+.3f}] off {off['est']:+.3f} [{off['lo']:+.3f},{off['hi']:+.3f}] on-off {fmt(r)}"
            )
        for a, b in (("room", "maze"), ("room", "body"), ("room", "route")):
            v = (d[f"{a}_c_light"] - d[f"{a}_c_dark"]) - (d[f"{b}_c_light"] - d[f"{b}_c_dark"])
            r = add(
                "light_interaction",
                s,
                k,
                f"({a} on-off)-({b} on-off)",
                "light-dark",
                v,
                d["animal"],
            )
            say(f"{s:7s} {k:9s} ({a} on-off)-({b} on-off) {fmt(r)}")

# ---------------------------------------------------------------- reliability between halves
say(
    "\n== reliability: Spearman correlation over ROIs between the two halves (alternate light cycles)"
)
for s in SIGNALS:
    for k in KINDS:
        d = wide[(wide["signal"] == s) & (wide["kind"] == k)]
        txt = []
        for f in (*FRAMES, "room-maze"):
            if f == "room-maze":
                v = np.column_stack(
                    [d["room_c_half0"] - d["maze_c_half0"], d["room_c_half1"] - d["maze_c_half1"]]
                )
            else:
                v = np.column_stack([d[f"{f}_c_half0"], d[f"{f}_c_half1"]])
            r = add(
                "split_half_spearman", s, k, f, "half0,half1", v, d["animal"], statistic=spearman
            )
            txt.append(f"{f} {r['est']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}]")
        say(f"{s:7s} {k:9s} " + "; ".join(txt))
say("\n== the same between lights on and off")
for s in SIGNALS:
    for k in KINDS:
        d = wide[(wide["signal"] == s) & (wide["kind"] == k)]
        txt = []
        for f in FRAMES:
            v = np.column_stack([d[f"{f}_c_light"], d[f"{f}_c_dark"]])
            r = add(
                "light_dark_spearman", s, k, f, "light,dark", v, d["animal"], statistic=spearman
            )
            txt.append(f"{f} {r['est']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}]")
        say(f"{s:7s} {k:9s} " + "; ".join(txt))

# ---------------------------------------------------------------- speed and movement state
say(
    "\n== speed and movement state: score with their means removed (resid) and travelling only, minus all"
)
for s in SIGNALS:
    for k in ("soma", "control"):
        d = wide[(wide["signal"] == s) & (wide["kind"] == k)]
        txt = []
        for f in FRAMES:
            for c in ("resid", "travel"):
                r = add("score", s, k, f, c, d[f"{f}_c_{c}"], d["animal"])
                txt.append(f"{f}/{c} {r['est']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}]")
        say(f"{s:7s} {k:9s} " + "; ".join(txt))

# ---------------------------------------------------------------- tested library functions
say(
    "\n== conjunctive_frame.frame_scores as it is (sign prediction, no minimum distance, no shifts): mean raw score"
)
d0 = sc[sc["cond"] == "all"]
for s in SIGNALS:
    for k in KINDS:
        d = d0[(d0["signal"] == s) & (d0["kind"] == k)]
        txt = []
        for tag in ("travel", "facing"):
            for fr in ("allo", "root"):
                r = add("library", s, k, f"{fr}_{tag}", "all", d[f"lib_{fr}_{tag}"], d["animal"])
                txt.append(f"{fr}/{tag} {r['est']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}]")
            r = add(
                "library",
                s,
                k,
                f"allo-root_{tag}",
                "all",
                d[f"lib_allo_{tag}"] - d[f"lib_root_{tag}"],
                d["animal"],
            )
            txt.append(f"allo-root/{tag} {r['est']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}]")
        say(f"{s:7s} {k:9s} " + "; ".join(txt))

# ---------------------------------------------------------------- two-direction tuning
say(
    "\n== head-direction harmonics: share of ROIs with p < 0.05 against shifts; a = tuning curve, r = after the place prediction"
)
hm = pd.read_csv(OUT / "harmonics.csv", dtype={"animal": str})
hm = hm[hm["kind"].isin(KINDS)].copy()
for j in range(1, 5):
    for t in ("a", "r"):
        hm[f"{t}{j}_z"] = (hm[f"{t}{j}"] - hm[f"{t}{j}_null"]) / hm[f"{t}{j}_null_sd"]
hm["bi_a"] = (hm["a2"] - hm["a1"]) / (hm["a2"] + hm["a1"])
hm["bi_r"] = (hm["r2"] - hm["r1"]) / (hm["r2"] + hm["r1"])
hm["two_dir"] = ((hm["r2_p"] < 0.05) & (hm["r2"] > hm["r1"])).astype(float)
hm["one_dir"] = ((hm["r1_p"] < 0.05) & (hm["r1"] >= hm["r2"])).astype(float)
for s in SIGNALS:
    for k in KINDS:
        d = hm[(hm["signal"] == s) & (hm["kind"] == k)]
        txt = []
        for c in ("a1", "a2", "a4", "r1", "r2", "r3", "r4"):
            r = add(
                "harmonic_share_p05",
                s,
                k,
                c,
                "all",
                (d[f"{c}_p"] < 0.05).astype(float),
                d["animal"],
                null_value=0.05,
            )
            txt.append(f"{c} {r['est']:.2f} [{r['lo']:.2f},{r['hi']:.2f}]")
        for c in ("two_dir", "one_dir"):
            r = add("harmonic_class", s, k, c, "all", d[c], d["animal"])
            txt.append(f"{c} {r['est']:.2f} [{r['lo']:.2f},{r['hi']:.2f}]")
        for c in ("r1_z", "r2_z", "r4_z", "bi_r"):
            r = add("harmonic_mean", s, k, c, "all", d[c], d["animal"])
            txt.append(f"{c} {r['est']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}]")
        say(f"{s:7s} {k:9s} " + "; ".join(txt))
say(
    "\n== Spearman over ROIs between harmonic strength (z against shifts, after the place prediction) and frame scores"
)
m = hm.merge(
    sc[sc["cond"] == "all"][["exp_id", "roi", "signal", "room_c", "maze_c", "body_c", "route_c"]],
    on=["exp_id", "roi", "signal"],
)
for s in SIGNALS:
    for k in KINDS:
        d = m[(m["signal"] == s) & (m["kind"] == k)]
        txt = []
        for h in ("r1_z", "r2_z", "r4_z", "bi_r"):
            for f in ("room_c", "maze_c"):
                r = add(
                    "harmonic_vs_frame",
                    s,
                    k,
                    f"{h}~{f}",
                    "all",
                    d[[h, f]].to_numpy(),
                    d["animal"],
                    statistic=spearman,
                )
                txt.append(f"{h}~{f} {r['est']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}]")
        say(f"{s:7s} {k:9s} " + "; ".join(txt))

# ---------------------------------------------------------------- dead-end arms
say(
    "\n== dead-end arms of the corner modules, facing the end wall: share of the variance between the eight arms per contrast (1/7 expected)"
)
ar = pd.read_csv(OUT / "arms.csv", dtype={"animal": str})
ar = ar[ar["kind"].isin(KINDS) & (ar["min_frames"] >= 30)].copy()
side = np.array([-1, 1, -1, 1, -1, 1, -1, 1])
tb = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
lr = np.array([-1, -1, 1, 1, -1, -1, 1, 1])
CON = {
    "compass (west or east arm)": side,
    "turn from the stem (left or right)": side * tb,
    "outer or inner arm": side * lr,
    "top or bottom": tb,
    "left or right module": lr,
    "diagonal": tb * lr,
    "three-way": side * tb * lr,
}
x = ar[[f"arm{i}" for i in range(8)]].to_numpy()
coef = np.stack([x @ c / 8.0 for c in CON.values()], axis=1)
with np.errstate(invalid="ignore", divide="ignore"):
    share = coef**2 / (coef**2).sum(axis=1, keepdims=True)
for i, name in enumerate(CON):
    ar[name] = share[:, i]
say(f"recordings with at least 30 frames in every arm: {ar['exp_id'].nunique()}")
for s in SIGNALS:
    for k in KINDS:
        d = ar[(ar["signal"] == s) & (ar["kind"] == k)]
        txt = []
        for name in CON:
            r = add(
                "arm_variance_share", s, k, name, "all", d[name], d["animal"], null_value=1 / 7
            )
            txt.append(f"{name.split(' (')[0]} {r['est']:.3f} [{r['lo']:.3f},{r['hi']:.3f}]")
        say(f"{s:7s} {k:9s} n={d[list(CON)[0]].notna().sum()} " + "; ".join(txt))

# ---------------------------------------------------------------- per mouse and by cell type
say("\n== per mouse, cell bodies, spikes: mean score minus shift mean (and control ROIs)")
d = sc[(sc["signal"] == "spikes") & (sc["cond"] == "all")]
pm = (
    d.groupby(["animal", "kind"])[[f"{f}_c" for f in ("room", "maze", "body", "route")]]
    .mean()
    .unstack("kind")
)
pm.insert(0, "n_soma", d[d["kind"] == "soma"].groupby("animal").size())
pm.insert(0, "celltype", [celltype.get(a, "") for a in pm.index])
say(pm.round(3).to_string())
pm.to_csv(OUT / "per-mouse-spikes.csv")
say("\n== cell type at mouse level (Mann-Whitney U on the mean of a mouse's cell bodies)")
for s in SIGNALS:
    d = sc[(sc["signal"] == s) & (sc["cond"] == "all") & (sc["kind"] == "soma")]
    g = d.groupby("animal")[[f"{f}_c" for f in FRAMES]].mean()
    g["celltype"] = [celltype.get(a, "") for a in g.index]
    txt = []
    for f in ("room", "maze", "body", "route"):
        a, b = (
            g.loc[g["celltype"] == "penk", f"{f}_c"].dropna(),
            g.loc[g["celltype"] == "nonpenk", f"{f}_c"].dropna(),
        )
        p = stats.mannwhitneyu(a, b).pvalue if len(a) > 1 and len(b) > 1 else np.nan
        ROWS.append(
            {
                "analysis": "celltype_mouse",
                "signal": s,
                "kind": "soma",
                "what": f,
                "cond": "penk,nonpenk",
                "est": a.median() - b.median(),
                "p": p,
                "n_mice": len(a) + len(b),
            }
        )
        txt.append(
            f"{f} penk {a.median():+.3f} (n={len(a)}) nonpenk {b.median():+.3f} (n={len(b)}) p={p:.2f}"
        )
    say(f"{s:7s} " + "; ".join(txt))

pd.DataFrame(ROWS).to_csv(OUT / "summary.csv", index=False)
say("\nwritten", OUT / "summary.csv")
