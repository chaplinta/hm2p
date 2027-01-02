"""Penk+ against Penk-negative CamKII+ cell bodies on the main measures of every analysis.

Reads the per-ROI tables that the other scripts of scripts/main_findings have written (it runs
none of them) and, for counted cell bodies, compares the two cell types on each measure in two
ways:

over cells  difference of the means over cells, with the mice of each cell type and then the
            cells of each drawn mouse resampled (cell_level.group_difference_test): ``p_cell``.
            Because cell type is fixed per mouse and one group has four mice, the same
            bootstrap is run with the cell types given to the mice in every other way
            (cell_level.group_shuffle_check): ``false_positive`` is the share of those
            labellings in which it gives p < 0.05, and ``p_shuffle`` is the exact permutation
            p value of the cell-level difference over the labellings of the mice.
per mouse   one value per mouse (mean over its cell bodies, five or more, of all its
            recordings), exact permutation of the cell type over the mice (mouse_level.py):
            ``p_mouse``.

The fibre type of a recording is not used: a mouse recorded with both fibre types is one mouse.

A measure is a number per cell body (an effect size, or 1 / 0 for "passes its test at p < 0.05",
whose mean is a share). Measures of the mice themselves (behaviour) and those that exist per
mouse only are compared per mouse.

Analyses covered: properties of the calcium signal and of the cells without behaviour
(celltype/basic.py); activity with movement and
light (robust/); head-direction and place tuning, with equal numbers of events, and the
similarity of maps within and across light (tuning/, robust/); wall tuning (walls/); junction
passes: the coming turn, the turn taken, the arm and the dead end the mouse came from
(passes/); turn preference at dead ends and head turns (neighbours/); what each variable adds
to a model of the activity on held-out time (encoding/); similarity of maze
squares of the same kind (neighbours/, per mouse); direction frames (frames/); wall maps
relative to the head (egocentric/); tuning to turning speed (turning/); behaviour of the mice
(behaviour/).

The p values are not corrected in the table; ``q_mouse`` and ``q_cell`` are the Benjamini-Hochberg
values over all rows (``hm2p.patching.statistics.fdr_correct``). Benjamini & Hochberg 1995. "Controlling the false discovery rate: a
practical and powerful approach to multiple testing." J R Stat Soc B 57(1):289-300.
doi:10.1111/j.2517-6161.1995.tb02031.x

Outputs: results/main-findings/celltype/comparison.csv and results/main-findings/data/celltype.json
(for the page). Local.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from cell_level import group_difference_test, group_shuffle_check  # noqa: E402
from mouse_level import stratified_permutation  # noqa: E402
from signals import POSITIVE  # noqa: E402

from hm2p.patching.statistics import fdr_correct  # noqa: E402

F = ROOT / "results" / "main-findings"
OUT = F / "celltype"
SIGNAL_NAME = {"spikes": "spike rate", "dff": "dF/F0", "deconv": "deconvolved", "events": "events"}
MIN_UNIT, N_BOOT, N_BOOT_SHUFFLE = 5, 2000, 1000
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "animals.csv", newline=""))
}
RECS = [
    r
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
    if r["exclude"] != "1"
]
EXPS = {r["exp_id"] for r in RECS}
rows: list[dict] = []


def label(frame: pd.DataFrame) -> pd.DataFrame:
    """Add animal and cell type to a table with ``exp_id``."""
    frame = frame[frame.exp_id.isin(EXPS)].copy()
    frame["animal"] = frame.exp_id.str.split("_").str[-1]
    frame["celltype"] = frame.animal.map(AN)
    return frame


def per_mouse(per: pd.DataFrame) -> dict:
    """Exact permutation over mice of a table with one row per mouse: mean, celltype."""
    t = stratified_permutation(per["mean"], per.celltype, np.zeros(len(per), dtype=int), "nonpenk")
    return dict(
        p_mouse=t["p"],
        delta_mouse=t["delta"],
        n_units_penk=int((per.celltype == "penk").sum()),
        n_units_nonpenk=int((per.celltype == "nonpenk").sum()),
        unit_median_penk=float(per["mean"][per.celltype == "penk"].median()),
        unit_median_nonpenk=float(per["mean"][per.celltype == "nonpenk"].median()),
    )


def put(analysis, measure, signal, frame, kind="mean", ratio=None) -> None:
    """Compare the cell types on ``frame.value`` (one row per cell body)."""
    x = label(frame)
    x = x[np.isfinite(x.value.astype(float))]
    if x.celltype.nunique() < 2:
        return
    row = dict(analysis=analysis, measure=measure, signal=signal, kind=kind, level="cells")
    for ty in ("penk", "nonpenk"):
        v = x.value[x.celltype == ty]
        row[f"n_{ty}"], row[f"mice_{ty}"] = int(v.size), int(x.animal[x.celltype == ty].nunique())
        row[ty] = float(v.mean())
        if ratio is not None:
            num, den = (x.loc[x.celltype == ty, c].mean() for c in ratio)
            row[f"ratio_{ty}"] = float(num / den) if den > 0 else np.nan
    try:
        c = group_difference_test(x.value, x.animal, x.celltype, "nonpenk", n_boot=N_BOOT)
        row.update(diff=c["est"], lo=c["lo"], hi=c["hi"], p_cell=c["p"])
        k = group_shuffle_check(x.value, x.animal, x.celltype, "nonpenk", n_boot=N_BOOT_SHUFFLE)
        row.update(
            false_positive=k["false_positive"],
            p_shuffle=k["p_shuffle"],
            n_shuffles=k["n_shuffles"],
        )
    except ValueError:
        pass
    per = x.groupby(["animal", "celltype"]).value.agg(["mean", "size"]).reset_index()
    row.update(per_mouse(per[per["size"] >= MIN_UNIT]))
    rows.append(row)


def put_mouse(analysis, measure, signal, per: pd.DataFrame) -> None:
    """Compare the cell types on a table with one value per mouse."""
    per = per[np.isfinite(per["mean"])].copy()
    row = dict(analysis=analysis, measure=measure, signal=signal, kind="mean", level="mice")
    for ty in ("penk", "nonpenk"):
        row[ty] = float(per["mean"][per.celltype == ty].mean())
        row[f"mice_{ty}"] = int((per.celltype == ty).sum())
    row.update(per_mouse(per))
    rows.append(row)


soma = pd.read_csv(F / "tuning" / "pvalues.csv").rename(columns={"exp": "exp_id"})
soma = soma[soma.group == "soma"]
KEYS = soma[["exp_id", "roi"]]


def cells(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of a per-ROI table that are counted cell bodies of the recordings in the analysis."""
    return frame.merge(KEYS, on=["exp_id", "roi"], how="inner")


# ---------------------------------------------------------------- the cells without behaviour
basic = cells(pd.read_csv(OUT / "basic-cells.csv"))
for col, name in (
    ("rate_hz", "Estimated spike rate (Hz)"),
    ("events_per_min", "Calcium events per minute"),
    ("amplitude", "Size of a calcium event (median, dF/F0)"),
    ("half_decay_all_s", "Half-decay of a calcium event (median, s)"),
    ("snr_event", "Event size over noise"),
    ("noise_sd", "Noise of the trace (dF/F0)"),
    ("f_over_neuropil", "Brightness of the cell over its surround"),
):
    put("Calcium signal", name, "", basic[["exp_id", "roi"]].assign(value=basic[col]))
for col, name in (
    ("rise_s", "Rise time of a calcium event (median, s)"),
    ("width_s", "Width of a calcium event (median, s)"),
    ("size_cv", "Spread of the event sizes over their mean"),
    ("interval_cv", "Irregularity of the intervals between events"),
    ("near_share", "Share of events within 2 s of the one before"),
    ("fano", "Variance over mean of the event counts in 10 s"),
    ("duty", "Share of the time inside a calcium event"),
    ("top_share", "Share of the spike rate in the most active tenth of the seconds"),
    ("ac_2s", "Spike rate against itself 2 s later (rank correlation)"),
    ("ac_10s", "Spike rate against itself 10 s later (rank correlation)"),
    ("drift", "Spike rate, last third of the recording minus first third, over the mean"),
    ("coupling", "Spike rate against the mean of the other cell bodies (rank correlation)"),
    ("on_size", "Change of the spike rate when the lights go on, over the mean"),
    ("on_rose", "Share of the switches to light at which the rate rose"),
    ("off_size", "Change of the spike rate when the lights go off, over the mean"),
    ("off_rose", "Share of the switches to dark at which the rate rose"),
    ("npix", "Pixels of the ROI"),
    ("aspect_ratio", "Aspect ratio of the ROI"),
    ("compact", "Compactness of the ROI"),
):
    put("Cell properties", name, "", basic[["exp_id", "roi"]].assign(value=basic[col]))

# ---------------------------------------------------------------- activity with movement and light
act = pd.read_csv(F / "robust" / "activity.csv", dtype={"animal": str})
act = act[act.group == "soma"]
for a, b, name in (
    ("move", "still", "Moving against still"),
    ("travel", "spot", "Travelling against moving on the spot"),
    ("light", "dark", "Lights on against off"),
    ("light_still", "dark_still", "Lights on against off, while still"),
    ("light_move", "dark_move", "Lights on against off, while moving"),
):
    for s in SIGNAL_NAME:
        x = act[(act.signal == s) & act[a].notna() & act[b].notna()]
        if s in POSITIVE:
            put("Activity", name, s, x.assign(value=x[a] - x[b]), ratio=(a, b))
        else:
            put("Activity", name, s, x.assign(value=(x[a] - x[b]) / x.sd.where(x.sd > 0)))

# ---------------------------------------------------------------- tuning
pv = soma[soma.rate > 0]
tun = cells(pd.read_csv(F / "robust" / "tuning.csv", dtype={"animal": str}))
for var, vname in (("hd", "head direction"), ("place", "place")):
    for cond, cname in (("all", ""), ("light", ", lights on"), ("dark", ", lights off")):
        for s in SIGNAL_NAME:
            src = tun if s == "deconv" else pv
            col = f"{s}_{var}_{cond}"
            x = src[src[col].notna()]
            put("Tuning", f"Tuned to {vname}{cname}", s, x.assign(value=x[col] < 0.05), "share")
    put(
        "Tuning",
        f"Tuned to {vname} with 15 events drawn",
        "events",
        tun[["exp_id", "roi"]].assign(value=tun[f"thin_{var}"]),
        "share",
    )
    for cond, cname in (("light", "on"), ("dark", "off")):
        put(
            "Tuning",
            f"Tuned to {vname}, lights {cname}, equal events",
            "events",
            tun[["exp_id", "roi"]].assign(value=tun[f"ld_{var}_{cond}"]),
            "share",
        )
maps = cells(pd.read_csv(F / "robust" / "maps.csv", dtype={"animal": str}))
for var in sorted(maps["var"].unique()):
    vname = "head direction" if "hd" in var or "head" in var else "place"
    for s in ("spikes", "events"):
        x = maps[(maps["var"] == var) & (maps.signal == s)]
        put("Tuning", f"Map of {vname}: repeat within one light", s, x.assign(value=x.within))
        put(
            "Tuning",
            f"Map of {vname}: within one light minus across",
            s,
            x.assign(value=x.within - x.across),
        )

# ---------------------------------------------------------------- walls
w = pd.read_csv(F / "walls" / "cells.csv")
w = w[(w.kind == "soma") & (w.exclude == 0)]
for col, name in (
    ("bearing_L1_p", "Direction of the nearest wall"),
    ("ahead_L1_p", "Distance to the wall ahead"),
    ("bearing_L2_p", "Direction of the nearest wall, place and heading removed"),
    ("ahead_L2_p", "Distance to the wall ahead, place and heading removed"),
):
    x = w[w[col].notna()]
    put("Walls", name, "spikes", x.assign(value=x[col] < 0.05), "share")

# ---------------------------------------------------------------- junction passes
for tag, s in (("", "spikes"), ("-events", "events")):
    path = F / "passes" / f"cells{tag}.csv"
    if path.exists():
        c = pd.read_csv(path)
        c = c[c.exclude == 0]
        for col, name in (
            ("p_approach", "Differs by the coming turn, before the junction"),
            ("p_inside", "Differs by the turn, in the junction"),
            ("p_after", "Differs by the arm taken, after the junction"),
        ):
            x = c[c[col].notna()]
            put("Junctions", name, s, x.assign(value=x[col] < 0.05), "share")
    for file, col, name in (
        ("from-cells", "p_after_all", "Differs by the arm it came from, 0.5 to 1.5 s after"),
        ("from-cells", "p_one_two_all", "Differs by the arm it came from, 1 to 2 s after"),
        ("stem-cells", "p_stem_all_turn", "Differs by the dead end it left, in the stem"),
    ):
        path = F / "passes" / f"{file}{tag}.csv"
        if path.exists():
            c = pd.read_csv(path)
            x = c[(c.exclude == 0) & (c.group == "soma") & c[col].notna()]
            put("Junctions", name, s, x.assign(value=x[col] < 0.05), "share")

# ---------------------------------------------------------------- turn preference
b = pd.read_csv(F / "neighbours" / "brain-movement-rois.csv", dtype={"animal": str})
b = b[b.kind == "soma"]
for s in ("spikes", "events"):
    for key, name in (
        ("dead_end", "Turn preference at dead ends repeats between halves"),
        ("head_turn", "Preference for left or right head turns repeats between halves"),
    ):
        put("Turning", name, s, b.assign(value=b[f"prod_{s}_{key}_before"]))
tp = pd.read_csv(F / "turning" / "per-roi.csv", dtype={"animal": str})
tp = tp[tp.group == "soma"]
for s in SIGNAL_NAME:
    x = tp[tp.signal == s]
    put(
        "Turning",
        "Left-right difference of head turns passes its test",
        s,
        x.assign(value=x.p_lr_held < 0.05)[x.p_lr_held.notna()],
        "share",
    )
    for col, name in (
        ("held_out_all", "Left-right difference in the held-out half"),
        ("held_out_light", "Left-right difference in the held-out half, lights on"),
        ("held_out_dark", "Left-right difference in the held-out half, lights off"),
    ):
        put("Turning", name, s, x.assign(value=x[col]))

# ---------------------------------------------------------------- direction frames
fr = pd.read_csv(F / "frames" / "scores.csv", dtype={"animal": str})
fr = fr[(fr.kind == "soma") & (fr.cond == "all")]
for s in ("spikes", "events"):
    x = fr[fr.signal == s]
    for frame, name in (("body", "body"), ("maze", "maze"), ("room", "room")):
        put(
            "Direction frame",
            f"Direction preference carries across the maze, frame of the {name}",
            s,
            x.assign(value=x[frame] - x[f"{frame}_null"]),
        )
ch = pd.read_csv(F / "frames" / "cross-half.csv", dtype={"animal": str})
ch = ch.groupby(["exp_id", "roi"])[["same", "cross"]].mean().reset_index()
put(
    "Direction frame",
    "Preferred head direction holds in the other half of the maze",
    "spikes",
    cells(ch).assign(value=lambda d: d.cross),
)

# ---------------------------------------------------------------- walls around the head
for s in ("spikes", "events"):
    eg = pd.read_csv(F / "egocentric" / f"rois_{s}.csv", dtype={"animal": str})
    eg = eg[eg.kind == "soma"]
    for col, name in (
        ("r_half_A_p", "Map of the walls around the head repeats between halves"),
        ("r_half_C_p", "The same with place and heading removed"),
        ("mrl_A_p", "One preferred wall direction (classic score)"),
    ):
        x = eg[eg[col].notna()]
        put("Walls around the head", name, s, x.assign(value=x[col] < 0.05), "share")

# ---------------------------------------------------------------- encoding model
enc = F / "encoding" / "cells-rois.csv"
if enc.exists():
    en = pd.read_csv(enc, dtype={"animal": str})
    en = en[en.data == "real"]
    names = (
        ("walls", "the walls around the head"),
        ("conj", "place by heading"),
        ("place", "place"),
        ("heading", "heading"),
        ("turn", "turning speed"),
        ("speed", "speed and movement"),
    )
    for s in ("spikes", "events"):
        x = en[en.signal == s]

        def flag(col, name, x=x, s=s):
            q = x[x[col].notna()]
            put("Encoding model", name, s, q.assign(value=q[col] < 0.05), "share")

        flag("p_full", "Held-out activity is predicted by all regressors together")
        flag("p_light", "The lights add to the prediction")
        for v, name in names:
            flag(f"p_{v}", f"Adds to the prediction: {name}")
        for v, name in names:
            flag(f"p_{v}_dark", f"Adds to the prediction with the lights off: {name}")
        for v, name in names:
            flag(f"p_inter_{v}", f"Curve differs between lights on and off: {name}")
        q = x[x.ev_full_5.notna()]
        put(
            "Encoding model",
            "Variance of activity over 5 s accounted for",
            s,
            q.assign(value=q.ev_full_5),
        )

pk = F / "encoding" / "peeks-rois.csv"
if pk.exists():
    pe = pd.read_csv(pk, dtype={"animal": str})
    pe = pe[(pe.data == "real") & pe.p_peek.notna()]
    for s in ("spikes", "events"):
        x = pe[pe.signal == s]
        put(
            "Encoding model",
            "Peeks add to the prediction",
            s,
            x.assign(value=x.p_peek < 0.05),
            "share",
        )
sh = F / "encoding" / "shared-rois.csv"
if sh.exists():
    so = pd.read_csv(sh, dtype={"animal": str})
    so = so[(so.data == "real") & so.gain_both.notna()]
    for s in ("spikes", "events"):
        x = so[so.signal == s]
        put(
            "Encoding model",
            "Other cells add to the prediction from behaviour",
            s,
            x.assign(value=x.p_peer_unique < 0.05)[x.p_peer_unique.notna()],
            "share",
        )
        q = x[x.ev_both_5.notna()]
        put(
            "Encoding model",
            "Variance over 5 s accounted for by behaviour and other cells",
            s,
            q.assign(value=q.ev_both_5),
        )

# ---------------------------------------------------------------- squares of the same kind (per mouse)
for s in ("spikes", "events"):
    pm = pd.read_csv(F / "neighbours" / f"per_mouse_{s}.csv", dtype={"animal": str})
    pm = pm[(pm.variant == "raw") & (pm.cond == "all") & (pm.group == "soma")]
    pm = pm[pm.n_roi >= MIN_UNIT].assign(celltype=lambda d: d.animal.map(AN))
    put_mouse(
        "Maze squares",
        "Squares of the same kind are more alike than of different kinds",
        s,
        pm.assign(mean=pm.S_type_same - pm.S_type_diff),
    )

# ---------------------------------------------------------------- behaviour of the mice
beh = json.load(open(F / "behaviour" / "behaviour.json"))
brows = []
for en in beh["entries"]:
    if en["exp_id"] not in EXPS:
        continue
    su = en["summary"]
    st = su["states"]
    minutes = st["all"]["minutes"]
    brows.append(
        dict(
            exp_id=en["exp_id"],
            still=st["all"]["still"],
            speed=st["all"]["speed_moving"],
            turning=st["all"]["ahv_moving"],
            moves=su["stats"]["n_moves"] / minutes,
            peeks=su["stats"]["n_peeks"] / minutes,
            still_dark_minus_light=st["dark"]["still"] - st["light"]["still"],
        )
    )
bt = label(pd.DataFrame(brows))
for col, name in (
    ("still", "Share of time still"),
    ("speed", "Speed while moving (cm/s)"),
    ("turning", "Turning speed while moving (deg/s)"),
    ("moves", "Moves between squares per minute"),
    ("peeks", "Peeks into side arms per minute"),
    ("still_dark_minus_light", "Share of time still, lights off minus on"),
):
    per = bt.groupby(["animal", "celltype"])[col].mean().reset_index(name="mean")
    put_mouse("Behaviour", name, "", per)

out = pd.DataFrame(rows)
out["q_mouse"], out["q_cell"] = fdr_correct(out.p_mouse)[1], fdr_correct(out.p_cell)[1]
out["q_shuffle"] = fdr_correct(out.p_shuffle)[1]
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "comparison.csv", index=False)


def clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 5)
    if isinstance(v, np.integer):
        return int(v)
    return v


records = [{k: clean(v) for k, v in r.items()} for r in out.to_dict("records")]
tested = out.p_mouse.notna()
summary = dict(
    rows=int(len(out)),
    tested=int(tested.sum()),
    mouse_below_05=int((out.p_mouse < 0.05).sum()),
    cell_below_05=int((out.p_cell < 0.05).sum()),
    both_below_05=int(((out.p_mouse < 0.05) & (out.p_cell < 0.05)).sum()),
    q_mouse_below_05=int((out.q_mouse < 0.05).sum()),
    q_cell_below_05=int((out.q_cell < 0.05).sum()),
    smallest_q_mouse=clean(out.q_mouse.min()),
    smallest_q_cell=clean(out.q_cell.min()),
    shuffle_tested=int(out.p_shuffle.notna().sum()),
    shuffle_below_05=int((out.p_shuffle < 0.05).sum()),
    cell_and_shuffle_below_05=int(((out.p_shuffle < 0.05) & (out.p_cell < 0.05)).sum()),
    q_shuffle_below_05=int((out.q_shuffle < 0.05).sum()),
    smallest_q_shuffle=clean(out.q_shuffle.min()),
    false_positive_median=clean(out.false_positive.median()),
    false_positive_low=clean(out.false_positive.quantile(0.1)),
    false_positive_high=clean(out.false_positive.quantile(0.9)),
    false_positive_mean=clean(out.false_positive.mean()),
    n_shuffles=int(out.n_shuffles.max()),
    signal_name=SIGNAL_NAME,
    classifier=[
        {k: clean(v) for k, v in r.items()}
        for r in pd.read_csv(OUT / "basic-classifier.csv").to_dict("records")
    ],
)
with open(F / "data" / "celltype.json", "w") as fh:
    json.dump(dict(rows=records, summary=summary), fh, allow_nan=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_colwidth", 70)
show = out.assign(
    measure=out.measure.str.slice(0, 66),
    penk=out.penk.round(3),
    nonpenk=out.nonpenk.round(3),
    diff=out["diff"].round(3),
    interval=[
        "" if not np.isfinite(lo) else f"{lo:+.3f} to {hi:+.3f}"
        for lo, hi in zip(out.lo, out.hi, strict=True)
    ],
    p_cell=out.p_cell.round(3),
    p_mouse=out.p_mouse.round(3),
    delta=out.delta_mouse.round(2),
)
print(
    show[
        [
            "analysis",
            "measure",
            "signal",
            "penk",
            "nonpenk",
            "diff",
            "interval",
            "p_cell",
            "p_mouse",
            "delta",
        ]
    ].to_string(index=False)
)
print({k: v for k, v in summary.items() if k not in ("signal_name", "classifier")})
