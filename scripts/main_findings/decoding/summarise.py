"""Summary of decoding/decode.py: accuracy, light against dark, and the two cell types.

Reads results/main-findings/decoding/sessions.csv, info.csv and frames-{exp_id}.npz, and writes
in the same folder:

  per-session.csv  one row per recording with every measure below
  summary.csv      one row per measure over the recordings
  celltype.csv     Penk-negative CamKII+ against Penk+ on the measures of aim 3
  timecourse.csv   median absolute error against the time since a switch of the lights

The unit is the recording, nested in the mouse. A measure over the recordings is its mean with
an interval and p value from a bootstrap that resamples mice and then their recordings
(``cell_level.cell_test``), and a Wilcoxon signed-rank test on one value per mouse beside it. The
two cell types are compared as in celltype/compare.py: the difference of the means over
recordings with mice and then recordings resampled (``group_difference_test``), the same
difference against every other way of giving the cell types to the mice
(``group_shuffle_check``), and an exact permutation on one value per mouse.

Aim 1. ``error``: median absolute error of the headline decoder (Bayesian, spike rate, 1 s).
``shift``: the mean of that error with the heading shifted in time (100 shifts); ``p_shift``:
share of the shifts with an error at or below the real one. ``other``: mean error with the
ROIs of the recordings of other mice; ``p_other`` likewise. ``prior``: the heading decoded from
the quarter of the maze square alone. ``with_prior``: that prior with the activity added, the
weight of the likelihood chosen in training. ``adds``: ``prior`` minus ``with_prior``, what the
activity adds to the position of the head; ``p_adds``: share of 20 shifts in which it adds as
much.

Aim 2. ``LL``, ``DD``: fitted and tested with the lights on, or off. ``LD``: fitted with the
lights on, tested with them off; ``DL`` the reverse. All four with the same number of training
frames, activity with the difference between the light conditions taken out ROI by ROI.
``cross_dark`` = LD - DD and ``cross_light`` = DL - LL are on the same test frames: above zero
when a decoder from the other condition does worse. Course of the error after a switch, for
the decoder fitted with the lights on: ``late_minus_early_dark`` is the error 40 to 60 s after
the lights go off minus that in the first 20 s; ``coherence_dark`` is
``decoding_stats.drift_coherence`` over the dark cycles, ``coherence_light`` over the lit ones.

``occupancy``: error of the most frequent heading of the training frames, given to every frame.
Measures that begin with ``m_`` are the same with the decoders fitted and tested only on the
frames in which the mouse moves (on the spot or travelling).

Aim 3. The measures above per recording, the error at 18 and at 40 ROIs, what the removal of
the tenth of the ROIs that contribute most costs against a tenth at random, the share of the
summed contribution in that tenth, the window with the smallest error, and the cost of
decoding in the part of the maze the decoder was not fitted in.

Usage: PYTHONPATH=src python scripts/main_findings/decoding/summarise.py
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
import decoding_stats as ds  # noqa: E402
from cell_level import cell_test, group_difference_test, group_shuffle_check  # noqa: E402
from mouse_level import stratified_permutation  # noqa: E402

from hm2p.patching.statistics import fdr_correct  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "decoding"
# the table of the recordings is built one column at a time
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
N_BOOT = 5000
EDGES = np.arange(0.0, 60.1, 5.0)
d = pd.read_csv(OUT / "sessions.csv", low_memory=False)
info = pd.read_csv(OUT / "info.csv", dtype={"animal": str}).set_index("exp_id")
ps = info[["animal", "celltype", "n_rois"]].copy()


def col(mask, index="exp_id") -> pd.Series:
    return d[mask].set_index(index).value


def below(null: pd.core.groupby.SeriesGroupBy, real: pd.Series) -> pd.Series:
    """Share of the null values of each recording at or below its real value, one added."""
    return pd.Series(
        {e: (1 + (v <= real[e]).sum()) / (1 + v.size) for e, v in null if e in real.index}
    )


# ---------------------------------------------------------------- aim 1
head = (d.analysis == "scan") & (d.signal == "spikes") & (d.window == 10)
bayes = head & (d.method == "bayes") & (d.scale == "stored")
for c in ("all", "light", "dark", "still", "spot", "travel"):
    ps["error" if c == "all" else f"error_{c}"] = col(bayes & (d.cond == c))
ps["linear"] = col(head & (d.method == "linear") & (d.cond == "all"))
shift = d[(d.analysis == "shift") & (d.method == "bayes")].groupby("exp_id").value
ps["shift"], ps["p_shift"] = shift.mean(), below(shift, ps.error)
shift_l = d[(d.analysis == "shift") & (d.method == "linear")].groupby("exp_id").value
ps["linear_shift"], ps["p_linear_shift"] = shift_l.mean(), below(shift_l, ps.linear)
other = d[d.analysis == "other"].groupby("exp_id").value
ps["other"], ps["p_other"] = other.mean(), below(other, ps.error)
ps["gain"] = ps["shift"] - ps.error
ps["linear_gain"] = ps.linear_shift - ps.linear
q = (d.analysis == "prior") & (d.cond == "all") & (d.label == "quarter")
ps["prior"], ps["with_prior"] = (
    col(q & (d.method == "prior")),
    col(q & (d.method == "bayes+prior")),
)
ps["adds"] = ps.prior - ps.with_prior
sp = d[(d.analysis == "shift") & d.method.isin(["prior", "bayes+prior"])].pivot_table(
    index=["exp_id", "shift"], columns="method", values="value"
)
null_adds = (sp["prior"] - sp["bayes+prior"]).groupby("exp_id")
ps["adds_shift"] = null_adds.mean()
ps["p_adds"] = pd.Series(
    {e: (1 + (v >= ps.adds[e]).sum()) / (1 + v.size) for e, v in null_adds if e in ps.index}
)
ps["gain_folds"] = col(
    (d.analysis == "gain") & (d.method == "folds_with_gain") & (d.label == "quarter")
)
for g in ("soma", "dendrite", "rejected_cell_like", "control"):
    m = (d.analysis == "class") & (d.rois == g)
    # decode.py writes the row of all ROIs of a kind first and the row of 10 drawn at random
    # second; a kind with exactly 10 ROIs has two rows of size 10
    ps[f"class_{g}"] = d[m].groupby("exp_id").value.first()
    ps[f"class10_{g}"] = d[m & (d["size"] == 10)].groupby("exp_id").value.last()
for size in (5, 10, 18, 20, 40, 80, 120):
    m = (d.analysis == "size") & (d["size"] == size) & (d.method == "bayes")
    ps[f"size_{size}"] = d[m].groupby("exp_id").value.mean()
scan = d[
    (d.analysis == "scan") & (d.cond == "all") & (d.signal == "spikes") & (d.method == "bayes")
]
scan = scan[scan.scale == "stored"].pivot(index="exp_id", columns="window", values="value")
ps["best_window_s"] = scan.idxmin(axis=1) / info.fps
ps["occupancy"] = col((d.analysis == "occupancy") & (d.cond == "all"))
ps["share_still"] = info.share_still
ps["linear_minus_occupancy"] = ps.occupancy - ps.linear

# the same on the frames in which the mouse moves
mv = d.analysis == "moving"
ps["m_error"] = col(mv & (d.method == "bayes") & (d.cond == "all"))
ps["m_linear"] = col(mv & (d.method == "linear"))
ps["m_occupancy"] = col(mv & (d.method == "occupancy"))
ps["m_prior"], ps["m_with_prior"] = (
    col(mv & (d.method == "prior")),
    col(mv & (d.method == "bayes+prior")),
)
ms = d[(d.analysis == "moving_shift") & (d.method == "bayes")].groupby("exp_id").value
ps["m_shift"], ps["p_m_shift"] = ms.mean(), below(ms, ps.m_error.dropna())
msl = d[(d.analysis == "moving_shift") & (d.method == "linear")].groupby("exp_id").value
ps["m_gain"], ps["m_linear_gain"] = ps.m_shift - ps.m_error, msl.mean() - ps.m_linear
ps["m_adds"] = ps.m_prior - ps.m_with_prior
msp = d[(d.analysis == "moving_shift") & d.method.isin(["prior", "bayes+prior"])].pivot_table(
    index=["exp_id", "shift"], columns="method", values="value"
)
m_null_adds = (msp["prior"] - msp["bayes+prior"]).groupby("exp_id")
ps["m_adds_shift"] = m_null_adds.mean()
ps["p_m_adds"] = pd.Series(
    {e: (1 + (v >= ps.m_adds[e]).sum()) / (1 + v.size) for e, v in m_null_adds if e in ps.index}
)
for size in (18, 40):
    ps[f"m_size{size}_gain"] = ps.m_shift - col(mv & (d.cond == "size") & (d["size"] == size))
ml = d[d.analysis == "moving_light"].pivot_table(
    index="exp_id", columns=["trained", "tested"], values="value"
)
ps["m_LL"], ps["m_DD"] = ml["light", "light"], ml["dark", "dark"]
ps["m_LD"], ps["m_DL"] = ml["light", "dark"], ml["dark", "light"]
ps["m_cross_dark"] = ml["light", "dark"] - ml["dark", "dark"]
ps["m_cross_light"] = ml["dark", "light"] - ml["light", "light"]
ps["m_dark_minus_light"] = ps.m_DD - ps.m_LL
ps["error_best_window"] = scan.min(axis=1)

# ---------------------------------------------------------------- aim 2
for method, tag in (("bayes", ""), ("linear", "_linear")):
    for norm in ("within", "raw"):
        m = (d.analysis == "light") & (d.method == method) & (d.norm == norm)
        for tr, te, name in (
            ("light", "light", "LL"),
            ("dark", "dark", "DD"),
            ("light", "dark", "LD"),
            ("dark", "light", "DL"),
        ):
            ps[f"{name}{tag}_{norm}"] = col(m & (d.trained == tr) & (d.tested == te))
        ps[f"cross_dark{tag}_{norm}"] = ps[f"LD{tag}_{norm}"] - ps[f"DD{tag}_{norm}"]
        ps[f"cross_light{tag}_{norm}"] = ps[f"DL{tag}_{norm}"] - ps[f"LL{tag}_{norm}"]
        ps[f"dark_minus_light{tag}_{norm}"] = ps[f"DD{tag}_{norm}"] - ps[f"LL{tag}_{norm}"]
m = (d.analysis == "light_conf") & (d.norm == "within") & (d.trained == "light")
ps["conf_dark_minus_light"] = col(m & (d.tested == "dark")) - col(m & (d.tested == "light"))

course = []
for e in ps.index:
    f = np.load(OUT / f"frames-{e}.npz", allow_pickle=True)
    since, cycle = ds.since_switch(f["t"], f["light"])
    light, hd = f["light"].astype(bool), f["heading"]
    after = cycle > 0  # the first cycle does not start with a switch
    for name, key in (("light_trained", "bayes_light_within"), ("all_trained", "bayes")):
        err = ds.circ_diff(f[key], hd)
        for cond, mask in (("dark", after & ~light), ("light", after & light)):
            med = ds.binned_median(np.abs(err[mask]), since[mask], EDGES)
            course += [
                dict(exp_id=e, decoder=name, cond=cond, t=float(EDGES[i]), error=float(v))
                for i, v in enumerate(med)
            ]
            early = np.nanmedian(np.abs(err[mask & (since < 20)]))
            late = np.nanmedian(np.abs(err[mask & (since >= 40) & (since < 60)]))
            with (
                warnings.catch_warnings()
            ):  # a recording can lack held-out frames right after a switch
                warnings.simplefilter("ignore")
                first = np.nanmedian(np.abs(err[mask & (since < 5)]))
            c = ds.drift_coherence(np.where(mask, err, np.nan), cycle, since)
            if name == "light_trained":
                ps.loc[e, f"late_minus_early_{cond}"] = late - early
                ps.loc[e, f"first5_minus_late_{cond}"] = first - late
                ps.loc[e, f"coherence_{cond}"] = c["delta"]
                ps.loc[e, f"abs_offset_{cond}"] = c["abs_offset"]
            else:
                ps.loc[e, f"coherence_all_{cond}"] = c["delta"]
ps["coherence_dark_minus_light"] = ps.coherence_dark - ps.coherence_light
ps["late_minus_early_dark_minus_light"] = ps.late_minus_early_dark - ps.late_minus_early_light
pd.DataFrame(course).to_csv(OUT / "timecourse.csv", index=False)

# ---------------------------------------------------------------- aim 3
drop = d[d.analysis == "drop"]
for f in (0.1, 0.2):
    top = drop[(drop.removed == "top") & np.isclose(drop.fraction, f)].set_index("exp_id").value
    rnd = drop[(drop.removed == "random") & np.isclose(drop.fraction, f)].set_index("exp_id").value
    ps[f"drop{int(100 * f)}_top_minus_random"] = top - rnd
    ps[f"drop{int(100 * f)}_top_cost"] = top - ps.error
for name in ("top_share_10", "linear_top_share_10", "share_positive"):
    ps[name] = col((d.analysis == "weights") & (d.measure == name))
for g in ("soma", "dendrite", "rejected_cell_like"):
    share = col((d.analysis == "weights") & (d.measure == f"share_of_{g}"))
    ps[f"weight_over_number_{g}"] = share / (info[f"n_{g}"] / info.n_rois)
mz = d[d.analysis == "maze"].pivot_table(
    index="exp_id", columns=["trained", "tested"], values="value"
)
if len(mz):
    within = (mz["west", "west"] + mz["east", "east"]) / 2
    across = (mz["west", "east"] + mz["east", "west"]) / 2
    ps["maze_within"], ps["maze_across"], ps["maze_cost"] = within, across, across - within
ps["size18_gain"] = ps["shift"] - ps.size_18.fillna(ps.error.where(ps.n_rois == 18))
ps["size40_gain"] = ps["shift"] - ps.size_40
ps["soma10_gain"] = ps["shift"] - ps.class10_soma
ps.to_csv(OUT / "per-session.csv")


# ---------------------------------------------------------------- over the recordings
def over(name: str, values: pd.Series, what: str) -> dict:
    v = values.dropna()
    t = cell_test(v.to_numpy(), ps.animal[v.index].to_numpy(), n_boot=N_BOOT)
    per = v.groupby(ps.animal[v.index]).mean()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = wilcoxon(per).pvalue if len(per) >= 6 and (per != 0).any() else np.nan
    return dict(
        measure=name,
        what=what,
        median=float(v.median()),
        mean=t["est"],
        lo=t["lo"],
        hi=t["hi"],
        p_boot=t["p"],
        p_mouse=float(w),
        positive=f"{int((v > 0).sum())}/{len(v)}",
        mice_positive=f"{int((per > 0).sum())}/{len(per)}",
    )


S = [
    over("gain", ps["gain"], "error with the heading shifted minus the real error (deg)"),
    over(
        "other_minus_error",
        ps.other - ps.error,
        "error with ROIs of another mouse minus the real error",
    ),
    over("linear_gain", ps.linear_gain, "the same for the ridge decoder"),
    over(
        "prior_minus_error",
        ps.prior - ps.error,
        "error from position alone minus error from activity alone",
    ),
    over("adds", ps.adds, "what activity adds to position (deg)"),
    over(
        "adds_minus_shift",
        ps.adds - ps.adds_shift,
        "the same minus its value with the heading shifted",
    ),
    over(
        "dark_minus_light",
        ps.error_dark - ps.error_light,
        "error in the dark minus in the light, one decoder",
    ),
    over(
        "travel_minus_still",
        ps.error_travel - ps.error_still,
        "error while travelling minus while still",
    ),
    over(
        "control_minus_cells_10",
        ps.class10_control - ps.size_10,
        "10 control ROIs minus 10 of the ROIs used",
    ),
    over(
        "soma_minus_cell_like_10",
        ps.class10_soma - ps.class10_rejected_cell_like,
        "10 cell bodies minus 10 cell-like ROIs",
    ),
    over(
        "soma_minus_dendrite_10",
        ps.class10_soma - ps.class10_dendrite,
        "10 cell bodies minus 10 dendrites",
    ),
]
for tag, label in (("", "Bayesian"), ("_linear", "ridge")):
    for norm in ("within", "raw"):
        S += [
            over(
                f"cross_dark{tag}_{norm}",
                ps[f"cross_dark{tag}_{norm}"],
                f"LD - DD, {label}, {norm}",
            ),
            over(
                f"cross_light{tag}_{norm}",
                ps[f"cross_light{tag}_{norm}"],
                f"DL - LL, {label}, {norm}",
            ),
            over(
                f"dark_minus_light{tag}_{norm}",
                ps[f"dark_minus_light{tag}_{norm}"],
                f"DD - LL, {label}, {norm}",
            ),
        ]
S += [
    over(
        "late_minus_early_dark",
        ps.late_minus_early_dark,
        "error 40-60 s after lights off minus 0-20 s",
    ),
    over("late_minus_early_light", ps.late_minus_early_light, "the same after lights on"),
    over(
        "first5_minus_late_light",
        ps.first5_minus_late_light,
        "error in the first 5 s of light minus 40-60 s",
    ),
    over("coherence_dark", ps.coherence_dark, "offset of the error specific to a dark cycle"),
    over("coherence_light", ps.coherence_light, "the same for lit cycles"),
    over("coherence_dark_minus_light", ps.coherence_dark_minus_light, "dark minus light"),
    over(
        "conf_dark_minus_light",
        ps.conf_dark_minus_light,
        "concentration of the posterior, dark minus light",
    ),
    over(
        "drop10_top_minus_random",
        ps.drop10_top_minus_random,
        "removing the top tenth of ROIs minus a random tenth",
    ),
    over("drop20_top_minus_random", ps.drop20_top_minus_random, "the same for a fifth"),
]
if "maze_cost" in ps:
    S.append(
        over(
            "maze_cost", ps.maze_cost, "error in the other part of the maze minus in the same part"
        )
    )
S += [
    over(
        "occupancy_minus_error",
        ps.occupancy - ps.error,
        "error of the most frequent heading minus the real error",
    ),
    over(
        "linear_minus_occupancy",
        ps.linear_minus_occupancy,
        "error of the most frequent heading minus the ridge error",
    ),
    over("m_gain", ps.m_gain, "moving frames only: shifted minus real error"),
    over("m_linear_gain", ps.m_linear_gain, "moving frames only: the same for the ridge decoder"),
    over(
        "m_occupancy_minus_error",
        ps.m_occupancy - ps.m_error,
        "moving frames only: most frequent heading minus real",
    ),
    over("m_adds", ps.m_adds, "moving frames only: what activity adds to position"),
    over(
        "m_adds_minus_shift",
        ps.m_adds - ps.m_adds_shift,
        "moving frames only: the same minus its shifted value",
    ),
    over("m_cross_dark", ps.m_cross_dark, "moving frames only: LD - DD"),
    over("m_cross_light", ps.m_cross_light, "moving frames only: DL - LL"),
    over("m_dark_minus_light", ps.m_dark_minus_light, "moving frames only: DD - LL"),
    over(
        "late_minus_early_dark_minus_light",
        ps.late_minus_early_dark_minus_light,
        "late minus early, dark minus light",
    ),
]
good = (ps.p_shift <= 0.05) & (
    ps.p_other <= 0.05
)  # recordings that decode against both references
for name in (
    "cross_dark_within",
    "cross_light_within",
    "late_minus_early_dark_minus_light",
    "coherence_dark_minus_light",
):
    S.append(
        over(
            f"{name} (decodable)",
            ps[name][good],
            f"in the {int(good.sum())} recordings below both references",
        )
    )
summary = pd.DataFrame(S)
summary.to_csv(OUT / "summary.csv", index=False)


# ---------------------------------------------------------------- the two cell types
def compare(name: str) -> dict | None:
    v = ps[name].astype(float)
    x = ps[np.isfinite(v)]
    if x.groupby("celltype").animal.nunique().min() < 2:
        return None
    v = v[x.index]
    c = group_difference_test(v, x.animal, x.celltype, "nonpenk", n_boot=N_BOOT)
    k = group_shuffle_check(v, x.animal, x.celltype, "nonpenk", n_boot=1000)
    per = v.groupby([x.animal, x.celltype]).mean().reset_index(name="mean")
    m = stratified_permutation(per["mean"], per.celltype, np.zeros(len(per), dtype=int), "nonpenk")
    means = v.groupby(x.celltype).mean()
    return dict(
        measure=name,
        penk=float(means["penk"]),
        nonpenk=float(means["nonpenk"]),
        diff=c["est"],
        lo=c["lo"],
        hi=c["hi"],
        p_boot=c["p"],
        p_shuffle=k["p_shuffle"],
        p_mouse=m["p"],
        sessions=f"{int((x.celltype == 'penk').sum())}+{int((x.celltype == 'nonpenk').sum())}",
        mice=f"{x.animal[x.celltype == 'penk'].nunique()}+{x.animal[x.celltype == 'nonpenk'].nunique()}",
    )


CT = [
    "n_rois",
    "share_still",
    "occupancy",
    "m_occupancy",
    "m_error",
    "m_gain",
    "m_linear_gain",
    "m_size18_gain",
    "m_size40_gain",
    "m_adds",
    "m_cross_dark",
    "m_cross_light",
    "m_dark_minus_light",
    "linear_minus_occupancy",
    "error",
    "gain",
    "linear_gain",
    "size18_gain",
    "size40_gain",
    "soma10_gain",
    "adds",
    "error_best_window",
    "best_window_s",
    "LL_within",
    "DD_within",
    "dark_minus_light_within",
    "cross_dark_within",
    "cross_light_within",
    "cross_dark_linear_within",
    "cross_light_linear_within",
    "late_minus_early_dark",
    "first5_minus_late_light",
    "coherence_dark",
    "coherence_dark_minus_light",
    "conf_dark_minus_light",
    "drop10_top_minus_random",
    "drop20_top_minus_random",
    "drop10_top_cost",
    "top_share_10",
    "linear_top_share_10",
    "weight_over_number_soma",
    "weight_over_number_dendrite",
    "weight_over_number_rejected_cell_like",
    "maze_cost",
]
ct = pd.DataFrame([r for r in (compare(n) for n in CT if n in ps) if r is not None])
tested = ~ct.measure.isin(["n_rois", "share_still", "occupancy", "m_occupancy"])
for c in ("p_boot", "p_shuffle", "p_mouse"):
    ct.loc[tested, c.replace("p_", "q_")] = fdr_correct(ct.loc[tested, c])[1]
ct.to_csv(OUT / "celltype.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_colwidth", 70)
show = [
    "celltype",
    "n_rois",
    "error",
    "shift",
    "p_shift",
    "other",
    "p_other",
    "linear",
    "linear_shift",
    "prior",
    "with_prior",
    "adds",
    "adds_shift",
    "p_adds",
]
show = [show[0], show[1], "share_still", "occupancy", *show[2:]]
show += [
    "m_occupancy",
    "m_error",
    "m_shift",
    "p_m_shift",
    "m_linear",
    "m_prior",
    "m_adds",
    "p_m_adds",
]
print(ps[show].round(2).to_string())
print(
    f"moving frames only: p_m_shift <= 0.05 in {int((ps.p_m_shift <= 0.05).sum())}/{int(ps.p_m_shift.notna().sum())}; "
    f"activity adds to position at p <= 0.05 in {int((ps.p_m_adds <= 0.05).sum())}"
)
print(
    f"\nrecordings with p_shift <= 0.05: {int((ps.p_shift <= 0.05).sum())}/{len(ps)}; with p_other <= 0.05: {int((ps.p_other <= 0.05).sum())}; both: {int(((ps.p_shift <= 0.05) & (ps.p_other <= 0.05)).sum())}; activity adds to position at p <= 0.05: {int((ps.p_adds <= 0.05).sum())}"
)
print(
    "\nmedians over recordings:",
    ps.drop(columns=["animal", "celltype"]).median().round(2).to_dict(),
)
print("\n" + summary.round(3).to_string(index=False))
tc = pd.DataFrame(course).groupby(["decoder", "cond", "t"]).error.median().unstack("t").round(1)
print(
    "\nmedian over recordings of the median absolute error against time since the switch (s)\n"
    + tc.to_string()
)
print("\n" + ct.round(3).to_string(index=False))
