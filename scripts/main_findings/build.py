"""Build reports/main-findings/main-findings.html. All numbers in the text come from the data.

By default the data are read from the page itself, which carries them as JSON blocks, so the
text, style and charts can be changed without the result files. ``--from-results`` reads the
JSON files that the other scripts of this folder write to results/main-findings.

Usage: python scripts/main_findings/build.py [--from-results]
"""

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from finding_scores import table as findings_table
from page_io import dirn, embed, iv, n1, pc, pt, read_blocks, span
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("HM2P_ROOT", str(HERE.parents[1])))
PAGE = HERE.parents[1] / "reports/main-findings/main-findings.html"
FILES = {
    "behaviour": "behaviour/behaviour.json",
    "cells": "data/cells.json",
    "inj": "data/inj.json",
    "ephys": "data/ephys.json",
    "morph": "data/morph.json",
    "groups": "data/groups.json",
    "light": "data/lightswitch.json",
    "syll": "data/syll.json",
    "walls": "data/walls.json",
    "lightdark": "data/lightdark.json",
    "extra": "data/extra.json",
    "robust": "data/robust.json",
    "celltype": "data/celltype.json",
    "encoding": "data/encoding.json",
    "decoding": "data/decoding.json",
    "somadend": "data/somadend.json",
}
folder = ROOT / "results/main-findings"
# The six analyses of 1 January 2027 (behaviour, tracking, population, timescales). Each has its
# data file and supplies its section as a function in its own file, <folder>/page_section.py.
# ``responses`` (events, speed, tuning strength, controls), ``strategy`` (choices, retracing,
# home base, hesitation) and ``junctions`` (activity at the junctions: light, peeks, retracing)
# are built in the same way, with charts.
CHAR_KEYS = (
    "exposure",
    "darkness",
    "strategy",
    "sampling",
    "hd_precision",
    "responses",
    "junctions",
    "population",
    "timescales",
)
# placed after the decoding; the others after the syllables
NEURAL = ("responses", "junctions", "population", "timescales")
FILES.update({k: f"data/{k}.json" for k in (*CHAR_KEYS, "roi_set")})
if "--from-results" in sys.argv[1:]:
    data = {k: json.loads((folder / n).read_text()) for k, n in FILES.items()}
else:
    data = read_blocks(PAGE.read_text())
    for k, n in FILES.items():  # a block the page does not hold yet comes from its result file
        if k not in data:
            data[k] = json.loads((folder / n).read_text())
            print(f"{k}: not in the page yet, read from {folder / n}")
B, C, I, P, M, G, L, S, W, LD, X, RB, CT, EN, DC, SD = (
    data[k] for k in FILES if k not in (*CHAR_KEYS, "roi_set")
)


def page_section(key):
    """The section of one of the six analyses: ``section(J)`` of its ``page_section.py``.

    Returns its dict: id, nav, html, findings, support, limits, celltype. The function stops
    the build when a sentence of its text no longer agrees with the numbers in ``J``.
    """
    spec = importlib.util.spec_from_file_location(
        f"page_section_{key}", HERE / key / "page_section.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.section(data[key])


# One ROI per cell (roi_set/): the sections that count all kinds of ROI have to be of that set.
ROI_SET = data["roi_set"]
for _k in ("responses", "junctions"):
    _n = {g: data[_k]["n"][g] for g in ROI_SET["stays"]}
    if _n != ROI_SET["stays"]:
        raise SystemExit(
            f"{_k}: computed on {_n}, the ROI set has {ROI_SET['stays']}: run it again."
        )

CHAR = {k: page_section(k) for k in CHAR_KEYS}
for _k, _s in CHAR.items():  # a line break after the heading, so the opening text is set in two
    _s["html"] = re.sub(r"</h2>\s*<p>", "</h2>\n<p>", _s["html"], count=1)  # columns like the rest
    # These sections hold tables only, several of them wide: every card takes the full width,
    # so that no column is cut off (and a width the style does not define cannot occur).
    if _k not in ("responses", "strategy", "junctions"):
        _s["html"] = re.sub(r'class="card w\d+"', 'class="card w12"', _s["html"])
# The abstract and the heading of the behaviour section state the key finding of the darkness
# section in their own words; its own checks stop the build when the numbers no longer carry it.
if [f[0] for f in CHAR["darkness"]["findings"]] != [
    "Mice are more active and peek more for about 20 s after the lights come on"
]:
    raise SystemExit(
        "Behaviour: the key finding of the darkness section has changed; the abstract and the "
        "heading of the behaviour section repeat it: revise them."
    )

R = {c["key"]: {r["measure"]: r for r in c["rows"]} for c in B["across"]["comparisons"]}
en = [e for e in B["entries"] if not e["exclude"]]


def bm(k, b="all"):
    return float(
        np.nanmedian(
            [
                np.nan
                if e["summary"]["blocks"][b]["measures"].get(k) is None
                else e["summary"]["blocks"][b]["measures"][k]
                for e in en
            ]
        )
    )


def rng(k):
    v = [e["summary"]["blocks"]["all"]["measures"][k] for e in en]
    return min(v), max(v)


def ratio(nm, sg, c="ratios"):  # per mouse: lights on against off
    v = np.array(
        [
            [np.nan if q is None else q for q in u[f"{nm}_{sg}_{c}"]]
            for u in L["units"]
            if f"{nm}_{sg}_{c}" in u
        ],
        float,
    )
    v = v[np.isfinite(v).all(1) & (v > 0).all(1)]
    r = v[:, 0] / v[:, 1]
    return float(np.median(r)), int((r > 1).sum()), len(r), float(wilcoxon(np.log(r)).pvalue)


def move(nm, sg):  # per mouse: moving against still
    v = np.array(
        [
            [np.nanmean(np.array(u[f"{nm}_{sg}_{c}"], float)) for c in ("still", "move")]
            for u in L["units"]
            if f"{nm}_{sg}_still" in u
        ]
    )
    r = v[:, 1] / v[:, 0]
    r = r[np.isfinite(r)]
    return float(np.median(r)), int((r > 1).sum()), len(r)


def paired(sg, f):  # soma against control ROIs in the same mice
    a = [
        (f(u, "soma", sg), f(u, "artefact", sg))
        for u in L["units"]
        if f"soma_{sg}_ratios" in u and f"artefact_{sg}_ratios" in u
    ]
    a = np.array([q for q in a if np.isfinite(q).all()])
    return (
        int((a[:, 0] > a[:, 1]).sum()),
        len(a),
        float(wilcoxon(np.log(a[:, 0]), np.log(a[:, 1])).pvalue),
    )


fl = lambda u, n, s: (
    u[f"{n}_{s}_ratios"][0] / u[f"{n}_{s}_ratios"][1] if u[f"{n}_{s}_ratios"][1] else np.nan
)  # noqa: E731
fm = lambda u, n, s: (
    np.nanmean(np.array(u[f"{n}_{s}_move"], float))
    / np.nanmean(np.array(u[f"{n}_{s}_still"], float))
)  # noqa: E731
ls, lc, lse, lce = (
    ratio("soma", "rate"),
    ratio("artefact", "rate"),
    ratio("soma", "events"),
    ratio("artefact", "events"),
)
ms, mc, mse, mce = (
    move("soma", "rate"),
    move("artefact", "rate"),
    move("soma", "events"),
    move("artefact", "events"),
)
# the same contrasts over cells: ratio of mean activity, with a bootstrap over mice then cells
CL = L["cells"]
cls, clc, clse, clce = (
    CL["soma_rate_light"],
    CL["artefact_rate_light"],
    CL["soma_events_light"],
    CL["artefact_events_light"],
)
cms, cmc = CL["soma_rate_move"], CL["artefact_rate_move"]


def bits(r):
    """A difference in bits per event over cells with its interval and p value, as text."""
    est = n1(r["est"], 3).replace("-", "−")
    return f"{est} bits per event ({iv(r['lo'], r['hi'], 3)}, {pt(r['p'])})"


def times(r, d=1, label=True):
    """A ratio over cells with its interval, as text."""
    rng = iv(r["lo"], r["hi"], d) if label else span(r["lo"], r["hi"], d)
    return f"{n1(r['est'], d)} times ({rng})"


pl, pm, ple, pme = (
    paired("rate", fl),
    paired("rate", fm),
    paired("events", fl),
    paired("events", fm),
)
print(
    "light rate soma/control",
    ls,
    lc,
    "paired",
    pl,
    "events",
    lse,
    lce,
    "paired",
    ple,
    "\nmove rate",
    ms,
    mc,
    pm,
    "events",
    mse,
    mce,
    pme,
)
sh = X["shares"]
eh, ep, kh, kp = (
    sh["events_hd_all"],
    sh["events_place_all"],
    sh["spikes_hd_all"],
    sh["spikes_place_all"],
)
ww = {(r["key"], r["level"]): r for r in W["rows"]}
wall_keys = ("ahead", "side", "bearing", "near", "view")
wall_s = [ww[k, "L1"]["soma"] for k in wall_keys]  # share passing each wall test, cell bodies
wall_c = [ww[k, "L1"]["control"] for k in wall_keys]
grp = {r["key"]: r for r in G["rows"]}
ig = {g["measure"]: g for g in I["groups"]}
est = {s["metric"]: s for s in P["stats"]}
mr = M["review"]
arm = X["arm"]
ev = X["passes"]["ev"]
st = X["states"]["soma"]
gm = lambda k, t: float(
    np.median(
        [v for v, u in zip(grp[k]["values"], G["units"]) if u["type"] == t and v is not None]
    )
)  # noqa: E731
rec = X["overview"]["recs"]
an = lambda t: len({r["animal"] for r in rec if r["type"] == t})
ns = lambda t: sum(r["n_soma"] for r in rec if r["type"] == t)
nu = lambda t: sum(u["type"] == t for u in G["units"])  # noqa: E731
light_ratio = lambda x: (1 + x) / (1 - x)  # noqa: E731
T, D = R["thirds"], R["light"]
dead = [
    e["summary"]["blocks"]["all"]["measures"]["min_to_all_dead_ends"]
    for e in en
    if e["summary"]["blocks"]["all"]["measures"]["dead_ends_entered"] == 9
]
hel = P["held"]
firm = {
    "holds": ("holds", "Holds"),
    "maybe": ("maybe", "Likely, needs more mice"),
    "none": ("none", "No difference found"),
    "field": ("no", "Not specific to cells"),
    "expl": ("maybe", "Exploratory"),
    "weak": ("holds", "Holds, but weak"),
    "dark": ("holds", "Holds; change of maps not shown"),
    "mice": ("no", "Between mice, not shown for neurons"),
}


def tag(k):
    return f'<span class="firm f-{firm[k][0]}">{firm[k][1]}</span>'


hdk, pdk = sh["events_hd_dark"], sh["events_place_dark"]
mx, th = est["rev_maxsp"], est["rev_ap1_threshold"]

# ---------------------------------------------------------------- checks: every signal, control split
SIGNAL = {
    "spikes": "Spike rate (CASCADE)",
    "dff": "dF/F0",
    "deconv": "Deconvolved",
    "events": "Calcium events",
}
ROIS = [
    ("soma", "Cell bodies"),
    ("dendrite", "Dendrites"),
    ("control", "Control ROIs"),
]
RS = RB["signals"]


def eff(r):
    """An effect over ROIs as text: a ratio, or for dF/F0 a difference in units of its SD."""
    unit = "" if r["measure"] == "ratio" else " SD"
    est = n1(r["est"], 2).replace("-", "−")
    return f"{est}{unit} ({span(r['lo'], r['hi'], 2)})"


def shr(r):
    """A share of ROIs with its interval as text."""
    return f"{pc(r['est'])} ({span(r['lo'], r['hi'], 0, 100, ' %')})"


def html_table(head, rows, first=2):
    """A table; the first columns are text, the others numbers."""
    th = "".join(f"<th{'' if i < first else ' class="n"'}>{h}</th>" for i, h in enumerate(head))
    body = "".join(
        "<tr>"
        + "".join(f"<td{'' if i < first else ' class="n"'}>{c}</td>" for i, c in enumerate(r))
        + "</tr>"
        for r in rows
    )
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def robust_rows():
    rows = []
    for key, name in (
        ("move", "Moving against still"),
        ("light", "Lights on against off"),
        ("light_still", "Lights on against off, while still"),
        ("light_move", "Lights on against off, while moving"),
    ):
        for k, lab in ROIS:
            rows.append([name, lab] + [eff(RB["activity"][key][s][k]) for s in RS])
    for key, name in (
        ("hd_all", "Tuned to head direction"),
        ("place_all", "Tuned to place"),
        ("hd_dark", "Tuned to head direction, lights off"),
        ("place_dark", "Tuned to place, lights off"),
    ):
        for k, lab in ROIS:
            rows.append([name, lab] + [shr(RB["tuned"][key][s][k]) for s in RS])
    for key, name in (
        ("square", "Place map: same light minus other light"),
        ("hd", "Head-direction map: same light minus other light"),
    ):
        for k, lab in ROIS[:3]:
            rows.append(
                [name, lab]
                + [
                    f"{n1(RB['maps'][key][s][k]['est'], 3).replace('-', '−')} "
                    f"({span(RB['maps'][key][s][k]['lo'], RB['maps'][key][s][k]['hi'], 3)})"
                    for s in RS
                ]
            )
    return rows


robust_table = html_table(["Finding", "ROIs"] + [SIGNAL[s] for s in RS], robust_rows())
RA, RT, RM, RP, RC, RR = (
    RB["activity"],
    RB["tuned"],
    RB["matched"],
    RB["maps"],
    RB["celltype_light"],
    RB["raw_step"],
)
thin_h, thin_p, ld_h, ld_p = (
    RM["thin"]["hd"],
    RM["thin"]["place"],
    RM["ld"]["hd"],
    RM["ld"]["place"],
)
rs_before, rs_stays, rs_crit = (ROI_SET[k] for k in ("before", "stays", "criteria"))
NG = X["n_group"]  # rejected ROIs: the control, and the two groups that are left out
n_control, n_cell_like, n_no_event = (
    NG["control"],
    NG["rejected_cell_like"],
    NG["rejected_no_event"],
)
# rejected ROIs taken for a part of a cell that is counted elsewhere
n_part = ROI_SET["before"]["rejected_cell_like"] - n_cell_like
n_rejected = n_control + n_cell_like + n_no_event + n_part
if n_cell_like != ROI_SET["stays"]["rejected_cell_like"]:
    raise SystemExit("extra.json and roi_set.json were made from different sets of ROIs.")
few = RM["bins"]["hd"]["control"]  # control ROIs by their number of events while moving


def ahead(table, key):
    """Signals in which cell bodies are above the control ROIs per mouse at p < 0.05."""
    return [s for s in RS if (table[key][s]["soma_vs_control"]["p"] or 1) < 0.05]


def count_of(signals):
    return ("none", "one", "two", "three", "all four")[len(signals)] + (
        " of the four signals" if 0 < len(signals) < 4 else ""
    )


if "events" in ahead(RA, "move") + ahead(RA, "light") or "spikes" not in ahead(RA, "move"):
    raise SystemExit(
        "The text says control ROIs change less in rate but not in events: revise it."
    )
ct = RC["spikes"]
npil = RR["neuropil_step"]["soma"]
map_sq, map_hd = RP["square"]["spikes"]["counted"]["mean"], RP["hd"]["spikes"]["counted"]["mean"]
if min(ld_h["dark_test"]["lo"], ld_p["dark_test"]["lo"]) <= 0.05:
    raise SystemExit("The title says that tuning remains in darkness: revise it.")
if not (thin_h["soma_minus_control"]["lo"] < 0 < thin_h["soma_minus_control"]["hi"]):
    raise SystemExit("The text says cell bodies and other ROIs are tuned alike at equal events.")
if not (0.05 <= ct["soma"]["p"] < 0.1 and ct["control"]["p"] < 0.05 and npil["p"] < 0.05):
    raise SystemExit(
        "The text on the cell types and light says: per mouse p of 0.05 to 0.1 in cell bodies, "
        "below 0.05 in control ROIs and in the neuropil: revise it."
    )


def pts(r):
    """A difference of two shares in percentage points with its interval."""
    est = n1(100 * r["est"], 1).replace("-", "−")
    est = "0.0" if est == "−0.0" else est
    return f"{est} points, {iv(r['lo'], r['hi'], 1, 100)}"


matched_table = html_table(
    [
        "Calcium events while moving",
        "ROIs",
        "Tuned to head direction",
        "Tuned to place",
        "ROIs counted",
    ],
    [
        [b["bin"], lab, pc(b["share"]), pc(q["share"]), str(b["n"])]
        for b, q, lab in (
            (b, q, lab)
            for i in range(len(RM["bins"]["hd"]["soma"]))
            for k, lab in (("soma", "Cell bodies"), ("control", "Control ROIs"))
            for b, q in [(RM["bins"]["hd"][k][i], RM["bins"]["place"][k][i])]
        )
    ]
    + [
        ["15 drawn at random", lab, shr(thin_h[k]), shr(thin_p[k]), str(thin_h[k]["n_cells"])]
        for k, lab in (
            ("soma", "Cell bodies"),
            ("dendrite", "Dendrites"),
            ("control", "Control ROIs"),
        )
    ],
)
maps_table = html_table(
    [
        "Map",
        "ROIs",
        "Signal",
        "Same light",
        "Other light",
        "Difference of the means",
        "Median cell",
    ],
    [
        [
            name,
            lab,
            SIGNAL[sg],
            n1(RP[v][sg][k]["mean_within"], 3),
            n1(RP[v][sg][k]["mean_across"], 3),
            f"{n1(RP[v][sg][k]['mean']['est'], 3).replace('-', '−')} "
            f"({span(RP[v][sg][k]['mean']['lo'], RP[v][sg][k]['mean']['hi'], 3)})",
            f"{n1(RP[v][sg][k]['est'], 3).replace('-', '−')} ({span(RP[v][sg][k]['lo'], RP[v][sg][k]['hi'], 3)})",
        ]
        for v, name in (("square", "Place"), ("hd", "Head direction"))
        for k, lab in (("soma", "Cell bodies"), ("counted", "Cell bodies and dendrites"))
        for sg in RS
    ],
    first=3,
)
times_of = lambda v: n1(float(np.exp(v)), 2)  # noqa: E731

# ---------------------------------------------------------------- cell types on every analysis
CTS = CT["summary"]
ctr = {(r["analysis"], r["measure"], r["signal"]): r for r in CT["rows"]}
ct_bright = ctr["Calcium signal", "Brightness of the cell over its surround", ""]
ct_place = [
    r
    for r in CT["rows"]
    if r["analysis"] == "Tuning" and r["measure"].startswith("Tuned to place")
]
ct_place_ev = ctr["Tuning", "Tuned to place", "events"]
ct_place15 = ctr["Tuning", "Tuned to place with 15 events drawn", "events"]
ct_move = ctr["Activity", "Moving against still", "spikes"]
ct_wall_s = ctr[
    "Walls around the head", "Map of the walls around the head repeats between halves", "spikes"
]
ct_wall_e = ctr[
    "Walls around the head", "Map of the walls around the head repeats between halves", "events"
]
ct_move_e = ctr["Activity", "Moving against still", "events"]
ct_light = ctr["Activity", "Lights on against off", "spikes"]
ct_still = ctr["Behaviour", "Share of time still", ""]
ct_cv = ctr["Cell properties", "Irregularity of the intervals between events", ""]
ct_near = ctr["Cell properties", "Share of events within 2 s of the one before", ""]
if min(ct_near["p_cell"], ct_near["p_mouse"]) < 0.05:
    raise SystemExit(
        "Summary of the cell types: events in quick succession now differ: revise it."
    )
CT_CLF = {r["properties"]: r for r in CTS["classifier"]}
clf_all, clf_time, clf_size = (
    CT_CLF["all properties"],
    CT_CLF["timing and course of the activity"],
    CT_CLF["size of the signal and the ROI"],
)
if not (clf_all["p"] < 0.05 and clf_size["p"] < 0.05 <= clf_time["p"]):
    raise SystemExit("Cell types: the result of the held-out-mouse check has changed: revise it.")
if CTS["q_mouse_below_05"] or CTS["q_cell_below_05"] or CTS["q_shuffle_below_05"]:
    raise SystemExit("A cell-type difference remains after correction: revise the text.")
if not (ct_bright["p_cell"] < 0.05 and ct_bright["p_shuffle"] < 0.05):
    raise SystemExit("The text names brightness among the smallest p values: revise it.")
if not (0.02 <= CTS["false_positive_mean"] <= 0.06):
    raise SystemExit("The text says the bootstrap keeps its level with shuffled cell types.")
if any(r["nonpenk"] >= r["penk"] for r in ct_place) or ct_move["nonpenk"] >= ct_move["penk"]:
    raise SystemExit(
        "The text says place tuning and the effect of movement are larger in Penk+ cells: revise it."
    )
if ct_light["p_cell"] < 0.05 or ct_still["penk"] <= ct_still["nonpenk"]:
    raise SystemExit("The text on light over cells or on time spent still no longer holds.")


def ct_num(r, key):
    """A value of the cell-type table as text: a share in per cent, or a number."""
    v = r.get(key)
    if v is None:
        return "–"
    if r["kind"] == "share":
        return pc(v, 1).replace("-", "−")
    return n1(v, 3 if abs(v) < 1 else 2).replace("-", "−")


def ct_diff(r):
    """Difference over cells (Penk-negative minus Penk+) with its interval, as text."""
    if r.get("diff") is None:
        return "per mouse only"
    if r["kind"] == "share":
        return f"{n1(100 * r['diff'], 1)} points ({span(r['lo'], r['hi'], 1, 100)})".replace(
            "-", "−"
        )
    d = 3 if abs(r["diff"]) < 1 else 2
    return f"{n1(r['diff'], d)} ({span(r['lo'], r['hi'], d)})".replace("-", "−")


def ct_p(v):
    return "–" if v is None else n1(v, 3)


ct_table = html_table(
    [
        "Analysis",
        "Measure",
        "Signal",
        "Penk+",
        "Penk⁻CamKII+",
        "Difference over cells (95 % interval)",
        "p over cells",
        "p, cell types shuffled over mice",
        "p per mouse",
    ],
    [
        [
            r["analysis"],
            r["measure"],
            CTS["signal_name"].get(r["signal"], ""),
            ct_num(r, "penk"),
            ct_num(r, "nonpenk"),
            ct_diff(r),
            ct_p(r.get("p_cell")),
            ct_p(r.get("p_shuffle")),
            ct_p(r.get("p_mouse")),
        ]
        for r in CT["rows"]
    ],
    first=3,
)
ct_text = f"""<h3 style="margin-top:18px">Every analysis, compared between the two cell types</h3>
<p>The main measures of every analysis on this page and of the exploratory analyses listed in the README, {CTS["rows"]} in all, were each compared between the two cell types. They cover the calcium signal itself, properties of the activity that need no behaviour, activity with movement and light, tuning, walls, junction passes, turning, direction frames, wall maps around the head, what each variable adds to a model of the activity on held-out time, and the behaviour of the mice.</p>
<p>The primary test is over cells: the difference of the means over cell bodies, with a hierarchical bootstrap that resamples the mice of each type and then the cells of each drawn mouse. Cell type is fixed per mouse and there are {an("nonpenk")} Penk⁻CamKII+ mice, so the bootstrap was checked on these data: the cell types were given to the mice in every other possible way ({CTS["n_shuffles"]:,} ways for {an("penk")} against {an("nonpenk")} mice), and the bootstrap was run for each. With the cell types shuffled it gives p &lt; 0.05 in {pc(CTS["false_positive_mean"], 1)} of cases on average over the measures (median {pc(CTS["false_positive_median"], 1)}; 10th to 90th percentile of the measures {pc(CTS["false_positive_low"], 1)} to {pc(CTS["false_positive_high"], 1)}), where a test at its nominal level gives 5 %. The bootstrap therefore does not overstate differences in this design. Two further p values are given for each measure: that of the cell-level difference against the same shuffles of the cell types over mice, which is an exact permutation test, and that of a test with one value per mouse. The fibre type of a recording is not used in any of them; a mouse recorded with both fibre types is one mouse.</p>
<p>{CTS["cell_below_05"]} of the {CTS["shuffle_tested"]} measures tested over cells differ at p &lt; 0.05, where about {round(0.05 * CTS["shuffle_tested"])} are expected by chance; {CTS["shuffle_below_05"]} do so against the shuffles and {CTS["mouse_below_05"]} of {CTS["rows"]} with one value per mouse. None remains after correction for the number of comparisons (smallest corrected p {n1(CTS["smallest_q_cell"], 2)} over cells, {n1(CTS["smallest_q_shuffle"], 2)} against the shuffles, {n1(CTS["smallest_q_mouse"], 2)} per mouse). The smallest p value belongs to the brightness of the cell bodies against their surround ({n1(ct_bright["penk"], 2)} against {n1(ct_bright["nonpenk"], 2)} times in Penk+ and Penk⁻CamKII+ cells; p = {n1(ct_bright["p_cell"], 3)} over cells, {n1(ct_bright["p_shuffle"], 3)} against the shuffles), which is a property of the labelling and not of what the cells do.</p>
<p>Two measures are higher in Penk+ cell bodies in every signal. Movement raises activity more: {n1(ct_move_e["ratio_penk"], 1)} against {n1(ct_move_e["ratio_nonpenk"], 1)} times for calcium events (p = {n1(ct_move_e["p_cell"], 3)} over cells, {n1(ct_move_e["p_shuffle"], 3)} against the shuffles) and {n1(ct_move["ratio_penk"], 1)} against {n1(ct_move["ratio_nonpenk"], 1)} times for the spike rate (p = {n1(ct_move["p_cell"], 2)} and {n1(ct_move["p_shuffle"], 2)}). Place tuning is more frequent in all {len(ct_place)} comparisons, none of them below 0.05 (with 15 events drawn from each cell: {pc(ct_place15["penk"], 1)} against {pc(ct_place15["nonpenk"], 1)}, p = {n1(ct_place15["p_cell"], 2)} over cells). Head-direction tuning shows no such difference. The Penk+ mice were also still for more of the recording ({pc(ct_still["penk"])} against {pc(ct_still["nonpenk"])} of the time; p = {n1(ct_still["p_mouse"], 2)} per mouse), so the larger effect of movement cannot be told apart from a difference in behaviour between the two groups of mice.</p>
<p>Properties of the cells that need no behaviour were added on 31 December 2026: the timing and shape of the calcium events, how irregular they are in time, the course of the spike rate over seconds, how far a cell follows the other cells of its recording, its response at the switches of the lights, and the size and shape of the ROI. One of them differs over cells: the intervals between events are more irregular in Penk+ cell bodies (coefficient of variation {n1(ct_cv["penk"], 2)} against {n1(ct_cv["nonpenk"], 2)}, where 1 is what events at random times give; p = {n1(ct_cv["p_cell"], 3)} over cells, {n1(ct_cv["p_shuffle"], 3)} against the shuffles, {n1(ct_cv["p_mouse"], 2)} per mouse). Events in quick succession are as frequent in both ({pc(ct_near["penk"])} and {pc(ct_near["nonpenk"])} within 2 s of the one before), so the difference lies in long gaps. Taken together, these properties tell the cell type of a mouse that was left out of the fit: the area under the curve over mice is {n1(clf_all["auc"], 2)} (p = {n1(clf_all["p"], 3)} against cell types given to the mice at random). The size of the signal and the ROI do so on their own ({n1(clf_size["auc"], 2)}, p = {n1(clf_size["p"], 3)}); the timing and course of the activity do not ({n1(clf_time["auc"], 2)}, p = {n1(clf_time["p"], 2)}). The two groups of mice can therefore be told apart, mostly by how the cells are labelled and imaged and not by what they do.</p>
<details><summary>Table of every comparison</summary><p class="cap">Counted cell bodies. A value in per cent is the share of cell bodies that pass the test of that measure at p &lt; 0.05. For activity, the value is the difference between the two conditions as a share of the mean activity of the cell (for dF/F0, in units of its standard deviation). The difference is Penk⁻CamKII+ minus Penk+. “p over cells”: hierarchical bootstrap over mice and cells. “p, cell types shuffled over mice”: the same cell-level difference against every other way of giving the cell types to the mice. “p per mouse”: one value per mouse (five or more cell bodies), exact permutation over mice. The p values are not corrected for the number of comparisons.</p>{ct_table}</details>"""
type_table = html_table(
    ["Lights on against off", "ROIs", "Penk+", "Penk⁻CamKII+", "Cliff's delta", "p"],
    [
        [
            SIGNAL[sg],
            lab,
            (times_of(RC[sg][k]["penk"]) + " times")
            if sg != "dff"
            else n1(RC[sg][k]["penk"], 3) + " SD",
            (times_of(RC[sg][k]["nonpenk"]) + " times")
            if sg != "dff"
            else n1(RC[sg][k]["nonpenk"], 3) + " SD",
            n1(RC[sg][k]["delta"], 2).replace("-", "−"),
            n1(RC[sg][k]["p"], 3),
        ]
        for sg in RS
        for k, lab in (("soma", "Cell bodies"), ("control", "Control ROIs"))
    ]
    + [
        [
            "Raw fluorescence, still",
            lab,
            pc(RR[c][k]["penk"], 1),
            pc(RR[c][k]["nonpenk"], 1),
            n1(RR[c][k]["delta"], 2).replace("-", "−"),
            n1(RR[c][k]["p"], 3),
        ]
        for c, k, lab in (
            ("raw_step", "soma", "Cell bodies"),
            ("neuropil_step", "soma", "Neuropil around cell bodies"),
            ("raw_step", "control", "Control ROIs"),
        )
    ],
)
arm_table = html_table(
    [
        "Signal",
        "1.5 to 0.5 s before",
        "Last 0.5 s before",
        "At the junction",
        "0.5 to 1.5 s after leaving",
    ],
    [
        [SIGNAL[sg]] + [shr(RB["arm"][sg][w]) for w in ("early", "approach", "inside", "after")]
        for sg in RS
    ],
    first=1,
)
wcp, wch = LD["square_all"]["wc"], LD["hd_all"]["wc"]  # map from the same against the other light
if not all(w["lo"] < 0 < w["hi"] for w in (wcp, wch, LD["square_soma"]["wc"])):
    raise SystemExit("The text says no difference between maps in light and darkness is shown.")
TITLE = "Weak head-direction and place tuning of mouse retrosplenial neurons remains in darkness, with no clear difference between Penk+ and Penk⁻CamKII+ neurons"
# ---------------------------------------------------------------- cell types: summary on the first page


def ct_row(label, r, reading, ratio=0, unit="", share=False):
    """One row of the summary: label, the two values, the three p values and how to read it."""
    if ratio:
        a, b = (n1(r[f"ratio_{t}"], ratio) + " times" for t in ("penk", "nonpenk"))
    elif share:
        a, b = (pc(r[t], 1) for t in ("penk", "nonpenk"))
    else:
        a, b = (ct_num(r, t) + unit for t in ("penk", "nonpenk"))
    cells = [a, b, ct_p(r.get("p_cell")), ct_p(r.get("p_shuffle")), ct_p(r.get("p_mouse"))]
    return (
        f"<tr><td>{label}</td>"
        + "".join(f'<td class="n">{c}</td>' for c in cells)
        + f"<td>{reading}</td></tr>"
    )


def ct_head(text):
    return f'<tr><td colspan="7" style="padding-top:14px"><b>{text}</b></td></tr>'


# Label, reading and format of the rows that may come up among the smallest p values over cells.
CT_NAMED = {
    ("Calcium signal", "Brightness of the cell over its surround", ""): dict(
        label="Brightness of the cell body against its surround",
        reading="A property of the labelling, not of what the cells do.",
        unit=" times",
    ),
    ("Cell properties", "Irregularity of the intervals between events", ""): dict(
        label="Irregularity of the intervals between calcium events (coefficient of variation; 1 = at random times)",
        reading=f"Needs no behaviour. Events in quick succession are as frequent in both ({pc(ct_near['penk'])} and {pc(ct_near['nonpenk'])} within 2 s of the one before), so the difference lies in long gaps.",
    ),
    ("Activity", "Moving against still", "events"): dict(
        label="Rise in calcium events when the mouse moves",
        reading="The same direction in all four signals. The Penk+ mice were also still for more of the recording.",
        ratio=1,
    ),
    ("Activity", "Travelling against moving on the spot", "events"): dict(
        label="Rise in calcium events when the mouse travels, against moving on the spot",
        reading="",
        ratio=2,
    ),
    ("Encoding model", "Adds to the prediction: speed and movement", "events"): dict(
        label="Cell bodies in which speed and movement add to the model (calcium events)",
        reading="Exploratory.",
    ),
    ("Encoding model", "Adds to the prediction: place by heading", "events"): dict(
        label="Cell bodies in which place by heading adds to the model (calcium events)",
        reading="Exploratory.",
    ),
    ("Encoding model", "Curve differs between lights on and off: heading", "spikes"): dict(
        label="Cell bodies whose heading curve differs between lights on and off (spike rate)",
        reading="Exploratory; this test has no check on the cells of another mouse.",
    ),
    ("Encoding model", "Curve differs between lights on and off: place", "spikes"): dict(
        label="Cell bodies whose place curve differs between lights on and off (spike rate)",
        reading="Exploratory; this test has no check on the cells of another mouse.",
    ),
    ("Encoding model", "Variance of activity over 5 s accounted for", "events"): dict(
        label="Variance of calcium events over 5 s that the model of behaviour accounts for",
        reading="Exploratory.",
        share=True,
    ),
}


def ct_auto(r):
    """A row of the summary for a measure that is among the smallest p values over cells."""
    d = CT_NAMED.get((r["analysis"], r["measure"], r["signal"]), {})
    sig = CTS["signal_name"].get(r["signal"], "")
    label = d.get("label") or f"{r['analysis']}: {r['measure']}" + (f" ({sig})" if sig else "")
    return ct_row(
        label, r, d.get("reading", ""), d.get("ratio", 0), d.get("unit", ""), d.get("share", False)
    )


CT_SMALL = sorted(
    (r for r in CT["rows"] if r.get("p_cell") is not None and r["p_cell"] < 0.05),
    key=lambda r: r["p_cell"],
)
CT_NONE = [
    ("Estimated spike rate (Hz)", ctr["Calcium signal", "Estimated spike rate (Hz)", ""], ""),
    ("Calcium events per minute", ctr["Calcium signal", "Calcium events per minute", ""], ""),
    (
        "Cell bodies tuned to head direction",
        ctr["Tuning", "Tuned to head direction", "events"],
        "",
    ),
    (
        "Cell bodies tuned to head direction with the lights off",
        ctr["Tuning", "Tuned to head direction, lights off", "events"],
        "",
    ),
    (
        "Cell bodies tuned to place, 15 events drawn from each",
        ct_place15,
        f"More frequent in Penk+ cell bodies in all {len(ct_place)} comparisons of place tuning, none below 0.05.",
    ),
    (
        "Difference between left and right head turns, held-out half",
        ctr["Turning", "Left-right difference in the held-out half", "spikes"],
        "As a share of the mean spike rate; exploratory, not on this page.",
    ),
    (
        "Cell bodies that differ by the arm taken after a junction",
        ctr["Junctions", "Differs by the arm taken, after the junction", "spikes"],
        "",
    ),
    (
        "Cell bodies that follow the direction of the nearest wall",
        ctr["Walls", "Direction of the nearest wall", "spikes"],
        "",
    ),
    (
        "Cell bodies whose map of the walls around the head repeats (spike rate)",
        ct_wall_s,
        f"Calcium events: {pc(ct_wall_e['penk'])} against {pc(ct_wall_e['nonpenk'])}.",
    ),
    (
        "Error of head direction decoded from the population while the mouse moves (degrees)",
        {
            "penk": DC["celltype"]["m_error"]["penk"],
            "nonpenk": DC["celltype"]["m_error"]["nonpenk"],
            "kind": "mean",
            "p_cell": DC["celltype"]["m_error"]["p_boot"],
            "p_shuffle": DC["celltype"]["m_error"]["p_shuffle"],
            "p_mouse": DC["celltype"]["m_error"]["p_mouse"],
        },
        'One value per recording, not per cell; exploratory (<a href="#decoding">section on decoding</a>).',
    ),
]
if any(r["p_cell"] < 0.05 for _, r, _ in CT_NONE):
    raise SystemExit("Summary of the cell types: a no-difference row now differs: revise it.")
CT_DASH = '<td class="n">–</td>'
CHAR_CT = [row for k in CHAR_KEYS for row in CHAR[k]["celltype"]]
ct_summary = (
    '<table class="wide"><thead><tr><th style="width:30%"></th><th class="n">Penk+</th><th class="n">Penk⁻CamKII+</th>'
    '<th class="n">p over cells</th><th class="n">p, cell types shuffled over mice</th><th class="n">p per mouse</th>'
    '<th style="width:28%">Reading</th></tr></thead><tbody>'
    + ct_head(
        f"Smallest p values over cells: {len(CT_SMALL)} of {CTS['shuffle_tested']} measures below 0.05, "
        f"where about {round(0.05 * CTS['shuffle_tested'])} are expected by chance; none remains after correction"
    )
    + "".join(ct_auto(r) for r in CT_SMALL)
    + ct_head("Light, and the behaviour of the mice")
    + ct_row(
        "Rise in spike rate with the lights on",
        ct_light,
        "Per mouse the rise tends to be larger in Penk⁻CamKII+ mice, as it does in control ROIs and in the raw neuropil; over cells it does not differ.",
        2,
    )
    + ct_row(
        "Share of the recording the mice spend still",
        {**ct_still, "kind": "share"},
        "One value per mouse. A difference in behaviour between the two groups of mice could produce the larger effect of movement in Penk+ cells.",
    )
    + ct_head("No difference found")
    + "".join(ct_row(a, r, t) for a, r, t in CT_NONE)
    + (
        ct_head(
            "Behaviour, population structure and timescales: exploratory analyses of 1 January 2027"
        )
        + "".join(ct_row(a, r, t) for a, r, t in CHAR_CT)
        if CHAR_CT
        else ""
    )
    + ct_head("In slices, other mice: Penk+ cells against unlabelled neighbours")
    + f'<tr><td>Spikes at most in a one-second current step</td><td class="n">{est["rev_maxsp"]["med_w_pos"]:.0f}</td>'
    f'<td class="n">{n1(est["rev_maxsp"]["med_w_neg"])}</td>{CT_DASH * 3}'
    f"<td>The one mouse with both types ({pt(est['rev_maxsp']['p_within'])}); needs more mice.</td></tr>"
    + f"<tr><td>Shape of the dendrites</td>{CT_DASH * 5}"
    f"<td>No difference found in {len(M['cells'])} reconstructed cells (smallest corrected p "
    f"{min(r['q_all'] for r in mr + M['legacy'] if r['q_all'] is not None):.2f}).</td></tr>"
    + "</tbody></table>"
)
ct_summary_text = f"""<h2 style="margin-top:26px">Penk+ against Penk⁻CamKII+: summary of differences</h2>
<p class="cap">In the maze the two cell types were compared on {CTS["rows"]} measures from every analysis, and none differs after correction for the number of comparisons. The table gives the measures with the smallest p values and the main measures in which no difference was found; all {CTS["rows"]} are in the <a href="#types">section on the cell types</a>. “Over cells”: the difference of the means over cell bodies, with the mice of each type and then their cells resampled (hierarchical bootstrap); this is the primary test. “Cell types shuffled over mice”: the same cell-level difference against every other way of giving the cell types to the mice. “Per mouse”: one value per mouse, permutation over mice. The fibre type of a recording is not used. The p values are not corrected. Values in per cent are shares of cell bodies that pass the test of that measure.</p>
<div class="card w12"><div style="overflow-x:auto">{ct_summary}</div></div>"""

# ---------------------------------------------------------------- the model of each cell
EV, ES = EN["signals"]["events"], EN["signals"]["spikes"]
EN_NAME = {
    "full": "All of them together",
    "beh": "Behaviour, beyond the lights",
    "speed": "Speed and movement",
    "walls": "Walls around the head",
    "conj": "Place × heading",
    "light": "Lights",
    "turn": "Turning speed",
    "place": "Place",
    "heading": "Heading",
}
EN_TESTED = [v for v in EN["order"] if v != "light"]
en_check = [
    EN["signals"][s]["check"][v]["est"] for s in ("events", "spikes") for v in ("beh", *EN_TESTED)
]
EN_STRONG = ("speed", "walls", "turn", "conj")  # clearly above chance in half the frames
if max(en_check) > 0.07:
    raise SystemExit("Model: the test passes too many cells of another mouse: revise the text.")
if any(EV["light"][v]["dark"]["lo"] <= 0.05 for v in EN_STRONG):
    raise SystemExit("Model: a variable no longer clearly counts in the dark: revise the text.")
en_peer_check = [
    EN["signals"][s]["peers"]["check"]["peer_unique"]["est"] for s in ("events", "spikes")
]
en_rank = {r["k"]: r for r in EV["shapes"]["ranks"]}
en_rank_s = {r["k"]: r for r in ES["shapes"]["ranks"]}
bh, bp = EN["binned"]["hd"], EN["binned"]["place"]
by_share = sorted(EN["order"], key=lambda v: -EV["passes"][v]["est"])
if set(by_share[:2]) != {"speed", "walls"} or by_share[-1] != "heading":
    raise SystemExit(
        "Model: movement and walls are no longer first, or heading last: revise the text."
    )
if any(
    not (S_["light"][v]["bits"]["lo"] < 0 < S_["light"][v]["bits"]["hi"])
    for S_ in (EV, ES)
    for v in EN_TESTED
):
    raise SystemExit(
        "Model: a variable now differs per event between light and dark: revise the text."
    )
if any(r["lo"] > 0 for S_ in (EV, ES) for r in S_["shapes"]["ranks"]):
    raise SystemExit("Model: shared shapes now beat the separate models: revise the text.")
if EV["peers"]["variance"]["5"]["peer"]["est"] >= EV["peers"]["variance"]["5"]["beh"]["est"]:
    raise SystemExit("Model: other cells now explain as much as the behaviour: revise the text.")
ct_model = [r for r in CT["rows"] if r["analysis"] == "Encoding model"]
ct_var5 = ctr[
    "Encoding model", "Variance over 5 s accounted for by behaviour and other cells", "events"
]
if ct_var5["penk"] <= ct_var5["nonpenk"]:
    raise SystemExit("Model: the text says it accounts for more in Penk+ cell bodies: revise it.")


def en_bar(v):
    """A share as a small bar with its value."""
    return (
        '<div style="display:flex;align-items:center;gap:8px"><div style="flex:0 0 110px;height:9px;'
        f'border-radius:5px;background:var(--grid)"><div style="width:{100 * max(0, min(1, v)):.0f}%;height:9px;'
        f'border-radius:5px;background:var(--accent)"></div></div><span>{pc(v)}</span></div>'
    )


def en_iv(r, d=0):
    return span(r["lo"], r["hi"], d, 100, " %")


def en_pc(v, d=1):
    return pc(v, d).replace("-", "−")


en_pass_table = html_table(
    [
        "What is added to the model",
        "Calcium events",
        "Spike rate",
        "95 % interval, events",
        "Mice above 5 %",
        "95 % interval, spike rate",
    ],
    [
        [
            EN_NAME[v],
            en_bar(EV["passes"][v]["est"]),
            en_bar(ES["passes"][v]["est"]),
            en_iv(EV["passes"][v]),
            f"{EV['passes'][v]['units_above']:.0f} of {EV['passes'][v]['n_units']:.0f}",
            en_iv(ES["passes"][v]),
        ]
        for v in ("full", "beh", *by_share)
    ],
    first=3,
)
en_bins = {
    "0": "Single frames (0.1 s)",
    "1": "Averaged over 1 s",
    "5": "Averaged over 5 s",
    "30": "Averaged over 30 s",
}
en_var_table = html_table(
    [
        "Share of held-out activity accounted for",
        "Behaviour",
        "Other cells",
        "Both",
        "Behaviour",
        "Other cells",
        "Both",
    ],
    [
        [name]
        + [
            en_pc(S_["peers"]["variance"][b][k]["est"])
            for S_ in (EV, ES)
            for k in ("beh", "peer", "both")
        ]
        for b, name in en_bins.items()
    ]
    + [
        ["Deviance (single frames)"]
        + [
            en_pc(S_["peers"]["deviance"][k]["est"])
            for S_ in (EV, ES)
            for k in ("beh", "peer", "both")
        ]
    ],
    first=1,
)


def en_light_table(S_):
    return html_table(
        [
            "Variable",
            "Counts with the lights on",
            "Counts with the lights off",
            "Bits per event, on minus off (95 % interval)",
            "A separate curve for the lit frames helps",
        ],
        [
            [
                EN_NAME[v],
                f"{pc(S_['light'][v]['lit']['est'])} ({en_iv(S_['light'][v]['lit'])})",
                f"{pc(S_['light'][v]['dark']['est'])} ({en_iv(S_['light'][v]['dark'])})",
                f"{n1(S_['light'][v]['bits']['est'], 3)} ({span(S_['light'][v]['bits']['lo'], S_['light'][v]['bits']['hi'], 3)})".replace(
                    "-", "−"
                ),
                f"{pc(S_['light'][v]['curve']['est'])} ({en_iv(S_['light'][v]['curve'])})",
            ]
            for v in sorted(EN_TESTED, key=lambda v: -S_["passes"][v]["est"])
        ],
        first=1,
    )


en_shape_table = html_table(
    [
        "Behavioural regressors of a cell",
        "Gain, calcium events",
        "Difference from its own model (95 % interval)",
        "Gain, spike rate",
        "Difference from its own model (95 % interval)",
    ],
    [
        [
            "Its own model (224 weights)",
            n1(EV["shapes"]["separate"], 2),
            "",
            n1(ES["shapes"]["separate"], 2),
            "",
        ]
    ]
    + [
        [
            f"{k} shared shape{'s' if k > 1 else ''}",
            n1(en_rank[k]["median"], 2),
            f"{n1(en_rank[k]['est'], 3)} ({span(en_rank[k]['lo'], en_rank[k]['hi'], 3)})".replace(
                "-", "−"
            ),
            n1(en_rank_s[k]["median"], 2),
            f"{n1(en_rank_s[k]['est'], 3)} ({span(en_rank_s[k]['lo'], en_rank_s[k]['hi'], 3)})".replace(
                "-", "−"
            ),
        ]
        for k in en_rank
    ],
    first=1,
)
en_first = EV["shapes"]["made_of"][0]["parts"]
# ---------------------------------------------------------------- head direction from the population
DS, DT, DCT = DC["stat"], DC["tests"], DC["celltype"]
if not (DT["gain"]["lo"] > 0 and DT["m_gain"]["lo"] > 0 and DT["other_minus_error"]["lo"] > 0):
    raise SystemExit("Decoding: the text says the population decodes better than the references.")
if not (DT["adds"]["lo"] > 0 and DT["m_adds"]["lo"] > 0 and DT["maze_cost"]["lo"] > 0):
    raise SystemExit("Decoding: the text on position no longer holds: revise it.")
if DS["maze_across"]["median"] < 85:
    raise SystemExit(
        "Decoding: the text says decoding in the other part of the maze is at chance."
    )
for _k in (
    "control_minus_cells_10",
    "dark_minus_light_within",
    "cross_dark_within",
    "cross_light_within",
    "m_cross_dark",
    "soma_minus_dendrite_10",
    "soma_minus_cell_like_10",
    "late_minus_early_dark_minus_light",
    "coherence_dark_minus_light",
):
    if not (DT[_k]["lo"] < 0 < DT[_k]["hi"]):
        raise SystemExit(f"Decoding: {_k} now differs from zero: revise the text.")
if not DT["drop10_top_minus_random"]["lo"] > 0:
    raise SystemExit("Decoding: the text on which ROIs carry the decoding no longer holds.")
if not DT["m_cross_light"]["lo"] > 0:
    raise SystemExit("Decoding: the cost of a decoder fitted in the dark is no longer shown.")
DC_CROSS = [
    DT[k]["mean"]
    for k in ("cross_dark_within", "cross_light_within", "m_cross_dark", "m_cross_light")
]
# the measures, other than the error itself, that the text says do not differ between the types
DC_ALIKE = (
    "m_cross_dark",
    "m_cross_light",
    "late_minus_early_dark",
    "top_share_10",
    "drop10_top_minus_random",
    "maze_cost",
)
if min(DCT[k]["p_boot"] for k in DC_ALIKE) < 0.05:
    raise SystemExit("Decoding: a measure that is said to be alike in the cell types differs.")
if DC["celltype_after_correction"] != ["error", "size18_gain"] or DCT["m_error"]["p_boot"] < 0.05:
    raise SystemExit("Decoding: the comparison of the cell types has changed: revise the text.")
if (
    DC["rest"]["celltypes"] != ["penk"]
    or DCT["share_still"]["penk"] <= DCT["share_still"]["nonpenk"]
):
    raise SystemExit(
        "Decoding: the text ties the all-frame difference to immobility of Penk+ mice."
    )


def dg(v, d=0):
    """Degrees as text."""
    text = f"{v:.{d}f}"
    return ("0" + text[2:] if float(text) == 0 and text.startswith("-") else text).replace(
        "-", "−"
    ) + "°"


def dg_iv(r, d=1):
    return iv(r["lo"], r["hi"], d, 1, "°")


def of(r, key="positive"):
    return r[key].replace("/", " of ")


dc_ref_table = html_table(
    ["Head direction decoded from", "All frames", "Frames in which the mouse moves"],
    [
        ["The activity of the population", dg(DS["error"]["median"]), dg(DS["m_error"]["median"])],
        [
            "The same, head direction shifted in time",
            dg(DS["shift"]["median"]),
            dg(DS["m_shift"]["median"]),
        ],
        ["The ROIs of another mouse", dg(DS["other"]["median"]), "–"],
        [
            "The most frequent heading, for every frame",
            dg(DS["occupancy"]["median"]),
            dg(DS["m_occupancy"]["median"]),
        ],
        ["The position of the head alone", dg(DS["prior"]["median"]), dg(DS["m_prior"]["median"])],
        [
            "Position and activity together",
            dg(DS["with_prior"]["median"]),
            dg(DS["m_with_prior"]["median"]),
        ],
    ],
    first=1,
)
dc_size_table = html_table(
    ["ROIs drawn at random", "Median error", "Recordings with that many"],
    [[str(r["rois"]), dg(r["error"]), str(r["n"])] for r in DC["size"] if r["n"]]
    + [
        [
            "All (median " + str(round(DS["n_rois"]["median"])) + ")",
            dg(DS["error"]["median"]),
            str(DC["n_sessions"]),
        ]
    ],
    first=1,
)
dc_light_table = html_table(
    [
        "Decoder fitted with the lights",
        "Tested with the lights",
        "All frames",
        "Frames in which the mouse moves",
    ],
    [
        ["on", "on", dg(DS["LL_within"]["median"]), dg(DS["m_LL"]["median"])],
        ["off", "off", dg(DS["DD_within"]["median"]), dg(DS["m_DD"]["median"])],
        [
            "on",
            "off",
            dg(DS["LD_within"]["median"]),
            dg(DS["m_LD"]["median"]),
        ],
        [
            "off",
            "on",
            dg(DS["DL_within"]["median"]),
            dg(DS["m_DL"]["median"]),
        ],
    ],
    first=2,
)
DC_ROWS = (
    ("share_still", "Share of the time the mouse is still", "pc"),
    ("error", "Error, all frames", "deg"),
    ("m_error", "Error, frames in which the mouse moves", "deg"),
    ("m_size18_gain", "Better than shifted with 18 ROIs, moving frames", "deg"),
    ("m_size40_gain", "Better than shifted with 40 ROIs, moving frames", "deg"),
    ("m_adds", "What the activity adds to position, moving frames", "deg"),
    ("m_dark_minus_light", "Dark minus light, moving frames", "deg"),
    (
        "m_cross_dark",
        "Cost of a decoder fitted in the light, tested in the dark, moving frames",
        "deg",
    ),
    (
        "m_cross_light",
        "Cost of a decoder fitted in the dark, tested in the light, moving frames",
        "deg",
    ),
    ("late_minus_early_dark", "Growth of the error through a dark minute", "deg"),
    (
        "coherence_dark_minus_light",
        "Offset specific to a light cycle, dark minus lit cycles",
        "num",
    ),
    ("top_share_10", "Share of the contribution in the top tenth of the ROIs", "pc"),
    ("drop10_top_minus_random", "Cost of removing the top tenth over a tenth at random", "deg"),
    ("maze_cost", "Cost of decoding in the other part of the maze", "deg"),
)


def dc_val(v, kind):
    return pc(v) if kind == "pc" else dg(v, 1) if kind == "deg" else n1(v, 2).replace("-", "−")


dc_type_table = html_table(
    [
        "Measure, one value per recording",
        "Penk+",
        "Penk⁻CamKII+",
        "p over recordings",
        "p, cell types shuffled over mice",
        "p per mouse",
    ],
    [
        [
            name,
            dc_val(DCT[k]["penk"], kind),
            dc_val(DCT[k]["nonpenk"], kind),
            n1(DCT[k]["p_boot"], 3),
            n1(DCT[k]["p_shuffle"], 3),
            n1(DCT[k]["p_mouse"], 3),
        ]
        for k, name, kind in DC_ROWS
    ],
    first=1,
)
decoding_section = f"""<section id="decoding"><h2>Head direction decoded from the population: above chance but weak, tied to place, and alike in light and dark</h2>
<p>The tests above take one ROI at a time. Here head direction is decoded from all ROIs of a recording at once: counted cell bodies, counted dendrites and the rejected ROIs with cell-like calcium events, {DS["n_rois"]["min"]:.0f} to {DS["n_rois"]["max"]:.0f} per recording (median {DS["n_rois"]["median"]:.0f}). A Bayesian decoder takes the tuning curve of each ROI to head direction as the mean of a Poisson likelihood, treats the ROIs as independent given head direction, and reads the head direction at the peak of the posterior. It is fitted to three quarters of a recording, in blocks of two light cycles, and applied to the remaining quarter, for each quarter in turn. Its input is the spike rate summed over about one second. The measure is the median absolute error between the decoded and the actual head direction over the held-out frames; a decoder without information gives 90° when all directions are equally frequent. This is exploratory: {DC["n_sessions"]} recordings of {DC["n_mice"]} mice, not repeated on other data.</p>
<div class="grid"><div class="card w7"><h3>How well is head direction decoded?</h3><p class="cap">Median over the recordings of the median absolute error on held-out frames. The position of the head is the quarter of the maze square it is in.</p><div style="overflow-x:auto">{dc_ref_table}</div></div>
<div class="card w5"><h3>More ROIs decode better</h3><p class="cap">Mean over 20 random draws of that many ROIs in each recording, then the median over the recordings.</p><div style="overflow-x:auto">{dc_size_table}</div></div></div>
<p>The population decodes head direction {dg(DT["gain"]["mean"], 1)} better than with the heading shifted in time ({dg_iv(DT["gain"])}; {of(DT["gain"])} recordings) and {dg(DT["other_minus_error"]["mean"], 1)} better than the ROIs of another mouse ({dg_iv(DT["other_minus_error"])}). In single recordings the error is below the shifted values at p ≤ 0.05 in {DC["counts"]["shift"]} of {DC["n_sessions"]} and below both references in {DC["counts"]["both"]}. A ridge regression onto the cosine and sine of head direction gives {dg(DS["linear"]["median"])} against {dg(DS["linear_shift"]["median"])} shifted.</p>
<p>Part of this is not head direction. A mouse at rest faces one way, and activity is lower at rest, so the level of activity alone points to the resting direction. In {DC["rest"]["n"]} recordings, all of Penk+ mice that were still for {pc(DC["rest"]["still"][0])} to {pc(DC["rest"]["still"][1])} of the time, the most frequent heading given to every frame has an error of {dg(DC["rest"]["occupancy"][0])} to {dg(DC["rest"]["occupancy"][1])}, as low as that of the decoder ({dg(DC["rest"]["error"][0])} to {dg(DC["rest"]["error"][1])}). With the decoders fitted and tested only on the frames in which the mouse moves, the error is {dg(DS["m_error"]["median"])} against {dg(DS["m_shift"]["median"])} shifted: {dg(DT["m_gain"]["mean"], 1)} better ({dg_iv(DT["m_gain"])}; {of(DT["m_gain"])} recordings; p ≤ 0.05 in {DC["counts"]["moving_shift"]}).</p>
<p>Where the head is says far more about head direction than the activity does. The quarter of the maze square alone gives {dg(DS["prior"]["median"])}, because corridors one square wide leave the mouse few ways to face. With the activity added to it, the weight of the activity chosen within the training data, the error falls by {dg(DT["adds"]["mean"], 1)} ({dg_iv(DT["adds"])}; {of(DT["adds"])} recordings), and by {dg(DT["m_adds"]["mean"], 1)} on the frames in which the mouse moves ({dg_iv(DT["m_adds"])}), which is {dg(DT["m_adds_minus_shift"]["mean"], 1)} more than with the heading shifted ({of(DT["m_adds_minus_shift"])}). A decoder fitted in the west or the east part of the maze has an error of {dg(DS["maze_within"]["median"])} in the same part and {dg(DS["maze_across"]["median"])} in the other (cost {dg(DT["maze_cost"]["mean"], 1)}, {dg_iv(DT["maze_cost"])}; {of(DT["maze_cost"])} recordings), which is what a decoder without information gives. The head direction that can be read from the population is therefore tied to place; it is not a compass signal that holds across the maze.</p>
<p>Ten control ROIs, rejected by the classifier and without cell-like calcium events, decode as well as ten of the ROIs used (difference {dg(DT["control_minus_cells_10"]["mean"], 1)}, {dg_iv(DT["control_minus_cells_10"])}), so the signal is not shown to be specific to cells. The error of ten cell bodies is {dg(-DT["soma_minus_dendrite_10"]["mean"], 1)} lower than that of ten dendrites ({dg_iv({"lo": -DT["soma_minus_dendrite_10"]["hi"], "hi": -DT["soma_minus_dendrite_10"]["lo"]})}) and {dg(-DT["soma_minus_cell_like_10"]["mean"], 1)} lower than that of ten cell-like ROIs ({dg_iv({"lo": -DT["soma_minus_cell_like_10"]["hi"], "hi": -DT["soma_minus_cell_like_10"]["lo"]})}); neither difference is shown. The error falls with the length of the window over which the activity is summed, from {dg(DC["window"][0]["error"])} at {DC["window"][0]["seconds"]:.1f} s to {dg(DC["window"][-1]["error"])} at {DC["window"][-1]["seconds"]:.0f} s. Removing the tenth of the ROIs that contribute most to the decoding costs {dg(DT["drop10_top_minus_random"]["mean"], 1)} more than removing a tenth at random ({dg_iv(DT["drop10_top_minus_random"])}); that tenth holds {pc(DS["top_share_10"]["median"])} of the summed contribution, so the information is spread over many ROIs.</p>
<h3 style="margin-top:18px">Light against dark</h3>
<p>Decoders were fitted on the frames of one light condition, with the same number of training frames, and tested on the held-out frames of both. Before that, each ROI was scaled to the same mean in the two conditions, so that the rise of the fluorescence with the room lights is not part of the comparison. A decoder fitted and tested in the dark is as accurate as one fitted and tested in the light (difference {dg(DT["dark_minus_light_within"]["mean"], 1)}, {dg_iv(DT["dark_minus_light_within"])}). A decoder fitted in the light and tested in the dark is {dg(DT["cross_dark_within"]["mean"], 1)} worse than one fitted in the dark ({dg_iv(DT["cross_dark_within"])}; on the frames in which the mouse moves {dg(DT["m_cross_dark"]["mean"], 1)}, {dg_iv(DT["m_cross_dark"])}). The reverse costs {dg(DT["cross_light_within"]["mean"], 1)} ({dg_iv(DT["cross_light_within"])}; moving frames {dg(DT["m_cross_light"]["mean"], 1)}, {dg_iv(DT["m_cross_light"])}). Of the four comparisons only this last one shows a cost ({of(DT["m_cross_light"])} recordings, p = {n1(DT["m_cross_light"]["p_boot"], 3)}), and it is small against an error near 80°. The tuning that the decoder uses is therefore largely the same with and without vision.</p>
<p>If the represented direction drifted without vision, the error of a decoder fitted in the light would grow through each dark minute and fall when the lights return. The error is {dg(DT["late_minus_early_dark"]["mean"], 1)} larger 40 to 60 s after the lights go off than in the first 20 s ({dg_iv(DT["late_minus_early_dark"])}), and {dg(DT["late_minus_early_light"]["mean"], 1)} larger at the same times after they go on ({dg_iv(DT["late_minus_early_light"])}); the difference between dark and light is {dg(DT["late_minus_early_dark_minus_light"]["mean"], 1)} ({dg_iv(DT["late_minus_early_dark_minus_light"])}). A rotation of the whole representation during a dark minute would give the error an offset specific to that minute. Such an offset is as large in lit cycles as in dark ones (difference {n1(DT["coherence_dark_minus_light"]["mean"], 2)}, {iv(DT["coherence_dark_minus_light"]["lo"], DT["coherence_dark_minus_light"]["hi"], 2)}), so it follows what the mouse does within a cycle. No drift in darkness is shown. With errors near 80°, a drift of a few tens of degrees would not be seen, so this does not rule one out.</p>
<div class="grid"><div class="card w6"><h3>Decoders fitted in one light condition</h3><p class="cap">Median over the recordings of the median absolute error on held-out frames; the same number of training frames for each decoder.</p><div style="overflow-x:auto">{dc_light_table}</div></div></div>
<h3 style="margin-top:18px">The two cell types</h3>
<p>A recording holds one cell type, so the comparison is between recordings: {DC["sessions_by_type"]["penk"]} recordings of {DC["mice_by_type"]["penk"]} Penk+ mice and {DC["sessions_by_type"]["nonpenk"]} recordings of {DC["mice_by_type"]["nonpenk"]} Penk⁻CamKII+ mice, tested as in the <a href="#types">section on the cell types</a> with the recording in the place of the cell. Over all frames the error is lower in Penk+ recordings ({dg(DCT["error"]["penk"])} against {dg(DCT["error"]["nonpenk"])}; {pt(DCT["error"]["p_boot"])} over recordings, {n1(DCT["error"]["p_shuffle"], 3)} against shuffles of the cell types over mice, {n1(DCT["error"]["p_mouse"], 3)} per mouse), also with 18 ROIs drawn from each recording. This follows from immobility: the Penk+ mice were still for {pc(DCT["share_still"]["penk"])} of the time against {pc(DCT["share_still"]["nonpenk"])}, and the {DC["rest"]["n"]} recordings in which the resting direction is decoded are theirs. On the frames in which the mouse moves the error is {dg(DCT["m_error"]["penk"], 1)} against {dg(DCT["m_error"]["nonpenk"], 1)} (p = {n1(DCT["m_error"]["p_boot"], 2)}). Of {DC["celltype_tested"]} comparisons, the two that remain after correction are the all-frame error and its value with 18 ROIs. The cost of decoding in the other light condition, the growth of the error in darkness, the spread of the information over the ROIs and the cost of decoding in the other part of the maze do not differ after correction. The smallest uncorrected p value among these is {n1(min(DCT[k]["p_boot"] for k in DC_ALIKE), 2)}.</p>
<div class="grid"><div class="card w12"><h3>Penk+ against Penk⁻CamKII+ recordings</h3><p class="cap">Mean over the recordings of each cell type. “p over recordings”: the mice of each type and then their recordings resampled. The p values are not corrected for the {DC["celltype_tested"]} comparisons.</p><div style="overflow-x:auto">{dc_type_table}</div></div></div></section>

"""
model_section = f"""<section id="model"><h2>A model of each cell: behaviour predicts most cells, but only a few per cent of their activity</h2>
<p>The tuning tests above take one variable at a time. In a maze of corridors one square wide, where the mouse is, which way it faces, what walls it sees and how it turns are tied together, so a cell tuned to one of them passes the tests for the others. Here one model per cell body predicts its activity in every frame from all of them at once: turning speed, heading, place (to a quarter of a maze square), place by heading, the distance to the walls ahead, to either side and behind, speed and movement state, and the lights. A variable is credited only with what it adds when it comes last, after all the others. The model is fitted to three quarters of a recording, in blocks of two light cycles, and tested on the remaining quarter, for each quarter in turn.</p>
<p>Each cell is tested on its own held-out time. The gain of one model over another in log-likelihood is summed within each two-minute block of held-out time, about fifteen blocks per recording, and tested across the blocks with a one-sided signed-rank test. As a check, the model of every recording was also fitted to the cell bodies of another mouse, frame for frame; the two share only the schedule of the lights. Of those {EV["n_check"]} cells, {pc(min(en_check), 1)} to {pc(max(en_check), 1)} pass for the behaviour and for each group of behavioural regressors, where 5 % or fewer are expected, and {pc(EV["check"]["light"]["est"])} pass for the lights. A first version of the test, which shifted the activity against the behaviour, passed about 10 % of such cells and was replaced. This is exploratory: {EN["n_cells"]} cell bodies of {EN["n_mice"]} mice, one model per cell, not repeated on other data.</p>
<div class="grid"><div class="card w12"><h3>In how many cells does it improve the prediction on held-out time?</h3><p class="cap">Share of cell bodies at p &lt; 0.05 in the test over blocks of held-out time; 5 % or fewer pass when nothing is encoded. “All of them together” is the whole model against a slow drift alone; every other row is what that group of regressors adds when it comes last.</p><div style="overflow-x:auto">{en_pass_table}</div></div></div>
<p>The model predicts held-out activity in {pc(EV["passes"]["full"]["est"])} of cell bodies when calcium events are counted ({en_iv(EV["passes"]["full"])}) and in {pc(ES["passes"]["full"]["est"])} for the spike rate. Movement and the distance to the walls around the head add to the prediction in the most cells, heading in the fewest. The walls still count when the model knows the place to a quarter of a square and has a term for every square and heading, so they do not stand in for position within a square or for a heading preferred in one spot. The earlier wall test on this page set cell bodies against control ROIs. In a first version of this model that did the same, with one shift of the activity per ROI, the walls passed in {pc(EN["first_version_walls"]["events_soma"])} of cell bodies and {pc(EN["first_version_walls"]["events_control"])} of control ROIs for calcium events, and in {pc(EN["first_version_walls"]["spikes_soma"])} and {pc(EN["first_version_walls"]["spikes_control"])} for the spike rate.</p>
<p>Of the {bh["n"]} cell bodies that pass the binned head-direction test of this page, {pc(bh["tuned"]["heading"])} keep a contribution of heading in the model (against {pc(bh["rest"]["heading"])} of the others), and {pc(bh["tuned"]["conj"])} have one of place by heading. Of the {bp["n"]} that pass the binned place test, {pc(bp["tuned"]["place"])} keep a contribution of place and {pc(bp["tuned"]["conj"])} one of place by heading. The turning curve of the model points the same way as the left-against-right difference of a separate analysis of head turns in the cells that passed there.</p>
<div class="grid"><div class="card w12"><h3>How much of a cell’s activity is accounted for?</h3><p class="cap">Median over the {EV["peers"]["n"]} cell bodies that have at least three other cell bodies 30 pixels or more away. Left three columns: calcium events; right three: spike rate. Variance: 1 = perfect prediction, 0 = no better than the mean of the cell. “Other cells” is the activity of the other cell bodies of the recording in the same frame.</p><div style="overflow-x:auto">{en_var_table}</div></div></div>
<p>Little of it. For the median cell the behaviour accounts for {en_pc(EV["variance"]["0"]["est"])} of the variance of calcium events in single frames, {en_pc(EV["variance"]["5"]["est"])} when the activity is averaged over 5 s and {en_pc(EV["variance"]["30"]["est"])} over 30 s ({en_pc(ES["variance"]["5"]["est"])} and {en_pc(ES["variance"]["30"]["est"])} for the spike rate); in the best tenth of cells it is above {pc(EV["variance"]["30"]["top_tenth"])} over 30 s. The activity of the other cells of the recording adds {n1(100 * EV["peers"]["variance"]["5"]["gain"]["est"])} percentage points over 5 s ({span(EV["peers"]["variance"]["5"]["gain"]["lo"], EV["peers"]["variance"]["5"]["gain"]["hi"], 1, 100)}), and improves the prediction in {pc(EV["peers"]["passes"]["peer_unique"]["est"])} of cells ({pc(ES["peers"]["passes"]["peer_unique"]["est"])} for the spike rate). When the cell bodies of another mouse are predicted from the same recording, its cells add to the prediction in {pc(min(en_peer_check))} to {pc(max(en_peer_check))} of them; the two mice share only the schedule of the lights, so that much can come from the common rhythm of the lights and not from activity that cells share. On their own the other cells account for far less than the behaviour. Most of what a cell does is therefore neither tied to the behaviour that was measured nor shared with the cells around it. Activity shared between cells can also come from anything that changes the brightness of the whole image, so the share put down to other cells is an upper bound.</p>
<div class="grid"><div class="card w12"><h3>Does it need the lights?</h3><p class="cap">Calcium events. The first two columns: the model fitted and tested on the frames with the lights on alone, and on those with the lights off alone; share of cell bodies in which the variable adds to the prediction. Last column: share of cell bodies in which a second curve for the lit frames improves the model of all frames. Activity with the lights on is {n1(EV["activity_light_over_dark"], 2)} times that with them off, so a test in the light has more events to work with.</p><div style="overflow-x:auto">{en_light_table(EV)}</div><details><summary>The same for the spike rate</summary>{en_light_table(ES)}</details></div></div>
<p>No. Fitted and tested within the dark frames alone, movement, the walls around the head, turning and place by heading still improve the prediction, about as often as within the lit frames. Heading and place on their own pass in few cells in either condition when only half the frames are used (heading {pc(EV["light"]["heading"]["lit"]["est"])} with the lights on and {pc(EV["light"]["heading"]["dark"]["est"])} with them off; place {pc(EV["light"]["place"]["lit"]["est"])} and {pc(EV["light"]["place"]["dark"]["est"])}), so for them the comparison says little. For no variable does the gain per event differ between light and dark. A separate curve for the lit frames improves the prediction in {pc(min(EV["light"][v]["curve"]["est"] for v in EN_TESTED))} to {pc(max(EV["light"][v]["curve"]["est"] for v in EN_TESTED))} of cell bodies, and for the median cell it adds nothing: the curves change with the lights in a small minority. This last test has no check of its own.</p>
<div class="grid"><div class="card w12"><h3>Do the cells share their tuning shapes?</h3><p class="cap">Held-out gain over a slow drift alone, in bits per frame inside a calcium event or per estimated spike; median over cell bodies. The shared shapes are the patterns of coefficients that the cells of all recordings have most in common, found without the block that is then predicted; each cell is fitted again with one weight per shape.</p><div style="overflow-x:auto">{en_shape_table}</div></div></div>
<p>It takes about 8 to 12 shared shapes to predict as well as the separate model of each cell, and no number of them predicts better, so the cells gain nothing here from learning from each other. The first shape is mostly speed and movement ({pc(en_first["speed"])}) and the lights ({pc(en_first["light"])}); the next ones are walls and place by heading. The first five shapes hold {pc(EV["shapes"]["first_five"])} of the coefficients of all cells: the cells are diverse and do not fall into a few types.</p>
<p>The two cell types were compared on {len(ct_model)} measures of this model. Over cells, {sum(r["p_cell"] < 0.05 for r in ct_model)} differ at p &lt; 0.05, where about {round(0.05 * len(ct_model))} are expected by chance, and none remains after correction over all comparisons of the cell types. The model accounts for somewhat more in Penk+ cell bodies ({en_pc(ct_var5["penk"])} against {en_pc(ct_var5["nonpenk"])} of the variance over 5 s with the other cells in the model; p = {n1(ct_var5["p_cell"], 2)} over cells, {n1(ct_var5["p_shuffle"], 2)} against shuffles of the cell types over mice). The measures are in the <a href="#types">table of every comparison</a>.</p></section>

"""

# ---------------------------------------------------------------- soma and dendrite ROIs of one neuron
SDS = SD["summary"]
sd_cls, sd_held = SDS["shares"], SDS["shares_held_out"]
sd_of_soma, sd_of_dend = SDS["shares_of_soma_transients"], SDS["shares_of_dendrite_transients"]
sd_top = SDS["top_share_counts"]
sd_touch = sum(p["gap_px"] <= 2 for p in SD["pairs"])
sd_amp = SDS["somata"]["amp_sd_soma_only_minus_joint"]
SD_SETS = [
    ("dendrite_only_vs_joint", "Dendrite-only against joint transients of the dendrite", "pairs"),
    ("soma_only_vs_joint", "Soma-only against joint transients of the cell body", "cell bodies"),
    (
        "soma_only_vs_joint_size_held",
        "The same, labels shuffled within thirds of transient size",
        "cell bodies",
    ),
]
SD_VARS = (("hd", "head direction"), ("place", "place"))
sd_dist = {(k, v): SDS[k][v]["pooled_distance"] for k, _, _ in SD_SETS for v, _ in SD_VARS}
sd_rand = {
    (k, v): SDS[k][v]["distance_at_random_times"] for k, _, _ in SD_SETS for v, _ in SD_VARS
}
sd_al = SDS["dendrite_only_vs_joint"]["hd"]["tuned"]
if not (max(sd_top[5:7]) < sd_top[8] and sd_top[4] < sd_top[1]):
    raise SystemExit("Soma and dendrite: the shares no longer fall into two groups: revise it.")
if not sd_of_soma["ev_joint"]["hi"] < sd_of_dend["ev_joint"]["lo"]:
    raise SystemExit("Soma and dendrite: the coupling is no longer clearly asymmetric.")
if any(sd_dist["dendrite_only_vs_joint", v]["p"] < 0.05 for v, _ in SD_VARS):
    raise SystemExit("Soma and dendrite: dendrite-only transients now differ in tuning.")
if not (
    sd_dist["soma_only_vs_joint", "place"]["p"] < 0.05
    and sd_dist["soma_only_vs_joint", "hd"]["p"] > 0.05
    and sd_dist["soma_only_vs_joint_size_held", "place"]["p"] > 0.05
):
    raise SystemExit(
        "Soma and dendrite: the text on soma-only transients and place no longer holds."
    )
if not sd_amp["hi"] < 0:
    raise SystemExit("Soma and dendrite: soma-only transients are no longer the smaller ones.")
if not sd_al["alignment"]["est"] > sd_al["alignment_at_random_times"]["range_est"][1]:
    raise SystemExit(
        "Soma and dendrite: the alignment of dendrite-only transients no longer holds."
    )


def sd_share(r, k):
    """A share of transients with its interval as text."""
    return f"{pc(r[k]['est'], 1)} ({span(r[k]['lo'], r[k]['hi'], 1, 100, ' %')})"


sd_class_table = html_table(
    ["Transients", "Share", "Chosen in one half, counted in the other"],
    [
        (name, sd_share(sd_cls, k), sd_share(sd_held, k))
        for k, name in (
            ("ev_joint", "in cell body and dendrite"),
            ("ev_soma_sub", "in the cell body; the dendrite rises below threshold"),
            ("ev_dend_sub", "in the dendrite; the cell body rises below threshold"),
            ("ev_soma_only", "in the cell body only"),
            ("ev_dend_only", "in the dendrite only"),
        )
    ],
    first=1,
)
sd_tune_table = html_table(
    [
        "Comparison",
        "Variable",
        "ROIs",
        "Transients of the first class",
        "Distance",
        "Labels shuffled",
        "p",
        "Mice above their shuffles",
        "Detected at random times",
    ],
    [
        (
            name,
            label,
            f"{sd_dist[k, v]['n']} {what}, {sd_dist[k, v]['mice']} mice",
            sd_dist[k, v]["transients"],
            n1(sd_dist[k, v]["est"], 3),
            f"{n1(sd_dist[k, v]['null_mean'], 3)} ± {n1(sd_dist[k, v]['null_sd'], 3)}",
            n1(sd_dist[k, v]["p"], 3),
            f"{sd_dist[k, v]['mice_above_shuffles']} of {sd_dist[k, v]['mice']}",
            f"{sd_rand[k, v]['p_below_0.05']} of {sd_rand[k, v]['draws']}",
        )
        for k, name, what in SD_SETS
        for v, label in SD_VARS
    ],
)
dd, dr = sd_dist["dendrite_only_vs_joint", "hd"], sd_rand["dendrite_only_vs_joint", "hd"]
sp, sh_ = sd_dist["soma_only_vs_joint", "place"], sd_dist["soma_only_vs_joint", "hd"]
sps = sd_dist["soma_only_vs_joint_size_held", "place"]
spsr = sd_rand["soma_only_vs_joint_size_held", "place"]
sd_range = sd_al["alignment_at_random_times"]["range_est"]
somadend_section = f"""<section id="somadend"><h2>Dendrites that fire with a cell body of the same image share most of their transients with it; the cell body has many they lack {tag("expl")}</h2>
<p>Cell bodies and dendrites lie in one image plane, and which dendrite belongs to which cell body is not known. A dendrite ROI was given to a cell body of its recording when at least half of its calcium transients started within 0.3 s of one of that cell body, and more of them than in any of 1,000 surrogates in which every onset of the dendrite was moved within its own 5 s. This gave {SDS["putative_pairs"]} of {SDS["dendrites_tested"]} dendrite ROIs to {SDS["somas_paired"]} of {SDS["somas_tested"]} cell bodies, in {SDS["mice"]} of {len({r["animal"] for r in rec})} mice. The dendrites fall into two groups: {sum(sd_top[:3])} have less than 30 % of their transients paired with those of any cell body and {sum(sd_top[8:])} have 80 % or more. {SDS["chosen_in_both_halves"]} of the pairs meet the criteria in each half of the recording alone, and the sizes of the paired transients are rank-correlated (median ρ {n1(SDS["median"]["amp_rho"], 2)}). The pairs are putative: none has been followed in the z-stack, and in {sd_touch} the two outlines touch, where fluorescence of the cell body in the dendrite ROI is not excluded. The images and traces of every pair are on the <a href="../qc/qc-somadend.html">quality page</a>.</p>
<p>The coupling is asymmetric. Of the transients of a dendrite, {pc(sd_of_dend["ev_joint"]["est"])} have a detected transient in its cell body and another {pc(sd_of_dend["ev_dend_sub"]["est"])} a rise below the detection threshold; {pc(sd_of_dend["ev_dend_only"]["est"])} have neither. Of the transients of the cell body, {pc(sd_of_soma["ev_joint"]["est"])} have a detected transient in the dendrite, {pc(sd_of_soma["ev_soma_sub"]["est"])} a rise below threshold and {pc(sd_of_soma["ev_soma_only"]["est"])} neither. The somatic transients that are missing in the dendrite are the small ones ({n1(-sd_amp["est"], 0)} noise SDs smaller, {iv(-sd_amp["hi"], -sd_amp["lo"], 0)}), as when single action potentials or short bursts do not raise calcium in the dendrite (Francioni et al. 2019). The share of dendrite-only transients is that of dendrites chosen for having few, because a pair is found only if most of the transients of the dendrite coincide with those of the cell body; the share of soma-only transients is not constrained in this way.</p>
<p>Whether transients seen in one ROI alone have the tuning of the joint ones was tested by shuffling the two labels among the transients of each ROI. Dendrite-only transients are too few to tell: over {dd["n"]} pairs their head directions differ from those of the joint transients no more than with shuffled labels ({pt(dd["p"])}), but the test detects transients moved to random times in only {dr["p_below_0.05"]} of {dr["draws"]} repeats. In the {sd_al["distance"]["n"]} dendrites that are tuned to head direction and have such transients, the dendrite-only transients lie towards the preferred direction of the joint ones (alignment {n1(sd_al["alignment"]["est"], 2)}, against {span(sd_range[0], sd_range[1], 2)} at random times). Soma-only transients are spread over the maze differently from joint ones ({pt(sp["p"])}; {sp["mice_above_shuffles"]} of {sp["mice"]} mice), about as differently as transients at random times, and not differently over head direction ({pt(sh_["p"])}). This cannot be separated from their smaller size: with the labels shuffled within thirds of transient size the difference in place is not shown ({pt(sps["p"])}), in a test that detects little ({spsr["p_below_0.05"]} of {spsr["draws"]} repeats).</p>
<div class="grid"><div class="card w4"><h3>Dendrites by the share of their transients that start with those of one cell body</h3><p class="cap">Each dendrite ROI with 10 transients or more, against the cell body with which most of its transients are paired. Dashed: the share a pair needs.</p><div id="sd-hist"></div></div>
<div class="card w4"><h3>The pairs: how much each side shares</h3><p class="cap">One dot per pair. Below the dashed line the dendrite shares more of its transients than the cell body does.</p><span data-leg="types"></span><div id="sd-pairs"></div></div>
<div class="card w4"><h3>Classes of transients</h3><p class="cap">Share of all transients of the pairs, a joint transient counted once, with 95 % intervals over mice and pairs. Last column: pairs chosen in alternate light cycles and counted in the other cycles.</p>{sd_class_table}</div>
<div class="card w12"><h3>Tuning of the transients seen in one ROI alone</h3><p class="cap">Distance: total variation distance between the histograms of the two classes (12 sectors of head direction; squares of the maze), averaged over ROIs with the number of transients of the first class as weight; 0 = spread alike. Labels shuffled within each ROI and state of the lights, 2,000 times (mean ± SD); p two-sided. Last column: in how many of 20 repeats the test gives p &lt; 0.05 when the transients of the first class are moved to random times of the recording. Onsets while the mouse moves.</p>{sd_tune_table}</div></div></section>

"""

ABSTRACT = f"""Retrosplenial cortex is thought to combine visual landmarks with self-motion signals to track heading and place, but whether its cell types contribute differently is unclear. We compared neurons that express proenkephalin (Penk+) with CamKII+ neurons that do not (Penk⁻CamKII+).
In slices, Penk+ neurons were more excitable than unlabelled neighbours, firing up to {mx["med_pos"]:.0f} against {n1(mx["med_neg"])} spikes in one second from a lower threshold; dendritic shape did not clearly differ.
We then used head-mounted two-photon calcium imaging to record {sum(r["n_soma"] for r in rec)} cell bodies in dorsal retrosplenial cortex of {len({r["animal"] for r in rec})} mice exploring a maze while the room lights went on and off every minute.
The amount of movement differed between light and darkness for about 20 s after the lights came on, when the mice were still less and looked into side arms more often. Their choices at junctions were close to a random walk that avoids turning back; throughout the light they left the right side of the maze towards the centre more often than in the dark.
Activity was higher during movement than at rest and higher in light than in darkness in each of four measures of activity (estimated spike rate {n1(cms["est"])} and {n1(cls["est"])} times, calcium events {n1(RA["move"]["events"]["soma"]["est"])} and {n1(RA["light"]["events"]["soma"]["est"])} times). Control regions, which the classifier rejected and whose calcium events are not like those of cells, changed less in {count_of(ahead(RA, "move"))} (spike rate {n1(cmc["est"], 2)} and {n1(clc["est"], 2)} times) and as much when calcium events were counted.
{pc(eh["soma"])} of cell bodies were tuned to head direction and {pc(ep["soma"])} to place, against {pc(eh["control"])} and {pc(ep["control"])} of control regions; 5 % is expected by chance. Control regions have far fewer calcium events, and with the number of events made equal a difference could not be shown ({pc(thin_h["soma"]["est"])} against {pc(thin_h["control"]["est"])} for head direction, with only {thin_h["control"]["n_cells"]} control regions left). Apparent tuning to walls was also found in control regions, less often, and activity before a junction did not reveal the coming turn.
Compared on {CTS["rows"]} measures from every analysis, the two populations did not differ after correction for the number of comparisons. The rise in activity with light did not differ between the two populations over cells (p = {n1(ct_light["p_cell"], 2)}). With one value per mouse it tended to be larger in Penk⁻CamKII+ mice ({times_of(ct["soma"]["nonpenk"])} against {times_of(ct["soma"]["penk"])} times, {pt(ct["soma"]["p"])}), as it did in control regions and in the raw fluorescence around the cells, so this difference between the two groups of mice cannot be assigned to the neurons.
Tuning remained in complete darkness: with equal numbers of events, {pc(ld_h["dark"])} of cell bodies were tuned to head direction with the lights off and {pc(ld_h["light"])} with them on, and {pc(ld_p["dark"])} against {pc(ld_p["light"])} to place. No single cell passed for head direction in the dark after correction for the number of cells.
A change of the maps with the light was not shown: a place map from the other lighting condition predicted calcium events slightly less well, but not demonstrably so ({pt(wcp["p"])}; cell bodies alone, {pt(LD["square_soma"]["wc"]["p"])}), and maps made from separate halves of the recording were about as similar across lighting conditions as within one.
A model that predicted each cell from turning, heading, place, the walls around the head, movement and the lights at once improved the prediction of held-out activity in {pc(EV["passes"]["full"]["est"])} of cell bodies but accounted for only {en_pc(EV["variance"]["5"]["est"])} of the variance of their activity over 5 s; movement and the distance to the walls around the head contributed in the most cells, in darkness as in light.
Retrosplenial cortex thus appears to hold weak heading and place signals that do not need continuous vision, while vision raises its activity. The difference in excitability seen in slices had no clear counterpart in the maze."""
rows = [
    (
        "Cells are more active when the mouse moves",
        f"Cell bodies are {times(cms)} as active when the mouse moves as when it is still, measured as the estimated spike rate. Control ROIs rise {n1(cmc['est'], 2)} times, and cell bodies rise more than control ROIs in {pm[0]} of {pm[1]} mice. The rise is seen in each of the four activity signals (calcium events {n1(RA['move']['events']['soma']['est'])} times, deconvolved {n1(RA['move']['deconv']['soma']['est'])} times, dF/F0 higher by {n1(RA['move']['dff']['soma']['est'], 2)} of its standard deviation) and in {ms[1]} of {ms[2]} mice. When calcium events are counted, control ROIs rise as much as cell bodies ({n1(RA['move']['events']['control']['est'])} times).",
        "holds",
        "activity",
    ),
    (
        "Cells are more active with the lights on",
        f"Cell bodies are {times(cls, 2)} as active with the room lights on as in darkness (estimated spike rate), against {n1(clc['est'], 2)} times in control ROIs; cell bodies rise more in {pl[0]} of {pl[1]} mice. The effect is the same whether the mouse is still ({n1(CL['soma_rate_light_still']['est'], 2)} times) or moving ({n1(CL['soma_rate_light_move']['est'], 2)} times), and it is seen in every signal (calcium events {n1(RA['light']['events']['soma']['est'], 2)} times, deconvolved {n1(RA['light']['deconv']['soma']['est'], 2)} times) and in {ls[1]} of {ls[2]} mice. When calcium events are counted, control ROIs rise as much as cell bodies ({n1(RA['light']['events']['control']['est'], 2)} times).",
        "holds",
        "activity",
    ),
    (
        "Some cells are tuned to head direction and to place, weakly",
        f"When calcium events are tested, {pc(eh['soma'])} of cell bodies are tuned to head direction and {pc(ep['soma'])} to place, where 5 % is expected by chance. Control ROIs pass in {pc(eh['control'])} and {pc(ep['control'])}, and cell bodies are ahead in {eh['higher']} and {ep['higher']} of {len(eh['units'])} mice. The tuning is weak. Most control ROIs have fewer than 10 events, and when 15 events are drawn from each ROI, {pc(thin_h['soma']['est'])} of cell bodies and {pc(thin_h['control']['est'])} of the {thin_h['control']['n_cells']} control ROIs that have that many pass for head direction ({pc(thin_p['soma']['est'])} and {pc(thin_p['control']['est'])} for place). At equal numbers of events a difference from the control is therefore not shown.",
        "weak",
        "tuning",
    ),
    (
        "Tuning remains in complete darkness",
        f"With equal numbers of events in the two conditions (median {ld_h['events']:.0f}), {pc(ld_h['dark'])} of cell bodies are tuned to head direction with the lights off against {pc(ld_h['light'])} with them on (difference {pts(ld_h)}), and {pc(ld_p['dark'])} against {pc(ld_p['light'])} to place. Tuning therefore does not vanish without vision. A change of the maps with the light is not shown. A place map from the other light predicts events less well by {bits(wcp)}, an interval that includes no difference, as it does with cell bodies alone ({pt(LD['square_soma']['wc']['p'])}) and for head direction ({pt(wch['p'])}), and maps from separate halves of the recording are about as similar across light conditions as within one (rank correlation lower by {n1(map_sq['est'], 3)}, {iv(map_sq['lo'], map_sq['hi'], 3)}, for place).",
        "dark",
        "tuning",
    ),
    (
        "Behaviour predicts most cells, but only a few per cent of their activity",
        f"A model that predicts the activity of a cell from turning, heading, place, the walls around the head, movement and the lights at once was fitted to three quarters of each recording and tested on the rest. It improves the prediction in {pc(EV['passes']['full']['est'])} of cell bodies when calcium events are counted ({iv(EV['passes']['full']['lo'], EV['passes']['full']['hi'], 0, 100, ' %')}; {EV['passes']['full']['units_above']:.0f} of {EV['passes']['full']['n_units']:.0f} mice). For the median cell it accounts for {en_pc(EV['variance']['5']['est'])} of the variance of the activity averaged over 5 s and {en_pc(EV['variance']['30']['est'])} over 30 s. The activity of the other cells of the recording adds {n1(100 * EV['peers']['variance']['5']['gain']['est'])} percentage points. Each cell is tested on its own held-out time, block by block; with the activity of another mouse in its place, {pc(min(en_check), 1)} to {pc(max(en_check), 1)} of cells pass for the behaviour and its parts, where 5 % or fewer are expected.",
        "expl",
        "model",
    ),
    (
        "In that model movement and the walls around the head count most, in the dark as in the light",
        f"With everything else in the model, movement still improves the prediction in {pc(EV['passes']['speed']['est'])} of cell bodies, the distance to the walls around the head in {pc(EV['passes']['walls']['est'])}, place by heading in {pc(EV['passes']['conj']['est'])}, the lights in {pc(EV['passes']['light']['est'])}, turning speed in {pc(EV['passes']['turn']['est'])}, place in {pc(EV['passes']['place']['est'])} and heading in {pc(EV['passes']['heading']['est'])}. Within the dark frames alone, movement ({pc(EV['light']['speed']['dark']['est'])}), the walls ({pc(EV['light']['walls']['dark']['est'])}), turning ({pc(EV['light']['turn']['dark']['est'])}) and place by heading ({pc(EV['light']['conj']['dark']['est'])}) still count, and for no variable is the gain per event smaller in the dark. Of the {bh['n']} cell bodies that pass the binned head-direction test, {pc(bh['tuned']['heading'])} keep a contribution of heading in the model.",
        "expl",
        "model",
    ),
    (
        "Dendrites that fire with a cell body share most of their transients with it",
        f"{SDS['putative_pairs']} of {SDS['dendrites_tested']} dendrite ROIs start at least half of their calcium transients together with one cell body of the same image ({SDS['somas_paired']} cell bodies, {SDS['mice']} mice). Of the transients of such a dendrite {pc(sd_of_dend['ev_joint']['est'])} are also detected in the cell body; of those of the cell body {pc(sd_of_soma['ev_joint']['est'])} are detected in the dendrite, and the ones that are missing are its small ones. Transients in the dendrite alone are rare ({pc(sd_cls['ev_dend_only']['est'], 1)} of all) and too few to say whether their tuning differs. The pairs rest on the timing of the transients; none has been confirmed anatomically.",
        "expl",
        "somadend",
    ),
    (
        "Head direction can be decoded from the population only weakly, and what is decoded is tied to place",
        f"From all ROIs of a recording at once, head direction is decoded with a median error of {dg(DS['error']['median'])}, against {dg(DS['shift']['median'])} with the heading shifted in time ({dg(DT['gain']['mean'], 1)} better, {dg_iv(DT['gain'])}; {of(DT['gain'])} recordings); on the frames in which the mouse moves, {dg(DS['m_error']['median'])} against {dg(DS['m_shift']['median'])}. The quarter of the maze square the head is in gives {dg(DS['prior']['median'])} on its own, and the activity adds {dg(DT['adds']['mean'], 1)} to it. A decoder fitted in one part of the maze gives {dg(DS['maze_across']['median'])} in the other. Decoding is as accurate in the dark as in the light (difference {dg(DT['dark_minus_light_within']['mean'], 1)}, {dg_iv(DT['dark_minus_light_within'])}), a decoder fitted in one light condition is at most {dg(max(DC_CROSS), 1)} worse in the other, and a larger growth of the error in darkness than in the light is not shown. The two cell types do not differ once the frames at rest are left out ({dg(DCT['m_error']['penk'], 1)} against {dg(DCT['m_error']['nonpenk'], 1)}, p = {n1(DCT['m_error']['p_boot'], 2)}).",
        "expl",
        "decoding",
    ),
    (
        "Activity does not give away the next turn",
        f"In the half second before a junction, {pc(arm['approach']['share'])} of cells differ by the arm the mouse is about to take ({iv(arm['approach']['test']['lo'], arm['approach']['test']['hi'], 0, 100, ' %')}; 5 % expected by chance, {pt(arm['approach']['test']['p'])}). After it has left the junction, {pc(arm['after']['share'])} do ({iv(arm['after']['test']['lo'], arm['after']['test']['hi'], 0, 100, ' %')}).",
        "none",
        "walls",
    ),
    (
        "Penk+ and Penk⁻CamKII+ cells look alike in the maze",
        f"The two cell types were compared on {CTS['rows']} measures from every analysis: the calcium signal, properties of the activity that need no behaviour, activity with movement and light, tuning, walls, junctions, turning, the model of each cell and the behaviour of the mice. Over cells, with the mice and then the cells resampled, {CTS['cell_below_05']} of {CTS['shuffle_tested']} differ at p < 0.05, where about {round(0.05 * CTS['shuffle_tested'])} are expected by chance, and none remains after correction for the number of comparisons. This test was checked by giving the cell types to the mice in every other way: it then gives p < 0.05 in {pc(CTS['false_positive_mean'], 1)} of cases, so it does not overstate differences with {an('nonpenk')} Penk⁻CamKII+ mice. The smallest p values are for measures that are higher in Penk+ cell bodies: their brightness against the surround ({n1(ct_bright['penk'], 2)} against {n1(ct_bright['nonpenk'], 2)} times, p = {n1(ct_bright['p_cell'], 3)}), which is a property of the labelling; the irregularity of the intervals between calcium events (coefficient of variation {n1(ct_cv['penk'], 2)} against {n1(ct_cv['nonpenk'], 2)}, p = {n1(ct_cv['p_cell'], 3)}); and the rise in calcium events with movement ({n1(ct_move_e['ratio_penk'], 1)} against {n1(ct_move_e['ratio_nonpenk'], 1)} times, p = {n1(ct_move_e['p_cell'], 3)}). With {an('nonpenk')} Penk⁻CamKII+ against {an('penk')} Penk+ mice, modest differences would be missed.",
        "none",
        "types",
    ),
    (
        "The rise in activity with light does not differ between the cell types over cells; per mouse it tends to be larger in Penk⁻CamKII+ mice, in the cells and around them",
        f"Over cells, light raises the spike rate {n1(ct_light['ratio_nonpenk'], 2)} times in Penk⁻CamKII+ and {n1(ct_light['ratio_penk'], 2)} times in Penk+ cell bodies (p = {n1(ct_light['p_cell'], 2)}). With one value per mouse the rise is {times_of(ct['soma']['nonpenk'])} against {times_of(ct['soma']['penk'])} times ({pt(ct['soma']['p'])}), and the same tendency is found in control ROIs ({pt(ct['control']['p'])}) and in the raw fluorescence of the neuropil around the cells ({pc(npil['nonpenk'], 1)} against {pc(npil['penk'], 1)} brighter with the lights on, {pt(npil['p'])}). Where the two groups differ, it is therefore a difference between the groups of mice and is not shown to be one between the neurons. Until 31 December 2026 this page compared the mice within fibre type, which gave p = 0.007 for the spike rate; the fibre type of a recording is no longer used when the cell types are compared.",
        "mice",
        "types",
    ),
    (
        "Wall tuning is not specific to cells",
        f"{pc(ww['bearing', 'L1']['soma'])} of cell bodies follow the direction of the nearest wall, and so do {pc(ww['bearing', 'L1']['control'])} of control ROIs; for the distance to the wall ahead it is {pc(ww['ahead', 'L1']['soma'])} against {pc(ww['ahead', 'L1']['control'])}.",
        "field",
        "walls",
    ),
    # The finding "In the dark, mice peek less into side arms but keep moving" stood here until
    # 1 January 2027. The analysis of behaviour with the lights on and off (darkness/) found the
    # difference in peeks confined to about 20 s after the lights come on, and that the comparison
    # it rested on counts the first, dark minute of each recording. Its own finding takes the
    # place of this one; it comes with the findings of the six analyses.
    (
        "Mice slow down as a recording goes on",
        f"Moves between squares fall from {n1(T['moves_per_min']['median_first'])} to {n1(T['moves_per_min']['median_second'])} per minute between the first and last third, and more junction passes include a pause ({pc(T['pass_paused_share']['median_first'])} to {pc(T['pass_paused_share']['median_second'])}).",
        "holds",
        "behaviour",
    ),
    (
        "Both groups were injected in the same area",
        f"Every measurable site is in dorsal retrosplenial cortex, with no clear difference from front to back ({pt(ig['expr_center_ap_mm']['p_mannwhitney'])}).",
        "holds",
        "injections",
    ),
    (
        "In slices, Penk+ cells fire more and faster than their neighbours",
        f"In the one mouse with both types, {est['rev_maxsp']['med_w_pos']:.0f} against {n1(est['rev_maxsp']['med_w_neg'])} spikes at most in a one-second step ({pt(est['rev_maxsp']['p_within'])}), and a lower spike threshold.",
        "maybe",
        "ephys",
    ),
    (
        "No difference in shape between Penk+ cells and their neighbours",
        f"{len(M['cells'])} reconstructed cells; the smallest corrected p is {min(r['q_all'] for r in mr + M['legacy'] if r['q_all'] is not None):.2f}. The scans cut the dendrites short, so a difference is not ruled out.",
        "none",
        "morphology",
    ),
]
# The order on the page, the category and the scores are in finding_scores.py.
rows += [tuple(f) for k in CHAR_KEYS for f in CHAR[k]["findings"]]
summ = findings_table(rows, tag, list(firm))
nav = [
    ("summary", "Executive summary"),
    ("data", "Data"),
    ("injections", "Injection sites"),
    ("behaviour", "Behaviour"),
    ("syllables", "Syllables"),
    *((CHAR[k]["id"], CHAR[k]["nav"]) for k in CHAR_KEYS if k not in NEURAL),
    ("activity", "Movement and light"),
    ("tuning", "Head direction and place"),
    ("walls", "Walls and junctions"),
    ("model", "Model of each cell"),
    ("decoding", "Population decoding"),
    *((CHAR[k]["id"], CHAR[k]["nav"]) for k in NEURAL),
    ("somadend", "Soma and dendrite"),
    ("types", "Penk+ against the rest"),
    ("checks", "Checks"),
    ("ephys", "Slice recordings"),
    ("morphology", "Cell shape"),
    ("limits", "Limits and methods"),
]


def card(w, title, cap, body):
    return (
        f'<div class="card w{w}"><h3>{title}</h3>'
        + (f'<p class="cap">{cap}</p>' if cap else "")
        + body
        + "</div>"
    )


def tbl(i, t="Table of all values"):
    return f'<details><summary>{t}</summary><div class="scroll" id="{i}"></div></details>'


lo, hi = rng("moves_per_min")
el = rng("least_recent_share")
minutes = sum(r["minutes"] for r in rec)
syd = float(np.median([s["median_s"] for s in S["sessions"]]))
syq = min(s["q"] for s in S["syll"])
top18 = [s for s in S["syll"] if s["use"] > 1]
char_behaviour = "".join(CHAR[k]["html"] + "\n" for k in CHAR_KEYS if k not in NEURAL)
char_neural = "".join(CHAR[k]["html"] + "\n" for k in NEURAL)
char_limits = "".join(li + "\n" for k in CHAR_KEYS for li in CHAR[k]["limits"])
secs = f"""
<section id="summary"><p class="eyebrow">Executive summary</p><h1>{TITLE}</h1>
<div class="card abstract"><h2>Abstract</h2><p>{ABSTRACT}</p></div>
<h2 style="margin-top:22px">Key findings</h2>
<p class="cap">Click a column heading to sort by it, and again to reverse the order. Click a finding to see its charts; point at a score, or tap it, for its reason.</p>
<div class="card w12">{summ}</div>
<p class="cap" style="margin-top:12px"><b>Order:</b> what the cells are, what the mice do, activity, tuning, junctions, structure of the activity, and last the comparison of the two cell types. <b>Category:</b> “behaviour” = the mice alone; “neural” = activity alone, or with the lights; “both” = activity together with behaviour; “misc” = injection sites, slice recordings and cell shape. <b>Confidence</b> (0 to 10): how sure it is that the finding, as its title states it, is right and would be found again in new recordings. <b>Interest</b> (0 to 10): how much it would tell about retrosplenial cortex or the two cell types if it is right, whatever the confidence. Both scores are judgements given by Claude on 2 January 2027, not statistics.</p>
<p class="cap"><b>How firm:</b> “Holds” = seen in nearly every mouse. “Likely, needs more mice” = the data point that way but rest on few animals or a p value near 0.05. “No difference found” = tested, with little power to see a modest effect. “Not specific to cells” = control ROIs show most of it. “Exploratory” = analysed once, on these recordings, with the question and the settings chosen on the same data; not repeated on held-out or new recordings. Where a label says more than this, the sentence beside it gives the reason.</p>{ct_summary_text}</section>

<section id="data"><h2>What the data are</h2>
<p class="lead">The maze results were computed on 28 December 2026 from the current files (retrained DeepLabCut model, corrected processing); the tests over cells were added on 30 December from the same files. On 2 January 2027 every analysis of activity was computed again with one ROI per cell. The slice results and injection sites are those of the review of 25 and 26 December.</p>
<div class="tiles"><div class="tile"><b>{len({r["animal"] for r in rec})}</b><span>mice ({an("penk")} Penk+, {an("nonpenk")} Penk⁻CamKII+)</span></div><div class="tile"><b>{len(rec)}</b><span>recordings used, of 26</span></div><div class="tile"><b>{sum(r["n_soma"] for r in rec)}</b><span>cell bodies ({ns("penk")} Penk+, {ns("nonpenk")} Penk⁻CamKII+)</span></div><div class="tile"><b>{sum(r["n_dend"] for r in rec)}</b><span>dendrites, none taken for part of a counted cell body</span></div><div class="tile"><b>{minutes / 60:.0f} h</b><span>of usable imaging</span></div><div class="tile"><b>{len(P["cells"])} and {len(M["cells"])}</b><span>cells recorded and reconstructed in slices (6 mice)</span></div></div>
<p>Where a cell is its own control (lights on against off, moving against still, a map from the same against the other light, activity against what the movement gives, a share of cells against chance), the result is given over cells, with a 95 % interval and a p value from a bootstrap that draws mice and then cells within each mouse. Cells of one mouse therefore do not count as independent. The number of mice that show the effect is given beside it.</p>
<p>The two cell types are compared over cells, with a hierarchical bootstrap that resamples the mice of each type and then the cells of each drawn mouse. Because cell type is fixed per mouse, each such comparison is also tested against every other way of giving the cell types to the mice, and with one value per mouse (<a href="#types">section on the cell types</a>). The fibre type of a recording is not used in these comparisons. Comparisons between cell bodies and control ROIs, and of behaviour, compare mice: each mouse gives one value. One mouse (1117646) was recorded with both fibre types and counts once for each in those comparisons and in their charts, so there are {len(B["across"]["units"])} data points from {len({r["animal"] for r in rec})} mice, called “mice” in the charts; the bootstrap takes it as one mouse. Comparisons that need at least five cell bodies per mouse have {len(eh["units"])}.</p>
<p>Many results are shown beside a control. The classifier rejected {n_rejected:,} ROIs because they look like neither a cell body nor a dendrite. {n_cell_like + n_part} of them have calcium events like those of cells (clear against the noise, with the decay of a cell, five or more in the recording); they are probably cells or their processes and are left out of the control, as are the {n_no_event} without any event. The control is the remaining {n_control:,}: rejected ROIs with some calcium events that are not like those of cells. They share the image, its movement and the background signal with the cells.</p>
<p>Each cell counts once. A soma, its dendrites and its other processes can be separate ROIs, and a cell counted several times is not several independent samples. Of all ROIs that may be one cell one is kept: the cell body if it is in the image, otherwise one dendrite, otherwise one rejected ROI with cell-like events. Of {rs_before["soma"]} cell bodies {rs_stays["soma"]} are kept, of {rs_before["dendrite"]} dendrites {rs_stays["dendrite"]} and of {rs_before["rejected_cell_like"]} cell-like ROIs {rs_stays["rejected_cell_like"]}, {sum(rs_stays.values()):,} in all. Every analysis of activity uses this set, except <a href="#somadend">the one on the soma and dendrite ROIs of one neuron</a>.</p>
{tbl("rec-table", "Table of the recordings")}</section>

<section id="injections"><h2>Both groups were injected in dorsal retrosplenial cortex</h2>
<p>All measurable sites are in the dorsal part (RSPd), {ig["expr_center_ap_mm"]["n_penk"]:.0f} in Penk+ and {ig["expr_center_ap_mm"]["n_nonpenk"]:.0f} in Penk⁻CamKII+ mice. The two groups overlap from front to back. The Penk⁻CamKII+ sites lie about {1000 * (ig["expr_ml_from_midline_mm"]["median_nonpenk"] - ig["expr_ml_from_midline_mm"]["median_penk"]):.0f} µm further from the midline ({pt(ig["expr_ml_from_midline_mm"]["p_mannwhitney"])}), and their size does not clearly differ ({pt(ig["expr_equiv_diameter_um"]["p_mannwhitney"])}).</p>
<div class="grid"><div class="card w5"><h3>Seen from above</h3><p class="cap">Each outline is one mouse; the open circle is a mouse with weak expression where only the painted site is known. All sites are drawn on one side. Front of the brain at the top. Click a site to see its section.</p><span data-leg="types"></span><div id="inj-map" style="max-width:520px"></div></div>
<div class="card w7"><h3 id="inj-name"></h3><p class="cap" id="inj-txt"></p><div class="ctl" id="inj-ctl"></div><div id="inj-sec"></div><p class="cap" style="margin-top:8px">Section through the middle of the site, brain surface at the top, midline in the centre, right side of the brain on the left of the picture. White: border of RSPd. Colour: measured extent of the bright expression.</p></div></div>
<div class="grid" id="inj-dots" data-ap="{pt(ig["expr_center_ap_mm"]["p_mannwhitney"])}" data-ml="{pt(ig["expr_ml_from_midline_mm"]["p_mannwhitney"])}" data-diam="{pt(ig["expr_equiv_diameter_um"]["p_mannwhitney"])}"></div>
<div class="grid">{card(12, "In three dimensions", "All sites of a group together. In these pictures Penk⁻CamKII+ is drawn in red.", '<div class="imgs" id="inj-3d"></div>')}</div></section>

<section id="behaviour"><h2>Mice cover the whole maze and slow down with time; they are most active just after the lights come on</h2>
<p>A mouse makes about {bm("moves_per_min"):.0f} moves between squares per minute ({lo:.0f} to {hi:.0f}) and had entered all nine dead ends in {len(dead)} of {len(en)} recordings, after a median of {np.median(dead):.1f} minutes. At junctions it rarely turns back ({pc(bm("back_share"))}), goes left about as often as right from the stem ({pc(bm("left_share_from_stem"))} left), and does not favour the arm it visited longer ago ({pc(bm("least_recent_share"))}). Its choices are more regular than a random walk ({bm("choice_entropy_bits"):.2f} against 1.58 bits).</p>
<p>From lights on to lights off, the time in the right third of the maze rises from {pc(D["time_right"]["median_first"])} to {pc(D["time_right"]["median_second"])} ({dirn(D["time_right"])} mice, {pt(D["time_right"]["p"])}) and going straight on along the bar from {pc(D["straight_share_from_bar"]["median_first"])} to {pc(D["straight_share_from_bar"]["median_second"])} ({pt(D["straight_share_from_bar"]["p"])}). The first of these is not explained.</p>
<div class="grid"><div class="card w6"><h3>One recording</h3><p class="cap"><span style="white-space:nowrap">Time in each square: little <i id="beh-scale" style="display:inline-block;width:90px;height:9px;border-radius:2px;border:1px solid var(--line)"></i> much.</span> The orange line is the last 14 moves of the head.</p><div class="ctl" id="beh-ctl"></div><div id="beh-maze"></div><div class="ctl" id="beh-play" style="margin-top:8px"></div><p class="cap" id="beh-now"></p><div class="tiles" id="beh-info"></div></div>
<div class="card w6"><h3>What the mouse does, minute by minute</h3><p class="cap">Bar at the top: room lights. Faded: left out because the mouse was caught in the fibre or cable.</p><span data-leg="sp"></span><div id="beh-time"></div><h3 style="margin-top:18px">All recordings</h3><p class="cap">Share of the time still, moving on the spot, and travelling. A mouse spends a median of {pc(np.median([e["summary"]["states"]["all"]["travel"] for e in en]))} of the time travelling and {pc(np.median([e["summary"]["states"]["all"]["still"] for e in en]))} still.</p><div id="states-chart"></div></div>
<div class="card w6"><h3>All mice compared</h3><p class="cap" id="ba-text"></p><div class="ctl" id="ba-ctl"></div><span data-leg="types"></span><div id="ba-chart"></div></div>
<div class="card w6"><h3>All measures</h3><p class="cap">Medians over mice; Wilcoxon signed-rank test, not corrected for the number of measures. A peek is a short look into a square with the head, without the body following. A move is the head going from one square to the next.</p><div class="scroll" id="ba-table"></div></div></div></section>

<section id="syllables"><h2>Movement syllables {tag("expl")}</h2>
<p>keypoint-MoSeq splits the movement of the mouse into short repeated patterns without any labels. {len(top18)} syllables cover {sum(s["use"] for s in top18):.0f} % of the time. They mostly separate resting postures, turns to either side and running at different speeds. None is used differently with the lights on and off once corrected for the number of syllables (smallest corrected p {syq:.2f}).</p>
<p>The fit is not final: a syllable lasts a median of {syd:.2f} s, longer than the 0.3 to 0.5 s aimed for, so quick actions are probably merged. The syllables have not been checked against video.</p>
<div class="grid"><div class="card w7"><h3>How much each syllable is used</h3><p class="cap">Coloured by what the mouse mostly does during it. Syllables below 1 % are in the table.</p><span data-leg="sp"></span><div id="syl-use"></div></div><div class="card w5"><h3>Lights on against lights off</h3><p class="cap">One dot per syllable, median over {S["n_units"]} mice. On the dashed line: used equally.</p><div id="syl-ld"></div></div></div>{tbl("syl-table")}</section>

{char_behaviour}<section id="activity"><h2>Activity rises with movement and with light in every signal; control ROIs rise less in three of four</h2>
<p>{pc(st["up05"])} of cell bodies are more active when travelling than when still, and {pc(st["down05"])} are less active. When the lights go off, activity falls within a few seconds and stays low until they come back.</p>
<p>Control ROIs follow both, less strongly. Movement: {times(cms)} in cell bodies against {times(cmc, 1, False)} in control ROIs for the spike rate; per mouse, cell bodies are higher in {pm[0]} of {pm[1]} ({pt(pm[2])}). Light: {times(cls, 2)} against {times(clc, 2, False)}; higher in {pl[0]} of {pl[1]} ({pt(pl[2])}). The deconvolved signal and dF/F0 give the same order. Counted as time in calcium events there is no difference, for movement ({times(RA["move"]["events"]["soma"], 2)} against {times(RA["move"]["events"]["control"], 2, False)}) or for light ({times(clse, 2)} against {times(clce, 2, False)}; higher in {ple[0]} of {ple[1]}, {pt(ple[2])}). Two things limit this comparison. Control ROIs have few events, so their event ratios are uncertain. And where the signal is small, part of an estimated rate is noise that follows neither movement nor light, which pulls a ratio towards 1. So the changes are clearest in cell bodies, and how much smaller they are in control ROIs depends on the measure. Room light reaching the detector was checked on 20 December and explains about 5 % of the effect; it has not been measured separately for the two groups of mice.</p>
<div class="grid"><div class="card w4"><h3>By what the mouse is doing</h3><p class="cap">Each line is one mouse (median of its cells); black: median of the mice. 1 = the cell’s average over the recording.</p><div class="ctl" id="act-ctl"></div><span data-leg="types"></span><div id="act-state"></div><p class="cap" id="act-text"></p></div>
<div class="card w4"><h3>When the lights switch</h3><p class="cap">Median over mice. Move the pointer over the chart to read values.</p><div class="ctl" id="sw-ctl"></div><span data-leg="cc"></span><div id="sw-chart"></div></div>
<div class="card w4"><h3>Lights on against off, per mouse</h3><p class="cap">How many times as active with the lights on; dashed: no difference. Dots in colour: cell bodies by cell type.</p><div class="ctl" id="ld-ctl"></div><span data-leg="ctl"></span><div id="ld-ratio"></div></div></div></section>

<section id="tuning"><h2>A minority of cells is tuned to head direction or place; control ROIs less often, but they have few events</h2>
<p>With calcium events, {pc(eh["soma"])} of cell bodies are tuned to head direction and {pc(ep["soma"])} to place, against {pc(eh["control"])} and {pc(ep["control"])} of control ROIs (cell bodies higher in {eh["higher"]} and {ep["higher"]} of {len(eh["units"])} mice). Part of that gap is a matter of event numbers. The share of ROIs that pass rises with the number of events they have; a cell body has a median of {np.median([c["n_moving"] for c in C["cells"]]):.0f} events while the mouse moves, and {few[0]["n"]:,} of the {sum(b["n"] for b in few):,} control ROIs have fewer than 10. With 15 events drawn from each ROI that has that many, {shr(thin_h["soma"])} of cell bodies and {shr(thin_h["control"])} of the {thin_h["control"]["n_cells"]} control ROIs pass for head direction, and {shr(thin_p["soma"])} against {shr(thin_p["control"])} for place (differences: {pts(thin_h["soma_minus_control"])}; {pts(thin_p["soma_minus_control"])}). So at equal numbers of events a difference is not shown, on few control ROIs.</p>
<p>With the continuous signals more ROIs pass, in the control as well ({pc(RT["hd_all"]["spikes"]["control"]["est"])} for head direction with the spike rate and {pc(RT["hd_all"]["dff"]["control"]["est"])} with dF/F0, against {pc(RT["hd_all"]["events"]["control"]["est"])} with events). For place, cell bodies are ahead of the control per mouse in {count_of(ahead(RT, "place_all"))} ({pc(RT["place_all"]["spikes"]["soma"]["est"])} against {pc(RT["place_all"]["spikes"]["control"]["est"])} with the spike rate); for head direction in {count_of(ahead(RT, "hd_all"))}. The tuning is weak: {eh["bh"]} cells for head direction and {ep["bh"]} for place remain after correcting for the number of cells.</p>
<div class="grid"><div class="card w6"><h3>Share of tuned ROIs in each mouse</h3><p class="cap" id="tun-text"></p><div class="ctl" id="tun-ctl"></div><span data-leg="types"></span><div id="tun-chart"></div></div>
<div class="card w6"><h3>Light against dark with the same number of events</h3><p class="cap" id="ldm-text"></p><div class="ctl" id="ldm-ctl"></div><span data-leg="types"></span><div id="ldm-chart"></div><p class="cap">How well held-out events are predicted by a map made from other events, above what shuffled events give. Cell bodies and dendrites, travelling only.</p></div>
<div class="card w12"><h3>Look at single cells</h3><p class="cap">All {len(C["cells"])} cell bodies, best first. Arrow keys move through the list. Expect about {0.05 * len(C["cells"]):.0f} cells below p = 0.05 by chance alone.</p><div class="ctl" id="cb-ctl"></div><p class="cap" id="cb-n"></p><div class="cb"><div class="list" id="cb-list"></div><div id="cb-pane"></div></div></div></div>{tbl("tun-table")}</section>

<section id="walls"><h2>Wall tuning is widespread, also in control ROIs, and nothing predicts the next turn</h2>
<p>{pc(min(wall_s))} to {pc(max(wall_s))} of the cell bodies pass a test for following the walls around the head, and so do {pc(min(wall_c))} to {pc(max(wall_c))} of the control ROIs. The first analysis, on 23 December, had no such control. Cell bodies are ahead by about {100 * np.median([a - b for a, b in zip(wall_s, wall_c)]):.0f} percentage points, and only that part can be put down to the cells. The same test with another mouse’s behaviour gives about 5 %, so the test itself is sound: the signal really follows the maze, but much of it is also in ROIs whose activity is not like that of cells. Head direction and place behave the same way in this more sensitive test. The control here is {ww["bearing", "L1"]["n_control"]} ROIs, those of the control group among a random sample of the rejected ROIs.</p>
<div class="grid"><div class="card w7"><h3>What the ROIs follow</h3><p class="cap">Hover for the numbers and the comparison between mice.</p><div class="ctl" id="wall-ctl"></div><div id="wall-chart"></div></div>
<div class="card w5"><h3>Does the cell know where the mouse will go?</h3><p class="cap">Cells whose activity differs by the arm taken, for the same junction and the same way in. {arm["approach"]["n"]} cells; each dot is a mouse, the bar all cells together.</p><div id="arm-chart"></div></div>
<div class="card w7"><h3>Activity around moves</h3><p class="cap">Activity peaks as the head crosses into the next square. Below the chart it is compared, cell by cell, with what the movement state alone gives.</p><div class="ctl" id="pass-ctl"></div><div id="pass-chart"></div><p class="cap" id="pass-text"></p></div></div></section>

{model_section}{decoding_section}{char_neural}{somadend_section}<section id="types"><h2>In the maze, Penk+ and Penk⁻CamKII+ cells look alike; per mouse the rise in activity with light tends to be larger in Penk⁻CamKII+ mice, in the cells and around them</h2>
<p>Light raises the activity of both cell types. Over cells the rise does not differ: {n1(ct_light["ratio_nonpenk"], 2)} times in Penk⁻CamKII+ and {n1(ct_light["ratio_penk"], 2)} times in Penk+ cell bodies for the spike rate (p = {n1(ct_light["p_cell"], 2)}). With one value per mouse it tends to be larger in Penk⁻CamKII+ mice: {times_of(ct["soma"]["nonpenk"])} against {times_of(ct["soma"]["penk"])} times for the spike rate ({pt(ct["soma"]["p"])}), and likewise for dF/F0 ({pt(RC["dff"]["soma"]["p"])}) and the deconvolved signal ({pt(RC["deconv"]["soma"]["p"])}), but not for calcium events ({pt(RC["events"]["soma"]["p"])}). The chart below shows the earlier form of this measure, the median over the cells of a mouse ({pt(grp["light_idx"]["p"])}).</p>
<p>The same tendency is found in the control ROIs ({times_of(ct["control"]["nonpenk"])} against {times_of(ct["control"]["penk"])} times, {pt(ct["control"]["p"])}) and, before any processing, in the raw fluorescence of the neuropil around the cell bodies while the mouse is still: {pc(npil["nonpenk"], 1)} brighter with the lights on in Penk⁻CamKII+ mice against {pc(npil["penk"], 1)} in Penk+ mice ({pt(npil["p"])}). Where the two groups differ it is therefore a difference between the groups of mice, which also differ in the virus and in the months of recording, and it can be optical (room light reaching the detector) as well as neural. Until 31 December 2026 this page compared the mice within fibre type, which gave p = 0.007 for the spike rate; the fibre type of a recording is no longer used when the cell types are compared. Of the other measures, none differs after correction for the number of comparisons (below).</p>
<p>This does not show that the two groups are the same. There are {an("penk")} Penk+ and {an("nonpenk")} Penk⁻CamKII+ mice ({nu("penk")} and {nu("nonpenk")} with five or more cell bodies), so only large differences would show.</p>
<div class="grid"><div class="card w7"><h3>Size of the difference</h3><p class="cap">Cliff’s delta: 0 = same, 1 = every mouse of one group above every mouse of the other; one value per mouse. Blue: p below 0.05 before correction. Click a row to see the mice.</p><div id="grp-forest"></div></div><div class="card w5"><h3 id="grp-name"></h3><p class="cap" id="grp-p"></p><div id="grp-units"></div></div></div>{tbl("grp-table")}{ct_text}</section>

<section id="ephys"><h2>In slices, Penk+ cells fire more, start faster and have a lower threshold</h2>
<p>These are other mice, and the comparison is a different one: Penk+ cells against <b>unlabelled neighbours</b> (Penk−), not against the virus-labelled Penk⁻CamKII+ cells of the maze recordings.</p>
<p>Across all cells {sum(s["q_all"] < 0.05 for s in P["stats"])} of {len(P["stats"])} measures differ after correction. But five of the six mice gave only one type of cell, so this could be a difference between mice. The one mouse with both types (1117044, 3 against 6 cells) points the same way: more spikes, a shorter first interval ({est["rev_isi_first"]["med_w_pos"]:.0f} against {est["rev_isi_first"]["med_w_neg"]:.0f} ms), a lower threshold ({n1(est["rev_ap1_threshold"]["med_w_pos"])} against {n1(est["rev_ap1_threshold"]["med_w_neg"])} mV) and a more negative resting potential ({n1(est["rev_rmp"]["med_w_pos"])} against {n1(est["rev_rmp"]["med_w_neg"])} mV). Two or three more mice with both types would settle it.</p>
<div class="grid"><div class="card w6"><h3>Spikes against current</h3><p class="cap">Thin: single cells. Thick with dots: median. Thick without dots: the cell shown on the right. Click a line to change it.</p><div class="ctl" id="ep-ctl"></div><span data-leg="vt"></span><div id="fi-chart"></div></div>
<div class="card w6"><h3>One cell</h3><p class="cap">Strongest inhibition, twice the current of the first spike, and strongest firing. Right: its first spike (black) over those of all other cells.</p><div class="ctl" id="tr-ctl"></div><div class="grid" style="margin-top:0"><div id="tr-chart" style="grid-column:span 8"></div><div id="ap-chart" style="grid-column:span 4"></div></div></div>
<div class="card w8"><h3>By mouse</h3><p class="cap" id="ep-text"></p><div class="ctl" id="ep-mctl"></div><span data-leg="vt"></span><div id="ep-strip"></div><p class="cap">Last four digits of the mouse. Open: cell with a quality flag.</p></div>
<div class="card w4"><h3>Can the type be told from the firing?</h3><p class="cap">A score trained on the other five mice, applied to the mouse with both types. It separates them with an area under the curve of {hel["auc"]:.2f} ({pt(hel["p2"])}); without the flagged cells {hel["aucqc"]:.2f} ({pt(hel["pqc"])}).</p><div id="held-chart"></div></div></div>{tbl("ep-table")}</section>

<section id="morphology"><h2>No difference in cell shape found, but the reconstructions are cut short</h2>
<p>{sum(c["type"] == "penkpos" for c in M["cells"])} Penk+ cells and {sum(c["type"] == "penkneg" for c in M["cells"])} unlabelled neighbours. Total dendrite length depends on how deep the scan went ({min(c["z"] for c in M["cells"]):.0f} to {max(c["z"] for c in M["cells"]):.0f} µm), so the fair comparison is within 12 µm of the cell body, and there nothing differs.</p>
<div class="grid"><div class="card w5"><h3>All cells</h3><p class="cap">Each drawn to fill its box, so sizes cannot be compared here. Click one to see it to scale.</p><div class="trees" id="tree-list"></div></div><div class="card w7"><h3 id="tree-name"></h3><p class="cap" id="tree-txt"></p><div class="ctl" id="tree-ctl"></div><div id="tree-big"></div></div>
<div class="card w6"><h3>Branching with distance</h3><p class="cap">Dendrites crossed by circles around the cell body. Thick: median.</p><div class="ctl" id="sh-ctl"></div><span data-leg="vt"></span><div id="sholl"></div></div><div class="card w6"><h3>Measures</h3><p class="cap" id="mo-text"></p><div class="ctl" id="mo-ctl"></div><div id="mo-strip"></div></div></div>{tbl("mo-table")}</section>

<section id="checks"><h2>Checks: four signals, the control ROIs split in two, equal numbers of events</h2>
<p>Each main result was repeated with four measures of activity: the spike rate estimated by CASCADE, dF/F0, dF/F0 deconvolved with a non-negative first-order model, and calcium events. The control is the {n_control:,} rejected ROIs with calcium events that are not like those of cells (see <a href="#data">what the data are</a>).</p>
<p>What holds in every signal: in cell bodies, activity rises with movement and with light; a share of ROIs above chance is tuned to head direction and to place, with the lights on and off; activity does not give away the next turn. What depends on the signal is how far cell bodies exceed the control. For movement and for light they do in the spike rate, the deconvolved signal and dF/F0, and not in calcium events, of which the control ROIs have few.</p>
<div class="grid">
<div class="card w12"><h3>Every result in every signal</h3><p class="cap">Over ROIs, with 95 % intervals. Movement and light: mean activity in one condition divided by that in the other; for dF/F0, which has no zero, the difference in units of the ROI’s own standard deviation. Tuned: share of ROIs with p &lt; 0.05, 5 % expected by chance. Maps: rank correlation between maps from separate halves of the recording, same light minus other light, median over ROIs.</p>{robust_table}</div>
<div class="card w6"><h3>Tuning with equal numbers of events</h3><p class="cap">Calcium events. Top: share of ROIs passing, by the number of events they have while the mouse moves. Bottom: 15 events drawn at random from each ROI that has that many, five times; share of draws that pass, with its interval.</p>{matched_table}<p class="cap" style="margin-top:8px">Lights on against off, each thinned to the smaller of its two event counts (median {ld_h["events"]:.0f}; {ld_h["n_cells"]} cell bodies): head direction {shr(ld_h["light_test"])} against {shr(ld_h["dark_test"])}, place {shr(ld_p["light_test"])} against {shr(ld_p["dark_test"])}.</p></div>
<div class="card w6"><h3>Maps from separate halves of the recording</h3><p class="cap">The light cycles of each condition were split into odd and even ones, which gives four maps from equal, interleaved shares of the recording. Same light: rank correlation of the two maps of one condition. Other light: of one lit and one dark map. Travelling only; maze squares or 30° of head direction.</p>{maps_table}</div>
<div class="card w6"><h3>The two cell types and light</h3><p class="cap">Median over mice of the effect of light in each group; one value per mouse, exact permutation of the cell type over mice. Raw fluorescence: lights on minus off as a share of the mean above the dark level of the detector, still frames only, no correction of any kind.</p>{type_table}</div>
<div class="card w6"><h3>Cell bodies that differ by the upcoming arm</h3><p class="cap">Share with p &lt; 0.05 for the same junction and the same way in; 5 % expected by chance. After leaving, the mouse is in different arms, so a difference then is expected.</p>{arm_table}</div>
</div></section>

<section id="limits"><h2>Limits and methods</h2>
<div class="grid"><div class="card w6"><h3>What to keep in mind</h3><ul style="margin:6px 0 0;padding-left:20px;max-width:88ch">
<li>Few Penk⁻CamKII+ mice ({an("nonpenk")}).</li>
<li>Tuning in the dark is shown for the cells as a group. Taken one by one and corrected for the number of cells, {hdk["bh"]} cells pass for head direction and {pdk["bh"]} for place. For head direction in the dark, Penk+ cells beat the control in {sum(u["soma"] > u["control"] for u in hdk["units"] if u["type"] == "penk")} of {sum(u["type"] == "penk" for u in hdk["units"])} mice and Penk⁻CamKII+ cells in {sum(u["soma"] > u["control"] for u in hdk["units"] if u["type"] == "nonpenk")} of {sum(u["type"] == "nonpenk" for u in hdk["units"])}.</li>
<li>Spike rates and event heights cannot be compared between cells, only within a cell. The background correction leaves a cell-dependent scale.</li>
<li>Unless marked “corrected”, p values are not corrected for the number of measures shown.</li>
<li>The intervals over cells come from {len({r["animal"] for r in rec})} mice. With so few, such an interval can be somewhat narrower than 95 %, which is why the number of mice showing an effect is given with each result.</li>
<li>Three recordings are left out ({", ".join(e["exp_id"][:4] + "-" + e["exp_id"][4:6] + "-" + e["exp_id"][6:8] for e in B["entries"] if e["exclude"])}). Repeated recordings of a mouse are averaged where mice are compared, and their cells are taken together in the results over cells; order of exposure to the maze is not used.</li>
<li>The decoding of head direction from the population is exploratory: one data set, not repeated. With errors near 80° it cannot show a drift of the represented direction of less than a few tens of degrees, so the absence of drift in darkness is weak evidence. Control ROIs decode as well as the ROIs used, so the signal is not shown to be specific to cells.</li>
<li>The model of each cell is exploratory: one model per cell, on one data set. Its test errs towards not passing ({pc(min(en_check), 1)} to {pc(max(en_check), 1)} of cells pass when the activity of another mouse is used), so its shares of cells are lower bounds.</li>
<li>The imaged side of mouse 1118317 is not settled. It only appears under the injection sites.</li>
{char_limits}</ul></div>
<div class="card w6"><h3>How it was done</h3><ul style="margin:6px 0 0;padding-left:20px;max-width:88ch">
<li><b>Tracking:</b> DeepLabCut, eight points on the mouse. Position in the maze is that of the head for routes and walls, and of the body for place maps.</li>
<li><b>Movement:</b> still = smoothed head speed below 1.5 cm/s; travelling = the body moves 1.5 cm or more within two seconds; the rest is on the spot.</li>
<li><b>Imaging:</b> Suite2p ROIs, sorted into cell body, dendrite or neither by a classifier; background removed with FISSA; calcium events at least five noise units high; spike rate estimated with CASCADE.</li>
<li><b>Signals:</b> spike rate from CASCADE; dF/F0 after the FISSA correction; calcium events; and dF/F0 deconvolved with a non-negative first-order decay model without sparsity penalty, time constant 0.4 s (Friedrich et al. 2017. “Fast online deconvolution of calcium imaging data.” PLoS Computational Biology 13(3): e1005423. doi:10.1371/journal.pcbi.1005423). Suite2p’s own deconvolution is switched off in this pipeline.</li>
<li><b>Tuning:</b> frames with speed of 2.5 cm/s or more; 2,000 time shifts of the activity within those frames give the p value.</li>
<li><b>Control ROIs:</b> rejected by the classifier, with at least one calcium event, and not cell-like. Cell-like = event signal-to-noise of 3 or more, decay between 0.2 and 4 s, and five or more events in the recording; rejected ROIs of that kind, and those with no event, are left out.</li>
<li><b>One ROI per cell:</b> two ROIs of a recording may be one cell if {100 * rs_crit["min_share"]:.0f} % or more of the calcium transients of the one with fewer start within {rs_crit["window_s"]} s of one of the other, in {rs_crit["min_joint"]} transients or more and in more than in any of 1,000 surrogates with the onsets redrawn inside windows of 5 s (interval jitter, Amarasingham et al. 2012, below); or if the smaller shares {100 * rs_crit["min_overlap"]:.0f} % or more of its pixels with the other. Two cell bodies are taken for one only if the smaller also shares {100 * rs_crit["soma_overlap"]:.0f} % or more of its pixels with the other. An ROI is kept if no such ROI of higher rank exists; rank: cell bodies by the probability of the classifier, then dendrites and then cell-like ROIs, each by the signal-to-noise of their events.</li>
<li><b>Model of each cell:</b> one ridge-penalised Poisson regression per cell body, with each variable entered through overlapping bumps; four folds made of blocks of two light cycles, with five seconds dropped at each block boundary; models with and without a group of regressors are compared on the held-out fold; the gain in log-likelihood is summed within each block and tested across the blocks of a recording with a one-sided Wilcoxon signed-rank test (Hardcastle et al. 2017. “A Multiplexed, Heterogeneous, and Adaptive Code for Navigation in Medial Entorhinal Cortex.” Neuron 94(2):375-387.e7. doi:10.1016/j.neuron.2017.03.025).</li>
<li><b>Soma and dendrite:</b> onsets of the calcium transients of a dendrite ROI and a cell body are paired one to one within 0.3 s, and the coincidences compared with 1,000 surrogates in which every dendrite onset is redrawn inside its own window of 5 s (interval jitter; Amarasingham et al. 2012. “Conditional modeling and the jitter method of spike resampling.” Journal of Neurophysiology 107(2):517-531. doi:10.1152/jn.00633.2011). A dendrite is given to the cell body with which at least half of its transients are paired. Classes of transients after Francioni et al. 2019 (“High and asymmetric somato-dendritic coupling of V1 layer 5 neurons independent of visual stimulation and locomotion.” eLife 8:e49145. doi:10.7554/eLife.49145) and Beaulieu-Laroche et al. 2019 (“Widespread and Highly Correlated Somato-dendritic Activity in Cortical Layer 5 Neurons.” Neuron 103(2):235-241.e4. doi:10.1016/j.neuron.2019.05.014); an unpaired transient at which the other ROI rises by 3 noise SDs or more counts as below threshold there.</li>
<li><b>Population decoding:</b> Bayesian decoder with independent Poisson likelihoods from the tuning curve of each ROI to head direction (36 bins of 10°, smoothed over one bin), on the spike rate summed over ten frames; four folds made of blocks of two light cycles, with five seconds dropped at each block boundary; median absolute error on the held-out frames. References: the heading shifted in time (100 shifts of a minute or more), the ROIs of the recordings of other mice, the most frequent heading of the training frames, and the distribution of headings in each quarter of a maze square. For what the activity adds to position, the log-likelihood is multiplied by a weight chosen within the training folds before it meets that distribution as a prior. Over recordings: the mean, with a bootstrap over mice and then recordings. Zhang et al. 1998. “Interpreting neuronal population activity by reconstruction: unified framework with application to hippocampal place cells.” Journal of Neurophysiology. doi:10.1152/jn.1998.79.2.1017. Decoded minus actual head direction as the measure of drift: Ajabi et al. 2023. “Population dynamics of head-direction neurons during drift and reorientation.” Nature. doi:10.1038/s41586-023-05813-2</li>
<li><b>Walls:</b> share of the variance explained by each variable against 500 time shifts, after removing speed, turning and light.</li>
<li><b>Frames left out:</b> times marked in the recording sheet as the mouse being caught in the fibre or cable, and frames marked as bad imaging, in every analysis of the maze recordings.</li>
<li><b>Tests over cells:</b> each cell is divided by its own mean; the result is the mean over cells in one condition divided by the mean in the other (or a share of cells, or bits per event pooled over cells). Interval and p value: hierarchical bootstrap, 10,000 draws of mice and then of cells within each mouse; 2.5th to 97.5th percentile; p is twice the smaller share of draws on either side of no effect (Saravanan et al. 2020. “Application of the hierarchical bootstrap to multi-level data in neuroscience.” Neurons, Behavior, Data analysis, and Theory 3(5). PMID 33644783; preprint doi:10.1101/819334).</li>
<li><b>Tests over mice:</b> Wilcoxon signed-rank within mice (cell bodies against control ROIs, behaviour), Mann-Whitney between mice, and exact permutation of the cell type over mice for the two cell types in the maze. Corrected = Benjamini-Hochberg.</li></ul></div></div></section>
"""
# Sentences of the six analyses that belong with a section already on the page go to its end,
# with a link to the section they come from.
for _k in CHAR_KEYS:
    for _sid, _sentence in CHAR[_k]["support"]:
        _link = f'<a href="#{CHAR[_k]["id"]}">'
        _more = "" if _link in _sentence else f" ({_link}{CHAR[_k]['nav']}</a>)"
        _add = f'<p class="cap">{_sentence}{_more}</p>'
        secs, _n = re.subn(
            rf'(<section id="{re.escape(_sid)}">.*?)(</section>)',
            lambda m, add=_add: m[1] + add + m[2],
            secs,
            count=1,
            flags=re.S,
        )
        if not _n:
            raise SystemExit(
                f"{_k}: a sentence is meant for section '{_sid}', which is not there."
            )
js = embed(data)
css, lib, sec = ((HERE / "page" / n).read_text() for n in ("style.css", "lib.js", "sections.js"))
secs = re.sub(
    r"(</h2>\n)((?:<p>(?:(?!</p>).)*</p>\n?){2,})",
    lambda m: m[1] + '<div class="cols">' + m[2].rstrip() + "</div>\n",
    secs,
    flags=re.S,
)
page = (
    f'<!DOCTYPE html>\n<html lang="en" data-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITLE}</title><style>{css}</style></head><body><nav aria-label="Sections">'
    + "".join(f'<a href="#{i}">{t}</a>' for i, t in nav)
    + f'<button id="theme" type="button">Light / dark</button></nav><main>{secs}</main>\n{js}<script>{lib}</script><script>{sec}</script></body></html>'
)
PAGE.write_text(page)
print(round(len(page) / 1e6, 1), "MB")
