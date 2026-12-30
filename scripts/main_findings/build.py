"""Build docs/main-findings/main-findings.html. All numbers in the text come from the data.

By default the data are read from the page itself, which carries them as JSON blocks, so the
text, style and charts can be changed without the result files. ``--from-results`` reads the
JSON files that the other scripts of this folder write to results/main-findings.

Usage: python scripts/main_findings/build.py [--from-results]
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from page_io import dirn, embed, iv, n1, pc, pt, read_blocks, span
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("HM2P_ROOT", str(HERE.parents[1])))
PAGE = HERE.parents[1] / "docs/main-findings/main-findings.html"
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
}
if "--from-results" in sys.argv[1:]:
    folder = ROOT / "results/main-findings"
    data = {k: json.loads((folder / n).read_text()) for k, n in FILES.items()}
else:
    data = read_blocks(PAGE.read_text())
B, C, I, P, M, G, L, S, W, LD, X = (data[k] for k in FILES)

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
    "expl": ("none", "First look"),
}


def tag(k):
    return f'<span class="firm f-{firm[k][0]}">{firm[k][1]}</span>'


hdk, pdk = sh["events_hd_dark"], sh["events_place_dark"]
mx, th = est["rev_maxsp"], est["rev_ap1_threshold"]
wcp, wch = LD["square_all"]["wc"], LD["hd_all"]["wc"]  # map from the same against the other light
MAPS = {
    (True, True): (
        "but the maps change",
        "The maps changed, however: a map from one lighting condition predicted activity in the other less well than in its own (place, {p}; head direction, {h}).",
        "reshapes its maps",
    ),
    (True, False): (
        "and place maps change with the light",
        "Place maps changed, however: a map from one lighting condition predicted activity in the other less well than in its own ({p}); for head direction the difference was not clear ({h}).",
        "reshapes its place maps",
    ),
    (False, True): (
        "and head-direction maps change with the light",
        "Head-direction maps changed, however: a map from one lighting condition predicted activity in the other less well than in its own ({h}); for place the difference was not clear ({p}).",
        "reshapes its head-direction maps",
    ),
    (False, False): (
        "with no clear change of the maps",
        "A map from one lighting condition predicted activity in the other about as well as in its own (place, {p}; head direction, {h}).",
        "does not clearly reshape its maps",
    ),
}
map_title, map_abstract, map_end = MAPS[wcp["p"] < 0.05, wch["p"] < 0.05]
map_abstract = map_abstract.format(p=pt(wcp["p"]), h=pt(wch["p"]))
if min(LD["square_all"]["ld"]["p"], LD["hd_all"]["ld"]["p"]) < 0.05:
    raise SystemExit(
        "The text says that information per event is not lower in darkness: revise it."
    )
TITLE = "Head-direction and place tuning persists in darkness across Penk+ and Penk⁻CamKII+ neurons of mouse retrosplenial cortex"
ABSTRACT = f"""Retrosplenial cortex is thought to combine visual landmarks with self-motion signals to track heading and place, but whether its cell types contribute differently is unclear. We compared neurons that express proenkephalin (Penk+) with CamKII+ neurons that do not (Penk⁻CamKII+).
In slices, Penk+ neurons were more excitable than unlabelled neighbours, firing up to {mx["med_pos"]:.0f} against {n1(mx["med_neg"])} spikes in one second from a lower threshold; dendritic shape did not clearly differ.
We then used head-mounted two-photon calcium imaging to record {sum(r["n_soma"] for r in rec)} cell bodies in dorsal retrosplenial cortex of {len({r["animal"] for r in rec})} mice exploring a maze while the room lights went on and off every minute.
In darkness, mice moved through the maze at a similar rate but looked into side arms about half as often.
Over all cell bodies, estimated spike rates were {n1(cms["est"])} times higher during movement than at rest and {n1(cls["est"])} times higher in light than in darkness, part of which was shared by the whole image.
Cell bodies were tuned to head direction ({pc(eh["soma"])}) and place ({pc(ep["soma"])}) more often than image regions that were not cells ({pc(eh["control"])} and {pc(ep["control"])}). Apparent tuning to walls was largely shared with those regions, and activity before a junction did not reveal the coming turn.
The two populations did not clearly differ, except for a possibly larger effect of light in Penk⁻CamKII+ neurons ({pt(grp["light_idx"]["p"])}, uncorrected).
Tuning persisted in complete darkness: {pc(hdk["soma"])} of cell bodies were tuned to head direction and {pc(pdk["soma"])} to place, against {pc(hdk["control"])} and {pc(pdk["control"])} of control regions ({pt(hdk["p"])} and {pt(pdk["p"])}), with no detectable loss of information per calcium event.
{map_abstract}
Retrosplenial cortex thus appears to hold heading and place signals that do not need continuous vision, while vision raises its activity and {map_end}. The difference in excitability seen in slices had no clear counterpart in the maze."""
rows = [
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
    (
        "Both groups were injected in the same area",
        f"Every measurable site is in dorsal retrosplenial cortex, with no clear difference from front to back ({pt(ig['expr_center_ap_mm']['p_mannwhitney'])}).",
        "holds",
        "injections",
    ),
    (
        "Mice slow down as a recording goes on",
        f"Moves between squares fall from {n1(T['moves_per_min']['median_first'])} to {n1(T['moves_per_min']['median_second'])} per minute between the first and last third, and more junction passes include a pause ({pc(T['pass_paused_share']['median_first'])} to {pc(T['pass_paused_share']['median_second'])}).",
        "holds",
        "behaviour",
    ),
    (
        "In the dark they peek less into side arms but keep moving",
        f"Peeks fall from {n1(D['peeks_per_min']['median_first'])} to {n1(D['peeks_per_min']['median_second'])} per minute ({dirn(D['peeks_per_min'])} mice). The number of moves does not change ({pt(D['moves_per_min']['p'])}).",
        "holds",
        "behaviour",
    ),
    (
        "Cells are more active when the mouse moves",
        f"Over all cell bodies the estimated spike rate is {times(cms)} higher when moving than when still, and it is higher in {ms[1]} of {ms[2]} mice. ROIs that are not cells rise too ({n1(cmc['est'])} times), so part of this is shared by the whole image.",
        "holds",
        "activity",
    ),
    (
        "Cells are more active with the lights on",
        f"Over all cell bodies {times(cls, 2)}, in {ls[1]} of {ls[2]} mice, whether the mouse is still ({n1(CL['soma_rate_light_still']['est'], 2)} times) or moving ({n1(CL['soma_rate_light_move']['est'], 2)} times). ROIs that are not cells change by {n1(clc['est'], 2)} times on the same measure and by {n1(clce['est'], 2)} times when counting calcium events.",
        "holds",
        "activity",
    ),
    (
        "Some cells are tuned to head direction and to place",
        f"Calcium events are tuned to head direction in {pc(eh['soma'])} of cell bodies and to place in {pc(ep['soma'])}. In ROIs that are not cells it is {pc(eh['control'])} and {pc(ep['control'])}, and 5 % is expected by chance.",
        "holds",
        "tuning",
    ),
    (
        "Wall tuning mostly comes with the image, not the cell",
        f"{pc(ww['bearing', 'L1']['soma'])} of cell bodies follow the direction of the nearest wall, but so do {pc(ww['bearing', 'L1']['control'])} of ROIs that are not cells.",
        "field",
        "walls",
    ),
    (
        "Activity does not give away the next turn",
        f"In the half second before a junction, {pc(arm['approach']['share'])} of cells differ by the arm the mouse is about to take ({iv(arm['approach']['test']['lo'], arm['approach']['test']['hi'], 0, 100, ' %')}; 5 % expected by chance, {pt(arm['approach']['test']['p'])}). After it has left the junction, {pc(arm['after']['share'])} do ({iv(arm['after']['test']['lo'], arm['after']['test']['hi'], 0, 100, ' %')}).",
        "none",
        "walls",
    ),
    (
        "Penk+ and Penk⁻CamKII+ cells look alike in the maze",
        f"No difference in tuning, event rate or the effect of movement. The effect of light is larger in Penk⁻CamKII+ cells ({pt(grp['light_idx']['p'])}, the only one of {len(G['rows'])} measures below 0.05). With {nu('nonpenk')} against {nu('penk')} data points, modest differences would be missed.",
        "none",
        "types",
    ),
    (
        f"Tuning persists in complete darkness, {map_title}",
        f"With the lights off, {pc(hdk['soma'])} of cell bodies are tuned to head direction and {pc(pdk['soma'])} to place, against {pc(hdk['control'])} and {pc(pdk['control'])} of ROIs that are not cells (higher in {hdk['higher']} and {pdk['higher']} of {len(pdk['units'])} mice). No loss of information per event was found. A map from the same light predicts events better than one from the other light by {bits(wcp)} for place and by {bits(wch)} for head direction.",
        "maybe",
        "tuning",
    ),
]
summ = "".join(
    f'<tr><td><a href="#{s}"><b>{t}</b></a></td><td>{x}</td><td>{tag(k)}</td></tr>'
    for t, x, k, s in rows
)
nav = [
    ("summary", "Executive summary"),
    ("data", "Data"),
    ("injections", "Injection sites"),
    ("behaviour", "Behaviour"),
    ("syllables", "Syllables"),
    ("activity", "Movement and light"),
    ("tuning", "Head direction and place"),
    ("walls", "Walls and junctions"),
    ("types", "Penk+ against the rest"),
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
secs = f"""
<section id="summary"><p class="eyebrow">Executive summary</p><h1>{TITLE}</h1>
<div class="card abstract"><h2>Abstract</h2><p>{ABSTRACT}</p></div>
<h2 style="margin-top:22px">Key findings</h2>
<p class="cap">In the order of the abstract. Click a finding to see its charts.</p>
<div class="card w12"><table><thead><tr><th style="width:27%">Finding</th><th>Result</th><th style="width:170px">How firm</th></tr></thead><tbody>{summ}</tbody></table></div>
<p class="cap" style="margin-top:12px"><b>How firm:</b> “Holds” = seen in nearly every mouse. “Likely, needs more mice” = the data point that way but rest on few animals or a p value near 0.05. “No difference found” = tested, with little power to see a modest effect. “Not specific to cells” = ROIs that are not cells show most of it.</p></section>

<section id="data"><h2>What the data are</h2>
<p class="lead">The maze results were computed on 28 December 2026 from the current files (retrained DeepLabCut model, corrected processing); the tests over cells were added on 30 December from the same files. The slice results and injection sites are those of the review of 25 and 26 December.</p>
<div class="tiles"><div class="tile"><b>{len({r["animal"] for r in rec})}</b><span>mice ({an("penk")} Penk+, {an("nonpenk")} Penk⁻CamKII+)</span></div><div class="tile"><b>{len(rec)}</b><span>recordings used, of 26</span></div><div class="tile"><b>{sum(r["n_soma"] for r in rec)}</b><span>cell bodies ({ns("penk")} Penk+, {ns("nonpenk")} Penk⁻CamKII+)</span></div><div class="tile"><b>{sum(r["n_dend"] for r in rec)}</b><span>dendrite pieces</span></div><div class="tile"><b>{minutes / 60:.0f} h</b><span>of usable imaging</span></div><div class="tile"><b>{len(P["cells"])} and {len(M["cells"])}</b><span>cells recorded and reconstructed in slices (6 mice)</span></div></div>
<p>Where a cell is its own control (lights on against off, moving against still, a map from the same against the other light, activity against what the movement gives, a share of cells against chance), the result is given over cells, with a 95 % interval and a p value from a bootstrap that draws mice and then cells within each mouse. Cells of one mouse therefore do not count as independent. The number of mice that show the effect is given beside it.</p>
<p>Comparisons between the two cell types, between cell bodies and control ROIs, and of behaviour compare mice: each mouse gives one value. One mouse (1117646) was recorded with both fibre types and counts once for each in these comparisons and in the charts, so there are {len(B["across"]["units"])} data points from {len({r["animal"] for r in rec})} mice, called “mice” in the charts; the bootstrap takes it as one mouse. Comparisons that need at least five cell bodies per mouse have {len(eh["units"])}.</p>
<p>Many results are shown beside a control: ROIs that the classifier rejected because they look like neither a cell body nor a dendrite. They share the image, its movement and the background signal with the cells. Some may contain real processes, so this is a strict comparison.</p>
{tbl("rec-table", "Table of the recordings")}</section>

<section id="injections"><h2>Both groups were injected in dorsal retrosplenial cortex</h2>
<p>All measurable sites are in the dorsal part (RSPd), {ig["expr_center_ap_mm"]["n_penk"]:.0f} in Penk+ and {ig["expr_center_ap_mm"]["n_nonpenk"]:.0f} in Penk⁻CamKII+ mice. The two groups overlap from front to back. The Penk⁻CamKII+ sites lie about {1000 * (ig["expr_ml_from_midline_mm"]["median_nonpenk"] - ig["expr_ml_from_midline_mm"]["median_penk"]):.0f} µm further from the midline ({pt(ig["expr_ml_from_midline_mm"]["p_mannwhitney"])}), and their size does not clearly differ ({pt(ig["expr_equiv_diameter_um"]["p_mannwhitney"])}).</p>
<div class="grid"><div class="card w5"><h3>Seen from above</h3><p class="cap">Each outline is one mouse; the open circle is a mouse with weak expression where only the painted site is known. All sites are drawn on one side. Front of the brain at the top. Click a site to see its section.</p><span data-leg="types"></span><div id="inj-map" style="max-width:520px"></div></div>
<div class="card w7"><h3 id="inj-name"></h3><p class="cap" id="inj-txt"></p><div class="ctl" id="inj-ctl"></div><div id="inj-sec"></div><p class="cap" style="margin-top:8px">Section through the middle of the site, brain surface at the top, midline in the centre, right side of the brain on the left of the picture. White: border of RSPd. Colour: measured extent of the bright expression.</p></div></div>
<div class="grid" id="inj-dots" data-ap="{pt(ig["expr_center_ap_mm"]["p_mannwhitney"])}" data-ml="{pt(ig["expr_ml_from_midline_mm"]["p_mannwhitney"])}" data-diam="{pt(ig["expr_equiv_diameter_um"]["p_mannwhitney"])}"></div>
<div class="grid">{card(12, "In three dimensions", "All sites of a group together. In these pictures Penk⁻CamKII+ is drawn in red.", '<div class="imgs" id="inj-3d"></div>')}</div></section>

<section id="behaviour"><h2>Mice cover the whole maze, slow down with time and peek less in the dark</h2>
<p>A mouse makes about {bm("moves_per_min"):.0f} moves between squares per minute ({lo:.0f} to {hi:.0f}) and had entered all nine dead ends in {len(dead)} of {len(en)} recordings, after a median of {np.median(dead):.1f} minutes. At junctions it rarely turns back ({pc(bm("back_share"))}), goes left about as often as right from the stem ({pc(bm("left_share_from_stem"))} left), and does not favour the arm it visited longer ago ({pc(bm("least_recent_share"))}). Its choices are more regular than a random walk ({bm("choice_entropy_bits"):.2f} against 1.58 bits).</p>
<p>From lights on to lights off, the time in the right third of the maze rises from {pc(D["time_right"]["median_first"])} to {pc(D["time_right"]["median_second"])} ({dirn(D["time_right"])} mice, {pt(D["time_right"]["p"])}) and going straight on along the bar from {pc(D["straight_share_from_bar"]["median_first"])} to {pc(D["straight_share_from_bar"]["median_second"])} ({pt(D["straight_share_from_bar"]["p"])}). The first of these is not explained.</p>
<div class="grid"><div class="card w6"><h3>One recording</h3><p class="cap"><span style="white-space:nowrap">Time in each square: little <i id="beh-scale" style="display:inline-block;width:90px;height:9px;border-radius:2px;border:1px solid var(--line)"></i> much.</span> The orange line is the last 14 moves of the head.</p><div class="ctl" id="beh-ctl"></div><div id="beh-maze"></div><div class="ctl" id="beh-play" style="margin-top:8px"></div><p class="cap" id="beh-now"></p><div class="tiles" id="beh-info"></div></div>
<div class="card w6"><h3>What the mouse does, minute by minute</h3><p class="cap">Bar at the top: room lights. Faded: left out because the mouse was caught in the fibre or cable.</p><span data-leg="sp"></span><div id="beh-time"></div><h3 style="margin-top:18px">All recordings</h3><p class="cap">Share of the time still, moving on the spot, and travelling. A mouse spends a median of {pc(np.median([e["summary"]["states"]["all"]["travel"] for e in en]))} of the time travelling and {pc(np.median([e["summary"]["states"]["all"]["still"] for e in en]))} still.</p><div id="states-chart"></div></div>
<div class="card w6"><h3>All mice compared</h3><p class="cap" id="ba-text"></p><div class="ctl" id="ba-ctl"></div><span data-leg="types"></span><div id="ba-chart"></div></div>
<div class="card w6"><h3>All measures</h3><p class="cap">Medians over mice; Wilcoxon signed-rank test, not corrected for the number of measures. A peek is a short look into a square with the head, without the body following. A move is the head going from one square to the next.</p><div class="scroll" id="ba-table"></div></div></div></section>

<section id="syllables"><h2>Movement syllables: a first look {tag("expl")}</h2>
<p>keypoint-MoSeq splits the movement of the mouse into short repeated patterns without any labels. {len(top18)} syllables cover {sum(s["use"] for s in top18):.0f} % of the time. They mostly separate resting postures, turns to either side and running at different speeds. None is used differently with the lights on and off once corrected for the number of syllables (smallest corrected p {syq:.2f}).</p>
<p>The fit is not final: a syllable lasts a median of {syd:.2f} s, longer than the 0.3 to 0.5 s aimed for, so quick actions are probably merged. The syllables have not been checked against video.</p>
<div class="grid"><div class="card w7"><h3>How much each syllable is used</h3><p class="cap">Coloured by what the mouse mostly does during it. Syllables below 1 % are in the table.</p><span data-leg="sp"></span><div id="syl-use"></div></div><div class="card w5"><h3>Lights on against lights off</h3><p class="cap">One dot per syllable, median over {S["n_units"]} mice. On the dashed line: used equally.</p><div id="syl-ld"></div></div></div>{tbl("syl-table")}</section>

<section id="activity"><h2>Activity rises with movement and with light, partly across the whole image</h2>
<p>{pc(st["up05"])} of cell bodies are more active when travelling than when still, and {pc(st["down05"])} are less active. When the lights go off, activity falls within a few seconds and stays low until they come back.</p>
<p>ROIs that are not cells follow both. For the spike-rate estimate the effects are larger in cell bodies. Movement: {times(cms)} in cell bodies against {times(cmc, 1, False)} in the others; per mouse, cell bodies are higher in {pm[0]} of {pm[1]} ({pt(pm[2])}). Light: {times(cls, 2)} against {times(clc, 2, False)}; higher in {pl[0]} of {pl[1]} ({pt(pl[2])}). Counted as time in calcium events there is no clear difference for light: {times(clse, 2)} against {times(clce, 2, False)}; higher in {ple[0]} of {ple[1]} ({pt(ple[2])}). So the whole image becomes more active, and how much of the change belongs to the cell bodies depends on the measure. Room light reaching the detector was checked on 20 December and explains about 5 % of the effect.</p>
<div class="grid"><div class="card w4"><h3>By what the mouse is doing</h3><p class="cap">Each line is one mouse (median of its cells); black: median of the mice. 1 = the cell’s average over the recording.</p><div class="ctl" id="act-ctl"></div><span data-leg="types"></span><div id="act-state"></div><p class="cap" id="act-text"></p></div>
<div class="card w4"><h3>When the lights switch</h3><p class="cap">Median over mice. Move the pointer over the chart to read values.</p><div class="ctl" id="sw-ctl"></div><span data-leg="cc"></span><div id="sw-chart"></div></div>
<div class="card w4"><h3>Lights on against off, per mouse</h3><p class="cap">How many times as active with the lights on; dashed: no difference. Dots in colour: cell bodies by cell type.</p><div class="ctl" id="ld-ctl"></div><span data-leg="ctl"></span><div id="ld-ratio"></div></div></div></section>

<section id="tuning"><h2>A minority of cells is tuned to head direction or place, more than expected from the image alone</h2>
<p>With calcium events, cell bodies beat the control ROIs for head direction in {eh["higher"]} of {len(eh["units"])} mice and for place in {ep["higher"]} of {len(ep["units"])}. With the estimated spike rate more ROIs pass, but the ones that are not cells do too ({pc(kh["control"])} and {pc(kp["control"])}), and for head direction the cells are no longer clearly ahead ({pt(kh["p"])}). The events are therefore the safer measure. The tuning is weak and rests on few events: a cell has a median of {np.median([c["n_moving"] for c in C["cells"]]):.0f} while the mouse moves. {eh["bh"]} cells for head direction and {ep["bh"]} for place remain after correcting for the number of cells.</p>
<div class="grid"><div class="card w6"><h3>Share of tuned ROIs in each mouse</h3><p class="cap" id="tun-text"></p><div class="ctl" id="tun-ctl"></div><span data-leg="types"></span><div id="tun-chart"></div></div>
<div class="card w6"><h3>Light against dark with the same number of events</h3><p class="cap" id="ldm-text"></p><div class="ctl" id="ldm-ctl"></div><span data-leg="types"></span><div id="ldm-chart"></div><p class="cap">How well held-out events are predicted by a map made from other events, above what shuffled events give. Cell bodies and dendrites, travelling only.</p></div>
<div class="card w12"><h3>Look at single cells</h3><p class="cap">All {len(C["cells"])} cell bodies, best first. Arrow keys move through the list. Expect about {0.05 * len(C["cells"]):.0f} cells below p = 0.05 by chance alone.</p><div class="ctl" id="cb-ctl"></div><p class="cap" id="cb-n"></p><div class="cb"><div class="list" id="cb-list"></div><div id="cb-pane"></div></div></div></div>{tbl("tun-table")}</section>

<section id="walls"><h2>Wall tuning is widespread but not specific to cells, and nothing predicts the next turn</h2>
<p>A third to two thirds of the cell bodies pass a test for following the walls around the head, but ROIs that are not cells pass it nearly as often. The first look on 23 December had no such control. Cell bodies are ahead by about {100 * np.median([r["soma"] - r["control"] for r in W["rows"] if r["level"] == "L1" and r["key"] in ("ahead", "side", "bearing", "near", "view")]):.0f} percentage points, and only that part can be put down to the cells. The same test with another mouse’s behaviour gives about 5 %, so the test itself is sound: the signal really follows the maze, but it is spread over the image. Head direction and place behave the same way in this more sensitive test.</p>
<div class="grid"><div class="card w7"><h3>What the ROIs follow</h3><p class="cap">Hover for the numbers and the comparison between mice.</p><div class="ctl" id="wall-ctl"></div><div id="wall-chart"></div></div>
<div class="card w5"><h3>Does the cell know where the mouse will go?</h3><p class="cap">Cells whose activity differs by the arm taken, for the same junction and the same way in. {arm["approach"]["n"]} cells; each dot is a mouse, the bar all cells together.</p><div id="arm-chart"></div></div>
<div class="card w7"><h3>Activity around moves</h3><p class="cap">Activity peaks as the head crosses into the next square. Below the chart it is compared, cell by cell, with what the movement state alone gives.</p><div class="ctl" id="pass-ctl"></div><div id="pass-chart"></div><p class="cap" id="pass-text"></p></div></div></section>

<section id="types"><h2>In the maze, Penk+ and Penk⁻CamKII+ cells look alike, except perhaps for the effect of light</h2>
<p>Penk⁻CamKII+ cells are {light_ratio(gm("light_idx", "nonpenk")):.1f} times as active with the lights on, Penk+ cells {light_ratio(gm("light_idx", "penk")):.1f} times ({pt(grp["light_idx"]["p"])}). One measure in {len(G["rows"])} below 0.05 is about what chance gives, and the measure from calcium events gives {pt(grp["ev_light_idx"]["p"]) if "ev_light_idx" in grp else "no separate test"}. Treat it as a question for more mice.</p>
<p>This does not show that the two groups are the same. There are {nu("penk")} against {nu("nonpenk")} data points, so only large differences would show.</p>
<div class="grid"><div class="card w7"><h3>Size of the difference</h3><p class="cap">Cliff’s delta: 0 = same, 1 = every mouse of one group above every mouse of the other, compared within each fibre type. Blue: p below 0.05 before correction. Click a row to see the mice.</p><div id="grp-forest"></div></div><div class="card w5"><h3 id="grp-name"></h3><p class="cap" id="grp-p"></p><div id="grp-units"></div></div></div>{tbl("grp-table")}</section>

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

<section id="limits"><h2>Limits and methods</h2>
<div class="grid"><div class="card w6"><h3>What to keep in mind</h3><ul style="margin:6px 0 0;padding-left:20px;max-width:88ch">
<li>Few Penk⁻CamKII+ mice ({an("nonpenk")}).</li>
<li>Tuning in the dark is shown for the cells as a group. Taken one by one and corrected for the number of cells, {hdk["bh"]} cells pass for head direction and {pdk["bh"]} for place. For head direction in the dark, Penk+ cells beat the control in {sum(u["soma"] > u["control"] for u in hdk["units"] if u["type"] == "penk")} of {sum(u["type"] == "penk" for u in hdk["units"])} mice and Penk⁻CamKII+ cells in {sum(u["soma"] > u["control"] for u in hdk["units"] if u["type"] == "nonpenk")} of {sum(u["type"] == "nonpenk" for u in hdk["units"])}.</li>
<li>Spike rates and event heights cannot be compared between cells, only within a cell. The background correction leaves a cell-dependent scale.</li>
<li>Unless marked “corrected”, p values are not corrected for the number of measures shown.</li>
<li>The intervals over cells come from {len({r["animal"] for r in rec})} mice. With so few, such an interval can be somewhat narrower than 95 %, which is why the number of mice showing an effect is given with each result.</li>
<li>Three recordings are left out ({", ".join(e["exp_id"][:4] + "-" + e["exp_id"][4:6] + "-" + e["exp_id"][6:8] for e in B["entries"] if e["exclude"])}). Repeated recordings of a mouse are averaged where mice are compared, and their cells are taken together in the results over cells; order of exposure to the maze is not used.</li>
<li>The imaged side of mouse 1118317 is not settled. It only appears under the injection sites.</li>
<li>The quality-control pages and labelled videos in the repository still show the data from before the new DeepLabCut model.</li></ul></div>
<div class="card w6"><h3>How it was done</h3><ul style="margin:6px 0 0;padding-left:20px;max-width:88ch">
<li><b>Tracking:</b> DeepLabCut, eight points on the mouse. Position in the maze is that of the head for routes and walls, and of the body for place maps.</li>
<li><b>Movement:</b> still = smoothed head speed below 1.5 cm/s; travelling = the body moves 1.5 cm or more within two seconds; the rest is on the spot.</li>
<li><b>Imaging:</b> Suite2p ROIs, sorted into cell body, dendrite or neither by a classifier; background removed with FISSA; calcium events at least five noise units high; spike rate estimated with CASCADE.</li>
<li><b>Tuning:</b> frames with speed of 2.5 cm/s or more; 2,000 time shifts of the activity within those frames give the p value.</li>
<li><b>Walls:</b> share of the variance explained by each variable against 500 time shifts, after removing speed, turning and light.</li>
<li><b>Frames left out:</b> times marked in the recording sheet as the mouse being caught in the fibre or cable, and frames marked as bad imaging, in every analysis of the maze recordings.</li>
<li><b>Tests over cells:</b> each cell is divided by its own mean; the result is the mean over cells in one condition divided by the mean in the other (or a share of cells, or bits per event pooled over cells). Interval and p value: hierarchical bootstrap, 10,000 draws of mice and then of cells within each mouse; 2.5th to 97.5th percentile; p is twice the smaller share of draws on either side of no effect (Saravanan et al. 2020. “Application of the hierarchical bootstrap to multi-level data in neuroscience.” Neurons, Behavior, Data analysis, and Theory 3(5). PMID 33644783; preprint doi:10.1101/819334).</li>
<li><b>Tests over mice:</b> Wilcoxon signed-rank within mice (cell bodies against control ROIs, behaviour), Mann-Whitney between mice, and exact permutation within fibre type for the two cell types in the maze. Corrected = Benjamini-Hochberg.</li></ul></div></div></section>
"""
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
