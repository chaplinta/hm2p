"""Patching review: build the ephys and morphology HTML reports.

Reads the tables written by ``patching_review_ephys.py``,
``patching_review_morph.py`` and ``patching_review_stats.py`` in
``results/patching_review/`` and writes two self-contained pages (data and
Plotly.js embedded, no server needed):

    reports/patching/ephys.html
    reports/patching/morphology.html
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots
from scipy.stats import spearmanr

from patching_review_stats import exact_rank_p

REPO = Path(__file__).resolve().parents[2]
POS, NEG = "penkpos", "penkneg"
MIXED = "CAA-1117044"
# Categorical slots 1 and 2 of the validated default chart palette.
COL = {POS: "#257de0", NEG: "#f47230"}
TINT = {POS: "#a9cbf3", NEG: "#fac4a8"}
NAME = {POS: "Penk+", NEG: "Penk\u2212"}
INK, MUTED, RULE = "#191919", "#666666", "#e3e3e3"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
CONFIG = {"displaylogo": False, "responsive": True}

#: Mouse/type groups in plotting order (single-type Penk+ mice, the mixed mouse, the Penk- mouse).
GROUPS = [
    ("CAA-1116161", POS),
    ("CAA-1116160", POS),
    ("CAA-1116461", POS),
    ("CAA-1116459", POS),
    (MIXED, POS),
    (MIXED, NEG),
    ("CAA-1116873", NEG),
]

CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; font: 15px/1.5 %(font)s; color: %(ink)s; background: #ffffff; }
.page { padding: 18px 28px 60px; }
h1 { font-size: 26px; margin: 6px 0 2px; }
h2 { font-size: 20px; margin: 38px 0 8px; padding-top: 14px; border-top: 1px solid %(rule)s; }
h3 { font-size: 16px; margin: 22px 0 6px; }
p, li { max-width: 110ch; }
.sub { color: %(muted)s; margin: 0 0 14px; }
nav a { margin-right: 14px; color: %(muted)s; text-decoration: none; border: 1px solid %(rule)s; border-radius: 6px; padding: 3px 10px; }
nav a.here { color: %(ink)s; font-weight: 600; background: #f4f4f4; }
.summary { background: #f7f7f7; border-left: 4px solid %(ink)s; padding: 12px 18px; border-radius: 0 8px 8px 0; }
.summary li { margin: 5px 0; }
.caption { color: %(muted)s; font-size: 13.5px; max-width: 130ch; margin: 4px 0 18px; }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0 6px; }
th, td { padding: 4px 9px; border-bottom: 1px solid %(rule)s; text-align: right; white-space: nowrap; }
th { background: #f4f4f4; position: sticky; top: 0; font-weight: 600; }
td.l, th.l { text-align: left; white-space: normal; }
td.wrap { white-space: normal; text-align: left; max-width: 60ch; }
tr.fam td { background: #fafafa; font-weight: 600; text-align: left; }
.hit { font-weight: 700; }
.wrapx { overflow-x: auto; }
.key span { display: inline-block; margin-right: 18px; }
.sw { display: inline-block; width: 11px; height: 11px; border-radius: 50%%; margin-right: 5px; vertical-align: -1px; }
code { font-size: 12.5px; background: #f4f4f4; padding: 1px 4px; border-radius: 4px; }
details { margin: 10px 0; }
summary { cursor: pointer; font-weight: 600; }
""" % {"font": FONT, "ink": INK, "muted": MUTED, "rule": RULE}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x))


def num(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "\u2013"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    ax = abs(x)
    if ax >= 100:
        out = f"{x:.0f}"
    elif ax >= 10:
        out = f"{x:.1f}"
    else:
        out = f"{x:.{nd}f}"
    return out.replace("-", "\u2212")


def pval(p) -> str:
    if p is None or np.isnan(p):
        return "\u2013"
    return "&lt;0.0001" if p < 0.0001 else (f"{p:.4f}" if p < 0.01 else f"{p:.3f}")


def fig_html(fig: go.Figure, height: int) -> str:
    fig.update_layout(
        template="plotly_white",
        height=height,
        font={"family": FONT, "size": 13, "color": INK},
        margin={"l": 55, "r": 20, "t": 46, "b": 46},
        hoverlabel={"font": {"family": FONT, "size": 12}},
        showlegend=False,
    )
    fig.update_xaxes(gridcolor="#efefef", zeroline=False, linecolor="#bdbdbd", ticks="outside", tickcolor="#bdbdbd")
    fig.update_yaxes(gridcolor="#efefef", zeroline=False, linecolor="#bdbdbd", ticks="outside", tickcolor="#bdbdbd")
    for a in fig.layout.annotations:
        a.font = {"size": 12.5, "color": INK}
    return fig.to_html(full_html=False, include_plotlyjs=False, config=CONFIG)


def page(title: str, here: str, body: str) -> str:
    nav = "".join(
        f'<a class="{"here" if key == here else ""}" href="{key}.html">{lab}</a>'
        for key, lab in (("ephys", "Electrophysiology"), ("morphology", "Morphology"))
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{esc(title)}</title><meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<style>{CSS}</style><script>{get_plotlyjs()}</script></head><body><div class='page'>"
        f"<nav>{nav}</nav><h1>{esc(title)}</h1>{body}</div></body></html>"
    )


def key_html(extra: str = "") -> str:
    return (
        "<p class='key'>"
        f"<span><i class='sw' style='background:{COL[POS]}'></i>Penk+ (tdTomato-positive)</span>"
        f"<span><i class='sw' style='background:{COL[NEG]}'></i>Penk\u2212 (tdTomato-negative neighbour)</span>"
        f"{extra}</p>"
    )


def group_label(animal: str, ctype: str, age: dict, mixed_both: bool = True) -> str:
    short = animal.split("-")[1][-4:]
    sign = ("+" if ctype == POS else "\u2212") if (animal == MIXED and mixed_both) else ""
    return f"{short}{sign}<br>P{age[animal]}"


def strip_grid(df: pd.DataFrame, metrics: list[tuple], groups: list[tuple], age: dict, ncols: int, open_col: str | None = None) -> go.Figure:
    """Small multiples: one panel per metric, cells grouped by mouse and type."""
    nrows = int(np.ceil(len(metrics) / ncols))
    titles = [f"{m[1]}" + (f" ({m[2]})" if m[2] else "") for m in metrics]
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles, horizontal_spacing=0.045, vertical_spacing=0.11 if nrows > 2 else 0.16)
    ticktext = [group_label(a, t, age) for a, t in groups]
    mixed_x = [i for i, (a, _) in enumerate(groups) if a == MIXED]
    for k, m in enumerate(metrics):
        r, c = k // ncols + 1, k % ncols + 1
        if mixed_x:
            fig.add_vrect(x0=min(mixed_x) - 0.5, x1=max(mixed_x) + 0.5, fillcolor="#f0f0f0", line_width=0, layer="below", row=r, col=c)
        for gi, (animal, ctype) in enumerate(groups):
            sub = df[(df.animal_id == animal) & (df.cell_type == ctype)][["cell_index", m[0]] + ([open_col] if open_col else [])].dropna(subset=[m[0]])
            if sub.empty:
                continue
            sub = sub.sort_values(m[0])
            n = len(sub)
            jit = (np.arange(n) - (n - 1) / 2) * min(0.11, 0.5 / max(n, 1))
            symbols = ["circle-open" if (open_col and v) else "circle" for v in (sub[open_col] if open_col else [0] * n)]
            fig.add_trace(
                go.Scatter(
                    x=gi + jit,
                    y=sub[m[0]],
                    mode="markers",
                    marker={"size": 8, "color": COL[ctype], "symbol": symbols, "line": {"width": 1.5, "color": COL[ctype] if open_col else "#ffffff"}},
                    customdata=np.c_[sub.cell_index],
                    hovertemplate="cell %{customdata[0]}<br>" + animal + "<br>%{y:.3g} " + m[2] + "<extra></extra>",
                    name=NAME[ctype],
                    legendgroup=ctype,
                    showlegend=(k == 0 and gi in (0, len(groups) - 1)),
                ),
                row=r,
                col=c,
            )
            med = float(sub[m[0]].median())
            fig.add_trace(
                go.Scatter(x=[gi - 0.3, gi + 0.3], y=[med, med], mode="lines", line={"color": INK, "width": 2}, hoverinfo="skip", showlegend=False),
                row=r,
                col=c,
            )
        fig.update_xaxes(tickmode="array", tickvals=list(range(len(groups))), ticktext=ticktext, tickfont={"size": 9.5}, tickangle=0, range=[-0.6, len(groups) - 0.4], showgrid=False, row=r, col=c)
    return fig


def stats_table(rows: list[dict], with_z: bool = False, within_n: str = "3 vs 6") -> str:
    head = (
        "<tr><th class='l' rowspan='2'>Metric</th><th colspan='6'>All cells (descriptive: cells are not independent)</th>"
        f"<th colspan='4'>Inside the mixed mouse ({within_n})</th><th colspan='2'>Same type, different mice</th>"
        + ("<th rowspan='2'>rho with<br>imaged z range</th>" if with_z else "")
        + "</tr><tr><th>n +/\u2212</th><th>median +</th><th>median \u2212</th><th>delta</th><th>p</th><th>q (FDR)</th>"
        "<th>median +</th><th>median \u2212</th><th>delta</th><th>exact p</th><th>delta + vs +</th><th>delta \u2212 vs \u2212</th></tr>"
    )
    body, fam = [], None
    ncol = 13 + (1 if with_z else 0)
    for r in rows:
        if r.get("family") and r["family"] != fam:
            fam = r["family"]
            body.append(f"<tr class='fam'><td colspan='{ncol}'>{esc(fam.capitalize())}</td></tr>")
        hit_all = r["q_all"] < 0.05
        hit_in = r["p_within"] < 0.05
        unit = f" ({esc(r['unit'])})" if r["unit"] else ""
        body.append(
            "<tr>"
            f"<td class='l'>{esc(r['label'])}{unit}</td>"
            f"<td>{r['n_pos']}/{r['n_neg']}</td><td>{num(r['med_pos'])}</td><td>{num(r['med_neg'])}</td>"
            f"<td>{num(r['delta_all'])}</td><td>{pval(r['p_all'])}</td>"
            f"<td class='{'hit' if hit_all else ''}'>{pval(r['q_all'])}{' *' if hit_all else ''}</td>"
            f"<td>{num(r['med_w_pos'])}</td><td>{num(r['med_w_neg'])}</td><td>{num(r['delta_within'])}</td>"
            f"<td class='{'hit' if hit_in else ''}'>{pval(r['p_within'])}{' *' if hit_in else ''}</td>"
            f"<td>{num(r['delta_pos_mice'])}</td><td>{num(r['delta_neg_mice'])}</td>"
            + (f"<td>{num(r.get('rho_z', np.nan))}</td>" if with_z else "")
            + "</tr>"
        )
    return f"<div class='wrapx'><table>{head}{''.join(body)}</table></div>"


STATS_NOTE = (
    "<p class='caption'>delta is Cliff's delta: +1 means every Penk+ value is above every Penk\u2212 value, 0 means complete overlap. "
    "p is a two-sided Mann-Whitney U test; q is the Benjamini-Hochberg adjustment over the rows of the table; * marks q &lt; 0.05 "
    "(all cells) or exact p &lt; 0.05 (mixed mouse, not adjusted). \u201cSame type, different mice\u201d compares the mixed mouse's cells "
    "with cells of the same type from the other mice: values near 0 mean mice do not differ for that metric.</p>"
)


# --------------------------------------------------------------------------
# Ephys page
# --------------------------------------------------------------------------
def build_ephys(d: Path) -> str:
    e = pd.read_csv(d / "ephys_cells.csv")
    arr = json.loads((d / "ephys_arrays.json").read_text())
    st = json.loads((d / "stats.json").read_text())
    age = st["age_days"]
    mets = [(r["metric"], r["label"], r["unit"]) for r in st["ephys"]]
    by = {r["metric"]: r for r in st["ephys"]}
    mix = e[e.animal_id == MIXED]

    def vals(col, t):
        return ", ".join(f"{float(v):g}" for v in sorted(mix.loc[mix.cell_type == t, col]))

    n_q = sum(r["q_all"] < 0.05 for r in st["ephys"])
    ho, hoq = st["held_out"], st["held_out_qc_pass"]
    hm = st["held_out_matlab"]
    n_pairs = sum(1 for a in ho["test"] if a["cell_type"] == POS for b in ho["test"] if b["cell_type"] == NEG)
    n_right = sum(1 for a in ho["test"] if a["cell_type"] == POS for b in ho["test"] if b["cell_type"] == NEG and a["score"] > b["score"])
    rin_ratio = (e.leg_rin / e.rev_rin_hyp)
    parts: list[str] = []
    parts.append(
        f"<p class='sub'>Whole-cell current-clamp recordings from retrosplenial cortex, mostly layer 2/3 where recorded, Penk-Cre x tdTomato mice, 2021-22. "
        f"Review of processing and of the Penk+ / Penk\u2212 comparison. Built {date.today().isoformat()} from the raw WaveSurfer files.</p>"
    )
    parts.append(key_html())

    # ---- Summary ----
    parts.append(
        "<h2>Summary and assessment (2026-12-23)</h2><div class='summary'>"
        "<p><b>Are Penk+ and Penk\u2212 cells different?</b> In how they fire, probably, but these data do not establish it. Resting potential also differs; for the other passive properties nothing holds up.</p><ul>"
        f"<li>Over all 37 cells, {n_q} of {len(mets)} metrics differ at q &lt; 0.05. That comparison cannot be taken at face value: four mice gave only Penk+ cells and one gave only "
        "Penk\u2212 cells, so cell type is mixed up with mouse, recording day and age (P42 to P84).</li>"
        f"<li>One mouse (CAA-1117044, P{age[MIXED]}) gave both types on the same day: 3 Penk+ and 6 Penk\u2212. Inside it, every Penk+ cell reaches a higher maximum spike count than every Penk\u2212 cell "
        f"({vals('rev_maxsp', POS)} against {vals('rev_maxsp', NEG)} spikes in 1 s). The Penk+ cells also have a shorter first inter-spike interval "
        f"(median {num(by['rev_isi_first']['med_w_pos'])} against {num(by['rev_isi_first']['med_w_neg'])} ms), a lower spike threshold "
        f"({num(by['rev_ap1_threshold']['med_w_pos'])} against {num(by['rev_ap1_threshold']['med_w_neg'])} mV) and a more negative resting potential; "
        "spike half-width and repolarisation rate go the same way as in the pooled data. With 3 against 6 cells the smallest p a single metric can reach is 0.024, so no single metric is established by this mouse.</li>"
        f"<li>One test uses all {len(mets)} metrics at once: a score fitted on the five single-type mice and applied unchanged to the mixed mouse "
        f"puts the Penk+ cell above the Penk\u2212 cell in {n_right} of {n_pairs} pairs (AUC {ho['auc']:.2f}; exact p = {ho['p_one_sided']:.3f} one-sided, {ho['p_two_sided']:.3f} two-sided). "
        f"Leaving out the five recordings that fail the quality check gives AUC {hoq['auc']:.2f} (p = {hoq['p_one_sided']:.3f} one-sided, {hoq['p_two_sided']:.3f} two-sided).</li>"
        f"<li>That result depends on the metric list. The {len(mets)} metrics were settled after a first look at the comparison that included the mixed mouse, so they are not a blind choice. "
        f"With the {len(hm['features'])} ephys metrics of the 2022 MATLAB analysis, which were not picked for this test, the score still orders the cells the same way but less clearly "
        f"(AUC {hm['auc']:.2f}, p = {hm['p_one_sided']:.3f} one-sided, {hm['p_two_sided']:.3f} two-sided). The direction is stable; significance at 0.05 is not.</li>"
        "<li>For the firing measures, cells of the same type look alike across mice, which is what a cell-type difference predicts. Three pooled differences do not hold inside the mixed mouse and look like mouse or batch effects: "
        "capacitance, spike peak, and part of the half-width difference (the Penk\u2212 cells of the Penk\u2212-only mouse, the oldest at P84, have broader spikes than the Penk\u2212 cells of the mixed mouse).</li>"
        "<li>No difference: input resistance, sag, rheobase, spike amplitude, upstroke, adaptation index, latency to first spike.</li></ul>"
        "<p><b>How strong is this?</b> Suggestive. The evidence that is free of the mouse confound rests on three Penk+ cells in one mouse. It is consistent across metrics and with the other mice, "
        "but it would take two or three more mice with both types recorded on the same day to make it firm.</p>"
        "<p><b>Is the processing sound?</b> The 2022 MATLAB numbers are reproduced exactly from the raw files here, so they are what the code says they are. Three things in them are wrong or misleading: "
        f"input resistance uses a baseline window that overlaps the response (legacy Rin is {num(float(rin_ratio.median()))} of the corrected value at the median, and the error varies from cell to cell: "
        f"{num(float(rin_ratio.min()))} to {num(float(rin_ratio.max()))}); spike shape is measured after a 1 kHz low-pass filter; and the legacy after-hyperpolarisation depends on the interval to the next spike. "
        "The Python code in <code>src/hm2p/patching</code> had further errors of its own. It was corrected on 2026-12-26 and now gives the corrected values of this report in all 37 cells. Details below.</p>"
        "<p><b>What Penk\u2212 means here.</b> Penk\u2212 cells are tdTomato-negative neighbours of the Penk+ cells in the reporter mouse. They are not the virus-labelled Penk\u207bCamKII+ population of the imaging experiments, "
        "and nothing in these data says what they are beyond having been filled and found pyramidal.</p></div>"
    )

    # ---- Data ----
    rows = []
    sites = pd.read_csv(REPO / "metadata" / "patching" / "cells.csv", encoding="latin-1")
    sites = sites[sites.cell_index.isin(e.cell_index)]
    n_noarea = int((sites.area.isna() | sites.layer.isna()).sum())
    n_other = int((sites.area.notna() & sites.layer.notna() & ~((sites.area == "RSPd") & (sites.layer == "L23"))).sum())
    located = e.merge(sites[["cell_index", "depth_pial", "layer"]], on="cell_index", validate="one_to_one")
    mixed = located[located.animal_id == MIXED]

    def depths(t):
        return ", ".join(f"{v:.0f}" for v in sorted(mixed.loc[mixed.cell_type == t, "depth_pial"].dropna()))

    n_nodepth = int(mixed.depth_pial.isna().sum())
    depth_p = exact_rank_p(*(mixed.loc[mixed.cell_type == t, "depth_pial"].dropna().to_numpy() for t in (POS, NEG)))
    l23 = located.loc[located.layer == "L23", "depth_pial"].dropna()
    depth_corr = [
        spearmanr(*located.loc[located.cell_type == t, ["depth_pial", k]].dropna().to_numpy().T).pvalue
        for t in (POS, NEG)
        for k in ("rev_maxsp", "rev_isi_first", "rev_ap1_threshold", "rev_ap1_halfwidth")
    ]
    animals = pd.read_csv(REPO / "metadata" / "patching" / "animals.csv", dtype=str)
    for a in animals.itertuples():
        s = e[e.animal_id == a.animal_id]
        protocols = ", ".join(sorted({name.split("_")[0] for name in s.iv_file}))
        rows.append(
            f"<tr><td class='l'>{a.animal_id}</td><td>{a.sex}</td><td>20{a.date_slice[:2]}-{a.date_slice[2:4]}-{a.date_slice[4:]}</td><td>P{age[a.animal_id]}</td>"
            f"<td>{int((s.cell_type == POS).sum())}</td><td>{int((s.cell_type == NEG).sum())}</td><td class='l'>{esc(protocols)}</td></tr>"
        )
    parts.append(
        "<h2>The data</h2><p>37 cells with recordings in six mice. Each cell has up to five files, recorded within a few minutes: Rheobase (30 to 220 pA in 10 pA steps), "
        "IV (\u2212300 to +900 pA in 50 pA steps), Passive (\u221250 to +50 pA in 10 pA steps), Sag (\u2212300 pA, five times) and Ramp. All steps last 1 s with 0.25 s between them, sampled at 20 kHz. "
        "No current monitor was recorded; the second input channel holds noise. Cell 8 has a shorter IV (to +600 pA) and no Sag file.</p>"
        "<table><tr><th class='l'>Mouse</th><th>Sex</th><th>Recorded</th><th>Age</th><th>Penk+ cells</th><th>Penk\u2212 cells</th><th class='l'>IV protocol file</th></tr>"
        + "".join(rows)
        + "</table><p class='caption'>Cell type is confounded with mouse in every mouse but CAA-1117044. The Penk\u2212 cells were also recorded last (March and April 2022). "
        "IV, IV2 and IV3 are the names of the protocol files; all run \u2212300 to +900 pA in 50 pA steps except the one IV3 recording of cell 8 (\u2212100 to +600 pA).</p>"
        "<h3>Where the cells were</h3>"
        f"<p>{n_noarea} cells, including all nine of the mixed mouse, have no area or layer in <code>cells.csv</code>. The mixed mouse's cells are all in retrosplenial cortex (confirmed 2026-12-25); their layer and subdivision are not recorded. "
        f"{n_other} other cells are logged as layer 1 or as agranular retrosplenial cortex (RSPagl), not layer 2/3 of RSPd. No cell was left out for its area or layer.</p>"
        f"<p>Soma depth below the pia, noted at tracing, is a partial check on layer. In the mixed mouse it is {depths(POS)} \u00b5m for the Penk+ cells and {depths(NEG)} \u00b5m for the Penk\u2212 cells "
        f"({n_nodepth} Penk\u2212 cells have none). The two overlap (exact p = {depth_p:.2f}), and all lie within the {l23.min():.0f} to {l23.max():.0f} \u00b5m of the cells logged as layer 2/3. "
        f"Over all mice, maximum spike count, first inter-spike interval, spike threshold and half-width do not correlate with depth within either type (all p &gt; {np.floor(min(depth_corr) * 100) / 100:.2f}). "
        "A difference in layer is therefore an unlikely explanation for the firing difference in the mixed mouse, but it cannot be excluded from these records.</p>"
    )

    # ---- Processing review ----
    ex = "33"
    tr = np.array(arr[ex]["passive_trace"])
    t = np.arange(len(tr)) / 2.0 - 125.0
    f1 = make_subplots(rows=1, cols=2, column_widths=[0.58, 0.42], subplot_titles=["Cell 33, \u221250 pA step of the Passive file", "Input resistance: legacy against corrected"])
    f1.add_trace(go.Scatter(x=t, y=tr, mode="lines", line={"color": INK, "width": 1.5}, name="Vm", showlegend=False, hovertemplate="%{x:.0f} ms<br>%{y:.1f} mV<extra></extra>"), row=1, col=1)
    top = float(tr.max())
    for y_off, lab, wins in (
        (2.2, "legacy windows", [(-125, 125, "baseline"), (375, 625, "steady state")]),
        (1.0, "corrected windows", [(-100, 0, "baseline"), (750, 1000, "steady state")]),
    ):
        for x0, x1, wl in wins:
            f1.add_trace(go.Scatter(x=[x0, x1], y=[top + y_off] * 2, mode="lines", line={"color": INK if "legacy" in lab else MUTED, "width": 5}, hoverinfo="skip", showlegend=False), row=1, col=1)
            f1.add_annotation(x=(x0 + x1) / 2, y=top + y_off + 0.45, text=f"{lab.split()[0]} {wl}", showarrow=False, font={"size": 11}, row=1, col=1)
    f1.add_vline(x=0, line={"color": "#bdbdbd", "dash": "dot"}, row=1, col=1)
    f1.update_xaxes(title_text="time from step onset (ms)", range=[-260, 1130], row=1, col=1)
    f1.update_yaxes(title_text="mV", row=1, col=1)
    lim = float(max(e.leg_rin.max(), e.rev_rin_hyp.max()) * 1.05)
    f1.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line={"color": "#bdbdbd", "dash": "dash"}, hoverinfo="skip", showlegend=False), row=1, col=2)
    for ctype in (POS, NEG):
        s = e[e.cell_type == ctype]
        f1.add_trace(
            go.Scatter(x=s.rev_rin_hyp, y=s.leg_rin, mode="markers", name=NAME[ctype], marker={"size": 9, "color": COL[ctype], "line": {"width": 1.5, "color": "#fff"}},
                       customdata=np.c_[s.cell_index], hovertemplate="cell %{customdata[0]}<br>corrected %{x:.0f} M\u03a9<br>legacy %{y:.0f} M\u03a9<extra></extra>"),
            row=1, col=2,
        )
    f1.update_xaxes(title_text="corrected Rin, hyperpolarising steps (M\u03a9)", row=1, col=2)
    f1.update_yaxes(title_text="legacy Rin (M\u03a9)", row=1, col=2)

    findings = [
        ("Input resistance baseline overlaps the response",
         "<code>penk-patching/ephys/ephys_intr.m:172</code>, copied to <code>src/hm2p/patching/protocols.py:304</code>",
         "Each sweep is cut to start 125 ms before its step. The baseline is then taken as the first 250 ms of the sweep, which includes the first 125 ms of the response. "
         "The fit also runs through the depolarising steps, where the response is larger (median depolarising / hyperpolarising slope "
         f"{num(float(e.rev_rectif.median()))}) and where {int(e.qc_passive_spiked.sum())} cells fire. The two errors pull in opposite directions, so the bias differs from cell to cell.",
         "Verified on the raw traces; legacy values reproduced exactly, then recomputed with a correct baseline. Python: fixed 2026-12-26."),
        ("Capacitance inherits the Rin error", "<code>procPC.m:249</code>", "tau / Rin with the biased Rin. The legacy p = 0.002 for capacitance is partly this.", "Recomputed."),
        ("Spike shape measured after a 1 kHz low-pass filter", "<code>ephys_intr.m:15-21</code>, <code>protocols.py:36-38</code>",
         f"Half-width is not affected here because the spikes are slow (median {num(float(e.rev_ap1_halfwidth.median()))} ms unfiltered, {num(float(e.rev_ap1_halfwidth_1k.median()))} ms filtered), "
         f"but the maximum upstroke is reduced from {num(float(e.rev_ap1_upstroke.median()))} to {num(float(e.rev_ap1_upstroke_1k.median()))} V/s.",
         "Same spike measured with and without the filter."),
        ("PANDORA run with the wrong sample rate", "<code>ephys/sp_parameters_pandora.m</code>, <code>procPC.m:276-299</code>",
         "PANDORA is told 10 kHz; the data are 20 kHz. The code then multiplies slope by 2 and divides half-width by 2. The corrected numbers agree with an independent measurement on the filtered trace "
         "(half-width and upstroke rank correlation 1.00), so the hand correction is right.", "Independent re-measurement."),
        ("Legacy after-hyperpolarisation depends on firing rate", "<code>procPC.m:285</code>",
         "PANDORA takes the minimum after the second spike up to the next spike. Penk\u2212 cells have longer intervals, so the minimum has longer to develop. Measured in a fixed 10 ms window after the first spike, "
         f"the difference is not there (p = {pval(by['rev_ap1_ahp']['p_all'])}).", "Recomputed with a fixed window."),
        ("\u201cHalf Vm\u201d is not a separate property", "<code>procPC.m:283</code>", "It is threshold plus half the amplitude (rank correlation 0.99 with that sum). Its legacy p-value restates the threshold difference.", "Recomputed."),
        ("Spike detector uses half the sweep maximum", "<code>ephys/spike_times.m</code>, <code>src/hm2p/patching/ephys.py:147</code>",
         "Any sweep whose maximum is above 0 mV has at least one \u201cspike\u201d, and spikes that peak below half the largest are missed. With a detector based on peak height and prominence the maximum spike count changes in "
         f"{int((e.rev_maxsp != e.leg_maxsp).sum())} of 37 cells (largest change {int((e.rev_maxsp - e.leg_maxsp).abs().max())} spikes). Rheobase is identical in all cells.", "Both detectors run on every sweep."),
        ("Rheobase is censored at 30 pA", "Rheobase protocol", f"{int(e.qc_rheo_floor.sum())} cells (8 and 18, both Penk+, both depolarised) fire at the first step.", "Read from the stimulus settings."),
        ("Resting potential is averaged over all 25 IV sweeps", "<code>ephys_intr.m:73-76</code>", "The baseline of each sweep is the 125 ms that end the 250 ms gap after the previous step, including after strong firing. The review value uses only the 200 ms before the first step.", "Recomputed."),
        ("Python port: resting potential from the wrong file", "<code>src/hm2p/patching/run.py:94</code>", "Taken from the Passive file with the contaminated 250 ms window instead of the IV file. Differs from MATLAB by up to 9 mV.", "Port run on the raw files. Fixed 2026-12-26."),
        ("Python port: time constant can be absurd", "<code>protocols.py:326-345</code>, <code>run.py:96</code>",
         "Mean of five unbounded exponential fits instead of the first. One fit for cell 4 returns 440,804 ms, which then enters the mean, the capacitance and every downstream table.", "Port run on the raw files. Fixed 2026-12-26."),
        ("Python port: three spike-shape values are different quantities", "<code>src/hm2p/patching/spike_features.py:128-133</code>, <code>run.py:131-145</code>",
         "<code>minVm</code> is the minimum of the whole trace, not the trough after the spike (rank correlation with MATLAB 0.09). <code>maxAHP</code> is an absolute voltage, not a depth (\u22120.16). "
         "<code>maxVmSlope</code> is eFEL's mean rise rate, not the maximum (median 70 against 112 V/s). The spike analysed is from the first sweep with one spike, not the first with two.", "Port run on the raw files. Fixed 2026-12-26."),
        ("Citations", "<code>src/hm2p/patching/ephys.py:11-13</code>, <code>src/hm2p/patching/lr_classify.py:40-41</code>",
         "The filter reference is garbled (\u201cChen, C. & Bhatt, D. H. & Bhatt, D. \u2026 2000\u201d; the MATLAB comment says Chen & Regehr 2000). "
         "In <code>lr_classify.py</code> the DOI 10.3389/fncir.2020.576504 is attributed to \u201cYousuf et al.\u201d; PubMed lists it as Robles et al. 2020, on layer 2/3 pyramidal neurons of granular retrosplenial cortex.", "Checked against PubMed. Fixed 2026-12-26."),
        ("Undeclared dependency", "<code>pyproject.toml</code>", "<code>efel</code> is imported by <code>spike_features.py</code> but is not listed, so the spike-shape step fails in a fresh environment.", "Read. Fixed 2026-12-26: eFEL is no longer used."),
    ]
    frows = "".join(f"<tr><td class='l'><b>{a}</b></td><td class='wrap'>{b}</td><td class='wrap'>{c}</td><td class='wrap'>{dd}</td></tr>" for a, b, c, dd in findings)
    stat_findings = [
        ("\u201cCluster permutation\u201d test says nothing about cell type", "<code>src/hm2p/patching/statistics.py:509-554</code>",
         "Labels are shuffled inside each mouse and the statistic is the pooled median difference over all cells. Only the nine cells of the mixed mouse can change label, the other 28 are fixed, so the null distribution sits on the observed value. "
         "The earlier cell-type report found nothing with this test (no adjusted p below 0.95); that should not be read as evidence of no difference. Fixed 2026-12-26: only the animals with both types are used, and the smallest possible p is reported."),
        ("Mouse-level paired Wilcoxon cannot run", "<code>statistics.py:802-874</code>", "It needs mice with both types. There is one. Still so; the code now says it."),
        ("Mixed model output is degenerate", "<code>statistics.py:379-386</code>", "Random-intercept variance is exactly 0 in 43 of 49 fits; the reported effect is then the contrast inside the mixed mouse with an optimistic standard error. The earlier statement that \u201cnothing survives\u201d with mouse as a random effect rests on these fits. Fixed 2026-12-26: no p-value is given for such a fit. Two rows are wrecked by the 440,804 ms time constant."),
        ("Low-rheobase classification", "<code>src/hm2p/patching/lr_classify.py:113-117</code>",
         "Thresholds are marked approximate and unverified in the code; two of them (half-width 2.0 ms, 15 spikes) fall between this data set's own group medians, so the classification is partly circular. Its enrichment test has the same shuffle defect. Fixed 2026-12-26: the thresholds are labelled as working values, unverified reference ranges are removed, and the test uses the animals with both types."),
        ("Docstrings describe a design that does not exist", "<code>statistics.py:593</code>, <code>scripts/patching/run_patching_celltype.py:9-11</code>", "They state that both cell types are present in every mouse. Fixed 2026-12-26."),
    ]
    srows = "".join(f"<tr><td class='l'><b>{a}</b></td><td class='wrap'>{b}</td><td class='wrap'>{c}</td></tr>" for a, b, c in stat_findings)
    parts.append(
        "<h2>Processing review</h2><p>Every cell was processed three ways from the raw files: with the legacy definitions re-implemented step by step, with the Python port as it was, and with corrected definitions. "
        "The re-implementation matches the 2022 MATLAB table to the last digit for resting potential, rheobase, input resistance and maximum spike count (37 of 37 cells), for sag (all 36 cells that have a Sag file) and to 0.001 ms for the time constant, "
        "so the findings below describe what the legacy code did, not a guess at it.</p>"
        "<p><b>Status, 2026-12-26:</b> everything listed below for <code>src/hm2p/patching</code> has been corrected there. Its line numbers refer to commit e0ad675, before the corrections. "
        "The MATLAB code is kept as it was.</p>"
        + key_html()
        + fig_html(f1, 400)
        + "<p class='caption'>Left: the legacy baseline window runs into the response. Right: each point is a cell; the dashed line is equality.</p>"
        "<h3>Measurement</h3><div class='wrapx'><table><tr><th class='l'>Finding</th><th class='l'>Where</th><th class='l'>What it does</th><th class='l'>How checked</th></tr>" + frows + "</table></div>"
        "<h3>Statistics code</h3><div class='wrapx'><table><tr><th class='l'>Finding</th><th class='l'>Where</th><th class='l'>What it does</th></tr>" + srows + "</table></div>"
    )

    # ---- QC ----
    qrows = []
    for r in e.sort_values("cell_index").itertuples():
        flag = esc(r.qc_reason.strip().rstrip(";")) if isinstance(r.qc_reason, str) and r.qc_reason else ""
        qrows.append(
            f"<tr><td>{r.cell_index}</td><td class='l'>{NAME[r.cell_type]}</td><td class='l'>{r.animal_id}</td><td>{num(r.rev_rmp)}</td><td>{num(r.qc_v0_rheobase)}</td><td>{num(r.qc_v0_passive)}</td>"
            f"<td>{num(r.qc_v0_sag)}</td><td>{num(r.qc_v0_range)}</td><td>{num(r.qc_bridge_mohm)}</td><td>{'yes' if r.qc_passive_spiked else ''}</td><td>{'yes' if r.qc_rheo_floor else ''}</td>"
            f"<td>{num(r.rev_ap1_peak)}</td><td class='l {'hit' if flag else ''}'>{flag}</td></tr>"
        )
    parts.append(
        "<h2>Recording quality</h2><p>There is no access-resistance record. What can be checked from the traces: the membrane potential at the start of each file, how much it moves between files, "
        "the fast voltage jump at step onset (uncompensated series resistance) and spike overshoot. A cell is flagged if it rests above \u221260 mV in the IV file or if its starting potential differs by more than 8 mV between files. "
        f"{len(st['qc_fail_cells'])} cells are flagged: {', '.join(str(c['cell_index']) + ' (' + NAME[c['cell_type']] + ')' for c in st['qc_fail_cells'])}. None is in the mixed mouse. "
        "All statistics are given with and without them.</p><details><summary>Per-cell table</summary><div class='wrapx'><table><tr><th>Cell</th><th class='l'>Type</th><th class='l'>Mouse</th><th>Vm IV</th><th>Vm Rheobase</th><th>Vm Passive</th><th>Vm Sag</th>"
        "<th>range</th><th>bridge error (M\u03a9)</th><th>fired in Passive</th><th>fired at 30 pA</th><th>spike peak (mV)</th><th class='l'>Flag</th></tr>"
        + "".join(qrows)
        + "</table></div></details>"
    )

    # ---- Results ----
    parts.append("<h2>Penk+ against Penk\u2212</h2><h3>Corrected metrics</h3>" + stats_table(st["ephys"]) + STATS_NOTE)
    short = {
        "rev_rin_hyp": "Input resistance",
        "rev_cap": "Capacitance",
        "rev_rheo": "Rheobase",
        "rev_maxsp": "Maximum spikes in 1 s",
        "rev_fi_gain": "F-I gain",
        "rev_isi_first": "First inter-spike interval",
        "rev_adapt": "Adaptation index",
        "rev_ap1_latency": "Latency to first spike",
    }
    fig = strip_grid(e, [(c, short.get(c, lab), u) for c, lab, u in mets], GROUPS, age, ncols=5, open_col="qc_fail")
    parts.append(
        "<h3>Every cell, by mouse</h3>"
        + key_html("<span>open circle: failed the recording check</span><span>black bar: group median</span><span>grey band: the mixed mouse</span>")
        + fig_html(fig, 1080)
        + "<p class='caption'>Columns are mice (last four digits of the ID, age below). The four mice on the left gave only Penk+ cells, the one on the right only Penk\u2212 cells. "
        "The grey band is the one mouse with both. A cell-type difference shows as a step inside the grey band that matches the step between the outer columns.</p>"
    )

    # F-I and waveforms
    f2 = make_subplots(rows=1, cols=4, subplot_titles=["Spikes per 1 s step, all cells", "Mixed mouse only", "First spike at rheobase, all cells", "Mixed mouse only"], horizontal_spacing=0.05)
    for col, subset in ((1, e), (2, mix)):
        for ctype in (POS, NEG):
            cur, mat = None, []
            for r in subset[subset.cell_type == ctype].itertuples():
                a = arr[str(r.cell_index)]
                x, y = np.array(a["iv_amps"]), np.array(a["iv_counts"])
                keep = x >= 0
                f2.add_trace(go.Scatter(x=x[keep], y=y[keep], mode="lines", line={"color": COL[ctype], "width": 1}, opacity=0.35, showlegend=False,
                                        hovertemplate=f"cell {r.cell_index}<br>" + "%{x:.0f} pA<br>%{y} spikes<extra></extra>"), row=1, col=col)
                if len(x) == 25:
                    cur = x[keep]
                    mat.append(y[keep])
            f2.add_trace(go.Scatter(x=cur, y=np.median(mat, axis=0), mode="lines", line={"color": COL[ctype], "width": 3}, name=f"{NAME[ctype]} median", legendgroup=ctype, showlegend=(col == 1),
                                    hovertemplate=NAME[ctype] + " median<br>%{x:.0f} pA<br>%{y:.1f} spikes<extra></extra>"), row=1, col=col)
        f2.update_xaxes(title_text="injected current (pA)", row=1, col=col)
    f2.update_yaxes(title_text="spikes", row=1, col=1)
    tw = np.arange(300) / 20.0 - 3.0
    for col, subset in ((3, e), (4, mix)):
        for ctype in (POS, NEG):
            mat = []
            for r in subset[subset.cell_type == ctype].itertuples():
                w = np.array(arr[str(r.cell_index)].get("ap1_wave", []))
                if len(w) != 300:
                    continue
                mat.append(w)
                f2.add_trace(go.Scatter(x0=-3.0, dx=0.05, y=w, mode="lines", line={"color": COL[ctype], "width": 1}, opacity=0.3, showlegend=False,
                                        hovertemplate=f"cell {r.cell_index}<br>" + "%{x:.2f} ms<br>%{y:.1f} mV<extra></extra>"), row=1, col=col)
            f2.add_trace(go.Scatter(x=tw, y=np.median(mat, axis=0), mode="lines", line={"color": COL[ctype], "width": 3}, showlegend=False, hoverinfo="skip"), row=1, col=col)
        f2.update_xaxes(title_text="time from threshold (ms)", range=[-1.5, 9], row=1, col=col)
    f2.update_yaxes(title_text="mV", row=1, col=3)
    parts.append(
        "<h3>Firing against current, and spike shape</h3>" + key_html("<span>thin line: one cell</span><span>thick line: median of the type</span>") + fig_html(f2, 430)
        + "<p class='caption'>Thin lines are cells, thick lines the median of each type. Nearly all cells stop firing through the step at high current (depolarisation block), so the count falls again; "
        "Penk\u2212 cells peak lower and earlier. Spikes are unfiltered and aligned at threshold.</p>"
    )

    # Example traces in the mixed mouse
    order = list(mix[mix.cell_type == POS].cell_index) + list(mix[mix.cell_type == NEG].cell_index)
    titles = []
    for ci in order:
        r = mix[mix.cell_index == ci].iloc[0]
        a = arr[str(ci)]["iv_traces"].get("rheo2")
        titles.append(f"cell {ci} {NAME[r.cell_type]}, +{a['amp']:.0f} pA")
    f3 = make_subplots(rows=3, cols=3, subplot_titles=titles, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.03, vertical_spacing=0.1)
    for k, ci in enumerate(order):
        r = mix[mix.cell_index == ci].iloc[0]
        v = np.array(arr[str(ci)]["iv_traces"]["rheo2"]["v"])
        f3.add_trace(go.Scatter(x0=-125, dx=0.5, y=v, mode="lines", line={"color": COL[r.cell_type], "width": 1.2}, showlegend=False,
                                hovertemplate="%{x:.0f} ms<br>%{y:.1f} mV<extra></extra>"), row=k // 3 + 1, col=k % 3 + 1)
    f3.update_xaxes(title_text="time from step onset (ms)", row=3)
    f3.update_yaxes(title_text="mV", col=1)
    parts.append(
        "<h3>The nine cells of the mixed mouse</h3>" + fig_html(f3, 620)
        + "<p class='caption'>Response to the IV step 100 pA above each cell's first spiking step. Top row: the three Penk+ cells. Traces are drawn at 2 kHz, so spike peaks are approximate. "
        f"The Penk+ cells fire more spikes at this drive. Two of the three start with a short first interval ({vals('rev_isi_first', POS)} ms); "
        f"five of the six Penk\u2212 cells do not ({vals('rev_isi_first', NEG)} ms). Over all mice the first interval is under 25 ms in "
        f"{int((e[e.cell_type == POS].rev_isi_first < 25).sum())} of {int((e.cell_type == POS).sum())} Penk+ cells and "
        f"{int((e[e.cell_type == NEG].rev_isi_first < 25).sum())} of {int((e.cell_type == NEG).sum())} Penk\u2212 cells.</p>"
    )

    # Held-out score
    f4 = go.Figure()
    f4.add_vrect(x0=3.5, x1=5.5, fillcolor="#f0f0f0", line_width=0, layer="below")
    pts = [dict(p, animal_id=MIXED) for p in ho["test"]] + ho["train"]
    sdf = pd.DataFrame(pts)
    n_low = int((sdf[sdf.cell_type == POS].score <= sdf[sdf.cell_type == NEG].score.max()).sum())
    for gi, (animal, ctype) in enumerate(GROUPS):
        s = sdf[(sdf.animal_id == animal) & (sdf.cell_type == ctype)].sort_values("score")
        n = len(s)
        jit = (np.arange(n) - (n - 1) / 2) * 0.09
        f4.add_trace(go.Scatter(x=gi + jit, y=s.score, mode="markers", marker={"size": 10, "color": COL[ctype], "line": {"width": 1.5, "color": "#fff"}}, name=NAME[ctype], legendgroup=ctype,
                                showlegend=gi in (0, 6), customdata=np.c_[s.cell_index], hovertemplate="cell %{customdata[0]}<br>score %{y:.2f}<extra></extra>"))
    f4.update_xaxes(tickmode="array", tickvals=list(range(7)), ticktext=[group_label(a, t, age) for a, t in GROUPS], showgrid=False)
    f4.update_yaxes(title_text="score (higher = more Penk+-like)")
    f4.add_annotation(x=4.5, y=1.02, yref="paper", text="held out: not used to fit the score", showarrow=False)
    wrows = "".join(
        f"<tr><td class='l'>{esc(by[m]['label'])}</td><td>{num(float(w))}</td></tr>" for m, w in sorted(zip(ho["features"], ho["weights"], strict=True), key=lambda x: -abs(x[1]))
    )
    parts.append(
        "<h3>One test on all metrics: fit on single-type mice, apply to the mixed mouse</h3>"
        "<p>Each metric is standardised with the mean and SD of the 28 cells from the five single-type mice. The score is the projection onto the difference between their Penk+ and Penk\u2212 means. "
        "The mixed mouse does not enter the fit, although the list of metrics was settled after a first look that included it (see the table). If the single-type mice differed only because they are different mice, the score would have no reason to order cells inside a sixth mouse.</p>"
        + key_html("<span>grey band: the mixed mouse, held out</span>")
        + fig_html(f4, 380)
        + f"<p class='caption'>AUC {ho['auc']:.2f} in the mixed mouse ({n_right} of {n_pairs} Penk+/Penk\u2212 pairs in the predicted order). Exact p over the {ho['n_labellings']} possible labellings: {ho['p_one_sided']:.3f} one-sided "
        f"(direction fixed in advance by the fit), {ho['p_two_sided']:.3f} two-sided. Without resting potential among the metrics: AUC {st['held_out_no_rmp']['auc']:.2f}. "
        f"Without the flagged recordings: AUC {hoq['auc']:.2f}, p = {hoq['p_one_sided']:.3f} / {hoq['p_two_sided']:.3f}. "
        f"The Penk+ cells are the more varied group: {n_low} of {int((sdf.cell_type == POS).sum())} score at or below the highest Penk\u2212 cell, while the Penk\u2212 cells sit in a narrow range. "
        "So the difference is carried by a majority of the Penk+ cells, not by all of them.</p>"
        + "<table><tr><th class='l'>Metric list</th><th>metrics</th><th>AUC</th><th>p one-sided</th><th>p two-sided</th><th>AUC, flagged cells out</th><th>p one-sided</th><th>p two-sided</th></tr>"
        + "".join(
            f"<tr><td class='l'>{lab}</td><td>{len(st[k]['features'])}</td><td>{num(st[k]['auc'])}</td><td>{pval(st[k]['p_one_sided'])}</td><td>{pval(st[k]['p_two_sided'])}</td>"
            f"<td>{num(st[k + '_qc_pass']['auc'])}</td><td>{pval(st[k + '_qc_pass']['p_one_sided'])}</td><td>{pval(st[k + '_qc_pass']['p_two_sided'])}</td></tr>"
            for k, lab in (
                ("held_out", "This report (settled after the first look)"),
                ("held_out_first_look", "Every metric in the first look"),
                ("held_out_matlab", "2022 MATLAB analysis, as saved in its metrics.csv"),
            )
        )
        + "</table><p class='caption'>The same test with three metric lists. The MATLAB list was not picked for this test, but it carries the measurement errors described above (input resistance, capacitance).</p>"
        "<details><summary>Weights of the score</summary><table><tr><th class='l'>Metric</th><th>weight</th></tr>" + wrows + "</table></details>"
    )

    parts.append(
        "<h3>Without the flagged recordings</h3>" + stats_table(st["ephys_qc_pass"])
        + "<h3>Legacy definitions, same tests</h3>" + stats_table(st["ephys_legacy"])
        + "<p class='caption'>The legacy input-resistance and capacitance columns carry the baseline error described above.</p>"
    )
    rrows = "".join(
        f"<tr><td class='l'>{esc(r['label'])}</td><td>{num(r['rho_penkpos'])}</td><td>{pval(r['p_penkpos'])}</td><td>{num(r['rho_penkneg'])}</td><td>{pval(r['p_penkneg'])}</td></tr>" for r in st["ephys_vs_rmp"]
    )
    parts.append(
        "<h3>Could resting potential explain it?</h3><p>Penk\u2212 cells rest about 3 mV more depolarised (6 mV in the mixed mouse). That may be a property of the cells or a sign of less healthy recordings, "
        "and a depolarised cell has a higher threshold and enters depolarisation block sooner. The table gives the rank correlation of each metric with resting potential inside each cell type. "
        "The held-out test above gives the same AUC with resting potential left out.</p>"
        "<details><summary>Rank correlation with resting potential, within cell type</summary><table><tr><th class='l'>Metric</th><th>rho Penk+</th><th>p</th><th>rho Penk\u2212</th><th>p</th></tr>" + rrows + "</table></details>"
    )

    # Cell browser
    cells = list(e.sort_values("cell_index").cell_index)
    panels = [("rheo_trace", "Rheobase sweep"), ("rheo2", "First spiking IV step + 100 pA"), ("max", "IV step with most spikes"), ("hyp", "IV step at \u2212300 pA")]
    f5 = make_subplots(rows=1, cols=4, subplot_titles=[p[1] for p in panels], shared_yaxes=True, horizontal_spacing=0.02)
    for ci in cells:
        a = arr[str(ci)]
        ctype = e.loc[e.cell_index == ci, "cell_type"].iloc[0]
        for k, (key, _) in enumerate(panels):
            src = a.get("rheo_trace") if key == "rheo_trace" else a.get("iv_traces", {}).get(key)
            v = np.array(src["v"]) if src else np.array([])
            f5.add_trace(go.Scatter(x0=-125, dx=0.5, y=v, mode="lines", line={"color": COL[ctype], "width": 1.1}, visible=(ci == cells[0]), showlegend=False,
                                    name=f"{src['amp']:.0f} pA" if src else "", hovertemplate="%{x:.0f} ms<br>%{y:.1f} mV<extra>%{fullData.name}</extra>"), row=1, col=k + 1)
    buttons = []
    for i, ci in enumerate(cells):
        vis = [False] * (len(cells) * 4)
        vis[i * 4 : i * 4 + 4] = [True] * 4
        r = e[e.cell_index == ci].iloc[0]
        buttons.append({"label": f"cell {ci} {NAME[r.cell_type]} ({r.animal_id[-4:]})", "method": "update", "args": [{"visible": vis}]})
    f5.update_layout(updatemenus=[{"buttons": buttons, "x": 0, "xanchor": "left", "y": 1.25, "yanchor": "top"}])
    f5.update_xaxes(title_text="time from step onset (ms)")
    f5.update_yaxes(title_text="mV", col=1)
    parts.append("<h2>Traces for every cell</h2>" + fig_html(f5, 400) + "<p class='caption'>Choose a cell from the menu. Hover shows the injected current. Traces are drawn at 2 kHz.</p>")

    # ---- Methods ----
    parts.append(
        "<h2>Methods and references</h2><details open><summary>Definitions used for the corrected metrics</summary><ul>"
        "<li>Voltage is the raw 20 kHz trace unless stated. No junction-potential correction.</li>"
        "<li>Resting potential: median of the 200 ms before the first step of the IV file.</li>"
        "<li>Input resistance: slope of steady-state deflection (last 250 ms of the step minus the 100 ms before it) against current, \u221250 to \u221210 pA.</li>"
        "<li>Time constant: single-exponential fit from 0.5 to 100 ms after onset of the \u221250, \u221240 and \u221230 pA steps; median. Capacitance: time constant / input resistance.</li>"
        "<li>Sag: 100 x (steady state \u2212 minimum) / (baseline \u2212 minimum) at \u2212300 pA, mean of five steps.</li>"
        "<li>Spikes: peaks at or above \u221220 mV with at least 15 mV prominence. Threshold: where dV/dt first reaches 20 V/s. Amplitude: peak minus threshold. Half-width: width at half amplitude. "
        "After-hyperpolarisation: threshold minus the minimum in the 10 ms after the peak, or up to the next spike if sooner. Spike shape is from the first spike of the first Rheobase sweep that fires.</li>"
        "<li>First inter-spike interval and adaptation index: IV step two steps (100 pA) above the first spiking IV step, if it has at least four spikes. Adaptation index: mean of (ISI<sub>n+1</sub> \u2212 ISI<sub>n</sub>) / (ISI<sub>n+1</sub> + ISI<sub>n</sub>).</li>"
        "<li>F-I gain: slope over the four IV steps from the first spiking step.</li></ul></details>"
        "<p>Statistics: Mann-Whitney U (exact inside the mixed mouse), Cliff's delta, Benjamini-Hochberg adjustment, exact permutation of labels for the held-out score. All tests are two-sided unless stated.</p><ul>"
        "<li>Mann &amp; Whitney 1947. \u201cOn a test of whether one of two random variables is stochastically larger than the other.\u201d Annals of Mathematical Statistics 18:50-60. doi:10.1214/aoms/1177730491</li>"
        "<li>Cliff 1993. \u201cDominance statistics: ordinal analyses to answer ordinal questions.\u201d Psychological Bulletin 114:494-509. doi:10.1037/0033-2909.114.3.494</li>"
        "<li>Benjamini &amp; Hochberg 1995. \u201cControlling the false discovery rate: a practical and powerful approach to multiple testing.\u201d Journal of the Royal Statistical Society B 57:289-300. doi:10.1111/j.2517-6161.1995.tb02031.x</li>"
        "<li>Spike feature definitions follow Gouwens et al. 2019. \u201cClassification of electrophysiological and morphological neuron types in the mouse visual cortex.\u201d Nature Neuroscience 22:1182-1195. doi:10.1038/s41593-019-0417-0. Code: https://github.com/AllenInstitute/ipfx</li>"
        "<li>Legacy spike analysis: PANDORA toolbox, G\u00fcnay et al. 2009. \u201cDatabase analysis of simulated and recorded electrophysiological datasets with PANDORA's toolbox.\u201d Neuroinformatics 7:93-111. doi:10.1007/s12021-009-9048-z. Code: https://github.com/cengique/pandora-matlab</li>"
        "</ul><p>Scripts: <code>scripts/patching/patching_review_ephys.py</code>, <code>scripts/patching/patching_review_stats.py</code>, <code>scripts/patching/patching_review_report.py</code>.</p>"
    )
    return page("Patching review: electrophysiology", "ephys", "".join(parts))


# --------------------------------------------------------------------------
# Morphology page
# --------------------------------------------------------------------------
def build_morph(d: Path) -> str:
    m = pd.read_csv(d / "morph_cells.csv")
    arr = json.loads((d / "morph_arrays.json").read_text())
    st = json.loads((d / "stats.json").read_text())
    age = st["age_days"]
    groups = [g for g in GROUPS if ((m.animal_id == g[0]) & (m.cell_type == g[1])).any()]
    leg = {r["metric"]: r for r in st["morph_legacy"]}
    rev = {r["metric"]: r for r in st["morph_review"]}
    n_p = int((m.cell_type == POS).sum())
    n_n = int((m.cell_type == NEG).sum())
    hits = [r for r in st["morph_legacy"] if r["p_all"] < 0.05]
    mix = m[m.animal_id == MIXED]

    def vals(col, t):
        return ", ".join(f"{float(v):g}" for v in sorted(mix.loc[mix.cell_type == t, col]))

    parts = [
        f"<p class='sub'>Dendritic reconstructions of the filled cells (confocal, traced in SNT by Benoit). Review of processing and of the Penk+ / Penk\u2212 comparison. Built {date.today().isoformat()} "
        "from the trees saved by the 2022 MATLAB run; the SWC tracings and image stacks are not on this machine.</p>",
        key_html(),
        "<h2>Summary and assessment (2026-12-23)</h2><div class='summary'>"
        "<p><b>Are Penk+ and Penk\u2212 cells different in morphology?</b> There is no evidence that they are, and these reconstructions could not show a moderate difference if there were one.</p><ul>"
        f"<li>{n_p} Penk+ and {n_n} Penk\u2212 cells have usable reconstructions. Of the {len(st['morph_legacy'])} legacy tree metrics, {len(hits)} have p &lt; 0.05 over all cells "
        f"({', '.join(esc(h['label'].lower()) for h in hits)}); none survives correction for {len(st['morph_legacy'])} tests (smallest q = {pval(min(r['q_all'] for r in st['morph_legacy']))}).</li>"
        f"<li>Those {len(hits)} follow how much of each cell was imaged and which mouse it came from. Every reconstruction is cut off in z on both sides of the soma: the dendrites span {num(float(m.rev_z_extent.min()))} to {num(float(m.rev_z_extent.max()))} \u00b5m in z "
        f"(median {num(float(m.rev_z_extent.median()))} \u00b5m), against roughly 200 \u00b5m or more for an intact layer 2/3 basal arbor. The Penk\u2212 cells happen to have a thicker imaged range "
        f"(median {num(rev['rev_z_extent']['med_neg'])} against {num(rev['rev_z_extent']['med_pos'])} \u00b5m), and basal length, branch points, Sholl peak and number of basal dendrites all rise with it "
        f"(rank correlation {num(leg['ml_bas_len']['rho_z'])}, {num(leg['ml_bas_bpoints']['rho_z'])}, {num(leg['ml_bas_shlpeakcr']['rho_z'])}, {num(leg['ml_bas_ntrees']['rho_z'])}).</li>"
        f"<li>Inside the one mouse with both types (3 against 3 cells) there is no difference in the number of basal dendrites ({vals('ml_bas_ntrees', POS)} against {vals('ml_bas_ntrees', NEG)}) "
        f"or basal branch points ({vals('ml_bas_bpoints', POS)} against {vals('ml_bas_bpoints', NEG)}). The Penk+ cells of that mouse have more basal dendrites and branch points than the Penk+ cells of the earlier mice, "
        "which points to a batch difference in filling, imaging or tracing, not to cell type.</li>"
        f"<li>Measured inside the same 24 \u00b5m slab around the soma in every cell, dendritic length, branch points and reach do not differ (all p &gt; {pval(min(r['p_all'] for r in st['morph_review'] if r['family'] == 'slab'))[:4]}).</li>"
        "<li>Soma depth below the pia is the same in both groups.</li></ul>"
        "<p><b>Is the processing sound?</b> The MATLAB metrics are what the TREES toolbox returns for the saved trees, but about half of them are not usable for this comparison: anything that scales with total tree size "
        "is dominated by truncation, and the basal metrics that depend on a root (path length, branch order, Sholl) are computed after the separate basal dendrites are chained into one artificial tree. "
        "The Python code had never been run on real morphology and had errors in the path / Euclidean ratio, branch order, Sholl and the joining of basal dendrites. It was corrected on 2026-12-26: "
        "on the saved trees every tree measure now equals the MATLAB value. Details below.</p></div>",
    ]

    # ---- Data ----
    rows = []
    for animal in dict.fromkeys(g[0] for g in groups):
        s = m[m.animal_id == animal]
        rows.append(f"<tr><td class='l'>{animal}</td><td>P{age[animal]}</td><td>{int((s.cell_type == POS).sum())}</td><td>{int((s.cell_type == NEG).sum())}</td>"
                    f"<td>{num(float(s.rev_z_extent.median()))}</td><td>{num(float(s.ml_bas_ntrees.median()))}</td><td class='l'>{esc(', '.join(sorted(set(s.quality))))}</td></tr>")
    parts.append(
        "<h2>The data</h2><p>28 cells have a <code>morph_data.mat</code> file written by <code>morphology_readout.m</code> in 2022. Each holds the apical tree, the basal dendrites joined into one tree, the soma outline, "
        "the pial surface trace and, where traced, the axon, all after soma subtraction, y flip and rotation to the pia, together with the TREES toolbox statistics. The stored statistics equal the 2022 <code>metrics.csv</code> "
        "to rounding. The first mouse (CAA-1116161, 4 Penk+ cells) has no morphology.</p>"
        "<table><tr><th class='l'>Mouse</th><th>Age</th><th>Penk+ cells</th><th>Penk\u2212 cells</th><th>median imaged z range (\u00b5m)</th><th>median basal dendrites</th><th class='l'>Tracing quality noted</th></tr>"
        + "".join(rows) + "</table>"
    )

    # ---- Processing ----
    prow = "".join(
        f"<tr><td class='l'>{'Apical' if r['metric'].startswith('api') else 'Basal'} {esc(st_label(r['metric']))}</td><td>{num(r['median_matlab'])}</td><td>{num(r['median_port'])}</td>"
        f"<td>{r['n_equal']}/{r['n']}</td><td>{num(r['median_rel_diff_pct'], 1)}</td><td>{num(r['rho'])}</td><td class='l {'hit' if r['n_equal'] < r['n'] else ''}'>{'differs' if r['n_equal'] < r['n'] else 'same'}</td></tr>"
        for r in st["morph_port_vs_matlab"]
    )
    findings = [
        ("Reconstructions are cut off in z on both sides", "data",
         f"The tree reaches the first plane of the image stack in many cells, and on the other side ends at the slice surface (the surface-side range matches the soma depth noted at tracing, rank correlation "
         f"{num(float(pd.Series(m.depth_slice).corr(m.rev_z_below, method='spearman')))}). Total length, branch points, number of basal dendrites and Sholl counts therefore measure how much was imaged."),
        ("Basal dendrites are chained into one tree before statistics", "<code>morphology_readout.m:44-59</code>, <code>cat_tree_sw.m</code>",
         "Each further basal dendrite is attached to the nearest node of the tree built so far. Path length from the root, branch order and Sholl counts (centred on the root of the first basal file, not the soma) "
         "then depend on the number of dendrites and on file order. Legacy basal maximum branch order reaches 14 and maximum path length 658 \u00b5m."),
        ("Sholl \u201cdistance\u201d is a diameter", "<code>stats_tree_sw.m:93,180</code>, <code>procPC.m:349-351</code>", "The TREES Sholl function takes sphere diameters, in 1 \u00b5m steps. The reported peak position is twice the radius."),
        ("Depth (z extent) and width / depth are imaging measures", "<code>procPC.m:345-347</code>", "They report the thickness of the imaged range. The legacy basal depth difference (p = 0.024) is the difference in imaged range."),
        ("Mean path length is a mean over tracing nodes", "<code>stats_tree_sw.m:221</code>, <code>procPC.m:341</code>", "It depends on how densely the tracer placed nodes, and the comment in <code>procPC.m</code> labels it \u201cmean branch length\u201d."),
        ("Superficial extent is partly a tracing convention", "<code>utils/getSurfDist.m</code>", f"It is zero to within 0.001 \u00b5m in {int((m.csv_morph_api_ext_super < 1e-3).sum())} of 28 cells: the surface trace shares points with dendrite tips."),
        ("Python port: morphology cannot be found on disk", "<code>src/hm2p/patching/run.py:332-335</code>, <code>config/patching.yaml</code>",
         "The port looks for <code>morph_dir/&lt;cell_slice_id&gt;</code>. The real layout is date / slice / hemisphere / Tracing / CellN and <code>cell_slice_id</code> is not unique. The config marks <code>morph_dir</code> as a placeholder. "
         "The morphology columns in the existing Python <code>metrics.csv</code> were merged from the MATLAB output (27 cells; cell 5 is missing), and no merge code is in the repository."),
        ("Python port: path / Euclidean ratio inverted", "<code>src/hm2p/patching/morphology.py:519</code>", "MATLAB stores Euclidean / path (0.41 to 0.85); the port computes path / Euclidean (above 1). Rank correlation with MATLAB on the same trees is \u22120.98."),
        ("Python port: branch order defined differently", "<code>morphology.py:400-416</code>", "Order is incremented at the branch node and the root is not counted. Mean branch order differs from MATLAB by a median 13 to 15 %."),
        ("Python port: Sholl differs", "<code>morphology.py:571-645</code>, <code>run.py:193</code>", "Centre is the soma instead of the tree root, radii are 10 \u00b5m apart instead of 0.5 \u00b5m, and crossings are counted from segment end points. Peak crossings differ by a median 20 to 30 %."),
        ("Python port: joining basal trees adds a duplicate edge", "<code>morphology.py:193-199</code>", "The bridge from the previous root is already in the edge list and is appended again, which double-counts its length and adds a false branch point. Not exercised here (needs SWC files)."),
        ("Python port: missing ratios written as 0", "<code>src/hm2p/patching/metrics.py:314,320</code>", "Width / height and width / depth become 0.0 for cells with no morphology, which would enter statistics as real values."),
        ("Undeclared dependency and citation", "<code>pyproject.toml</code>, <code>morphology.py:15-16</code>", "<code>navis</code> is cited and advertised but neither installed nor used; the citation has no journal or DOI."),
    ]
    frows = "".join(f"<tr><td class='l'><b>{a}</b></td><td class='wrap'>{b}</td><td class='wrap'>{c}</td></tr>" for a, b, c in findings)
    parts.append(
        "<h2>Processing review</h2><p><b>Status, 2026-12-26:</b> everything listed below for the Python code has been corrected. Its line numbers refer to commit e0ad675, before the corrections. The MATLAB code is kept as it was.</p>"
        "<div class='wrapx'><table><tr><th class='l'>Finding</th><th class='l'>Where</th><th class='l'>What it does</th></tr>" + frows + "</table></div>"
        "<h3>Corrected Python code against MATLAB on the same 28 saved trees</h3><div class='wrapx'><table><tr><th class='l'>Metric</th><th>MATLAB median</th><th>Python median</th><th>cells equal</th><th>median difference (%)</th><th>rank correlation</th><th class='l'>Verdict</th></tr>"
        + prow + "</table></div><p class='caption'>The tree statistics were run on the trees MATLAB saved, so this checks the metric definitions. File loading, soma subtraction and rotation could only be tested on made-up tracings, because the SWC files are not here. "
        "Sholl circles are placed as MATLAB places them for this comparison (around the root of the tree, as diameters). On new tracings the pipeline differs from MATLAB on purpose: it measures each basal dendrite from its own root instead of joining them, "
        "and centres the Sholl circles on the soma, as radii.</p>"
    )

    # ---- Truncation ----
    order = list(m.sort_values(["cell_type", "animal_id", "cell_index"], ascending=[False, True, True]).cell_index)
    ncol = 7
    nrow = int(np.ceil(len(order) / ncol))
    titles = [f"{ci} {NAME[m.loc[m.cell_index == ci, 'cell_type'].iloc[0]]}" for ci in order]
    fz = make_subplots(rows=nrow, cols=ncol, subplot_titles=titles, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.012, vertical_spacing=0.06)
    fxy = make_subplots(rows=nrow, cols=ncol, subplot_titles=titles, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.012, vertical_spacing=0.05)
    for k, ci in enumerate(order):
        r, c = k // ncol + 1, k % ncol + 1
        a = arr[str(ci)]
        ctype = m.loc[m.cell_index == ci, "cell_type"].iloc[0]
        for key, colour in (("bas", TINT[ctype]), ("api", COL[ctype])):
            p = np.array(a[f"{key}_xyz"])
            fz.add_trace(go.Scattergl(x=p[:, 0], y=p[:, 2], mode="markers", marker={"size": 2.5, "color": colour}, hoverinfo="skip", showlegend=False), row=r, col=c)
            fxy.add_trace(go.Scattergl(x=p[:, 0], y=p[:, 1], mode="markers", marker={"size": 2.2, "color": colour}, hoverinfo="skip", showlegend=False), row=r, col=c)
        sf = np.array(a["surface"])
        keep = np.abs(sf[:, 0]) < 420
        fxy.add_trace(go.Scattergl(x=sf[keep, 0], y=sf[keep, 1], mode="markers", marker={"size": 1.6, "color": "#9a9a9a"}, hoverinfo="skip", showlegend=False), row=r, col=c)
        for f in (fz, fxy):
            f.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker={"size": 7, "color": INK}, hoverinfo="skip", showlegend=False), row=r, col=c)
        for yv in (-12, 12):
            fz.add_hline(y=yv, line={"color": "#9a9a9a", "width": 1, "dash": "dot"}, row=r, col=c)
    fz.update_xaxes(range=[-400, 400], showticklabels=False)
    fz.update_yaxes(range=[-70, 110])
    fz.update_yaxes(title_text="z from soma (\u00b5m)", col=1)
    fxy.update_xaxes(range=[-420, 420], showticklabels=False)
    fxy.update_yaxes(range=[-300, 320])
    fxy.update_yaxes(title_text="\u00b5m", col=1)

    fs = make_subplots(rows=1, cols=4, subplot_titles=["Basal length (\u00b5m)", "Basal branch points", "Number of basal dendrites", "Basal length inside the 24 \u00b5m slab (\u00b5m)"], horizontal_spacing=0.05)
    for k, col in enumerate(["ml_bas_len", "ml_bas_bpoints", "ml_bas_ntrees", "rev_bas_len_slab"]):
        for ctype in (POS, NEG):
            s = m[m.cell_type == ctype]
            fs.add_trace(go.Scatter(x=s.rev_z_extent, y=s[col], mode="markers", name=NAME[ctype], legendgroup=ctype, showlegend=(k == 0),
                                    marker={"size": 9, "color": COL[ctype], "line": {"width": 1.5, "color": "#fff"}}, customdata=np.c_[s.cell_index, s.animal_id],
                                    hovertemplate="cell %{customdata[0]}<br>%{customdata[1]}<br>z range %{x:.0f} \u00b5m<br>%{y:.4g}<extra></extra>"), row=1, col=k + 1)
        rho = (leg.get(col) or rev.get(col))["rho_z"]
        fs.add_annotation(x=0.02, y=0.98, xref=f"x{k + 1 if k else ''} domain", yref=f"y{k + 1 if k else ''} domain", text=f"rho = {rho:.2f}", showarrow=False, xanchor="left")
        fs.update_xaxes(title_text="imaged z range of the dendrites (\u00b5m)", row=1, col=k + 1)
    parts.append(
        "<h2>How much of each cell was imaged</h2>" + key_html("<span>lighter shade: basal dendrites</span><span>black dot: soma</span>")
        + fig_html(fz, 150 * nrow + 60)
        + "<p class='caption'>Side view of every reconstruction: horizontal position against z, with z stretched about fourfold. Dotted lines mark the 24 \u00b5m slab used below. "
        "No cell extends more than about 100 \u00b5m to one side of the soma in z, and many are cut within 20 to 40 \u00b5m on both sides.</p>"
        + key_html()
        + fig_html(fs, 380)
        + "<p class='caption'>Whole-tree measures rise with the imaged z range; the slab measure does not. rho is the Spearman correlation over all 28 cells.</p>"
    )

    # ---- Results ----
    parts.append(
        "<h2>Penk+ against Penk\u2212</h2><h3>Measures added for this review: imaging, soma position, slab around the soma, and extents</h3>"
        + stats_table(st["morph_review"], with_z=True, within_n="3 vs 3") + STATS_NOTE.replace("</p>", " Inside the mixed mouse the smallest possible two-sided p is 0.1.</p>")
    )
    sm = [
        ("rev_z_extent", "Imaged z range", "\u00b5m"), ("ml_bas_ntrees", "Basal dendrites", "count"), ("ml_bas_bpoints", "Basal branch points", "count"), ("ml_bas_len", "Basal length", "\u00b5m"),
        ("ml_api_len", "Apical length", "\u00b5m"), ("ml_api_bpoints", "Apical branch points", "count"), ("rev_bas_len_slab", "Basal length in slab", "\u00b5m"), ("rev_api_len_slab", "Apical length in slab", "\u00b5m"),
        ("rev_bas_bp_slab", "Basal branch points in slab", "count"), ("depth_pial", "Soma depth below pia", "\u00b5m"), ("ml_api_width", "Apical width", "\u00b5m"), ("ml_api_height", "Apical height", "\u00b5m"),
    ]
    parts.append(
        "<h3>Every cell, by mouse</h3>" + key_html("<span>black bar: group median</span><span>grey band: the mixed mouse</span>") + fig_html(strip_grid(m, sm, groups, age, ncols=4), 820)
        + "<p class='caption'>Columns are mice (last four digits of the ID, age below). Basal dendrite and branch-point counts climb from the earliest mouse (6160) to the later ones within the Penk+ cells, "
        "and the Penk+ cells of the mixed mouse sit with its Penk\u2212 cells.</p>"
    )

    # Sholl
    grid = np.arange(0, 301, 5.0)
    fsh = make_subplots(rows=1, cols=4, subplot_titles=["Apical, all cells", "Apical, mixed mouse only", "Basal, all cells", "Basal, mixed mouse only"], horizontal_spacing=0.045)
    col = 0
    for key in ("api", "bas"):
        for subset in (m, mix):
            col += 1
            for ctype in (POS, NEG):
                mat = []
                for r in subset[subset.cell_type == ctype].itertuples():
                    a = arr[str(r.cell_index)]
                    rad = np.array(a[f"{key}_sholl_r"]) / 2.0
                    y = np.interp(grid, rad, np.array(a[f"{key}_sholl_n"]), right=0.0)
                    mat.append(y)
                    fsh.add_trace(go.Scatter(x=grid, y=y, mode="lines", line={"color": COL[ctype], "width": 1}, opacity=0.3,
                                             hovertemplate=f"cell {r.cell_index}<br>" + "%{x:.0f} \u00b5m<br>%{y:.0f} crossings<extra></extra>"), row=1, col=col)
                fsh.add_trace(go.Scatter(x=grid, y=np.median(mat, axis=0), mode="lines", line={"color": COL[ctype], "width": 3},
                                         hovertemplate=NAME[ctype] + " median<br>%{x:.0f} \u00b5m<br>%{y:.1f}<extra></extra>"), row=1, col=col)
            fsh.update_xaxes(title_text="radius from the tree root (\u00b5m)", row=1, col=col)
    fsh.update_yaxes(title_text="crossings", row=1, col=1)
    parts.append(
        "<h3>Sholl profiles as stored by MATLAB</h3>" + key_html("<span>thin line: one cell</span><span>thick line: median of the type</span>") + fig_html(fsh, 400)
        + "<p class='caption'>Diameters converted to radii. The basal profile is centred on the root of the first basal dendrite of the chained tree, not on the soma. "
        "Over all cells the Penk\u2212 basal profile is higher. That is the imaged-range and batch difference described above: inside the mixed mouse the two types overlap "
        f"(basal peak crossings {vals('ml_bas_shlpeakcr', POS)} against {vals('ml_bas_shlpeakcr', NEG)}).</p>"
    )
    parts.append(
        "<h3>All legacy metrics</h3>" + stats_table(st["morph_legacy"], with_z=True, within_n="3 vs 3")
        + f"<h3>Legacy metrics, cells with at least 60 \u00b5m imaged z range ({st['morph_n_z60'][POS]} Penk+, {st['morph_n_z60'][NEG]} Penk\u2212)</h3>"
        + stats_table(st["morph_legacy_z60"], with_z=False, within_n=f"{st['morph_legacy_z60'][0]['n_w_pos']} vs {st['morph_legacy_z60'][0]['n_w_neg']}")
        + "<p class='caption'>Restricting to cells with a comparable imaged range does not remove the batch difference between early and late mice, and nothing reaches q &lt; 0.05.</p>"
    )
    parts.append(
        "<h2>All reconstructions</h2>" + key_html("<span>lighter shade: basal dendrites</span><span>grey: pial surface trace</span><span>black dot: soma</span>")
        + fig_html(fxy, 190 * nrow + 60) + "<p class='caption'>View in the plane of the slice after rotation, pia up. Same scale in every panel (840 \u00b5m wide).</p>"
    )
    parts.append(
        "<h2>Methods and references</h2><ul>"
        "<li>Legacy values: TREES toolbox statistics stored in <code>morph_data.mat</code> by <code>morphology_readout.m</code> / <code>stats_tree_sw.m</code>.</li>"
        "<li>Imaged z range: maximum minus minimum z of the apical and basal nodes; the two sides are measured from the soma centroid.</li>"
        "<li>Slab measures: segments whose midpoint lies within 12 \u00b5m of the soma plane in z (branch points and reach: nodes within 12 \u00b5m). Cells 11 and 25 have less than 12 \u00b5m on one side.</li>"
        "<li>Statistics as on the electrophysiology page. Inside the mixed mouse the comparison is 3 against 3 cells.</li></ul><ul>"
        "<li>Cuntz et al. 2010. \u201cOne rule to grow them all: a general theory of neuronal branching and its practical application.\u201d PLoS Computational Biology 6:e1000877. doi:10.1371/journal.pcbi.1000877. Code: https://www.treestoolbox.org</li>"
        "<li>Sholl 1953. \u201cDendritic organization in the neurons of the visual and motor cortices of the cat.\u201d Journal of Anatomy 87:387-406.</li>"
        "<li>Tracing: Arshadi et al. 2021. \u201cSNT: a unifying toolbox for quantification of neuronal anatomy.\u201d Nature Methods 18:374-377. doi:10.1038/s41592-021-01105-7</li>"
        "<li>Mann &amp; Whitney 1947, Cliff 1993, Benjamini &amp; Hochberg 1995: see the electrophysiology page.</li></ul>"
        "<p>Scripts: <code>scripts/patching/patching_review_morph.py</code>, <code>scripts/patching/patching_review_stats.py</code>, <code>scripts/patching/patching_review_report.py</code>.</p>"
    )
    return page("Patching review: morphology", "morphology", "".join(parts))


def st_label(metric: str) -> str:
    names = {
        "len": "total length", "max_plen": "maximum path length", "bpoints": "branch points", "mpeucl": "Euclidean / path ratio", "maxbo": "maximum branch order",
        "mblen": "mean branch length", "mplen": "mean path length", "mbo": "mean branch order", "width": "width", "height": "height", "depth": "depth",
        "shlpeakcr": "Sholl peak crossings", "shlpeakcrdist": "Sholl peak position",
    }
    return names[metric.split("_", 1)[1]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, default=REPO / "results" / "patching_review")
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "patching")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, build in (("ephys", build_ephys), ("morphology", build_morph)):
        text = build(args.dir)
        (args.out / f"{name}.html").write_text(text, encoding="utf-8")
        print(f"wrote {args.out / (name + '.html')} ({len(text) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
