"""The section of the main-findings page on activity shared between cell bodies.

``section(J)`` takes the content of results/main-findings/data/population.json
(population/page_data.py) and returns the section and what belongs elsewhere on the page. It
reads no file and computes nothing: it picks values out of ``J`` and formats them. Where a
sentence states a conclusion, the function stops (SystemExit) when ``J`` no longer supports
it. build.py imports it; it is not run on its own.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_io import iv, n1, pc, pt, span  # noqa: E402

SERIES = (("total", "Total"), ("residual", "After the model"))
MINUS = "Penk+ minus Penk-negative CamKII+"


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


def card(width: int, title: str, caption: str, table: str) -> str:
    return f'<div class="card w{width}"><h3>{title}</h3><p class="cap">{caption}</p>{table}</div>'


def num(v, d: int = 3) -> str:
    """A number with ``d`` decimals and a true minus sign; a dash where there is none."""
    if v is None:
        return "–"
    text = n1(v, d)
    return (text[1:] if float(text) == 0 and text.startswith("-") else text).replace("-", "−")


def rng(r: dict, d: int = 3, scale: float = 1.0, unit: str = "") -> str:
    return span(r["lo"], r["hi"], d, scale, unit)


def whole(v) -> int:
    """A count, which the file may hold as 13, 13.0 or "13"."""
    return int(float(v))


def of(r: dict, positive: bool = True) -> str:
    """In how many mice the value is above (or below) zero."""
    mice, above = whole(r["mice"]), whole(r["mice_positive"])
    return f"{above if positive else mice - above} of {mice}"


def pick(J: dict, section: str, measure: str, signal: str = "", contrast: str = "", group="soma"):
    """The one result with these labels."""
    found = [
        r
        for r in J["results"]
        if r["section"] == section
        and r["measure"] == measure
        and r.get("group", "") == group
        and r.get("signal", "") == signal
        and r.get("contrast", "") == contrast
    ]
    if len(found) != 1:
        raise SystemExit(
            f"Population: {len(found)} results for {section} / {measure} / {group} / {signal} "
            f"/ {contrast}; one is expected."
        )
    return found[0]


def stop(what: str) -> None:
    raise SystemExit(f"Population: {what} no longer holds: revise it.")


def section(J: dict) -> dict:
    n, x = J["n"], J["extra"]
    k = n["set_size"]
    corr, cond, lev = "correlation", "conditions", "conditions, levels"
    shifted_name = "median over pairs minus that of shifted series"

    # ------------------------------------------------------------------ values and guards
    r = {s: pick(J, corr, "median over pairs", s) for s, _ in SERIES}
    r0 = {s: pick(J, corr, "median over pairs of shifted series", s) for s, _ in SERIES}
    above = {s: pick(J, corr, shifted_name, s) for s, _ in SERIES}
    ctrl = {s: pick(J, corr, "median over pairs", s, group="control") for s, _ in SERIES}
    ctrl0 = {
        s: pick(J, corr, "median over pairs of shifted series", s, group="control")
        for s, _ in SERIES
    }
    ctrl_above = {s: pick(J, corr, shifted_name, s, group="control") for s, _ in SERIES}
    removed = pick(J, corr, "median over pairs, total minus residual")
    plain = pick(
        J, corr, "median over pairs, ranks of rate minus prediction (not used)", "residual"
    )
    less = {
        s: pick(J, corr, "cell bodies minus control ROIs at the same distances", s)
        for s, _ in SERIES
    }
    rho = {s: pick(J, "distance", "rank correlation of r with distance", s) for s, _ in SERIES}
    if not all(above[s]["lo"] > 0 for s in above):
        stop("that cell bodies are more correlated than shifted series")
    if not removed["lo"] > 0:
        stop("that the model removes part of the correlation")
    if not all(v["est"] < 0 for v in less.values()):
        stop("that cell bodies are no more correlated than control ROIs at the same distance")
    if not all(v["lo"] < 0 < v["hi"] for v in rho.values()):
        stop("that the correlation does not depend on distance")
    if not r["total"]["est"] < 0.1:
        stop("that cell bodies share little activity")

    def dim(measure, s):
        return pick(J, "dimension", measure, s)

    pr = {s: dim(f"participation ratio of {k} cells", s) for s, _ in SERIES}
    pr0 = {s: dim(f"participation ratio of {k} cells, shifted", s) for s, _ in SERIES}
    pr_d = {s: dim("participation ratio minus shifted", s) for s, _ in SERIES}
    eig = {s: dim("eigenvalues above those of shifted cells", s) for s, _ in SERIES}
    held = {
        s: [
            dim(f"held-out share of variance predicted through {q} dimensions", s)
            for q in range(1, 6)
        ]
        for s, _ in SERIES
    }
    held0 = {s: dim("the same through 1 dimension for shifted cells", s) for s, _ in SERIES}
    stops = {
        s: dim("dimensions at which the held-out prediction stops improving", s) for s, _ in SERIES
    }
    stops0 = {s: dim("the same for shifted cells", s) for s, _ in SERIES}
    if not all(v["hi"] < 0 for v in pr_d.values()):
        stop(f"that the participation ratio of {k} cells is below that of shifted cells")
    if not pr["total"]["est"] > 0.75 * k:
        stop(f"that {k} cell bodies are close to independent")
    if not all(held[s][0]["est"] > held0[s]["est"] for s in held):
        stop("that the other cells predict a cell better than shifted cells do")

    ev = pick(J, "events", "population events per minute")
    ev0 = pick(J, "events", "population events per minute, shifted")
    ev_d = pick(J, "events", "share of bins that are events minus shifted")
    size = pick(J, "events", f"active cells of {k} in a population event")
    if not ev_d["lo"] > 0:
        stop("that population events are more frequent than for shifted cells")
    if round(pick(J, "events", f"threshold (active cells of {k})")["est"]) != 2:
        stop("that a population event is three or more cells")

    light = {s: pick(J, cond, "median r minus shifted", s, "light minus dark") for s, _ in SERIES}
    move = {s: pick(J, cond, "median r minus shifted", s, "moving minus still") for s, _ in SERIES}
    marked = pick(
        J,
        "conditions, tether periods marked",
        "median r minus shifted",
        "residual",
        "light minus dark",
    )
    level = {
        c: {s: pick(J, lev, "median r minus shifted", s, c) for s, _ in SERIES}
        for c in ("dark", "light", "still", "moving")
    }
    pr_light = pick(J, cond, "participation ratio minus shifted", "residual", "light minus dark")
    ev_light = pick(J, cond, "share of event bins minus shifted", "", "light minus dark")
    ev_rate = {c: pick(J, lev, "population events per minute", "", c) for c in ("dark", "light")}
    if not (light["residual"]["hi"] < 0 and marked["hi"] < 0):
        stop("that the residual correlation is lower with the lights on")
    if not light["total"]["est"] < 0:
        stop("that the total correlation is lower with the lights on")
    if not all(v["lo"] < 0 < v["hi"] for v in move.values()):
        stop("that still and moving do not differ")
    if not ev_light["lo"] < 0 < ev_light["hi"]:
        stop("that population events beyond the shifted rate are alike in light and dark")

    types = [q for q in J["results"] if q["section"].startswith("cell types")]
    by_cell = {
        s: pick(J, "cell types, over cells", f"median r of a cell with the others, {s}", "", MINUS)
        for s, _ in SERIES
    }
    pr_type = pick(
        J, "cell types, one value per mouse", "participation ratio of a set, total", "", MINUS
    )
    if not all(q["lo"] < 0 < q["hi"] for q in types if "lo" in q):
        stop("that the cell types do not differ over cells")
    if not all(q["p_mouse"] >= 0.05 for q in types):
        stop("that the cell types do not differ per mouse")

    # ------------------------------------------------------------------ tables
    pair_table = html_table(
        [
            "ROIs",
            "Series",
            "Median r over pairs",
            "95 % interval",
            "Shifted in time",
            "Above shifted, mice",
            "Recordings",
            "Mice",
        ],
        [
            [
                name,
                label,
                num(a[s]["est"]),
                rng(a[s]),
                num(b[s]["est"]),
                of(c[s]),
                whole(a[s]["recordings"]),
                whole(a[s]["mice"]),
            ]
            for name, a, b, c in (
                ("Cell bodies", r, r0, above),
                ("Control ROIs", ctrl, ctrl0, ctrl_above),
            )
            for s, label in SERIES
        ],
    )
    by_bin = {
        (q["group"], q["signal"], q["under_30_px"], q.get("um_from")): q
        for q in J["distance"]["mean"]
    }
    edges = n["distance_edges_um"]

    def dist_row(label, under, lo):
        cells = [by_bin.get((g, s, under, lo), {}) for g in ("soma", "control") for s, _ in SERIES]
        out = [label]
        for q in cells:
            out += [num(q.get("r_mean")), num(q.get("null_mean"))]
        return [*out, whole(cells[0].get("pairs", 0))]

    dist_table = html_table(
        [
            "Distance between the centres",
            "Cell bodies, total",
            "cells exchanged",
            "Cell bodies, after the model",
            "cells exchanged",
            "Control ROIs, total",
            "cells exchanged",
            "Control ROIs, after the model",
            "cells exchanged",
            "Pairs of cell bodies",
        ],
        [dist_row("under 30 pixels (left out elsewhere)", True, 0.0)]
        + [
            dist_row(f"{lo:.0f} to {hi:.0f} µm", False, lo)
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ],
        first=1,
    )
    set_rows = [
        ["Participation ratio", *[num(pr[s]["est"], 2) for s, _ in SERIES]],
        ["the same, every cell shifted on its own", *[num(pr0[s]["est"], 2) for s, _ in SERIES]],
        [
            "difference (95 % interval)",
            *[f"{num(pr_d[s]['est'], 2)} ({rng(pr_d[s], 2)})" for s, _ in SERIES],
        ],
        ["Eigenvalues above those of shifted cells", *[num(eig[s]["est"], 1) for s, _ in SERIES]],
        *[
            [
                f"Held-out variance of a cell predicted through {q + 1} shared "
                f"dimension{'s' if q else ''}",
                *[pc(held[s][q]["est"], 1) for s, _ in SERIES],
            ]
            for q in range(5)
        ],
        [
            "the same through 1 dimension, shifted cells",
            *[pc(held0[s]["est"], 1).replace("-", "−") for s, _ in SERIES],
        ],
        [
            "Dimensions at which the prediction stops improving",
            *[num(stops[s]["est"], 1) for s, _ in SERIES],
        ],
        ["the same, shifted cells", *[num(stops0[s]["est"], 1) for s, _ in SERIES]],
    ]
    set_table = html_table(
        [f"Sets of {k} cell bodies", *[label for _, label in SERIES]], set_rows, 1
    )
    shares = ("share_of_bins", "share_shifted")
    count_table = html_table(
        [f"Cell bodies of {k} with an event onset in the bin", "Share of bins", "Shifted cells"],
        [
            [whole(q["active_cells"]), *[pc(q[c], 4 if q[c] < 1e-4 else 2) for c in shares]]
            for q in J["event_counts"]["mean"]
            if q["active_cells"] <= x["most_active_cells"]
        ],
        first=1,
    )

    def cond_row(label, measure, s, d, scale=1.0):
        out = [label]
        for a, b in (("dark", "light"), ("still", "moving")):
            diff = pick(J, cond, measure, s, f"{b} minus {a}")
            out += [
                num(scale * pick(J, lev, measure, s, a)["est"], d),
                num(scale * pick(J, lev, measure, s, b)["est"], d),
                f"{num(scale * diff['est'], d)} ({rng(diff, d, scale)})",
                pt(diff["p"]),
                whole(diff["recordings"]),
            ]
        return out

    cond_table = html_table(
        [
            "Measure",
            "Lights off",
            "Lights on",
            "On minus off (95 % interval)",
            "p",
            "Recordings",
            "Still",
            "Moving",
            "Moving minus still (95 % interval)",
            "p",
            "Recordings",
        ],
        [
            cond_row("Median r above shifted, total", "median r minus shifted", "total", 3),
            cond_row(
                "Median r above shifted, after the model", "median r minus shifted", "residual", 3
            ),
            cond_row(
                f"Participation ratio of {k} cells minus shifted, total",
                "participation ratio minus shifted",
                "total",
                2,
            ),
            cond_row(
                f"Participation ratio of {k} cells minus shifted, after the model",
                "participation ratio minus shifted",
                "residual",
                2,
            ),
            cond_row(
                "Population events, % of bins above shifted",
                "share of event bins minus shifted",
                "",
                2,
                100.0,
            ),
            cond_row("Population events per minute", "population events per minute", "", 2),
        ],
        first=1,
    )
    type_table = html_table(
        [
            "Measure",
            "Penk+",
            "Penk⁻CamKII+",
            "Difference (95 % interval)",
            "p over cells",
            "p, cell types shuffled over mice",
            "p per mouse",
            "Mice",
        ],
        [
            [
                q["measure"] + (", over cells" if "lo" in q else ", one value per mouse"),
                num(q["penk"]),
                num(q["nonpenk"]),
                num(q["est"]) + (f" ({rng(q)})" if "lo" in q else ""),
                num(q.get("p")),
                num(q.get("p_shuffle")),
                num(q["p_mouse"]),
                q["mice"],
            ]
            for q in types
        ],
        first=1,
    )

    # ------------------------------------------------------------------ text
    near = x["near_pairs"]
    html = f"""<section id="population"><h2>Cell bodies imaged together share little activity, no more than control ROIs at the same distance, and less with the lights on</h2>
<p>This exploratory analysis asks how activity is shared between the cell bodies of one recording. The spike rate of every counted cell body (CASCADE, bins of about 1 s) was correlated with that of every other cell body whose centre is at least 30 pixels (15 to 21 µm) away, as a Spearman correlation. {n["recordings_used"]} recordings of {n["mice_used"]} mice have {n["min_pairs"]} or more such pairs ({n["cells_used"]:,} cell bodies, {n["pairs_used"]:,} pairs; {n["mice_used_penk"]} Penk+ and {n["mice_used_nonpenk"]} Penk⁻CamKII+ mice). The control ROIs ({n["control_rois"]:,}) were analysed in the same way. The reference for every value is the same measure after the cells are shifted against each other in time, by at least 60 s and never by a shift that keeps the phase of the lights. Dendrites are left out, because a dendrite and the cell body of one neuron are correlated at any distance.</p>
<p>The median correlation over the pairs of a recording is {num(r["total"]["est"])} ({iv(r["total"]["lo"], r["total"]["hi"], 3)}), against {num(r0["total"]["est"])} for shifted cells, and is above the shifted value in {of(above["total"])} mice. With the held-out prediction of the <a href="#model">model of each cell</a> taken out it is {num(r["residual"]["est"])} ({rng(r["residual"])}; above shifted in {of(above["residual"])} mice): the model, which contains the lights and a slow drift, removes {num(removed["est"])} ({rng(removed)}). This residual correlation is not a noise correlation; what the model lacks, such as movement of the image in depth, stays in it. It is taken on ranks: the ranks of the prediction are regressed out of the ranks of the rate, because the rate is exactly zero in {pc(n["zero_share"])} of the bins, where the ranks of rate minus prediction are those of the prediction and give a correlation of {num(plain["est"], 2)} through the model alone.</p>
<div class="grid">{card(7, "How correlated are two ROIs of a recording?", "Mean over the recordings of the median Spearman correlation over pairs at least 30 pixels apart; interval from a bootstrap over mice and then recordings. “Shifted in time”: the same after one ROI of each pair is shifted, 200 shifts.", pair_table)}</div>
<p>Control ROIs are at least as correlated: {num(ctrl["total"]["est"])} ({rng(ctrl["total"])}) in total and {num(ctrl["residual"]["est"])} ({rng(ctrl["residual"])}) after the model. At the same distances cell bodies are {num(-less["total"]["est"])} below them in total ({rng(less["total"])}, {pt(less["total"]["p"])}) and {num(-less["residual"]["est"])} below after the model ({rng(less["residual"])}, {pt(less["residual"]["p"])}), and above them in {of(less["residual"])} mice. The correlation between cell bodies can therefore not be told apart from signal shared across the field of view: neuropil, out-of-focus fluorescence and movement of the image.</p>
<p>The correlation does not depend on the distance between the cell bodies over the 15 to {n["max_pair_um"]:.0f} µm of one field of view: its rank correlation with distance is {num(rho["total"]["est"])} per recording ({rng(rho["total"])}, {pt(rho["total"]["p"])}), after the model {num(rho["residual"]["est"])} ({rng(rho["residual"])}, {pt(rho["residual"]["p"])}). Of the pairs closer than 30 pixels, the {near[0]["pairs"]} under 15 pixels have a median of {num(near[0]["median_total"])} and the {near[1]["pairs"]} from 15 to 30 pixels one of {num(near[1]["median_total"])}, so overlap of the ROIs shows only under 15 pixels.</p>
<div class="grid">{card(12, "Correlation against distance", "Mean correlation of the pairs in each bin of distance, over all recordings. “Cells exchanged”: the same after the identities of the ROIs of a recording are permuted, 1,000 times.", dist_table)}</div>
<h3 style="margin-top:18px">How many dimensions do {k} cell bodies share?</h3>
<p>Recordings hold different numbers of cell bodies, and any measure of dimensionality grows with that number, so it was taken in sets of {k} cell bodies that are all at least 30 pixels apart (up to 20 random sets per recording). Such sets exist in {n["recordings_sets"]} recordings of {n["mice_sets"]} mice ({n["mice_sets_penk"]} Penk+, {n["mice_sets_nonpenk"]} Penk⁻CamKII+). The participation ratio of the eigenvalues of their correlation matrix, which is {k} for independent cells and 1 when all follow one course, is {num(pr["total"]["est"], 2)} ({rng(pr["total"], 2)}) against {num(pr0["total"]["est"], 2)} when every cell is shifted on its own (difference {num(pr_d["total"]["est"], 2)}, {rng(pr_d["total"], 2)}; lower in {of(pr_d["total"], False)} mice). {num(eig["total"]["est"], 1)} eigenvalues on average exceed those of shifted cells. In time left out of the fit, the other {k - 1} cells predict {pc(held["total"][0]["est"], 1)} of the variance of a cell through one shared dimension ({rng(held["total"][0], 1, 100, " %")}; median over recordings {pc(held["total"][0]["median"], 1)}), {pc(held["total"][1]["est"], 1)} through two and {pc(held["total"][4]["est"], 1)} through five; after the model {pc(held["residual"][0]["est"], 1)} ({rng(held["residual"][0], 1, 100, " %")}; median {pc(held["residual"][0]["median"], 1)}) and {pc(held["residual"][1]["est"], 1)}.</p>
<p>Sets of {k} cell bodies are thus close to independent. Three or more of the {k} have the onset of a calcium event in the same bin {num(ev["est"], 2)} times per minute ({rng(ev, 2)}), against {num(ev0["est"], 2)} ({rng(ev0, 2)}) for shifted cells: {pc(x["event_share"], 2)} of the bins against {pc(x["event_share_shifted"], 2)}, more than shifted in {of(ev_d)} mice. Such an event has {num(size["est"], 1)} active cells on average and never more than {x["most_active_cells"]}.</p>
<div class="grid">{card(7, f"Sets of {k} cell bodies", f"Mean over {n['recordings_sets']} recordings. Held-out variance: a factor model fitted to three quarters of the recording predicts each cell from the other {k - 1} in the remaining quarter. Within a light condition the cells of a set cannot all be 60 s apart, so the smallest shift between two of them there is {x['min_shift_condition'][0]} to {x['min_shift_condition'][1]} s ({x['min_shift_all'][0]} to {x['min_shift_all'][1]} s over the whole recording).", set_table)}{card(5, "Cell bodies active in the same second", f"Share of the bins of about 1 s by the number of the {k} cell bodies with the onset of a calcium event, and the same with every cell shifted on its own.", count_table)}</div>
<h3 style="margin-top:18px">Light against dark, still against moving</h3>
<p>Each measure was taken again within the bins with the lights on, with the lights off, with the mouse still and with it moving, each against shifts made within the same bins, because a correlation depends on the rates and the mice are more active with the lights on. After the model, cell bodies are less correlated with the lights on than off: {num(level["light"]["residual"]["est"])} against {num(level["dark"]["residual"]["est"])} above the shifted value, a difference of {num(-light["residual"]["est"])} ({span(-light["residual"]["hi"], -light["residual"]["lo"], 3)}, {pt(light["residual"]["p"])}) seen in {of(light["residual"], False)} mice, and also in the {whole(marked["recordings"])} recordings in which the periods on the tether are marked ({num(-marked["est"])}, {span(-marked["hi"], -marked["lo"], 3)}). The participation ratio after the model is correspondingly closer to that of shifted cells in the light (by {num(pr_light["est"], 2)}, {rng(pr_light, 2)}). For the total correlation the difference is {num(-light["total"]["est"])} ({span(-light["total"]["hi"], -light["total"]["lo"], 3)}, {pt(light["total"]["p"])}). Still against moving shows no difference (after the model {num(move["residual"]["est"])}, {rng(move["residual"])}, {pt(move["residual"]["p"])}; {whole(move["residual"]["recordings"])} recordings of {whole(move["residual"]["mice"])} mice have enough still bins). Population events are more frequent in the light ({num(ev_rate["light"]["est"], 2)} against {num(ev_rate["dark"]["est"], 2)} per minute) only as far as the rates are higher: beyond the shifted rate the difference is {num(100 * ev_light["est"], 2)} points of the bins ({rng(ev_light, 2, 100)}).</p>
<div class="grid">{card(12, "Within one condition", "Mean over the recordings, each value against shifts made within the bins of that condition; differences are paired within the recording, with a bootstrap over mice and then recordings. A condition needs 200 bins.", cond_table)}</div>
<h3 style="margin-top:18px">The two cell types</h3>
<p>Penk+ and Penk⁻CamKII+ cell bodies do not differ. The median correlation of a cell with the other cell bodies of its recording is {num(by_cell["total"]["penk"])} in Penk+ and {num(by_cell["total"]["nonpenk"])} in Penk⁻CamKII+ cells (difference {num(by_cell["total"]["est"])}, {rng(by_cell["total"])}, {pt(by_cell["total"]["p"])}; {by_cell["total"]["cells"]} cells of {by_cell["total"]["mice"]} mice), after the model {num(by_cell["residual"]["penk"])} and {num(by_cell["residual"]["nonpenk"])} ({num(by_cell["residual"]["est"])}, {rng(by_cell["residual"])}, {pt(by_cell["residual"]["p"])}). The participation ratio of {k} cells is {num(pr_type["penk"], 2)} in Penk+ and {num(pr_type["nonpenk"], 2)} in Penk⁻CamKII+ mice ({pr_type["mice"]} mice, {pt(pr_type["p_mouse"])}).</p>
<div class="grid">{card(12, "Penk+ against Penk⁻CamKII+", "Over cells: mean over the cell bodies of each cell type, with the mice and then the cells resampled. One value per mouse: mean over the recordings of a mouse, exact permutation of the cell type over mice. The p values are not corrected.", type_table)}</div>
<p>Sets of {k} cells do not give the dimensionality of the population: they bound the participation ratio at {k} and the number of factors that can be tried at five. What the cell bodies share is small, and it cannot be attributed to the neurons themselves, because the control ROIs share as much.</p></section>

"""
    # Each title states a result; the guards above stop the build before this point when the
    # level is not small, when cell bodies are above the control ROIs, or when the residual
    # correlation is not lower with the lights on.
    findings = [
        (
            "Cell bodies imaged together share little activity, no more than control ROIs at "
            "the same distance",
            f"Median rank correlation of the spike rate in bins of 1 s: {num(r['total']['est'])} "
            f"between cell bodies ({num(r0['total']['est'])} when shifted in time) and "
            f"{num(r['residual']['est'])} after the model of each cell; between control ROIs "
            f"{num(ctrl['total']['est'])} and {num(ctrl['residual']['est'])}.",
            "field",
            "population",
        ),
        (
            "Once the model of each cell is taken out, cell bodies are less correlated with "
            "the lights on than off",
            f"{num(level['light']['residual']['est'])} against "
            f"{num(level['dark']['residual']['est'])} above the shifted value (difference "
            f"{num(-light['residual']['est'])}, "
            f"{span(-light['residual']['hi'], -light['residual']['lo'], 3)}), in "
            f"{of(light['residual'], False)} mice.",
            "expl",
            "population",
        ),
    ]
    support = [
        (
            "model",
            f"Taken pair by pair, what the cell bodies share beyond the model is a rank "
            f"correlation of {num(r['residual']['est'])} ({num(r['total']['est'])} before the "
            f"model), no higher than between control ROIs at the same distance "
            f'(<a href="#population">shared activity</a>).',
        )
    ]
    limits = [
        f"<li>The shared activity of cell bodies is an exploratory analysis of one data set. Sets of {k} "
        f"cell bodies do not give the dimensionality of the population, and control ROIs are at "
        f"least as correlated as cell bodies, so what is shared is not shown to be specific to "
        f"cells. The periods on the tether are not marked in "
        f"{n['recordings_used'] - n['recordings_tether_marked']} of the {n['recordings_used']} "
        f"recordings, which bears on still against moving.</li>"
    ]
    celltype = [
        (
            f"Median correlation of a cell body with the others, {label.lower()}",
            dict(
                penk=by_cell[s]["penk"],
                nonpenk=by_cell[s]["nonpenk"],
                kind="mean",
                p_cell=by_cell[s]["p"],
                p_shuffle=by_cell[s]["p_shuffle"],
                p_mouse=by_cell[s]["p_mouse"],
            ),
            "Spearman correlation of the spike rate in bins of 1 s with cell bodies at least "
            "30 pixels away; no difference found.",
        )
        for s, label in SERIES
    ]
    return dict(
        id="population",
        nav="Shared activity",
        html=html,
        findings=findings,
        support=support,
        limits=limits,
        celltype=celltype,
    )
