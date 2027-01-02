"""The section of the main-findings page on the joint sampling of heading and place.

``section(J)`` takes the content of results/main-findings/data/sampling.json, which
sampling/page_data.py writes, and returns the section as HTML together with the rows it adds
to other parts of the page. It reads no file and computes nothing beyond picking values out of
``J`` and formatting them. Where a sentence states a conclusion the build is stopped when ``J``
no longer supports it. Tables only: the charts listed in reports/main-findings/README.md are the
specification for a later step.
"""
# ruff: noqa: E501  (the text of the section is written as long lines, as in build.py)

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_io import n1, pc, pt, span  # noqa: E402

CELLTYPE = {"penk": "Penk+", "nonpenk": "Penk⁻CamKII+"}
PLACE = (
    ("square", "The maze square"),
    ("quarter", "A quarter of a maze square"),
    ("walls", "Which sides of the square are open"),
)
KIND = (("dead_end", "Dead ends"), ("corridor", "Corridor squares"), ("t_junction", "T-junctions"))
VARIABLE = {
    "heading": "heading",
    "square": "maze square",
    "speed": "speed",
    "ahv": "angular head velocity",
    "state": "movement state",
}
LIGHT_ROWS = {
    "share_square": ("Share of the entropy of heading: maze square", True),
    "share_quarter": ("Share of the entropy of heading: quarter of a square", True),
    "share_walls": ("Share of the entropy of heading: open sides of the square", True),
    "squares_passes": ("Squares with three sampled heading quadrants", False),
}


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


def stop(what: str) -> None:
    raise SystemExit(f"Sampling: {what} no longer holds: revise it.")


def rng(d: dict, digits: int = 1) -> str:
    """The range over recordings of a share, in per cent."""
    return span(d["min"], d["max"], digits, 100, " %")


def signed(x: float, d: int) -> str:
    """A number that may be negative: a true minus sign, and no sign on a rounded zero."""
    text = f"{x:.{d}f}"
    return (text.lstrip("-") if float(text) == 0 else text).replace("-", "−")


def light_row(J: dict, measure: str, frames: str) -> dict:
    return next(r for r in J["light_dark"] if r["measure"] == measure and r["frames"] == frames)


def pair_name(pair: str) -> str:
    a, b = pair.split("-")
    return f"{VARIABLE[a].capitalize()} and {VARIABLE[b]}"


def section(J: dict) -> dict:
    """The section "sampling" of the page and what it adds elsewhere, from ``sampling.json``."""
    M, A = J["conditions"]["moving"], J["conditions"]["all"]
    lay, st, crit = J["layout"], J["statement"], J["criterion"]
    n_rec, n_mice = J["n_recordings"], J["n_mice"]
    sq, qu, wa = (M["place"][k] for k in ("square", "quarter", "walls"))
    into, towards = M["dead_end"]["into"], M["dead_end"]["towards"]
    ld, ld_q = light_row(J, "share_square", "moving"), light_row(J, "share_quarter", "moving")
    ld_all = light_row(J, "share_square", "all")
    ld_n = light_row(J, "squares_passes", "moving")
    others = {k: v["corrected"]["median"] for k, v in M["mi"].items() if k != "heading-square"}
    others_all = {k: v["corrected"]["median"] for k, v in A["mi"].items() if k != "heading-square"}
    rows = st["recordings"]
    unmet = [r for r in rows if not r["estimable"]]
    least = sorted(rows, key=lambda r: r["minutes"])[:5]
    per_mouse = [sum(x["animal"] == r["animal"] for x in rows) for r in unmet]
    penk, nonpenk = (J["celltype"][k]["share_square"] for k in ("penk", "nonpenk"))

    # ---- the text states these; stop the build when the numbers no longer do
    if J["simulation"]["done"]:
        stop("that no cells of known tuning were simulated")
    if M["heading_entropy"]["min"] < 0.95 * lay["heading_entropy_max"]:
        stop("that heading as such is sampled almost evenly")
    if min(sq["share"]["min"], qu["share"]["min"], wa["share"]["min"]) <= 0:
        stop("that place accounts for part of the entropy of heading in every recording")
    if M["walls_of_square"]["median"] < 0.8:
        stop("that nearly all of the dependence follows from the walls of the square")
    if into["median"] < 0.6 or towards["median"] > 0.05:
        stop("that in the dead ends the head points in and hardly ever out")
    if M["dead_end"]["top_into"] < 0.9 * M["dead_end"]["squares"]:
        stop("that the most occupied quadrant of a dead end points into it")
    if min(M["quadrants"][k]["two"]["min"] for k in ("corridor", "t_junction")) <= 0.5:
        stop("that two heading quadrants hold more than half of the time in every recording")
    if not (ld["hi"] < 0 and ld_q["hi"] < 0 and ld["mice_dark_larger"] > ld["mice_light_larger"]):
        stop("that place accounts for more of the entropy of heading with the lights off")
    if not (ld_all["lo"] < 0 < ld_all["hi"] and ld_n["lo"] < 0 < ld_n["hi"]):
        stop("that two of the comparisons of light and dark show no difference")
    if abs(penk["median"] - nonpenk["median"]) > 0.02:
        stop("that the two cell types are alike in the share for the maze square")
    if max(others.values()) >= 0.1:
        stop("that no other pair of variables shares 0.1 bit while the mouse moves")
    if max(others_all, key=others_all.get) != "speed-state":
        stop("that over all frames speed and movement state share the most")
    if st["met_b"] != n_rec or st["met"] != st["met_a"] or st["met"] == n_rec:
        stop("that the second condition holds everywhere and the first decides")
    if not all(r in least for r in unmet) or per_mouse.count(1) != 1:
        stop("which recordings do not meet the criterion")

    place_table = html_table(
        [
            "Place taken as",
            "Before the correction",
            "Place shifted in time",
            "Difference",
            "Range over recordings",
            "Bits",
        ],
        [
            [
                name,
                pc(M["place"][k]["plugin"]["median"], 1),
                pc(M["place"][k]["shifts"]["median"], 1),
                pc(M["place"][k]["share"]["median"], 1),
                rng(M["place"][k]["share"]),
                n1(M["place"][k]["bits"]["median"], 2),
            ]
            for k, name in PLACE
        ],
        first=1,
    )
    kind_table = html_table(
        [
            "Kind of square",
            "Squares",
            "Most occupied quadrant",
            "Range",
            "Two most occupied",
            "Range",
        ],
        [
            [
                name,
                str(lay[k]),
                pc(M["quadrants"][k]["one"]["median"]),
                rng(M["quadrants"][k]["one"], 0),
                pc(M["quadrants"][k]["two"]["median"]),
                rng(M["quadrants"][k]["two"], 0),
            ]
            for k, name in KIND
        ],
        first=1,
    )
    mi_table = html_table(
        ["Pair of variables", "Moving frames", "Range", "All frames", "Range"],
        [
            [
                pair_name(k),
                signed(M["mi"][k]["corrected"]["median"], 3),
                span(M["mi"][k]["corrected"]["min"], M["mi"][k]["corrected"]["max"], 3),
                signed(A["mi"][k]["corrected"]["median"], 3),
                span(A["mi"][k]["corrected"]["min"], A["mi"][k]["corrected"]["max"], 3),
            ]
            for k in M["mi"]
        ],
        first=1,
    )
    light_rows = []
    for r in J["light_dark"]:
        name, share = LIGHT_ROWS[r["measure"]]
        scale, d, unit = (100, 1, " %") if share else (1, 1, "")
        light_rows.append(
            [
                name,
                "Moving" if r["frames"] == "moving" else "All",
                f"{scale * r['light']:.{d}f}{unit}",
                f"{scale * r['dark']:.{d}f}{unit}",
                signed(-scale * r["est"], d),
                span(-r["hi"], -r["lo"], d, scale),
                n1(r["p"], 3),
                f"{r['mice_dark_larger']:.0f} of {r['n_mice']:.0f}",
            ]
        )
    light_table = html_table(
        [
            "Measure",
            "Frames",
            "Lights on",
            "Lights off",
            "Off minus on",
            "95 % interval",
            "p",
            "Mice with the larger value in the dark",
        ],
        light_rows,
    )
    statement_table = html_table(
        [
            "Recording",
            "Mouse",
            "Cell type",
            "Tether periods marked",
            "Minutes moving",
            "Squares with three sampled quadrants",
            "The same, a pass counted in every quadrant it has a frame in",
            "Entropy of heading left by a quarter of a square",
            "Both conditions met",
        ],
        [
            [
                f"{r['exp_id'][:4]}-{r['exp_id'][4:6]}-{r['exp_id'][6:8]}",
                r["animal"],
                CELLTYPE[r["celltype"]],
                "yes" if r["tether_marked"] else "no",
                n1(r["minutes"]),
                n1(r["squares_passes"], 0),
                n1(r["squares_passes_frames"], 0),
                pc(r["entropy_left_quarter"]),
                "yes" if r["estimable"] else "no",
            ]
            for r in rows
        ],
        first=4,
    )

    share_sq, share_qu = pc(sq["share"]["median"], 1), pc(qu["share"]["median"], 1)
    entropy = n1(M["heading_entropy"]["median"], 2)
    bits_sq, bits_qu = n1(sq["bits"]["median"], 2), n1(qu["bits"]["median"], 2)
    walls_share = pc(M["walls_of_square"]["median"])
    unmet_text = ", ".join(
        f"{r['exp_id'][:4]}-{r['exp_id'][4:6]}-{r['exp_id'][6:8]} of mouse {r['animal']} "
        f"({n1(r['squares_passes'], 0)} squares, {n1(r['minutes'])} min moving)"
        for r in unmet
    )
    html = f"""<section id="sampling"><h2>Where the head is restricts where it points, but only in part: the maze square accounts for {pc(sq["share"]["median"])} of the entropy of heading, through the layout of the corridors (exploratory)</h2>
<p>This analysis is exploratory and uses the behaviour alone. Tuning to head direction and tuning to place can be told apart only as far as the mouse takes different headings in one place and the same heading in different places. That was measured at the imaging frames in {n_rec} recordings of {n_mice} mice ({J["n_mice_by_celltype"]["penk"]} Penk+, {J["n_mice_by_celltype"]["nonpenk"]} Penk⁻CamKII+), in the frames in which the mouse moves (median {n1(M["minutes"]["median"], 0)} min per recording, {span(M["minutes"]["min"], M["minutes"]["max"], 0)}). Heading was taken in {lay["heading_bins"]} bins of {lay["heading_bin_deg"]:.0f}° and place as the maze square ({lay["squares"]}) or a quarter of a square ({lay["quarters"]}). The measure is the share of the entropy of heading that place accounts for, 1 − H(heading | place) / H(heading). Estimated from frame counts it is biased towards dependence, so every value is given after the same share for place shifted in time against heading has been taken off ({J["settings"]["n_shifts"]} circular shifts of at least {J["settings"]["min_shift_s"]:.0f} s). Cells of known tuning were not simulated, so whether the analyses of this page separate head direction from place in a given recording is not shown; the statement per recording at the end of this section rests on necessary conditions only.</p>
<p>Heading as such is sampled almost evenly: its entropy is {entropy} bits of {n1(lay["heading_entropy_max"], 2)} possible ({span(M["heading_entropy"]["min"], M["heading_entropy"]["max"], 2)} over recordings). The maze square accounts for {share_sq} of it ({rng(sq["share"])} over recordings) and a quarter of a square for {share_qu} ({rng(qu["share"])}). Nearly all of this follows from the walls of the square: which of its sides are open ({lay["wall_configurations"]} configurations among the {lay["squares"]} squares) accounts for {pc(wa["share"]["median"], 1)}, which is {walls_share} of the value for the square ({rng(M["walls_of_square"], 0)} over recordings). It is strongest in the {lay["dead_end"]} dead-end squares, where {pc(into["median"])} of the time ({rng(into, 0)}) is spent with the head within 45° of the direction into the dead end and {pc(towards["median"], 1)} ({rng(towards)}) within 45° of the direction out of it: the head has left the square by the time the mouse has turned round. In the corridor squares {pc(M["quadrants"]["corridor"]["two"]["median"])} of the time falls in two of the four heading quadrants and in the T-junctions {pc(M["quadrants"]["t_junction"]["two"]["median"])}; 50 % is expected for a heading that does not depend on the square.</p>
<div class="grid"><div class="card w12"><h3>How much of the entropy of heading does place account for?</h3><p class="cap">Frames in which the mouse moves; median over {n_rec} recordings of {n_mice} mice. Share of the entropy of heading, 1 − H(heading | place) / H(heading): as estimated from the frame counts, for place shifted in time against heading, and the difference of the two. The difference can take off more than the bias, so it is the low estimate and the value before the correction the high one. Bits: the difference times the entropy of heading.</p>{place_table}</div>
<div class="card w12"><h3>Heading within a square, by kind of square</h3><p class="cap">Share of the moving time in the squares of one kind that falls in the one or the two most occupied heading quadrants (of four, 90° each) of each square. Median and range over {n_rec} recordings; 25 % and 50 % for a heading that does not depend on the square.</p>{kind_table}</div></div>
<p>With the lights off the maze square accounts for more of the entropy of heading than with them on: {pc(ld["dark"], 1)} against {pc(ld["light"], 1)} in equal numbers of frames, a difference of {n1(-100 * ld["est"])} percentage points (95 % interval {span(-ld["hi"], -ld["lo"], 1, 100)}, {pt(ld["p"])}, mice and then recordings resampled; larger in the dark in {ld["mice_dark_larger"]:.0f} of {ld["n_mice"]:.0f} mice). Over all frames the difference is {signed(-100 * ld_all["est"], 1)} points ({span(-ld_all["hi"], -ld_all["lo"], 1, 100)}), and the number of squares with three sampled heading quadrants does not differ ({pt(ld_n["p"])}). The share for the maze square is alike in the two cell types, {pc(penk["median"], 1)} in the Penk+ mice and {pc(nonpenk["median"], 1)} in the Penk⁻CamKII+ mice; it is a property of the behaviour and was not tested. In {J["n_tether_unmarked"]} of the {n_rec} recordings the periods in which the mouse was held by the tether are not marked; the share there is {pc(J["tether"]["unmarked"]["share_square"]["median"], 1)} against {pc(J["tether"]["marked"]["share_square"]["median"], 1)} in the others.</p>
<p>No other pair of the behavioural variables shares as much as 0.1 bit while the mouse moves: speed and angular head velocity {n1(others["speed-ahv"], 2)} bits, heading and speed {n1(others["heading-speed"], 2)}, heading and angular head velocity {n1(others["heading-ahv"], 3)}. Over all frames the movement state carries most of the dependence (speed and movement state {n1(others_all["speed-state"], 2)} bits, maze square and movement state {n1(others_all["square-state"], 2)}, heading and movement state {n1(others_all["heading-state"], 2)}).</p>
<div class="grid"><div class="card w12"><h3>Mutual information between the behavioural variables</h3><p class="cap">Bits, after the value for one variable shifted in time against the other has been taken off; median and range over {n_rec} recordings. Heading in {lay["heading_bins"]} bins, speed in {len(J["settings"]["edges"]["speed"]) + 1} and angular head velocity in {len(J["settings"]["edges"]["ahv"]) + 1} bins with the same edges in every recording, movement state still, on the spot or travelling.</p>{mi_table}</div>
<div class="card w12"><h3>Lights on against off</h3><p class="cap">Equal numbers of frames in the two conditions, the larger one thinned at random. Mean over {n_rec} recordings; interval and p from a bootstrap that resamples the {n_mice} mice and then their recordings. p values are not corrected for the number of rows.</p>{light_table}</div></div>
<p>Whether a recording samples enough for tuning to heading independent of place to be estimated was judged by two conditions fixed before the measures were computed, in the frames in which the mouse moves: at least {crit["min_squares"]} squares in which {crit["min_quadrants"]} or more heading quadrants have {crit["min_passes"]} or more passes each (a pass is one stay of the head in a square, counted in the quadrant of its mean heading), and at least {pc(crit["min_left"])} of the entropy of heading left by a quarter of a square. The second holds in all {st["met_b"]} recordings ({rng(st["entropy_left_quarter"], 0)} left). The first holds in {st["met_a"]}, so both hold in {st["met"]} of {n_rec} recordings and in at least one recording of {st["mice_with_a_recording_that_meets_it"]} of the {n_mice} mice; a recording has a median of {n1(M["counts"]["squares_passes"]["median"], 0)} such squares ({span(M["counts"]["squares_passes"]["min"], M["counts"]["squares_passes"]["max"], 0)}). Not met: {unmet_text}. They are among the five recordings with the least time moving, and one of them is the only recording of its mouse. Both conditions are necessary conditions on the behaviour, and their thresholds are conventions. They do not show that the <a href="#model">model of each cell</a> or the binned tests credit a cell with the variable it is tuned to: that takes activity of known tuning, simulated on the behaviour of each recording, which was not done.</p>
<div class="grid"><div class="card w12"><h3>The statement per recording</h3><p class="cap">Frames in which the mouse moves. A square counts when {crit["min_quadrants"]} or more heading quadrants have {crit["min_passes"]} or more passes each. The last column is both conditions of the text, with a pass counted in the quadrant of its mean heading.</p><details><summary>Table of all {n_rec} recordings</summary>{statement_table}</details></div></div>
<p>What this means for the results on this page. The <a href="#tuning">binned test of tuning to head direction</a> takes no account of place, and the binned test of place none of heading. With heading restricted at a given place, and to one quadrant in the dead ends, a cell whose activity differs between places has a tuning curve over head direction that is not flat, and a cell tuned to heading has a map that is not flat. The cell bodies that pass one binned test therefore include cells tuned to the other variable, and the binned tests do not say to which of the two a cell is tuned. The <a href="#model">model of each cell</a> holds place, place by heading and the walls while it tests heading and is built to separate them; how well it does so in each recording was not tested. For the <a href="#decoding">decoding of head direction</a>, the reference is what the position of the head alone gives: the maze square carries {bits_sq} bits about heading and a quarter of a square {bits_qu} bits, of {entropy}.</p></section>

"""
    finding = (
        "Head direction and place are only partly separable in this maze",
        f"In corridors one square wide, where the head is restricts where it points. In the frames in which the mouse moves, the maze square accounts for {share_sq} of the entropy of heading and a quarter of a square for {share_qu} (median of {n_rec} recordings, after the value for place shifted in time has been taken off), and {walls_share} of the former follows from which sides of the square are open. In the dead-end squares the head points into the dead end for {pc(into['median'])} of the time and out of it for {pc(towards['median'], 1)}, so a cell with a place field there and a cell tuned to that heading can be told apart only by the other squares in which the same heading occurs. The binned tests of head direction and of place do not say to which of the two a cell is tuned. Measured on the behaviour alone; cells of known tuning were not simulated, so it is not shown in which recordings the model of each cell separates the two.",
        "expl",
        "sampling",
    )
    support = [
        (
            "decoding",
            f'Measured on the behaviour alone (<a href="#sampling">sampling of heading and place</a>, {n_rec} recordings, frames in which the mouse moves), the quarter of the maze square the head is in carries {bits_qu} bits about heading and the maze square {bits_sq} bits, of {entropy} bits; in the dead-end squares the head points into the dead end for {pc(into["median"])} of the time.',
        ),
        (
            "tuning",
            f'The two tests take one variable at a time, and in this maze place restricts heading: the maze square accounts for {share_sq} of the entropy of heading and a quarter of a square for {share_qu}, and in the dead-end squares the head points into the dead end for {pc(into["median"])} of the time (<a href="#sampling">sampling of heading and place</a>). Cell bodies that pass the test of head direction therefore include cells whose activity differs between places, and the reverse.',
        ),
    ]
    limits = [
        f"<li>The sampling of heading and place is an exploratory analysis of the behaviour alone. Cells of known tuning were not simulated, so it is not shown in which recordings the binned tests or the model of each cell separate head direction from place; the statement per recording ({st['met']} of {n_rec} meet it) rests on two necessary conditions whose thresholds are conventions.</li>",
        f"<li>In {J['n_tether_unmarked']} of the {n_rec} recordings the periods in which the mouse was held by the tether are not marked, so they are in the frames of those recordings.</li>",
    ]
    return dict(
        id="sampling",
        nav="Heading by place",
        html=html,
        findings=[finding],
        support=support,
        limits=limits,
        celltype=[],
    )
