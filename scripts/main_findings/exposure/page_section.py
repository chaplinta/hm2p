"""The section of the main-findings page on exploration over the recordings of a mouse.

``section(J)`` turns the content of results/main-findings/data/exposure.json
(exposure/page_data.py) into the HTML of the section and the rows it adds to the tables at
the top and the end of the page. It reads no file and computes nothing: it picks values out of
``J`` and formats them. Where a sentence states a conclusion the function stops with
SystemExit when ``J`` no longer supports it. scripts/main_findings/build.py calls it.
"""

# ruff: noqa: E501  (the paragraphs of the page are single lines, as in build.py)

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_io import iv, n1, pc, span  # noqa: E402

TYPE = {"penk": "Penk+", "nonpenk": "Penk⁻CamKII+"}
EXPOSURE = {"first": "first exposure", "later": "later session", "not known": "not known"}
SHARES = ("return_share", "repeat_share", "back_share")
DECIMALS = {"squares": 0, "directness": 2, "choice_entropy": 2, "junction_entropy": 2}
# the mouse recorded twice within a few hours, and the order of those two recordings
CLOSE_PAIR = ("1117646", 2, 3)


def html_table(head, rows, first=2):
    """A table; the first columns are text, the others numbers. Markup as in build.py."""
    num = ' class="n"'
    th = "".join(f"<th{'' if i < first else num}>{h}</th>" for i, h in enumerate(head))
    body = "".join(
        "<tr>"
        + "".join(f"<td{'' if i < first else num}>{c}</td>" for i, c in enumerate(r))
        + "</tr>"
        for r in rows
    )
    return (
        '<div class="scroll"><table><thead><tr>'
        + th
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def stop(what: str):
    raise SystemExit(f"Exposure: {what} no longer holds: revise it.")


def minus(text: str) -> str:
    return text.replace("-", "−")


def val(m: str, x, censored: bool = False) -> str:
    """The value of measure ``m`` as text: a share as a percentage, a time not reached with >."""
    if x is None:
        return "–"
    text = pc(x, 1 if m == "back_share" else 0) if m in SHARES else n1(x, DECIMALS.get(m, 1))
    return ("&gt;" if censored else "") + minus(text)


def change(m: str, r: dict) -> tuple[str, str]:
    """Change and its interval as text; for a share in percentage points."""
    scale, d = (100.0, 1) if m in SHARES else (1.0, 2 if m in DECIMALS and m != "squares" else 1)
    return minus(n1(scale * r["change"], d)), span(r["lo"], r["hi"], d, scale)


def section(J: dict) -> dict:
    n, e, flag = J["n"], J["each"], {m["key"]: m["censored"] for m in J["measures"]}
    name = {
        m["key"]: m["label"] + ("" if m["key"] in SHARES else f" ({m['unit']})")
        for m in J["measures"]
    }
    within = {r["measure"]: r for r in J["within"]["rows"]}
    over = {r["measure"]: r for r in J["courses"]["direction"]}
    geno = {r["measure"]: r for r in J["celltype"]["rows"]}
    n_rec, n_rep = n["recordings"], n["recorded_more_than_once"]
    by_mouse = {
        a: sorted((r for r in J["recordings"] if r["animal"] == a), key=lambda r: r["date_rank"])
        for a in J["courses"]["animals"]
    }
    later = J["first_by_exposure"].get("later", {"n": 0, "nonpenk": 0})
    known = J["known_first"]
    tether = J["tether"]
    pair = [r for r in by_mouse.get(CLOSE_PAIR[0], []) if r["date_rank"] in CLOSE_PAIR[1:]]

    # ------------------------------------------------ what the sentences below state
    if e["choice_entropy"]["below_walk"] != n_rec:
        stop("the entropy given the arm in is below the random walk in every recording")
    if abs(e["junction_entropy"]["median"] - e["junction_entropy"]["walk"]["median"]) >= 0.05:
        stop("the entropy given the junction equals that of a random walk")
    for m in ("moves_per_min", "dead_entries_per_min", "return_share"):
        if not within[m]["hi"] < 0:
            stop(f"the fall of {m} within a recording")
    for m in ("repeat_share", "back_share"):
        if not within[m]["lo"] > 0:
            stop(f"the rise of {m} within a recording")
    for m in ("directness", "choice_entropy", "junction_entropy"):
        if not within[m]["lo"] < 0 < within[m]["hi"]:
            stop(f"no change of {m} within a recording")
    if n_rep != 5:
        stop("the smallest p of a signed-rank test over five mice")
    if any(max(r["up"], r["down"]) >= n_rep for r in over.values()):
        stop("no measure changes in the same direction in all mice recorded more than once")
    if not over["moves_per_min"]["down"] > over["moves_per_min"]["up"]:
        stop("moves per minute are lower in the last recording in most mice")
    hours = J["courses"]["gap_hours_min"]
    if (
        len(pair) != 2
        or abs(24 * (pair[1]["days_since_first"] - pair[0]["days_since_first"]) - hours) > 0.5
    ):
        stop("the two recordings of one mouse a few hours apart")
    if J["celltype"]["p"][0] < 0.05:
        stop("no measure separates the cell types at the first recording")
    if later["nonpenk"] != 0:
        stop("the first recordings known to be a later session are all of Penk+ mice")
    if len(known["ranges_overlap"]) != len(J["measures"]):
        stop("the cell types overlap in every measure at a known first exposure")

    # ------------------------------------------------------------------ the tables
    within_table = html_table(
        [
            "Measure",
            "First third",
            "Last third",
            "Change",
            "95 % interval",
            "Mice in which it fell",
            "Mice in which it rose",
            "Mice",
            "Recordings",
        ],
        [
            [
                name[m],
                val(m, r["first_third"]),
                val(m, r["last_third"]),
                change(m, r)[0],
                change(m, r)[1],
                r["mice_down"],
                r["mice_up"],
                r["n_mice"],
                r["n_recordings"],
            ]
            for m, r in within.items()
        ],
        first=1,
    )
    course_table = html_table(
        [
            "Measure",
            *(
                f"{a}, {TYPE[g[0]['celltype']]}<br>day "
                + "; ".join(n1(r["days_since_first"], 1) for r in g)
                + "<br>tether periods: "
                + "; ".join(r["bad_times"] for r in g)
                for a, g in by_mouse.items()
            ),
            "Mice higher in the last",
            "Mice lower in the last",
        ],
        [
            [
                name[m],
                *(
                    "; ".join(val(m, r[m], bool(flag[m] and r[flag[m]])) for r in g)
                    for g in by_mouse.values()
                ),
                over[m]["up"],
                over[m]["down"],
            ]
            for m in name
        ],
        first=1,
    )
    type_table = html_table(
        [
            "Measure",
            "Penk+, median",
            "Penk+, range",
            "Penk⁻CamKII+, median",
            "Penk⁻CamKII+, range",
            "Cliff's delta",
            "p",
        ],
        [
            [
                name[m],
                val(m, r["penk_median"]),
                f"{val(m, r['penk_min'])} to {val(m, r['penk_max'])}",
                val(m, r["nonpenk_median"]),
                f"{val(m, r['nonpenk_min'])} to {val(m, r['nonpenk_max'])}",
                minus(n1(r["delta"], 2)),
                n1(r["p"], 2),
            ]
            for m, r in geno.items()
        ],
        first=1,
    )
    known_table = html_table(
        ["Measure", *(f"{r['animal']}, {TYPE[r['celltype']]}" for r in known["mice"])],
        [[name[m], *(val(m, r[m]) for r in known["mice"])] for m in name],
        first=1,
    )
    all_table = html_table(
        [
            "Mouse",
            "Date",
            "Cell type",
            "Exposure",
            "Tether periods in the sheet",
            "Note on the tether",
            "Order of recording",
            "Days since the first",
            "Min marked",
            "Min of route",
            *name.values(),
        ],
        [
            [
                r["animal"],
                f"{r['exp_id'][:4]}-{r['exp_id'][4:6]}-{r['exp_id'][6:8]}",
                TYPE[r["celltype"]],
                EXPOSURE[r["exposure"]],
                r["bad_times"],
                r["tether_note"] or "",
                r["date_rank"],
                n1(r["days_since_first"], 1),
                n1(r["bad_min"], 1) if r["bad_times"] == "periods given" else "–",
                n1(r["route_min"], 1),
                *(val(m, r[m], bool(flag[m] and r[flag[m]])) for m in name),
            ]
            for r in J["recordings"]
        ],
        first=6,
    )

    # ------------------------------------------------------------------- the text
    window, need = J["window_min"], J["squares_needed"]["min_to_90"]
    t90, moves, dead = e["min_to_90"], e["moves_per_min"], e["dead_entries_per_min"]
    ret, back = e["return_share"], e["back_share"]
    jun, cho = e["junction_entropy"], e["choice_entropy"]
    w_moves, w_dead = within["moves_per_min"], within["dead_entries_per_min"]
    w_ret, w_rep, w_back = within["return_share"], within["repeat_share"], within["back_share"]
    times = sorted({r["n_recordings"] for g in by_mouse.values() for r in g})
    g_moves = geno["moves_per_min"]
    not_reached = f"; not reached in {t90['not_reached']}" if t90["not_reached"] else ""
    states = tether["states"]
    html = f"""<section id="exposure"><h2>Exploration of the maze (exploratory analysis): it slows within a recording and shows no consistent change over the recordings of a mouse ({n_rep} mice, a description)</h2>
<p>This section is exploratory and descriptive. How a mouse covers the maze was measured in the first {window:.0f} min of each of {n_rec} recordings of {n["mice"]} mice ({n["penk"]} Penk+, {n["nonpenk"]} Penk⁻CamKII+): the recordings used for imaging and {n["excluded_for_imaging"]} left out for the quality of the imaging alone. Time is counted as minutes of route, which leaves out the periods marked as bad behaviour. All {J["n_squares"]} squares were visited in {J["all_squares"]} of the {n_rec} recordings, and {need} squares had been entered after a median of {n1(t90["median"])} min ({span(t90["min"], t90["max_reached"], 1)}{not_reached}). A mouse made {n1(moves["median"])} moves between squares per minute ({span(moves["min"], moves["max"], 1)}) and entered a dead end {n1(dead["median"])} times per minute ({span(dead["min"], dead["max"], 1)}); {pc(ret["median"])} of these entries ({span(ret["min"], ret["max"], 0, 100, " %")}) were followed by a return to the same dead end within {J["return_s"]:.0f} s. At a junction it went back by the arm it came in by in {pc(back["median"], 1)} of passes ({span(back["min"], back["max"], 1, 100, " %")}).</p>
<p>Taken junction by junction, without the arm the mouse came in by, the arm out is as uncertain as in a random walk on the maze graph: {n1(jun["median"], 2)} against {n1(jun["walk"]["median"], 2)} bits, both estimated in {J["passes_per_entropy"]} passes per recording. Given the arm in as well, the entropy is below that of the random walk in all {cho["below_walk"]} recordings ({n1(cho["median"], 2)} against {n1(cho["walk"]["median"], 2)} bits), which is the rarity of going back.</p>
<h3 style="margin-top:18px">Within a recording</h3>
<p>Exploration slows. From the first to the last third of a recording, about {J["within"]["third_min"]["median"]:.0f} min each, moves between squares fell by {n1(-w_moves["change"])} per minute ({iv(-w_moves["hi"], -w_moves["lo"], 1)}; in {w_moves["mice_down"]} of {w_moves["n_mice"]} mice) and dead-end entries by {n1(-w_dead["change"])} per minute ({iv(-w_dead["hi"], -w_dead["lo"], 1)}; in {w_dead["mice_down"]} of {w_dead["n_mice"]}). Returns to the same dead end within {J["return_s"]:.0f} s fell by {n1(-100 * w_ret["change"], 0)} percentage points ({iv(-w_ret["hi"], -w_ret["lo"], 0, 100)}; in {w_ret["mice_down"]} of {w_ret["n_mice"]} mice), while entries into the dead end the mouse had just left rose by {n1(100 * w_rep["change"], 0)} points ({iv(w_rep["lo"], w_rep["hi"], 0, 100)}; in {w_rep["mice_up"]} of {w_rep["n_mice"]}): fewer returns fall within {J["return_s"]:.0f} s because the mouse moves more slowly, not because it returns less. Going back at a junction rose by {n1(100 * w_back["change"], 1)} points ({iv(w_back["lo"], w_back["hi"], 1, 100)}; in {w_back["mice_up"]} of {w_back["n_mice"]}). Directness between dead ends and the entropy of the choices did not change. The thirds of a recording differ in tiredness and in the pull of the fibre as well as in time spent in the maze.</p>
<div class="grid"><div class="card w9"><h3>First against last third of a recording</h3><p class="cap">Medians over the mice of each third, and the mean over recordings of last minus first third, in percentage points for a share. {J["within"]["test"]} A share of fewer than {J["min_events"]} entries or passes is not given, so some measures have fewer recordings.</p>{within_table}</div></div>
<h3 style="margin-top:18px">Over the recordings of a mouse</h3>
<p>Of the {n["mice"]} mice, {n_rep} were recorded {times[0]} to {times[-1]} times, {n1(hours)} h to {J["courses"]["gap_days_max"]:.0f} days apart. From the first to the last recording no measure changed in the same direction in all {n_rep}. Moves per minute were lower in the last recording in {over["moves_per_min"]["down"]} of {n_rep} (median change {minus(n1(over["moves_per_min"]["median_change"]))} per minute), and the time to {need} squares was longer in {over["min_to_90"]["up"]} and shorter in {over["min_to_90"]["down"]}. Two recordings of one mouse can differ as much as two mice: one mouse made {n1(pair[0]["moves_per_min"])} and {n1(pair[1]["moves_per_min"])} moves per minute in two recordings {n1(hours)} h apart. This is a description without a test. The order of recording is not the number of the exposure: only {J["courses"]["start_known_first"]} of the {n_rep} mice were recorded from their first exposure to the maze. A rank correlation over three recordings can take four values only, and a signed-rank test over five mice cannot give a two-sided p below 0.0625, so neither is given.</p>
<div class="grid"><div class="card w12"><h3>Each measure over the recordings of the {n_rep} mice</h3><p class="cap">The values of the first {window:.0f} min of each recording, in the order of recording, with the days since the first recording and what the sheet has on periods held by the tether (“?”: not recorded). &gt;: not reached within the minutes of route of the recording. A description of {n_rep} mice; no test.</p>{course_table}</div></div>
<h3 style="margin-top:18px">The two cell types</h3>
<p>At the first recording no measure separates the {n["penk"]} Penk+ from the {n["nonpenk"]} Penk⁻CamKII+ mice: Cliff's delta lies between {minus(n1(J["celltype"]["delta"][0], 2))} and {minus(n1(J["celltype"]["delta"][1], 2))} and p between {n1(J["celltype"]["p"][0], 2)} and {n1(J["celltype"]["p"][1], 2)} over {len(geno)} measures, not corrected. The {later["n"]} first recordings known to be a second or third session in the maze are all of Penk+ mice, so cell type and exposure are not separated, and with {n["nonpenk"]} mice in one group only a near-complete separation could have shown. At a known first exposure, {known["penk"]} Penk+ and {known["nonpenk"]} Penk⁻CamKII+ mice, the ranges of the two groups overlap in all {len(known["ranges_overlap"])} measures; these are too few mice for a test.</p>
<div class="grid"><div class="card w7"><h3>Penk+ against Penk⁻CamKII+ mice at the first recording</h3><p class="cap">One value per mouse, {n["penk"]} against {n["nonpenk"]} mice. {J["celltype"]["test"]} A time that was not reached counts as {window:.0f} min.</p>{type_table}</div>
<div class="card w5"><h3>Mice at a known first exposure</h3><p class="cap">The {known["penk"] + known["nonpenk"]} recordings known to be the first time the mouse was in the maze. No test.</p>{known_table}</div></div>
<h3 style="margin-top:18px">The tether</h3>
<p>Squares visited, the time to cover the maze and the dead-end measures reflect the reach the tether allowed as well as exploration. Periods in which the mouse was held by the tether are marked in {states["periods given"]} of the {n_rec} recordings, not recorded in {states["?"]} (“?” in the sheet) and absent in {states["empty"]}, and the notes of {len(tether["notes"])} recordings mention restriction by the tether. In {tether["repeated_mice_that_differ"]} of the {n_rep} mice recorded more than once the first and the last recording differ in this.</p>
<div class="grid"><div class="card w12"><details><summary>Table of all values</summary><p class="cap">One row per recording: the first {window:.0f} min. “First exposure” is written only where the recording is known to be one.</p>{all_table}</details></div></div>
</section>
"""
    return {
        "id": "exposure",
        "nav": "Maze exploration",
        "html": html,
        "findings": [],
        "support": [
            (
                "behaviour",
                f"Counted per mouse over {n_rec} recordings, moves between squares fall from the "
                f"first to the last third of a recording in {w_moves['mice_down']} of "
                f"{w_moves['n_mice']} mice, by {n1(-w_moves['change'])} per minute "
                f'({iv(-w_moves["hi"], -w_moves["lo"], 1)}; <a href="#exposure">exploration</a>).',
            )
        ],
        "limits": [
            f"<li>Whether exploration changes with repeated exposure to the maze cannot be said: "
            f"{n_rep} mice were recorded more than once, {J['courses']['start_known_first']} of "
            f"them from their first exposure, and no measure changes in the same direction in "
            f"all of them.</li>",
            f"<li>The measures of exploration reflect the reach the tether allowed: periods in "
            f"which the mouse was held by it are marked in {states['periods given']} of "
            f"{n_rec} recordings and not recorded in {states['?']}.</li>",
        ],
        "celltype": [
            (
                "Moves between squares per minute at the first recording (median over mice)",
                {
                    "penk": g_moves["penk_median"],
                    "nonpenk": g_moves["nonpenk_median"],
                    "kind": "mean",
                    "p_cell": None,
                    "p_shuffle": None,
                    "p_mouse": g_moves["p"],
                },
                f"One value per mouse. No difference found in {len(geno)} measures of "
                f"exploration (smallest p {n1(J['celltype']['p'][0], 2)}); {n['penk']} against "
                f"{n['nonpenk']} mice.",
            )
        ],
    }
