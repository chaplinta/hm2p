"""The section of the main-findings page on activity at the junctions of the maze.

``section(J)`` takes the content of results/main-findings/data/junctions.json
(junctions/page_data.py) and returns the section and what belongs elsewhere on the page. It reads
no file and computes nothing. Where a sentence states a conclusion, the function stops
(SystemExit) when ``J`` no longer supports it. The charts are drawn by page/sections.js.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_io import n1, pt, span  # noqa: E402

ALL = ("events", "dff", "deconv", "spikes")
THREE = ("dff", "deconv", "spikes")
NAME = dict(events="calcium events", dff="dF/F0", deconv="deconvolved", spikes="spike rate")


def stop(claim: str) -> None:
    raise SystemExit(f"Activity at junctions: {claim} no longer holds: revise it.")


def num(v, d: int = 2) -> str:
    """A number with a true minus sign; a dash where there is none."""
    return "–" if v is None else n1(v, d).replace("-", "−")


def between(rows, d: int = 0, scale: float = 100.0, unit: str = " %") -> str:
    """The smallest and the largest estimate of ``rows``; one number when both read the same."""
    v = sorted(scale * r["est"] for r in rows)
    a, b = num(v[0], d), num(v[-1], d)
    return f"{a}{unit}" if a == b else f"{a} to {b}{unit}"


def crosses(r: dict, null: float = 0.0) -> bool:
    return r["lo"] < null < r["hi"]


def html_table(head, items) -> str:
    def cells(tag, r):
        return "".join(f"<{tag}{' class=n' * (i > 0)}>{c}</{tag}>" for i, c in enumerate(r))

    body = "".join(f"<tr>{cells('td', r)}</tr>" for r in items)
    return (
        f'<div class="scroll"><table><thead><tr>{cells("th", head)}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def section(J: dict) -> dict:
    """The section, its rows for other parts of the page, and its guards; see the module."""
    n, trials = J["n"], J["trials"]

    def t(key: str, signal: str, comparison: str = "level", variant: str = "held") -> dict:
        """``key``: contrast|subset|window|measure; all ROIs together."""
        c, sub, w, m = key.split("|")
        return J["tests"]["|".join((c, sub, w, variant, signal, m, "cells", comparison))]

    def many(key, signals=ALL, comparison="level", variant="held"):
        return [t(key, s, comparison, variant) for s in signals]

    # ------------------------------------------------------- what the sentences state
    same, came = "arm of a peek|peeks|at|same arms", "way it came|all"
    peek = many(same, THREE)
    peek_over = many(same, THREE, "above other")
    visit = many("arm of a peek|entries|at|same arms", THREE)
    if not all(r["lo"] > 0 for r in peek + peek_over + visit):
        stop("that activity in a peek resembles that in an entry of the same arm")
    ev, ev_over = t(same, "events"), t(same, "events", "above other")
    if not (ev["lo"] > 0 and crosses(ev_over)):
        stop("that the resemblance in calcium events is small and not above the control")
    back = many("arm of a peek|peeks|after|same arms", ALL, "above other")
    if not all(crosses(r) for r in back):
        stop("that the resemblance is not shown once the head is back")
    still = many("arm of a peek|peeks|after|same arms", THREE)
    if not all(crosses(r) for r in many("peek|all|at|difference")):
        stop("that the mean activity does not differ between peeks and entries")
    gone = many("arm of a peek|peeks, arm not taken|at|same arms", THREE)
    gone_over = many("arm of a peek|peeks, arm not taken|at|same arms", THREE, "above other")
    if not (
        all(r["lo"] > 0 for r in [*gone, gone_over[0]]) and all(crosses(r) for r in gone_over[1:])
    ):
        stop("that peeks resemble entries also when the arm is not taken")
    dark, light = (
        many(f"arm of a peek|peeks, {k}|at|same arms", THREE) for k in ("dark", "light")
    )
    if not all(crosses(r) for r in many("arm of a peek|light - dark|at|same arms", ALL, "light")):
        stop("that the resemblance does not differ between light and darkness")
    memory = [r for w in ("at", "after") for r in many(f"{came}|{w}|share", ALL)]
    memory_over = [
        r for w in ("at", "after") for r in many(f"{came}|{w}|share", ALL, "above other")
    ]
    if not all(crosses(r) for r in memory_over):
        stop("that activity does not tell how the mouse had come")
    after, over = (
        many("arm|all|after|share", THREE),
        many("arm|all|after|share", THREE, "above other"),
    )
    other = many("arm|all|after|share", THREE, variant="other")
    if not all(r["lo"] > 0 for r in over):
        stop("that activity after a junction differs by the arm taken")
    ahead = many("arm|all|before|share", ALL, "above other")
    if not all(crosses(r) for r in ahead):
        stop("that activity before a junction does not tell the arm taken")
    lit = [
        r for c in ("light, right side", "light, left side", "light, elsewhere")
        for r in many(f"{c}|all|at|difference")
    ]  # fmt: skip
    if not all(r["lo"] > 0 for r in lit):
        stop("that activity at the junctions is higher with the lights on")
    side = [r for w in ("before", "at", "after")
            for r in many(f"light, right side|all|{w}|difference", ALL, "side")]  # fmt: skip
    if not all(crosses(r) for r in side):
        stop("that the effect of light does not differ between the right and left side junction")
    half = "map|right - left|moving|lights on minus off"
    less, late = (many(half, ALL, "side", v) for v in ("held", "late"))
    if not (less[1]["hi"] < 0 and less[2]["hi"] < 0 and all(crosses(r) for r in late)):
        stop("the smaller effect of light on the right, and its loss without the first 20 s")
    typed, equal = (
        t("arm|all|after|share", "dff", "type"),
        t("arm, 60 trials|all|after|share", "dff", "type"),
    )
    size = many("arm|all|after|repeat", ALL, "type")
    if not J["passes"]["nonpenk"] > J["passes"]["penk"]:
        stop("that the recordings of Penk-negative mice hold more passes")
    if not (typed["p"] < 0.05 and equal["p"] > 0.05 and all(r["p"] > 0.05 for r in size)):
        stop("that the cell types do not differ with equal numbers of trials")
    kinds = [r for k, r in J["tests"].items() if k.endswith("|cells|type")]
    below, q_min = sum(r["p"] < 0.05 for r in kinds), min(r["q"] for r in kinds)
    if q_min < 0.05:
        stop("that no measure differs between the cell types after correction")
    early = many("peek|all|before|difference", THREE)
    later = many("pass with a peek|all|after|difference", THREE)

    # ------------------------------------------------------------------------ tables
    def share(contrast: str, signal: str) -> str:
        r, o = t(contrast, signal), t(contrast, signal, variant="other")
        text = f"{num(100 * r['est'], 0)} / {num(100 * o['est'], 0)} %"
        return f"<b>{text}</b>" if t(contrast, signal, "above other")["lo"] > 0 else text

    def row(label, contrast, window):
        c, sub = contrast.split("|")
        m = trials[contrast]
        return [label, f"{m['one']:,} / {m['two']:,}", f"{m['recordings']} ({m['mice']})",
                *(share(f"{c}|{sub}|{window}|share", s) for s in ALL)]  # fmt: skip

    shares = html_table(
        ["Trials compared, and when", "Trials of each kind", "Recordings (mice)",
         *(NAME[s][0].upper() + NAME[s][1:] if s != "dff" else NAME[s] for s in ALL)],
        [
            row("One arm ahead against the other: second before the junction", "arm|all", "before"),
            row("&nbsp; in the junction", "arm|all", "at"),
            row("&nbsp; 0.5 to 1.5 s after it", "arm|all", "after"),
            row("&nbsp; the same, lights on", "arm|light", "after"),
            row("&nbsp; the same, lights off", "arm|dark", "after"),
            row("Peek against entry: first second in the arm", "peek|all", "at"),
            row("Same movement, had come by this arm against by the third: in the junction",
                "way it came|all", "at"),
            row("&nbsp; 0.5 to 1.5 s after it", "way it came|all", "after"),
            row("Right side, turn in against straight on: second before the junction",
                "turn in, right|all", "before"),
            row("Left side, the same", "turn in, left|all", "before"),
        ],
    )  # fmt: skip
    dff = t(same, "dff")
    image = many(same, THREE, variant="image")
    if not (image[0]["lo"] > 0 and all(crosses(r) for r in image[1:])):
        stop(
            "that with the movement of the image regressed out peeks resemble entries in dF/F0 only"
        )
    if not t("arm|all|after|repeat", "dff", variant="image")["lo"] > 0:
        stop("that the arm taken shows with the movement of the image regressed out")
    kind = {
        g: J["tests"][f"arm of a peek|peeks|at|held|dff|same arms|{g}|level"]
        for g in ("soma", "dendrite", "rejected_cell_like")
    }
    if not (kind["soma"]["lo"] > 0 and crosses(kind["dendrite"])):
        stop("that peeks resemble entries in cell bodies and not demonstrably in dendrites")
    control = many(same, THREE, variant="other")

    html = f"""<section id="junctions"><h2>At junctions activity goes with the arm the head is in, also when the mouse does not enter it</h2>
<p>The behaviour at junctions (<a href="#strategy">exploration strategy</a>) asked of the neurons: {n["rois"]:,} ROIs, one per cell ({n["soma"]} cell bodies, {n["dendrite"]} dendrites, {n["rejected_cell_like"]} cell-like ROIs) in {n["recordings"]} recordings of {n["mice"]} mice, in all four signals. Trials are compared within the same junction, arm of origin and light condition. Speed, turning, head direction and movement state, now and up to 2 s before, were regressed out of the activity. The control is the same analysis with the behaviour of another mouse. Exploratory: no measure was fixed beforehand.</p>
<p><b>Peeks.</b> ROIs that are more active in one of the two arms ahead when the mouse enters it are also more active there when only the head goes in and comes back. The agreement is {num(dff["est"])} of the variance between trials in dF/F0 ({span(dff["lo"], dff["hi"])}; {pt(dff["p"])}; {dff["mice_above"]:.0f} of {dff["mice"]} mice) and {between(peek, 2, 1, "")} over dF/F0, deconvolved signal and spike rate, as large as between two halves of the entries ({between(visit, 2, 1, "")}); with the behaviour of another mouse it is {between(control, 2, 1, "")}. In calcium events alone it is smaller ({num(ev["est"])}, {pt(ev["p"])}) and not above that control ({pt(ev_over["p"])}). In dF/F0 it is {num(kind["soma"]["est"])} in cell bodies ({pt(kind["soma"]["p"])}), {num(kind["rejected_cell_like"]["est"])} in cell-like ROIs ({pt(kind["rejected_cell_like"]["p"])}) and {num(kind["dendrite"]["est"])} in dendrites ({pt(kind["dendrite"]["p"])}). With the movement of the image regressed out it remains in dF/F0 ({num(image[0]["est"])}, {span(image[0]["lo"], image[0]["hi"])}); in deconvolved signal and spike rate it is then {between(image[1:], 2, 1, "")}, and the intervals just include 0 ({pt(image[1]["p"])} and {pt(image[2]["p"])}). It is no smaller in the peeks after which the mouse left by another arm ({between(gone, 2, 1, "")}; above that control in dF/F0, {pt(gone_over[0]["p"])}, but not demonstrably in deconvolved signal, {pt(gone_over[1]["p"])}, and spike rate, {pt(gone_over[2]["p"])}). With fewer peeks in each, it is {between(light, 2, 1, "")} with the lights on ({light[0]["mice"]} mice) and {between(dark, 2, 1, "")} with the lights off ({dark[0]["mice"]} mice), without a difference between the two. Once the head is back in the junction it is {num(still[0]["est"])} in dF/F0 ({span(still[0]["lo"], still[0]["hi"])}), which outlasts the activity itself, and {between(still[1:], 2, 1, "")} in deconvolved signal and spike rate, and it is above the control in none of the signals. Mean activity does not differ between peeks and entries. So the activity goes with the arm the head is in, not with the arm the mouse then takes. Tuning to head direction that is the same everywhere in the maze was regressed out and cannot account for it.</p>
<p><b>The way the mouse had come.</b> After a dead end the mice avoid the arm by which they had come. At that junction, passes with the same movement, from the same arm into the same arm, were compared by how the mouse had entered the corridor before. {between(memory)} of ROIs differ at p &lt; 0.05, where 5 % are expected and {between(many(f"{came}|at|share", variant="other") + many(f"{came}|after|share", variant="other"))} are found with the behaviour of another mouse. Whatever lets the mouse avoid the way back was not found in the activity of single ROIs.</p>
<p><b>The arm taken.</b> After the junction {between(after)} of ROIs differ by the arm the mouse is in ({between(other)} with the behaviour of another mouse), with the lights on and off alike. In the second before it none do beyond the control, in agreement with the <a href="#walls">earlier analysis of cell bodies</a>, and the choice to turn in on the right side is not announced either.</p>
<p><b>The right side and light.</b> An effect of light on the choice of the mice is shown at the right side junction only. Activity at both side junctions is higher with the lights on, as it is at every other junction, and the rise does not differ between the sides (smallest {pt(min(r["p"] for r in side))} in four signals and three windows). Over all squares the rise is smaller on the right half of the maze than on the left (dF/F0 {num(less[1]["est"], 3)} SD, {pt(less[1]["p"])}), but not demonstrably so without the first 20 s after each switch of the lights ({num(late[1]["est"], 3)} SD, {pt(late[1]["p"])}), so it may reflect where the mice are just after a switch. No difference in activity was found that could account for the change in behaviour.</p>
<p><b>Cell types.</b> More Penk⁻CamKII+ than Penk+ ROIs differ by the arm taken in dF/F0 ({num(100 * typed["b"], 0)} against {num(100 * typed["a"], 0)} %, {pt(typed["p"])}), but their recordings hold more passes (median {J["passes"]["nonpenk"]:.0f} against {J["passes"]["penk"]:.0f}). With 60 passes from every recording the shares are {num(100 * equal["b"], 0)} and {num(100 * equal["a"], 0)} % ({pt(equal["p"])}), and the size of the difference between the arms is the same in the two types (smallest {pt(min(r["p"] for r in size))}). Of {len(kinds)} measures {below} differ at p &lt; 0.05 and none after correction (smallest q {num(q_min)}).</p>
<div class="grid">
<div class="card w6"><h3>Does a peek into an arm look like an entry of it?</h3><p class="cap">Difference in activity between the two arms ahead, in units of the SD between trials: product of the difference in entries and that in the trials named at the left. 0: unrelated; bars: 95 % interval.</p><div class="ctl" id="jn-peek-ctl"></div><span id="jn-peek-leg"></span><div id="jn-peek"></div></div>
<div class="card w6"><h3>Mean activity as the head crosses into an arm</h3><p class="cap">Peeks and entries of the same arms from the same side, weighted alike; activity as recorded, all ROIs; band: 95 % interval.</p><div class="ctl" id="jn-course-ctl"></div><span id="jn-course-leg"></span><div id="jn-course"></div></div>
<div class="card w6"><h3>Effect of light in every square</h3><p class="cap">Lights on minus off while moving, mean over ROIs, behaviour held constant; maze coordinates.</p><div class="ctl" id="jn-map-ctl"></div><div id="jn-map"></div><p class="cap" id="jn-map-n"></p></div>
<div class="card w6"><h3>Effect of light at the junctions</h3><p class="cap">Lights on minus off in passes from the same arm, behaviour held constant; bars: 95 % interval.</p><div class="ctl" id="jn-light-ctl"></div><div id="jn-light"></div></div>
<div class="card w12"><h3>Share of ROIs that tell two kinds of trial apart</h3><p class="cap">ROIs with p &lt; 0.05 (labels exchanged within strata): recorded / with the behaviour of another mouse. Bold: above the control, 95 % interval of the difference in the same ROIs. Calcium events are 0 in most trials, so that regressing out behaviour alone produces differences between arms; the control shows how many.</p>{shares}</div>
<div class="card w12"><details><summary>Every test of this section</summary><p class="cap">q: Benjamini–Hochberg over all tests of the same comparison, all ROIs together, behaviour held constant.</p><div id="jn-all"></div></details></div>
</div>
<p class="cap">Activity is a little higher in the second before a peek than before an entry (dF/F0 {num(early[0]["est"], 3)} SD, {pt(early[0]["p"])}, q = {num(early[0]["q"])}) and after passes with a peek than after the same passes without (dF/F0 {num(later[0]["est"], 3)} SD, {pt(later[0]["p"])}, q = {num(later[0]["q"])}): to be followed, not shown. Movement of the image was regressed out in a further variant of every test; the results on the arm taken remain, those on peeks in dF/F0. Head movement at the choice point: Redish 2016, “Vicarious trial and error”, Nat Rev Neurosci 17:147–159, doi:10.1038/nrn.2015.30. Retrosplenial neurons that combine place in a route with the turn made: Alexander and Nitz 2015, “Retrosplenial cortex maps the conjunction of internal and external spaces”, Nat Neurosci 18:1143–1151, doi:10.1038/nn.4058.</p>
</section>
"""
    findings = [
        (
            "Activity during a peek resembles that of an entry into the same arm",
            f"ROIs that are more active in one of the two arms ahead when the mouse enters it are "
            f"also more active there when it only puts its head in (agreement {num(dff['est'])} "
            f"of the variance between trials in dF/F0, {span(dff['lo'], dff['hi'])}; "
            f"{dff['mice_above']:.0f} of {dff['mice']} mice), with speed, turning and head "
            "direction held constant, and also when it then leaves by another arm. With the "
            "behaviour of another mouse there is no agreement. With the movement of the image "
            "regressed out it remains in dF/F0, but is no longer shown in the deconvolved signal "
            "and the spike rate.",
            "expl",
            "junctions",
        ),
        (
            "Activity does not show which way the mouse had come",
            f"After a dead end mice avoid the way they came, but {between(memory)} of ROIs tell "
            "apart two passes with the same movement and a different way in; 5 % are expected "
            "by chance.",
            "none",
            "junctions",
        ),
    ]
    limits = [
        "<li>At a junction the two arms ahead differ in place, in the direction of travel and in "
        "the turn made. Behaviour was regressed out, but a neuron that follows head direction "
        "only at one place cannot be told from one that follows the place.</li>",
        "<li>The absence of a trace of the route before a dead end holds for single ROIs in "
        f"{trials['way it came|all']['one'] + trials['way it came|all']['two']:,} passes; a code "
        "spread over many neurons was not tested.</li>",
    ]
    celltype = [
        (
            "Share of ROIs that differ by the arm taken, 60 passes per recording, all ROIs",
            dict(penk=equal["a"], nonpenk=equal["b"], kind="share", p_cell=equal["p"],
                 p_shuffle=equal.get("p_shuffle"), p_mouse=None),
            "No difference with equal numbers of passes; with all passes more Penk⁻CamKII+ ROIs "
            "pass the test, and their recordings hold more passes.",
        )
    ]  # fmt: skip
    return {
        "id": "junctions",
        "nav": "Activity at junctions",
        "html": html,
        "findings": findings,
        "support": [],
        "limits": limits,
        "celltype": celltype,
    }
