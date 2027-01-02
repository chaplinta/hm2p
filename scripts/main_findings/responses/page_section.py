"""The section of the main-findings page on calcium events, speed, tuning strength and controls.

``section(J)`` takes the content of results/main-findings/data/responses.json
(responses/page_data.py) and returns the section and what belongs elsewhere on the page. It reads
no file and computes nothing. Where a sentence states a conclusion, the function stops
(SystemExit) when ``J`` no longer supports it. The charts are drawn by page/sections.js.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_io import n1, pc, pt, span  # noqa: E402

SIGNALS = ("events", "dff", "deconv", "spikes")


def stop(claim: str) -> None:
    raise SystemExit(f"Events, speed and tuning strength: {claim} no longer holds: revise it.")


def num(v, d: int = 2) -> str:
    """A number with a true minus sign; a dash where there is none."""
    return "–" if v is None else n1(v, d).replace("-", "−")


def est(r: dict, d: int = 2, scale: float = 1.0, unit: str = "", p: bool = True) -> str:
    """Estimate, 95 % interval and p value as text."""
    text = f"{num(scale * r['est'], d)}{unit} ({span(r['lo'], r['hi'], d, scale, unit)}"
    return text + (f"; {pt(r['p'])})" if p else ")")


def cells(tag: str, items, first: int) -> str:
    """Cells of one table row; the first columns are text, the others numbers."""
    number = ' class="n"'
    return "".join(f"<{tag}{number * (i >= first)}>{c}</{tag}>" for i, c in enumerate(items))


def html_table(head, items, first: int = 1) -> str:
    body = "".join(f"<tr>{cells('td', r, first)}</tr>" for r in items)
    return (
        f'<div class="scroll"><table><thead><tr>{cells("th", head, first)}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def section(J: dict) -> dict:
    """The section, its rows for other parts of the page, and its guards; see the module."""
    tests, n, beh = J["tests"], J["n"], J["behaviour"]
    total = sum(n.values())

    def t(section: str, measure: str, signal: str, contrast: str, group: str = "cells") -> dict:
        return tests["|".join((section, measure, signal, group, contrast))]

    def four(section: str, measure: str, contrast: str, group: str = "cells") -> list[dict]:
        return [t(section, measure, s, contrast, group) for s in SIGNALS]

    def between(rs, d: int = 0, scale: float = 100.0, unit: str = " %") -> str:
        """Smallest to largest estimate of the four signals."""
        v = [r["est"] for r in rs]
        return span(min(v), max(v), d, scale, unit)

    # ---------------------------------------------------------------- events
    freq = t("events", "freq", "events", "light")
    still = t("events", "freq", "events", "light, still")
    moving = t("events", "freq", "events", "light, moving")
    move = t("events", "freq", "events", "movement")
    amp = t("events", "amp", "dff", "light")
    soma_amp = t("events", "amp", "dff", "light", "soma")
    shape = [t("events", m, "dff", "light") for m in ("rise", "half_decay", "width")]
    if not (freq["lo"] > 1.2 and still["lo"] > 1 and moving["lo"] > 1 and amp["est"] < 1.1):
        stop("that light changes the number of events much more than their size")
    if not all(r["lo"] < 1 < r["hi"] for r in shape):
        stop("that the time course of an event is the same in light and darkness")
    # ---------------------------------------------------------------- speed
    start, end = (four("speed", f"{k} of movement", "level") for k in ("start", "stop"))
    matched = four("speed", "matched movement", "movement")
    up = four("speed", "share up, rho_speed", "level")
    on_moving = four("speed", "switch on, moving", "level")
    on_still = four("speed", "switch on, still", "level")
    if not (all(r["lo"] > 0 for r in start) and all(r["hi"] < 0 for r in end)):
        stop("that activity rises when movement starts and falls when it stops")
    if not all(r["lo"] > 0 for r in on_moving) or any(r["lo"] > 0 for r in on_still):
        stop("the response to the lights while moving, and its absence while still")
    # ---------------------------------------------------------------- tuning and controls
    share = {
        (v, k): four("controls", f"share tuned, {v}: {k}", "level")
        for v in ("hd", "place")
        for k in ("own", "image", "other")
    }
    gap = {
        v: four("controls", f"share tuned, {v}", "image movement out - other mouse")
        for v in ("hd", "place")
    }
    if not all(r["lo"] > 0 for v in gap.values() for r in v):
        stop("that more ROIs are tuned than with the behaviour of another mouse")
    if any(r["est"] > 0.07 for v in ("hd", "place") for r in share[v, "other"]):
        stop("that the test passes about 5 % of ROIs with the behaviour of another mouse")
    hd_ld, place_ld = (four("tuning", f"share tuned, {v}", "light") for v in ("hd", "place"))
    hd_eq = t("tuning", "mvl_x, equal events", "events", "light")
    place_eq = t("tuning", "info_x, equal events", "events", "light")
    if not all(r["lo"] > 0 for r in hd_ld):
        stop("that fewer ROIs are tuned to head direction in the dark")
    if not hd_eq["lo"] < 0 < hd_eq["hi"]:
        stop("that weaker tuning to head direction in the dark is not shown at equal events")
    if not place_eq["lo"] < 0 < place_eq["hi"] or sum(r["lo"] > 0 for r in place_ld) > 1:
        stop("that tuning to place does not differ consistently between light and darkness")
    both = four("tuning", "share tuned to both", "level")
    syl = four("conditions", "share, syllable", "level")
    down = t("controls", "events per minute, downward", "events", "light")
    down_move, up_move = (
        t("controls", f"events per minute, {k}ward", "events", "movement") for k in ("down", "up")
    )
    ratio = t("controls", "downward events for one upward", "events", "down / up")
    light_im = [t("controls", "lights on against off: image", s, "light") for s in SIGNALS]
    move_im = [t("controls", "moving against still: image", s, "movement") for s in SIGNALS]
    if not (down["lo"] < 1 < down["hi"] and ratio["hi"] < 0.15):
        stop("that downward events are few and do not change with the light")
    if not all(r["p"] < 0.05 for r in light_im + move_im):
        stop("that the effects of light and movement remain without movement of the image")
    off1, off2 = (
        t("controls", f"switch off, raw, {k}", "dff", "level") for k in ("first", "later")
    )
    on2 = t("controls", "switch on, raw, later", "dff", "level")
    if not off1["lo"] < 0 < off1["hi"] or -off1["lo"] > on2["est"] / 2:
        stop("that the raw trace does not fall at once when the lights go off")
    # ---------------------------------------------------------------- shared activity
    pair, pair_im, pair_cy = (
        t("conditions", "pair", "spikes", "level"),
        t("controls", "pair_image", "spikes", "level"),
        t("controls", "pair_cycle", "spikes", "level"),
    )
    pair_ld = four("conditions", "pair", "light")
    if all(r["hi"] < 0 for r in pair_ld) or all(r["lo"] > 0 for r in pair_ld):
        stop("that the signals disagree on whether ROIs share more in light or in darkness")
    # ---------------------------------------------------------------- cell types
    typed = {k: v for k, v in tests.items() if "|cells|" in k and k.endswith("type")}
    below = sum(r["p"] < 0.05 for r in typed.values())
    q_min = min(r["q"] for r in typed.values() if "q" in r)
    if q_min < 0.05:
        stop("that no difference between the cell types is left after correction")
    cross = {k: v for k, v in typed.items() if k.endswith("x type")}
    ahv = four("speed", "share up, rho_ahv", "type")
    sp_t = four("speed", "share up, rho_speed", "type")
    lr = four("earlier turning", "share, left against right", "type")
    freq_t = t("events", "freq", "events", "light x type")
    if sum(r["hi"] < 0 for r in ahv) < 3:
        stop("that fewer Penk+ ROIs rise with angular head velocity in three signals")

    # ---------------------------------------------------------------- tables
    def forty(r: dict, d: int, scale: float = 1.0) -> str:
        star = "<b>" if r["p"] < 0.05 else ""
        text = f"{num(scale * r['est'], d)} ({span(r['lo'], r['hi'], d, scale)})"
        return f"{star}{text}{'</b>' if star else ''}"

    def line(label, sec, measure, contrast, d=2, scale=1.0, group="cells"):
        return [label, *(forty(r, d, scale) for r in four(sec, measure, contrast, group))]

    head = ["", "Calcium events", "dF/F0", "Deconvolved dF/F0", "Spike rate"]
    by_light = html_table(
        head,
        [
            line("Activity, lights on / off*", "earlier activity", "lights on against off", "light"),
            line("&nbsp; the same while still*", "earlier activity",
                 "lights on against off, still", "light"),
            line("&nbsp; the same while moving*", "earlier activity",
                 "lights on against off, moving", "light"),
            line("Moving / still*", "earlier activity", "moving against still", "movement"),
            line("&nbsp; at 1.5 to 12 cm/s / first 1 to 5 s of rest*", "speed",
                 "matched movement", "movement"),
            line("Start of movement, change", "speed", "start of movement", "level"),
            line("Stop of movement, change", "speed", "stop of movement", "level"),
            line("Lights come on while moving, change", "speed", "switch on, moving", "level"),
            line("Lights come on while still, change", "speed", "switch on, still", "level"),
            line("Tuned to head direction, on − off (points)", "tuning", "share tuned, hd",
                 "light", 1, 100),
            line("Mean vector length above chance, on − off", "tuning", "mvl_x", "light", 3),
            line("Tuned to place, on − off (points)", "tuning", "share tuned, place", "light",
                 1, 100),
            line("Spatial information above chance, on − off", "tuning", "info_x", "light", 4),
            line("Correlation between ROIs, on − off", "conditions", "pair", "light", 3),
            line("Autocorrelation at 2 s, on − off", "conditions", "ac2", "light", 3),
        ],
    )  # fmt: skip

    def pair_row(label, rs, d=0, scale=100.0, unit=" %"):
        return [
            label,
            *(
                f"{num(scale * r['a'], d)} / {num(scale * r['b'], d)}{unit}<br>{pt(r['p'])}, "
                f"{num(r['p_shuffle'], 3)}"
                for r in rs
            ),
        ]

    by_type = html_table(
        head,
        [
            pair_row("Tuned to head direction", four("tuning", "share tuned, hd", "type")),
            pair_row("Tuned to place", four("tuning", "share tuned, place", "type")),
            pair_row("Left against right head turns", lr),
            pair_row("Rises with angular head velocity", ahv),
            pair_row("Rises with speed", sp_t),
            pair_row("Differs between syllables", four("conditions", "share, syllable", "type")),
            pair_row("Lights on − off", four("earlier activity", "lights on against off",
                     "light x type"), 2, 1, ""),
            pair_row("Moving − still", four("earlier activity", "moving against still",
                     "movement x type"), 2, 1, ""),
            pair_row("Tuned to head direction, on − off (points)",
                     four("tuning", "share tuned, hd", "light x type"), 0, 100, ""),
            pair_row("Tuned to place, on − off (points)",
                     four("tuning", "share tuned, place", "light x type"), 0, 100, ""),
            pair_row("Correlation between ROIs", four("conditions", "pair", "type"), 3, 1, ""),
        ],
    )  # fmt: skip
    b_names = (
        ("right_all", "Share of the time in the right three of seven columns", 100, 1),
        ("right_moving", "&nbsp; the same, moving", 100, 1),
        ("right_still", "&nbsp; the same, still", 100, 1),
        ("share_still", "Share of the time still", 100, 1),
        ("bout_median_still", "Median rest (s)", 1, 2),
        ("bouts_still", "Rests per minute", 1, 2),
        ("bout_median_travel", "Median travel bout (s)", 1, 2),
        ("speed_q50", "Median speed while moving (cm/s)", 1, 2),
        ("speed_q95", "95th percentile of speed (cm/s)", 1, 1),
        ("ahv_q50", "Median angular head velocity (°/s)", 1, 1),
        ("ahv_q95", "95th percentile of angular head velocity (°/s)", 1, 0),
    )
    by_behaviour = html_table(
        ["", "Lights on", "Lights off", "On − off", "p", "Penk+", "Penk⁻CamKII+", "p"],
        [
            [
                name,
                num(k * beh[m]["on"], d),
                num(k * beh[m]["off"], d),
                f"{num(k * beh[m]['light'][0], d)} "
                f"({span(beh[m]['light'][1], beh[m]['light'][2], d, k)})",
                pt(beh[m]["light"][3]),
                num(k * beh[m]["type"][0], d),
                num(k * beh[m]["type"][1], d),
                pt(beh[m]["type"][5]),
            ]
            for m, name, k, d in b_names
        ],
    )
    right, rest = beh["right_all"], beh["bout_median_still"]
    if not (right["light"][2] < 0 and rest["light"][2] < 0):
        stop("that the mice keep to the right and rest longer in the dark")
    turn = [beh[f"ahv_q{q}"]["light"][3] for q in (25, 50, 75, 95)]
    if min(turn) < 0.05:
        stop("that angular head velocity does not differ between light and darkness")

    html = f"""<section id="responses"><h2>Light and movement change how often calcium events occur, not their shape; fewer ROIs are tuned to head direction in the dark</h2>
<p>All counted ROIs are taken together here, one per cell: {n["soma"]} cell bodies, {n["dendrite"]} dendrites and {n["rejected_cell_like"]} ROIs that the classifier rejected but that have calcium events like those of cells, {total:,} in {J["recordings"]} recordings of {J["mice"]} mice. Every measure is tested over ROIs and in all four signals. Rejected ROIs are not used as a control; the controls are made from these same ROIs.</p>
<p><b>Events.</b> Calcium events are {est(freq)} times as frequent with the lights on. The rise is similar while the mouse is still ({num(still["est"])}) and while it moves ({num(moving["est"])}), and movement itself raises the frequency {est(move, 1)} times. Their peak is only {num(100 * (amp["est"] - 1), 0)} % larger with the lights on, {num(100 * (soma_amp["est"] - 1), 0)} % in cell bodies ({pt(soma_amp["p"])}), and rise time, half-decay time and width do not change.</p>
<p><b>Speed.</b> Most of the effect of movement is the step from rest to movement: activity rises around the start of movement, falls when the mouse stops, and is {between([q for q, k in zip(matched, SIGNALS, strict=True) if k != "dff"], 1, 1, "")} times as high during movement as in the first seconds of rest (events, deconvolved and spike rate; dF/F0 {num(matched[1]["est"])} standard deviations higher). During movement {between(up)} of ROIs rise further with speed (2.5 % expected by chance). When the lights come on while the mouse is moving, activity rises in all four signals; when it is still at the switch no rise was found, but only {on_still[0]["mice"]} mice have such switches and the intervals are wide.</p>
<p><b>Tuning.</b> {between(share["hd", "own"])} of ROIs are tuned to head direction and {between(share["place", "own"])} to place. Paired with the behaviour of another mouse, {between(share["hd", "other"])} and {between(share["place", "other"])} pass, as expected by chance at p &lt; 0.05. In the dark, {between(hd_ld, 0, 100, "")} percentage points fewer ROIs are tuned to head direction, in all four signals. That the tuning itself is weaker is not shown: with the same number of events in light and dark the mean vector length above chance is {num(hd_eq["est"], 3)} higher with the lights on ({span(hd_eq["lo"], hd_eq["hi"], 3)}; {pt(hd_eq["p"])}; {hd_eq["n"]} ROIs with enough events), so the smaller number of events in the dark may account for part of the difference. Tuning to place shows no consistent difference (equal events: {pt(place_eq["p"])}).</p>
<p><b>Cell types.</b> Of {len(typed)} comparisons of Penk+ with Penk⁻CamKII+ ROIs, {len(cross)} of them on the effect of light or movement, {below} have p &lt; 0.05 and none is left after correction (smallest q {num(q_min)}). The effect of light on event frequency is alike ({pt(freq_t["p"])}). The most consistent difference: activity rises with angular head velocity in fewer Penk+ ROIs, in three of the four signals (spike rate {pc(ahv[3]["a"])} against {pc(ahv[3]["b"])}; {pt(ahv[3]["p"])}, cell types shuffled over mice {pt(ahv[3]["p_shuffle"])}). Tuning to left against right turns points the same way. Both rest on {ahv[3]["mice"][1:-1].split(", ")[1]} Penk⁻CamKII+ mice and need more of them.</p>
<div class="grid">
<div class="card w6"><h3>Events with the lights on against off</h3><p class="cap">Mean over ROIs, each divided by its own mean; line: 95 % interval. Dashed: no difference. Kinetics without the mouse with GCaMP8f.</p><div class="ctl" id="rs-size-ctl"></div><div id="rs-size"></div></div>
<div class="card w6"><h3>Mean calcium event</h3><p class="cap" id="rs-course-n"></p><div class="ctl" id="rs-course-ctl"></div><span id="rs-course-leg"></span><div id="rs-course"></div></div>
<div class="card w6"><h3>Activity against head speed</h3><p class="cap">Mean over all ROIs; band: 95 % interval.</p><div class="ctl" id="rs-speed-ctl"></div><span id="rs-speed-leg"></span><div id="rs-speed"></div></div>
<div class="card w6"><h3>When movement starts and stops</h3><p class="cap">Mean over all ROIs; the mouse is in the state before and after for 1 s or more.</p><div class="ctl" id="rs-onset-ctl"></div><span id="rs-onset-leg"></span><div id="rs-onset"></div></div>
<div class="card w6"><h3>Tuned to head direction, with two controls</h3><p class="cap">Share of ROIs at p &lt; 0.05. Dashed: 5 %, expected by chance.</p><span id="rs-hd-leg"></span><div id="rs-hd"></div></div>
<div class="card w6"><h3>Tuned to place, with two controls</h3><p class="cap">Share of ROIs at p &lt; 0.05. Dashed: 5 %, expected by chance.</p><span id="rs-place-leg"></span><div id="rs-place"></div></div>
<div class="card w12"><h3>Light and movement in the four signals</h3><p class="cap">All {total:,} ROIs: estimate and 95 % interval; bold: p &lt; 0.05. * Ratio of means (1: no difference); for dF/F0, which has no zero, the difference in standard deviations of the ROI (0: no difference). Changes are in units of the mean of the ROI (dF/F0: standard deviations).</p>{by_light}</div>
<div class="card w12"><h3>Penk+ / Penk⁻CamKII+</h3><p class="cap">All ROIs, {ahv[3]["n"][1:-1].split(", ")[0]} against {ahv[3]["n"][1:-1].split(", ")[1]}. Under each pair: p over ROIs, and p with the cell types shuffled over mice. Not corrected.</p>{by_type}</div>
<div class="card w12"><h3>Controls for the effects of light and movement</h3><p class="cap">In place of rejected ROIs.</p><ul>
<li><b>Movement of the image.</b> With the registration shifts regressed out of every trace, activity is still higher with the lights on and during movement in all four signals (spike rate {num(light_im[3]["est"])} and {num(move_im[3]["est"])} times), and {between(share["hd", "image"])} of ROIs are still tuned to head direction, {between(share["place", "image"])} to place.</li>
<li><b>Fluctuations of the trace.</b> The event detector finds {num(100 * ratio["est"], 0)} downward events for every 100 upward ones. Downward events are as frequent with the lights on as off (ratio {num(down["est"])}, {span(down["lo"], down["hi"])}). During movement they rise {num(down_move["est"], 1)} times, upward events {num(up_move["est"], 1)} times.</li>
<li><b>Room light on the detector.</b> When the lights go off the raw trace does not fall at once ({num(100 * off1["est"], 1)} % in the first two frames; {span(off1["lo"], off1["hi"], 1, 100)}) but over seconds ({num(100 * off2["est"], 1)} % after 3 to 10 s), as activity does and added light would not. Light from the room can therefore make up at most about {num(-100 * off1["lo"], 1)} % of the raw trace, against a rise of {num(100 * on2["est"], 1)} % after the lights come on.</li>
<li><b>Shared activity.</b> ROIs 30 pixels or more apart correlate by {num(pair["est"], 3)} (spike rate, 1 s), {num(pair_im["est"], 3)} with movement of the image held constant, and {num(pair_cy["est"], 3)} when one of the two is taken one light cycle later. The signals disagree on whether they share more in light or in darkness.</li></ul></div>
<div class="card w12"><h3>What the mice do in light and darkness</h3><p class="cap">{right["n"]} recordings of {right["mice"]} mice, resampled as recordings within mice. The dark stretch before the first switch is left out. In the dark the mice spend {num(-100 * right["light"][0], 0)} percentage points more of their time on the right of the maze, also without that first stretch and while moving. In the light they turn in from that side towards the centre more often (<a href="#strategy">exploration strategy</a>); why is not known. Turning does not differ.</p>{by_behaviour}</div>
<div class="card w12"><details><summary>Every test of this section, by ROI kind</summary><p class="cap">Against the reference: the value itself, tested against zero, the share expected by chance or a ratio of 1. Two conditions are compared as a ratio of means for frequencies, sizes, times and activity (dF/F0 activity: difference), as a difference for shares, tuning and correlations. Penk+ − Penk⁻CamKII+ and comparisons of ROI kinds are differences; where they compare an effect of light or movement, it is the difference between the two conditions of each ROI, in units of its own mean. q: Benjamini–Hochberg over all tests of the same comparison, all ROIs.</p><div id="rs-all"></div></details></div>
</div>
<p class="cap">{between(both, 0)} of ROIs are tuned to both head direction and place. Activity differs between movement syllables beyond what movement state and speed explain in {between(syl)} of ROIs (5 % expected). Speed scores follow Kropff et al. 2015, “Speed cells in the medial entorhinal cortex”, Nature 523:419–424, doi:10.1038/nature14622, with rank correlation; downward events follow Dombeck et al. 2007, “Imaging large-scale neural activity with cellular resolution in awake, mobile mice”, Neuron 56:43–57, doi:10.1016/j.neuron.2007.08.003.</p>
</section>
"""
    findings = [
        (
            "Light and movement change how often calcium events occur, not their shape",
            f"Over {total:,} ROIs, events are {num(freq['est'])} times as frequent with the "
            f"lights on ({freq['mice_above']:.0f} of {J['mice']} mice) and {num(move['est'], 1)} times "
            f"as frequent during movement ({move['mice_above']:.0f} of {J['mice']}); their peak "
            f"differs by {num(100 * (amp['est'] - 1), 0)} % with the light and their time course "
            "not at all. Movement of the image, fluctuations of the trace and room light do not "
            "account for it.",
            "holds",
            "responses",
        ),
        (
            "Tuning to head direction and place is well above what the test gives with the "
            "behaviour of another mouse",
            f"{between(share['hd', 'own'])} of ROIs are tuned to head direction and "
            f"{between(share['place', 'own'])} to place, by signal; with the behaviour of "
            f"another mouse {between(share['hd', 'other'])} and "
            f"{between(share['place', 'other'])}. With movement of the image regressed out, "
            f"{between(share['hd', 'image'])} and {between(share['place', 'image'])} remain.",
            "holds",
            "responses",
        ),
        (
            "Fewer ROIs are tuned to head direction in the dark",
            f"{between(hd_ld, 0, 100, '')} percentage points fewer ROIs are tuned in the dark, in "
            f"all four signals ({min(r['mice_above'] for r in hd_ld):.0f} to "
            f"{max(r['mice_above'] for r in hd_ld):.0f} of {J['mice']} mice). With equal numbers of "
            f"events in light and dark the difference is not shown ({pt(hd_eq['p'])}), so fewer "
            "events in the dark may account for part of it. Tuning to place does not change "
            "consistently.",
            "expl",
            "responses",
        ),
    ]
    limits = [
        "<li>Regressing out the movement of the image also removes activity that goes with the "
        "movement of the mouse, so the effects that remain are lower bounds. Movement in depth "
        "was not measured.</li>",
        f"<li>With the behaviour of another mouse {between(four('controls', 'share tuned, speed: other', 'level'))} "
        "of ROIs pass the test for speed, more than 5 %, because all recordings share the light "
        "schedule; the shares for speed are to be read against that.</li>",
    ]
    celltype = [
        (
            "Share of ROIs whose spike rate rises with angular head velocity, all ROIs",
            dict(
                penk=ahv[3]["a"],
                nonpenk=ahv[3]["b"],
                kind="share",
                p_cell=ahv[3]["p"],
                p_shuffle=ahv[3]["p_shuffle"],
                p_mouse=None,
            ),
            "Lower in Penk+ in three of four signals; not significant after correction for all "
            "comparisons of its section.",
        )
    ]
    return {
        "id": "responses",
        "nav": "Events, speed, tuning",
        "html": html,
        "findings": findings,
        "support": [
            (
                "activity",
                "The comparison with control ROIs in this section is being replaced: rejected "
                "ROIs are no longer used as a control (rule of 1 January 2027). Controls made "
                'from the cells themselves are in the section <a href="#responses">events, '
                "speed, tuning</a>.",
            ),
            (
                "tuning",
                "The comparison with control ROIs in this section is being replaced (rule of "
                "1 January 2027). Tested against the behaviour of another mouse, tuning is well "
                'above chance: <a href="#responses">events, speed, tuning</a>.',
            ),
        ],
        "limits": limits,
        "celltype": celltype,
    }
