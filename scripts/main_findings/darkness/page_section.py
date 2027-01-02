"""The section of the main-findings page on behaviour with the lights on and off.

``section(J)`` takes the content of results/main-findings/data/darkness.json (written by
darkness/page_data.py) and returns the section as HTML with what belongs elsewhere on the page.
It reads no file and computes nothing: it picks values out of ``J`` and formats them. Where a
sentence states a conclusion, the build stops when ``J`` no longer supports it.
"""

# ruff: noqa: E501  (the text of the section is written as whole paragraphs)
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_io import iv, span  # noqa: E402

# unit of a measure: factor, decimals, unit as written in a table
UNITS = {
    "share of time": (100.0, 1, "% of the time"),
    "share of moving frames": (100.0, 3, "% of moving frames"),
    "cm/s": (1.0, 2, "cm/s"),
    "deg/s": (1.0, 1, "°/s"),
    "maze squares": (1.0, 4, "maze squares"),
    "circular variance": (1.0, 4, "circular variance"),
    "per min": (1.0, 2, "per minute"),
    "per min of movement": (1.0, 2, "per minute of movement"),
    "bits": (1.0, 3, "bits"),
}
BINS_10 = ["0 to 10 s", "10 to 20 s", "20 to 30 s", "30 to 40 s", "40 to 50 s", "50 to 60 s"]
NO_DIFFERENCE = (
    "frac_spot",
    "speed_moving",
    "ahv_moving",
    "headbody_moving",
    "moves_per_min",
    "dead_end_per_min",
    "choice_entropy",
)
TRACKED = ("speed_moving", "ahv_moving", "headbody_moving")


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


def num(x, d: int = 1, scale: float = 1.0, sign: bool = False) -> str:
    """A number as text with a true minus sign; "–" when there is none."""
    if x is None:
        return "–"
    text = f"{scale * x:+.{d}f}" if sign else f"{scale * x:.{d}f}"
    if float(text) == 0:
        text = text.lstrip("+-")
    return text.replace("-", "−")


def p_text(p) -> str:
    """A p value for a table column."""
    if p is None:
        return "–"
    return "&lt; 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def between(r: dict, d: int = 1, scale: float = 1.0, unit: str = "") -> str:
    """The interval of a result as "a to b"; "–" when there is none."""
    return "–" if r["lo"] is None else span(r["lo"], r["hi"], d, scale, unit)


def mice(r: dict) -> str:
    """Mice in the more common direction, as "a of n mice"."""
    return f"{max(r['mice_above'], r['mice_below'])} of {r['n_mice']} mice"


def apart(r: dict) -> bool:
    """True when the interval of a result excludes zero."""
    return r["lo"] > 0 or r["hi"] < 0


def stop(what: str) -> None:
    raise SystemExit(f"Darkness: {what} no longer holds: revise it.")


def check(J: dict) -> None:
    """Stops the build when a conclusion of the text is no longer supported by ``J``."""
    M, C, T, E, K = J["measures"], J["contrasts"], J["timecourse"], J["events"], J["tracking"]
    if not (M["frac_still"]["hi"] < 0 and M["frac_travel"]["lo"] > 0):
        stop("that the mouse is still less and travels more with the lights on")
    if not (M["peeks_per_min"]["lo"] > 0 and M["peeks_per_moving_min"]["lo"] > 0):
        stop("that peeks are more frequent with the lights on, also per minute of movement")
    if not M["midline_moving"]["lo"] > 0:
        stop("that the head is further from the midline with the lights on")
    for m in NO_DIFFERENCE:
        if apart(M[m]):
            stop(f"that {m} does not differ between light and dark")
    peeks = E["peeks"]["per_min"]
    if not (
        C["frac_still"]["early_on"]["hi"] < 0
        and C["frac_travel"]["early_on"]["lo"] > 0
        and peeks["early_on"]["lo"] > 0
        and C["midline_moving"]["early_on"]["lo"] > 0
    ):
        stop("that the differences are largest in the first 10 s after the lights come on")
    late = (C["frac_still"]["late"], C["frac_travel"]["late"], C["midline_moving"]["late"])
    if any(apart(r) for r in (*late, peeks["late"])):
        stop("that no difference is shown in the last 30 s of the minute")
    if J["derived"]["early_off"]["excluding_zero"] != 0:
        stop("that nothing changes when the lights go off")
    still, spot = T["frac_still"], T["frac_spot"]["s1"]["light"]
    if not (
        still["s1"]["light"][0]["est"] < still["s10"]["dark"][-1]["est"]
        and min(spot[0]["est"], spot[1]["est"]) > max(r["est"] for r in spot[4:])
    ):
        stop("the course of the first seconds after the lights come on")
    if J["derived"]["celltype_p_min"] < 0.05:
        stop("that no measure differs between the two cell types")
    groups = ("penk", "nonpenk")
    if not all(M["frac_still"][g] < 0 and M["peeks_per_min"][g] > 0 for g in groups):
        stop("that both groups of mice respond to the lights in the same direction")
    if any(apart(r) for r in K["speed_moving"]["other"].values()):
        stop("that the precision of the tracking does not differ between light and dark")
    if not J["derived"]["midline_mm"]["est"] < 1.0:
        stop("that the difference in the distance from the midline is below 1 mm")
    for m in TRACKED:
        alone, seen = K[m]["diff_from_tracking"], K[m]["diff"]
        if max(abs(alone["lo"]), abs(alone["hi"])) > 0.1 * (seen["hi"] - seen["lo"]):
            stop(f"that the tracking cannot account for a difference in {m}")
    if J["tracking_after_switch"]["low_any"]["light"]["lo"] > 0:
        stop("that the likelihoods are no lower in the first second after the lights come on")
    F = J["first_minute"]
    if not (F["frac_still"]["hi"] < 0 and F["moves_per_min"]["lo"] > 0):
        stop("that the mouse moves more in the first minute of a recording")


def section(J: dict) -> dict:
    """The section, its key finding, and the sentences and rows for other parts of the page."""
    check(J)
    M, C, T, E, K = J["measures"], J["contrasts"], J["timecourse"], J["events"], J["tracking"]
    F, X = J["first_minute"], J["derived"]
    still, travel, spot = M["frac_still"], M["frac_travel"], M["frac_spot"]
    peeks, peeks_moving, midline = (
        M["peeks_per_min"],
        M["peeks_per_moving_min"],
        M["midline_moving"],
    )

    def share(x, sign=False):
        return num(x, 1, 100, sign)

    def points(r):
        return f"{share(r['est'], True)} points, {iv(r['lo'], r['hi'], 1, 100)}"

    def difference(m, unit=""):
        _, d, _ = UNITS[M[m]["unit"]]
        return f"{num(M[m]['est'], d, 1, True)}{unit}, {between(M[m], d)}"

    def measure_row(m):
        r = M[m]
        k, d, unit = UNITS[r["unit"]]
        return [
            r["label"],
            unit,
            num(r["light_mean"], d, k),
            num(r["dark_mean"], d, k),
            num(r["est"], d, k, True),
            between(r, d, k),
            p_text(r["p"]),
            f"{r['mice_above']} / {r['mice_below']}",
            str(r["n_recordings"]),
            num(r["est_tether_known"], d, k, True),
        ]

    head = [
        "Measure",
        "Unit",
        "Lights on",
        "Lights off",
        "On minus off",
        "95 % interval",
        "p",
        "Mice higher on / off",
        "Recordings",
        "On minus off, tether periods marked",
    ]
    planned = html_table(head, [measure_row(m) for m in J["primary"]])
    others = html_table(head, [measure_row(m) for m in M if m not in J["primary"]])

    def course(m, key, light):
        k, d, _ = UNITS[M[m]["unit"]]
        return [num(r["est"], d, k) for r in T[m][key][light]]

    lights = (("light", "on"), ("dark", "off"))
    course_rows = [
        [f"{M[m]['label'].capitalize()}, {UNITS[M[m]['unit']][2]}", name, *course(m, "s10", key)]
        for m in ("frac_still", "frac_spot", "frac_travel", "midline_moving")
        for key, name in lights
    ]
    course_rows[6:6] = [
        ["Peeks per minute", name, *(num(r["est"], 2) for r in E["peeks"]["per_min"][key])]
        for key, name in lights
    ]
    course_table = html_table(["Measure", "Lights", *BINS_10], course_rows)
    second_table = html_table(
        ["Measure", "After the lights go", *(f"{i + 1}" for i in range(10))],
        [
            [
                f"{M[m]['label'].capitalize()}, {UNITS[M[m]['unit']][2]}",
                name,
                *course(m, "s1", key),
            ]
            for m in ("frac_still", "frac_spot", "frac_travel", "speed_moving", "ahv_moving")
            for key, name in lights
        ],
    )

    def contrast_cells(rows, d, k):
        return [
            f"{num(rows[c]['est'], d, k, True)} ({between(rows[c], d, k)})"
            for c in ("early_on", "early_off", "late")
        ]

    contrast_rows = [
        [f"{M[m]['label'].capitalize()}, {unit}", *contrast_cells(C[m], d, k)]
        for m in ("frac_still", "frac_spot", "frac_travel", "midline_moving")
        for k, d, unit in [UNITS[M[m]["unit"]]]
    ]
    contrast_rows += [
        [label, *contrast_cells(E[e]["per_min"], 2, 1)]
        for e, label in (
            ("peeks", "Peeks per minute"),
            ("moves", "Moves between squares per minute"),
            ("dead_end", "Dead-end entries per minute"),
        )
    ]
    contrast_rows.append(
        ["Entropy of the arm taken at a junction, bits"]
        + contrast_cells(E["choice_entropy"]["passes"], 3, 1)
    )
    contrast_table = html_table(
        [
            "Measure",
            "First 10 s minus last 30 s, lights on",
            "First 10 s minus last 30 s, lights off",
            "Last 30 s, lights on minus off",
        ],
        contrast_rows,
        first=1,
    )
    tracked = {"speed_moving": (2, 3), "ahv_moving": (1, 2), "headbody_moving": (4, 5)}
    tracking_table = html_table(
        [
            "Measure",
            "Unit",
            "On minus off, observed",
            "Reading in a still mouse, lights on",
            "Lights off",
            "On minus off from those readings alone",
        ],
        [
            [
                M[m]["label"].capitalize(),
                UNITS[M[m]["unit"]][2],
                f"{num(K[m]['diff']['est'], d, 1, True)} ({between(K[m]['diff'], d)})",
                num(K[m]["floor_light"], fine),
                num(K[m]["floor_dark"], fine),
                f"{num(K[m]['diff_from_tracking']['est'], fine, 1, True)} "
                f"({between(K[m]['diff_from_tracking'], fine)})",
            ]
            for m, (d, fine) in tracked.items()
        ],
    )
    first_table = html_table(
        [
            "Measure",
            "Unit",
            "First minute",
            "Later dark minutes",
            "Lit minutes",
            "First minus later dark",
        ],
        [
            [
                M[m]["label"].capitalize(),
                unit,
                num(r["first_mean"], d, k),
                num(r["dark_mean"], d, k),
                num(r["light_mean"], d, k),
                f"{num(r['est'], d, k, True)} ({between(r, d, k)})",
            ]
            for m, r in F.items()
            for k, d, unit in [UNITS[M[m]["unit"]]]
        ],
    )

    s10, s1 = T["frac_still"]["s10"], T["frac_still"]["s1"]
    dark_still = [r["est"] for r in s10["dark"]]
    lit_peeks = [r["est"] for r in E["peeks"]["per_min"]["light"]]
    dark_peeks = [r["est"] for r in E["peeks"]["per_min"]["dark"]]
    spot_s1 = [r["est"] for r in T["frac_spot"]["s1"]["light"]]
    speed_s1 = [r["est"] for r in T["speed_moving"]["s1"]["light"]]
    ahv_s1 = [r["est"] for r in T["ahv_moving"]["s1"]["light"]]
    early_still, late_still = C["frac_still"]["early_on"], C["frac_still"]["late"]
    late_peeks = E["peeks"]["per_min"]["late"]
    mm = X["midline_mm"]
    speed, ahv = K["speed_moving"], K["ahv_moving"]
    low = J["tracking_after_switch"]["low_any"]["light"]
    first_still, first_moves = F["frac_still"], F["moves_per_min"]
    n, n_mice = J["n_recordings"], J["n_mice"]

    html = f"""<section id="darkness"><h2>When the lights come on the mouse moves more for about 20 s; in steady light and darkness it behaves alike (exploratory)</h2>
<p>Exploratory, on {n} recordings of {n_mice} mice ({J["n_penk"]} Penk+, {J["n_nonpenk"]} Penk⁻CamKII+): the recordings of the analysis and {J["n_outside_analysis"]} that were left out for imaging quality alone. Behaviour was measured in each of the {J["periods"]["total"]} minutes between two switches of the lights, and each minute was compared with the two minutes of the other light either side of it, which removes the decline of activity over a recording. A recording gives one difference, lights on minus off; the mean over recordings has a 95 % interval from a bootstrap over mice and then recordings. {J["n_measures"]} measures were looked at, {J["n_primary"]} of them planned beforehand; p values are not corrected. In {J["n_tether_unknown"]} recordings the periods in which the tether held the mouse are not marked; the last column of the table gives each difference without them.</p>
<p>With the lights on the mouse is still for {share(still["light_mean"])} % of the time against {share(still["dark_mean"])} % in darkness ({points(still)}; {mice(still)}) and travels for {share(travel["light_mean"])} % against {share(travel["dark_mean"])} % ({points(travel)}; {mice(travel)}). The time it moves on the spot is the same ({share(spot["light_mean"])} % and {share(spot["dark_mean"])} %). It peeks into side arms {num(peeks["light_mean"], 2)} times a minute against {num(peeks["dark_mean"], 2)} ({num(peeks["est"], 2, 1, True)}, {iv(peeks["lo"], peeks["hi"])}; {mice(peeks)}), and as much more per minute of movement ({num(peeks_moving["est"], 2, 1, True)}, {between(peeks_moving, 2)}). In corridors its head is {num(mm["est"], 1)} mm further from the midline ({between(mm, 1, 1, " mm")}; {mice(midline)}).</p>
<div class="grid"><div class="card w12"><h3>Lights on against off</h3><p class="cap">Mean over the recordings of the value in the lit and in the dark minutes, and of the difference of each minute from its two neighbours. Interval and p: bootstrap over mice, then recordings. The {J["n_primary"]} measures planned beforehand.</p>{planned}<details><summary>The other {J["n_measures"] - J["n_primary"]} measures: the same by movement state, and events per minute of movement</summary>{others}</details></div></div>
<p>All three differences are a response to the lights coming on. In the first 10 s of light the mouse is still for {share(s10["light"][0]["est"])} % of the time and in the last 10 s for {share(s10["light"][-1]["est"])} %, against {span(min(dark_still), max(dark_still), 1, 100, " %")} throughout the dark minute; the first 10 s of light differ from its last 30 s by {points(early_still)} ({mice(early_still)} in that direction). Peeks are at {num(lit_peeks[0], 2)} a minute in the first 10 s of light and at {span(min(lit_peeks[1:]), max(lit_peeks[1:]))} afterwards, against {span(min(dark_peeks), max(dark_peeks))} in darkness. In the last 30 s the lit and the dark minute differ by {share(late_still["est"], True)} points of time still ({iv(late_still["lo"], late_still["hi"], 1, 100)}) and by {num(late_peeks["est"], 2, 1, True)} peeks a minute ({between(late_peeks, 2)}): a lasting difference is neither shown nor excluded. When the lights go off nothing changes: of the {X["early_off"]["n"]} comparisons of the first 10 s of darkness with its last 30 s, none has an interval that excludes zero.</p>
<div class="grid"><div class="card w7"><h3>From the switch, in bins of 10 s</h3><p class="cap">Mean over the {n} recordings of the frames of all minutes of that light; peeks pooled over the minutes of all mice.</p>{course_table}</div>
<div class="card w5"><h3>Start against end of the minute, and the ends of the two minutes</h3><p class="cap">Difference with its 95 % interval. Events and the entropy at junctions are pooled over mice, with a bootstrap over mice and then minutes.</p>{contrast_table}</div></div>
<p>The mouse reacts within a second. In the first second after the lights come on it is still for {share(s1["light"][0]["est"])} % of the time, against {share(s10["dark"][-1]["est"])} % in the last 10 s of darkness. It moves on the spot for {share(spot_s1[0])} and {share(spot_s1[1])} % of the first two seconds, slowly (head speed {num(speed_s1[0], 2)} cm/s and absolute angular head velocity {num(ahv_s1[0], 1)}°/s in the first second, against {span(min(speed_s1[3:]), max(speed_s1[3:]), 1)} cm/s from the fourth second and {span(min(ahv_s1[1:]), max(ahv_s1[1:]), 1)}°/s from the second), and from the third second it travels more.</p>
<div class="grid"><div class="card w12"><h3>The first 10 s after each switch, second by second</h3><p class="cap">Mean over the {n} recordings. Columns: seconds from the switch.</p>{second_table}</div></div>
<p>None of the other measures of this section differs. While the mouse moves, head speed is {num(M["speed_moving"]["light_mean"], 2)} against {num(M["speed_moving"]["dark_mean"], 2)} cm/s ({difference("speed_moving")}), absolute angular head velocity {num(M["ahv_moving"]["light_mean"], 1)} against {num(M["ahv_moving"]["dark_mean"], 1)}°/s ({difference("ahv_moving")}) and the circular variance of the angle of the head on the body {num(M["headbody_moving"]["light_mean"], 4)} against {num(M["headbody_moving"]["dark_mean"], 4)} ({difference("headbody_moving")}). Moves between squares ({difference("moves_per_min", " per minute")}), entries of dead ends ({difference("dead_end_per_min", " per minute")}) and the entropy of the arm taken at a junction ({difference("choice_entropy", " bits")}) do not differ either. No measure differs between Penk+ and Penk⁻CamKII+ mice (smallest p = {num(X["celltype_p_min"], 2)}, one value per mouse, exact permutation over mice).</p>
<p>The tracking does not produce these results. Its precision does not differ between lights on and off. In frames in which the mouse is still, head speed reads {num(speed["floor_light"], 2)} cm/s with the lights on and {num(speed["floor_dark"], 2)} off, and absolute angular head velocity {num(ahv["floor_light"], 1)} and {num(ahv["floor_dark"], 1)}°/s; a difference of these readings alone would change head speed while moving by {num(speed["diff_from_tracking"]["est"], 3)} cm/s and angular head velocity by {num(ahv["diff_from_tracking"]["est"], 2)}°/s. In the first second after the lights come on, head keypoints fall below the likelihood cut-off no more often than in the rest of the lit minute ({num(low["diff_mean"], 1, 100, True)} points, {between(low, 1, 100)}). Two things cannot be excluded: that part of the movement on the spot in that first second is a shift of the tracked points with the illumination, and that the {num(mm["est"], 1)} mm of distance from the midline, which is less than the error of a head keypoint against the human labels, is one too, although it is absent in the second half of the lit minute.</p>
<div class="grid"><div class="card w7"><h3>What the tracking alone would give</h3><p class="cap">Readings in frames in which the mouse is still are an upper limit of the error of the tracking. Last column: the difference between light and dark if the behaviour were the same and only those readings differed.</p>{tracking_table}</div>
<div class="card w5"><h3>The first minute of a recording</h3><p class="cap">The {num(X["first_s"], 0)} s of darkness before the first switch against the later dark minutes; difference with its 95 % interval.</p>{first_table}</div></div>
<p>Every recording begins with a minute of darkness before the first switch. In it the mouse is still for {share(first_still["first_mean"])} % of the time ({share(first_still["dark_mean"])} % in the later dark minutes) and makes {num(first_moves["first_mean"], 1)} moves between squares a minute ({num(first_moves["dark_mean"], 1)}). That minute is not part of this comparison, but a comparison that takes darkness as all frames with the lights off includes it.</p>
<p>For the rest of the page this means: a difference in activity between light and dark over all frames includes that of {share(-still["est"])} points less immobility, while the comparisons within still and within moving frames do not; a rise of activity when the lights come on coincides with the onset of movement, while the fall when they go off has no counterpart in behaviour; and tuning, the model and the decoding on moving frames are compared under the same speed, turning and angle of the head on the body.</p></section>"""

    findings = [
        (
            "Mice are more active and peek more for about 20 s after the lights come on",
            f'With the lights on the mouse is still for {share(-still["est"])} points less of the time ({iv(-still["hi"], -still["lo"], 1, 100)}; {mice(still)}) and peeks {num(peeks["est"], 2)} times a minute more ({between(peeks, 2)}; {mice(peeks)}). Both differences are largest in the first 10 s after the lights come on and are not shown in the last 30 s of the minute; nothing changes when the lights go off. Head speed, angular head velocity, the angle of the head on the body, the number of dead-end entries and the entropy of the choice of arm do not differ; which way the mice take on the right side of the maze does (<a href="#strategy">exploration strategy</a>). Exploratory: {J["n_measures"]} measures, {n} recordings of {n_mice} mice.',
            "expl",
            "darkness",
        )
    ]
    support = [
        (
            "behaviour",
            f'The difference in peeks between light and dark is confined to the first 20 s after the lights come on ({num(lit_peeks[0], 2)} a minute in the first 10 s, {span(min(lit_peeks[1:]), max(lit_peeks[1:]))} afterwards, {span(min(dark_peeks), max(dark_peeks))} in darkness), and the mouse is still for {share(-still["est"])} points more of the time in the dark; the comparison here counts the first minute of each recording, in which the mouse makes {num(first_moves["first_mean"], 1)} moves a minute, as dark (<a href="#darkness">behaviour with the lights on and off</a>).',
        ),
        (
            "activity",
            f'Over all frames the mouse is still for {share(-still["est"])} points less of the time with the lights on, and it starts to move within a second of the lights coming on; the ratios within still and within moving frames are free of the first, and the course of activity after lights-on is not separated from the onset of movement (<a href="#darkness">behaviour with the lights on and off</a>).',
        ),
        (
            "tuning",
            f"On the frames in which the mouse moves, head speed ({difference('speed_moving', ' cm/s')}), absolute angular head velocity ({difference('ahv_moving', '°/s')}) and the angle of the head on the body do not differ between light and dark; the lit minutes hold more moving frames ({share(X['moving_share']['light'])} % against {share(X['moving_share']['dark'])} % of the time).",
        ),
        (
            "model",
            "Head speed and turning, which enter the model, do not differ between lit and dark moving frames. The share of the time travelling does; the model holds the movement state. Peeks, which are more frequent after the lights come on, are not in it.",
        ),
        (
            "decoding",
            f"Over all frames {share(-still['est'])} points more of the dark frames are of a still mouse; on the frames in which the mouse moves the kinematics do not differ between light and dark.",
        ),
    ]
    limits = [
        f"<li>Every recording begins with {num(X['first_s'], 0)} s of darkness in which the mouse is still for {share(first_still['first_mean'])} % of the time, against {share(first_still['dark_mean'])} % in the later dark minutes. Comparisons between light and dark that take all frames with the lights off include it.</li>",
        f"<li>In {J['n_tether_unknown']} of the {n} recordings of the comparison of behaviour between light and dark, the periods in which the tether held the mouse are not marked.</li>",
    ]
    celltype = [
        (
            "Time still, lights on minus off (share of the time)",
            {
                "penk": still["penk"],
                "nonpenk": still["nonpenk"],
                "kind": "share",
                "p_cell": None,
                "p_shuffle": None,
                "p_mouse": still["celltype_p"],
            },
            "Behaviour of the mice, one value per mouse: both groups are still less with the lights on, so behaviour does not explain a difference between the groups in the effect of light on activity.",
        ),
        (
            "Peeks per minute, lights on minus off",
            {
                "penk": peeks["penk"],
                "nonpenk": peeks["nonpenk"],
                "kind": "mean",
                "p_cell": None,
                "p_shuffle": None,
                "p_mouse": peeks["celltype_p"],
            },
            "Behaviour of the mice, one value per mouse: both groups peek more after the lights come on.",
        ),
    ]
    return {
        "id": "darkness",
        "nav": "Behaviour in darkness",
        "html": html,
        "findings": findings,
        "support": support,
        "limits": limits,
        "celltype": celltype,
    }
