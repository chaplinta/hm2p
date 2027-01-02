"""The section of the main-findings page on the measurement error of head direction.

``section(J)`` takes the content of results/main-findings/data/hd_precision.json (written by
hd_precision/page_data.py) and returns the section as HTML, with the rows it adds elsewhere on
the page. It reads no file and computes nothing: every number is picked out of ``J`` and
formatted. Where a sentence states a conclusion, the function stops with ``SystemExit`` when
``J`` no longer supports it, so that the sentence is revised and not the check.
"""

# ruff: noqa: E501  (the HTML of the page is written in long lines, as in build.py)
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_io import iv, n1, pc, pt, span  # noqa: E402

SECTION = "hd-precision"
CELLTYPE = {"penk": "Penk+", "nonpenk": "Penk⁻CamKII+"}
KEYPOINTS = (
    ("nose_tip", "nose"),
    ("left_ear", "left ear"),
    ("right_ear", "right ear"),
    ("head_midpoint", "head midpoint"),
    ("neck", "neck"),
)
# rows of the table of error terms: label, measure, kind of number
TERMS = (
    ("Scatter within 1 s of stillness: stored direction", "still_sd_fused", "deg"),
    ("Scatter within 1 s of stillness: ear vector", "still_sd_ears", "deg"),
    ("Scatter within 1 s of stillness: nose line", "still_sd_nose_head", "deg"),
    ("Scatter within 1 s of stillness: ear vector, unfiltered output", "still_sd_ears_raw", "deg"),
    ("Ears minus nose line: median size", "agree_mad_deg", "deg"),
    ("Ears minus nose line: circular SD", "agree_sd", "deg"),
    ("Ears minus nose line: mean", "agree_mean", "deg"),
    ("Its part that repeats, SD over 36 bins of head direction", "offset_rep_sd_heading", "deg"),
    ("Its part that repeats, SD over the 23 squares", "offset_rep_sd_square", "deg"),
    ("Its part that repeats, SD over square by head direction", "offset_rep_sd_map", "deg"),
    ("First harmonic over head direction, amplitude", "offset_heading_h1_deg", "deg"),
    ("Second harmonic over head direction, amplitude", "offset_heading_h2_deg", "deg"),
    ("Fourth harmonic over head direction, amplitude", "offset_heading_h4_deg", "deg"),
    ("Frames in which ears and nose line differ by more than 45°", "gross45", "share"),
    ("by more than 90°", "gross90", "share"),
    ("by more than 135°", "gross135", "share"),
    (
        "Body faster than 10 cm/s: stored direction opposite to the direction of travel",
        "travel_opposite",
        "share",
    ),
    *(
        (f"Frames with the {name} below the likelihood cut-off", f"low_{k}", "share")
        for k, name in KEYPOINTS
    ),
    ("Frames with any of these below the cut-off", "low_any", "share"),
    ("Frames without a stored direction", "hd_missing", "share"),
)
# rows of the table of lights on against off: label, measure, frames used
LIGHT_ROWS = (
    ("Scatter within 1 s of stillness, stored direction", "still_sd_fused", "still"),
    ("The same, ear vector of the unfiltered output", "still_sd_ears_raw", "still"),
    ("Ears minus nose line, circular SD", "agree_sd", "all"),
    ("Ears minus nose line, mean", "agree_mean", "all"),
    ("Ears and nose line differ by more than 45°", "gross45", "all"),
    ("A head keypoint below the likelihood cut-off", "low_any", "all"),
    ("No stored direction", "hd_missing", "all"),
    ("Stored direction opposite to the direction of travel", "travel_opposite", "fast_travel"),
    ("Factor on mean vector length, tracking", "mvl_factor_tracking", "moving"),
    ("Factor on mean vector length, time course of the spike rate", "mvl_factor_spikes", "moving"),
    ("Factor on mean vector length, time course of dF/F0", "mvl_factor_dff", "moving"),
    ("Median size of ears minus nose line", "decode_floor_deg", "moving"),
)
# comparisons of light and dark that the text says show no difference
SAME_IN_LIGHT_AND_DARK = (
    ("still_sd_fused", "still"),
    ("agree_sd", "all"),
    ("agree_mean", "all"),
    ("gross45", "all"),
    ("low_any", "all"),
    ("hd_missing", "all"),
    ("mvl_factor_tracking", "moving"),
    ("mvl_factor_spikes", "moving"),
    ("mvl_factor_dff", "moving"),
)
FRAMES = {
    "all": "all",
    "still": "still",
    "on_the_spot": "on the spot",
    "travelling": "travelling",
    "moving": "on the spot or travelling",
    "fast_travel": "body faster than 10 cm/s",
}
PER_RECORDING = (
    ("Minutes", "minutes", "num1"),
    ("Scatter while still", "still_sd_fused", "deg"),
    ("Ears minus nose line, SD", "agree_sd", "deg"),
    ("Differ by more than 45°", "gross45", "share"),
    ("Keypoint below cut-off", "low_any", "share"),
    ("No direction", "hd_missing", "share"),
    ("Opposite to travel", "travel_opposite", "share"),
    ("Factor, tracking", "mvl_factor_tracking", "factor"),
    ("Factor, spike rate", "mvl_factor_spikes", "factor"),
    ("Factor, dF/F0", "mvl_factor_dff", "factor"),
)


# the table of build.py, unchanged, so that the markup is that of the page
# fmt: off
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
# fmt: on


def minus(text: str) -> str:
    """A formatted number with a proper minus sign, and no sign on zero."""
    return ("0" + text[2:] if text.startswith("-0") and float(text) == 0 else text).replace(
        "-", "−"
    )


def dg(v: float, d: int = 1) -> str:
    """Degrees as text."""
    return minus(f"{v:.{d}f}") + "°"


def show(v, kind: str) -> str:
    """A value of a table by its kind; a dash where there is none."""
    if v is None:
        return "–"
    if kind == "deg":
        return dg(v, 2 if abs(v) < 10 else 1)
    if kind == "share":
        return pc(v, 2)
    if kind == "factor":
        return n1(v, 3)
    return minus(n1(v, 1))


def difference(r: dict, kind: str) -> str:
    """Mean difference light minus dark with its 95 % interval, in the unit of the measure."""
    if kind == "deg":
        return f"{dg(r['diff_mean'], 2)} ({span(r['lo'], r['hi'], 2, 1, '°')})"
    if kind == "share":
        return f"{minus(n1(100 * r['diff_mean'], 2))} ({span(r['lo'], r['hi'], 2, 100)}) points"
    return f"{minus(n1(r['diff_mean'], 4))} ({span(r['lo'], r['hi'], 4)})"


def kind_of(unit: str) -> str:
    return {"deg": "deg", "share of frames": "share", "factor": "factor"}[unit]


def stop(claim: str) -> None:
    raise SystemExit(f"Head-direction precision: {claim} no longer holds: revise it.")


def section(J: dict) -> dict:
    """The section, its rows for other parts of the page, and its guards; see the module."""
    m, lab, d, n = J["measures"], J["labels"], J["derived"], J["n"]
    ears, nose = lab["ears"], lab["nose_head"]
    ld = {(r["measure"], r["state"]): r for r in J["light_dark"]}
    sw = {(r["measure"], r["switch_to"]): r for r in J["after_switch"]}
    opposite = ld["travel_opposite", "fast_travel"]
    low, loss = ld["low_any", "all"], d["loss_tracking"]

    # ---- guards: what the sentences below conclude
    if not (ears["median_deg"] < 10 and m["agree_mad_deg"]["median"] < 10):
        stop("that head direction is measured to within a few degrees")
    if not 2 / 3 < d["agree_robust_sd_deg"] / d["label_two_errors_sd_deg"] < 3 / 2:
        stop("that the two estimates differ by about what two errors of the labelled size give")
    if not d["gross90_fused_not_reported"] > 0.5:
        stop("that stage 3 reports no direction in most frames with a difference above 90°")
    peak = m["offset_heading_h2_peak_deg"]
    if not peak["max"] - peak["min"] < 90:
        stop("that the second harmonic has the same phase in every recording")
    for key in SAME_IN_LIGHT_AND_DARK:
        if not ld[key]["lo"] < 0 < ld[key]["hi"]:
            stop(f"that {key[0]} ({key[1]}) does not differ between lights on and off")
    if not ears["dark_median_deg"] <= ears["light_median_deg"]:
        stop("that the error against the labels is not larger in darkness")
    if not all(sw["low_any", to]["lo"] <= 0 for to in ("dark", "light")):
        stop("that the first second after a switch has no more keypoints below the cut-off")
    if not (
        d["n_light_dark_below_005"] == 1
        and opposite["p"] < 0.05
        and opposite["diff_mean"] < 0
        and d["n_light_dark_below_005"] <= 0.05 * d["n_light_dark_tests"]
    ):
        stop("that one comparison of light and dark, opposite to travel, has p < 0.05")
    if not loss[0] <= loss[1] < d["loss_spikes"] < d["loss_dff"]:
        stop("that the time course of the signal costs more than the tracking error")
    if not d["mice_time_costs_more"]["spikes"] == d["mice_time_costs_more"]["dff"] == n["mice"]:
        stop("that the time course costs more than the tracking error in all mice")

    # ---- tables
    terms = html_table(
        ["Error term", "Median", "Range over recordings"],
        [
            [
                name,
                show(m[k]["median"], kind),
                show(m[k]["min"], kind) + " to " + show(m[k]["max"], kind),
            ]
            for name, k, kind in TERMS
        ],
        first=1,
    )
    label_angles = html_table(
        ["Against the labels", "Ear vector", "Nose line"],
        [
            [name] + [fmt(e[k]) for e in (ears, nose)]
            for name, k, fmt in (
                ("Distance between the two keypoints", "distance_px", lambda v: n1(v, 0) + " px"),
                ("Error, median size", "median_deg", dg),
                ("Error, circular SD", "circ_sd_deg", dg),
                ("Errors above 45°", "above45", pc),
                ("SD derived from the median pixel error", "derived_from_median_deg", dg),
                ("SD derived from the root mean square pixel error", "derived_from_rms_deg", dg),
                ("Median size with the lights on", "light_median_deg", dg),
                ("Median size with the lights off", "dark_median_deg", dg),
                (
                    "p, on against off, lights permuted within recording",
                    "light_minus_dark_p",
                    lambda v: n1(v, 3),
                ),
            )
        ],
        first=1,
    )
    label_pixels = html_table(
        ["Keypoint", "Median error", "Root mean square error"],
        [
            [name, n1(lab[k]["median_px"]) + " px", n1(lab[k]["rms_px"]) + " px"]
            for k, name in KEYPOINTS
        ],
        first=1,
    )

    def light_row(name, r):
        kind = kind_of(r["unit"])
        return [
            name,
            FRAMES[r["state"]],
            show(r["light_median"], kind),
            show(r["dark_median"], kind),
            difference(r, kind),
            n1(r["p"], 3),
            str(r["mice_higher_light"]),
            str(r["mice_higher_dark"]),
        ]

    light_head = [
        "Measure",
        "Frames",
        "Lights on",
        "Lights off",
        "Mean difference, on minus off (95 % interval)",
        "p",
        "Mice higher with the lights on",
        "Mice higher in darkness",
    ]
    light_main = html_table(light_head, [light_row(name, ld[k, s]) for name, k, s in LIGHT_ROWS])
    light_all = html_table(light_head, [light_row(r["measure"], r) for r in J["light_dark"]])
    switch = html_table(
        [
            "Below the cut-off",
            "Switch to",
            "First second",
            "Rest of the period",
            "Mean difference (95 % interval)",
            "p",
        ],
        [
            [
                name,
                to,
                pc(r["first_s_median"], 2),
                pc(r["rest_median"], 2),
                difference(r, "share"),
                n1(r["p"], 3),
            ]
            for k, name in (("any", "any head keypoint"), *KEYPOINTS)
            for to in ("dark", "light")
            for r in [sw[f"low_{k}", to]]
        ],
    )
    dash = "–"
    factors = html_table(
        ["Term", "Factor", "Range over recordings", "Median turn of the head", "90th percentile"],
        [
            [
                name,
                n1(v["median"], 3),
                f"{n1(v['min'], 3)} to {n1(v['max'], 3)}" if "min" in v else dash,
                dg(m[f"turn_{turn}_median_deg"]["median"]) if turn else dash,
                dg(m[f"turn_{turn}_p90_deg"]["median"], 0) if turn else dash,
            ]
            for name, v, turn in (
                (
                    "Tracking, if the whole difference between ears and nose line were error",
                    m["mvl_factor_tracking"],
                    None,
                ),
                (
                    "Tracking, if the two err independently and equally",
                    m["mvl_factor_tracking_each"],
                    None,
                ),
                ("Tracking, ear vector against the labels", {"median": ears["mvl_factor"]}, None),
                (
                    "Turn of the head over the CASCADE spike rate (SD 0.2 s)",
                    m["mvl_factor_spikes"],
                    "spikes",
                ),
                ("Turn of the head over dF/F0 (decay 0.4 s)", m["mvl_factor_dff"], "dff"),
                (
                    "Spike rate, from angular head velocity times lag",
                    m["mvl_factor_spikes_ahv"],
                    None,
                ),
                ("dF/F0, from angular head velocity times lag", m["mvl_factor_dff_ahv"], None),
            )
        ],
        first=1,
    )
    by_heading = html_table(
        ["Head direction in the maze frame", "Ears minus nose line, median over recordings"],
        [
            [dg(h, 0), show(v, "deg")]
            for h, v in zip(J["by_heading"]["heading_deg"], J["by_heading"]["median"], strict=True)
        ],
        first=1,
    )
    bin_head = [
        "Ears minus nose line",
        "Its circular SD",
        "Differ by more than 45°",
        "Keypoint below cut-off",
        "No direction",
    ]
    bin_cols = (
        ("offset_mean_deg", "deg"),
        ("offset_sd_deg", "deg"),
        ("gross45", "share"),
        ("low_any", "share"),
        ("hd_missing", "share"),
    )

    def bin_rows(rows, label):
        return [[label(r)] + [show(r[c], kind) for c, kind in bin_cols] for r in rows]

    def speed_label(r):
        return "head speed " + r["bin"].replace("-", " to ").replace(">", "above ") + " cm/s"

    by_square = html_table(
        ["Maze square (column, row)", *bin_head],
        bin_rows(J["by_square"], lambda r: f"{r['cell'][0]}, {r['cell'][1]}"),
        first=1,
    )
    by_movement = html_table(
        ["Frames", *bin_head],
        bin_rows(J["by_state"], lambda r: FRAMES[r["bin"]]) + bin_rows(J["by_speed"], speed_label),
        first=1,
    )
    per_recording = html_table(
        ["Recording", "Mouse", "Cell type", *(name for name, _, _ in PER_RECORDING)],
        [
            [r["exp_id"], r["animal"], CELLTYPE[r["celltype"]]]
            + [show(r[k], kind) for _, k, kind in PER_RECORDING]
            for r in J["recordings"]
        ],
        first=3,
    )

    # ---- text
    n_rec, n_mice = n["recordings"], n["mice"]
    still, agree = ld["still_sd_fused", "still"], ld["agree_sd", "all"]
    f_track, f_dff = ld["mvl_factor_tracking", "moving"], ld["mvl_factor_dff", "moving"]
    floor = f"{dg(ears['median_deg'], 0)} to {dg(m['decode_floor_deg']['median'], 0)}"
    turn_spikes, turn_dff = (
        m["turn_spikes_median_deg"]["median"],
        m["turn_dff_median_deg"]["median"],
    )
    count = f"Median over the {n_rec} recordings of {n_mice} mice"
    html = f"""<section id="{SECTION}"><h2>Exploratory: head direction is measured to within a few degrees, equally well with the lights on and off; the time course of the calcium signal costs more tuning than the tracking error</h2>
<p>This exploratory analysis asks how exactly head direction is measured. Head direction on this page is the direction stage 3 stores: the mean of up to four estimates from the keypoints of the head and neck that agree with each other to within 30°, smoothed over 5 video frames (0.17 s). On {lab["n_frames"]} labelled frames of {lab["n_recordings"]} recordings that the network was not trained on, the ear vector lies {dg(ears["median_deg"])} from the one the labeller marked (median size of the error; circular SD {dg(ears["circ_sd_deg"])}) and the line from the head midpoint to the nose {dg(nose["median_deg"])} (circular SD {dg(nose["circ_sd_deg"])}).</p>
<p>In all {n_rec} recordings ({n_mice} mice) the two estimates that are fixed to the head, ears and nose line, can be compared in every frame. They differ by {dg(m["agree_mad_deg"]["median"])} (median size; circular SD {dg(m["agree_sd"]["median"])}, {span(m["agree_sd"]["min"], m["agree_sd"]["max"], 1, 1, "°")} over recordings). Two independent errors of the size found against the labels would differ by an SD of about {dg(d["label_two_errors_sd_deg"], 0)}; by the same measure the difference here has {dg(d["agree_robust_sd_deg"], 0)}. The two estimates differ by more than 90° in {pc(m["gross90"]["median"], 2)} of frames, in episodes with a median length of {n1(m["episode_median_s"]["median"], 2)} s, and in {pc(d["gross90_fused_not_reported"])} of those frames stage 3 reports no direction. While the mouse is still the stored direction scatters by {dg(m["still_sd_fused"]["median"])} within a second.</p>
<div class="grid"><div class="card w7"><h3>Size of each error term</h3><p class="cap">{count}, and the range over recordings. Frames marked as held by the tether are left out; those periods are not marked in {n["tether_not_marked"]} recordings. The parts that repeat are those found again between odd and even light cycles.</p>{terms}</div>
<div class="card w5"><h3>Against the human labels</h3><p class="cap">{lab["n_frames"]} labelled frames of the {lab["n_recordings"]} recordings held out of the training of the network, {lab["n_light"]} with the lights on and {lab["n_dark"]} off; one labeller. The derived SD assumes errors of the two keypoints that are independent and equal in all directions.</p>{label_angles}{label_pixels}</div></div>
<p>The difference between the two estimates depends on where the head points in the maze. Its first harmonic over head direction has an amplitude of {dg(m["offset_heading_h1_deg"]["median"])} and its second of {dg(m["offset_heading_h2_deg"]["median"])}, the second with its maximum between {dg(peak["min"], 0)} and {dg(peak["max"], 0)} (modulo 180°) in every recording; the fourth, which could draw preferred directions to the axes of the maze, has {dg(m["offset_heading_h4_deg"]["median"])}. At least one of the two estimates is therefore off by a few degrees in a way that depends on head direction. How much of this is in the stored direction is not known, because there is no reference for it.</p>
<div class="grid"><div class="card w5"><h3>Ears minus nose line by head direction</h3><p class="cap">{count} of the mean difference in each bin of 10°, relative to the mean of the recording.</p><details><summary>Table of all values</summary>{by_heading}</details></div>
<div class="card w7"><h3>By movement and by maze square</h3><p class="cap">{count} in each bin. Shares are of the frames of the bin.</p>{by_movement}<details><summary>Table of the 23 squares</summary>{by_square}</details></div></div>
<p>None of this differs between lights on and off (mean difference, lights on minus off, over {still["n_recordings"]} recordings; hierarchical bootstrap over mice and then recordings): scatter while still {dg(still["diff_mean"], 2)} ({iv(still["lo"], still["hi"], 2, 1, "°")}), SD of the difference between the two estimates {dg(agree["diff_mean"], 2)} ({iv(agree["lo"], agree["hi"], 2, 1, "°")}), share of frames with a head keypoint below the likelihood cut-off {minus(n1(100 * low["diff_mean"], 1))} percentage points ({iv(low["lo"], low["hi"], 1, 100)}). Against the labels the error is not larger in darkness (ear vector {dg(ears["light_median_deg"])} with the lights on, {dg(ears["dark_median_deg"])} off). The first second after a switch of the lights has no more keypoints below the cut-off than the rest of the period. Of {d["n_light_dark_tests"]} comparisons of light and dark one has p &lt; 0.05, which is no more than chance gives: with the body moving faster than 10 cm/s the stored direction is opposite to the direction of travel in {pc(opposite["light_median"], 2)} of frames with the lights on and {pc(opposite["dark_median"], 2)} in darkness ({pt(opposite["p"])}; higher in darkness in {opposite["mice_higher_dark"]} mice, with the lights on in {opposite["mice_higher_light"]}). That is either the network exchanging head and tail or the mouse moving backwards.</p>
<div class="grid"><div class="card w12"><h3>Lights on against off</h3><p class="cap">Median over the recordings in each condition, and the mean over recordings of the difference within a recording; interval and p from a hierarchical bootstrap over mice and then recordings. The p values are not corrected for the {d["n_light_dark_tests"]} comparisons.</p>{light_main}<details><summary>Table of all {d["n_light_dark_tests"]} comparisons</summary>{light_all}</details></div>
<div class="card w12"><h3>The first second after a switch of the lights</h3><p class="cap">Share of frames with a keypoint below the likelihood cut-off, median over recordings; difference in percentage points, first second minus rest, tested in the same way.</p>{switch}</div></div>
<p>An error of head direction that is independent of the activity multiplies the mean vector length of every tuning curve by the mean vector length of the error. For the tracking error this factor is {n1(m["mvl_factor_tracking"]["median"], 3)} to {n1(ears["mvl_factor"], 3)}, a loss of {pc(loss[0])} to {pc(loss[1])}. More is lost to the activity signal. A calcium signal reports firing late and spread out in time, and in that time the head turns: by {dg(turn_spikes)} (median; 90th percentile {dg(m["turn_spikes_p90_deg"]["median"], 0)}) over the 0.2 s smoothing of the CASCADE spike rate and by {dg(turn_dff)} ({dg(m["turn_dff_p90_deg"]["median"], 0)}) over a 0.4 s decay of dF/F0. The factors are {n1(m["mvl_factor_spikes"]["median"], 3)} and {n1(m["mvl_factor_dff"]["median"], 3)}, a loss of {pc(d["loss_spikes"])} and {pc(d["loss_dff"])}. In all {n_mice} mice this is more than the tracking error costs.</p>
<div class="grid"><div class="card w12"><h3>Factor on mean vector length</h3><p class="cap">{count}, on the frames a tuning curve uses (mouse on the spot or travelling). The turn of the head is taken from the stored direction over the time course of each signal; angular head velocity times lag overstates it, because the velocity does not last for the whole lag.</p>{factors}</div></div>
<p>For the results on this page: tracking error and the lag of the signal lower the tuning of a cell and cannot produce it, because the time-shifted activity that sets chance is measured against the same directions. The shares of cells <a href="#tuning">tuned to head direction</a> are therefore not raised by the tracking, and the strength of tuning, as mean vector length, is underestimated by {pc(d["loss_spikes"])} for the spike rate and {pc(d["loss_dff"])} for dF/F0, besides the {pc(loss[0])} to {pc(loss[1])} of the tracking. The time course of calcium events, which the main tests use, was not modelled. The comparison of tuning with the lights on and off is not affected, because both factors are the same in the two conditions (tracking {minus(n1(f_track["diff_mean"], 4))}, {iv(f_track["lo"], f_track["hi"], 4)}; dF/F0 {minus(n1(f_dff["diff_mean"], 4))}, {iv(f_dff["lo"], f_dff["hi"], 4)}). A decoder scored against the stored direction cannot reach a median error below about {floor} because of the tracking, and about {dg(turn_spikes, 0)} (spike rate) to {dg(turn_dff, 0)} (dF/F0) while the mouse moves unless it allows for the lag. Both are small against the errors of the <a href="#decoding">decoder of the population</a>.</p>
<div class="grid"><div class="card w12"><h3>Every recording</h3><p class="cap">The measures of the tables above for each of the {n_rec} recordings.</p><details><summary>Table of all values</summary>{per_recording}</details></div></div></section>

"""
    link = f'<a href="#{SECTION}">measurement error of head direction</a>'
    return {
        "id": SECTION,
        "nav": "Head-direction error",
        "html": html,
        "findings": [],
        "support": [
            (
                "tuning",
                f"Head direction is tracked equally well with the lights on and off ({link}), so the comparison of tuning in light and darkness does not rest on a difference in tracking.",
            ),
            (
                "decoding",
                f"The stored head direction has an error with a median size of about {floor}, and the head turns by about {dg(turn_spikes, 0)} over the time course of the spike rate while the mouse moves ({link}); neither accounts for the errors of the decoder.",
            ),
        ],
        "limits": [
            f"<li>The measurement error of head direction was analysed once and not repeated. Its reference is one labeller on {lab['n_frames']} frames of {lab['n_recordings']} recordings; between the two estimates from the head only their difference is known. That difference depends on head direction (second harmonic {dg(m['offset_heading_h2_deg']['median'])}), and how much of it is in the stored direction is not known, so preferred directions could be displaced by a few degrees.</li>",
            f"<li>The loss of tuning strength to the time course of the signal ({pc(d['loss_spikes'])} for the spike rate, {pc(d['loss_dff'])} for dF/F0) comes from a model of that time course (smoothing of 0.2 s, decay of 0.4 s), not from each cell, and was not worked out for calcium events.</li>",
        ],
        "celltype": [],
    }
