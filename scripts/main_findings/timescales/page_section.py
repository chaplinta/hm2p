"""The section of the main-findings page on timescales, built from ``data/timescales.json``.

``section(J)`` takes the content of that file (written by timescales/page_data.py) and returns
the section as HTML with the rows it adds to the key findings, the limits and the summary table
of the two cell types. It reads no file and computes nothing: it picks values out of ``J`` and
formats them. Where a sentence states a conclusion the function stops with ``SystemExit`` when
``J`` no longer supports it; change the sentence then, not the check. scripts/main_findings/
build.py calls it when the page is assembled.

The section has tables only. The charts it should get are listed in
reports/main-findings/README.md, entry ``timescales/``, part "For the page".
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_io import iv, n1, pc, pt, span  # noqa: E402

AT = ("1.5", "3", "5", "10", "20", "60")  # lags of the table of the autocorrelation (s)


# fmt: off
def html_table(head, rows, first=2):
    """A table; the first columns are text, the others numbers."""
    th = "".join(f"<th{'' if i < first else ' class=\"n\"'}>{h}</th>" for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(f"<td{'' if i < first else ' class=\"n\"'}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'
# fmt: on


def num(x, d: int = 2) -> str:
    """A number with ``d`` decimals and a proper minus sign; a dash when there is none."""
    return "–" if x is None else n1(x, d).replace("-", "−")


def sec(r: dict, d: int = 1) -> str:
    """An estimate in seconds with its 95 % interval."""
    return f"{n1(r['est'], d)} s ({iv(r['lo'], r['hi'], d, 1, ' s')})"


def stop(what: str) -> None:
    raise SystemExit(f"Timescales: {what} no longer holds: revise it.")


def section(J: dict) -> dict:
    R, L = J["results"], J["limits"]
    cells, cells60, onsets = R["tau_cells_20"], R["tau_cells"], R["tau_onsets_20"]
    light, state, types = (
        R["tau_light_over_dark_20"],
        R["tau_still_over_moving_10"],
        R["celltype_tau_20"],
    )
    area_state, area_light, area_types = (
        R["area_still_minus_moving"],
        R["area_light_minus_dark"],
        R["celltype_area"],
    )
    over_speed, over_heading = R["tau_cells_over_speed"], R["tau_cells_over_heading"]
    few = R["single_cells_enough_events"]
    halves = R["single_cells_halves_all"]
    from_lag = [R["tau_cells_20_from_1s"]["est"], cells["est"]] + [
        R[f"tau_cells_20_from_{k}s"]["est"] for k in ("2", "3")
    ]
    onsets_from = [R["tau_onsets_20_from_1s"]["est"], onsets["est"]] + [
        R[f"tau_onsets_20_from_{k}s"]["est"] for k in ("2", "3")
    ]

    # ---- the conclusions the text states
    if J["parts"] != {"residual": True, "population": True}:
        stop("that the residual of the model and the population components are both computed")
    pop = {
        (kind, k): R[f"tau_population_{kind}_{k}_20"]
        for kind in ("total", "residual")
        for k in (1, 2, 3)
    }

    def pop_r(kind: str, k: int, at: str) -> dict:
        return R[f"r_population_{kind}_{k}_{at}s"]

    more, same = R["area_population_minus_cells"], R["tau_population_over_cells_20"]
    if not (
        more["lo"] > 0
        and pop_r("total", 1, "10")["lo"] > R["r_cells_10s"]["est"]
        and same["lo"] < 1 < same["hi"]
    ):
        stop("that the first population component adds a slow part at the same time constant")
    if not all(
        pop_r("total", k, "10")["est"] < 0.5 * pop_r("total", 1, "10")["est"] for k in (2, 3)
    ):
        stop("that the second and third components lack the slow part of the first")
    if not (
        pop_r("residual", 1, "60")["lo"] < 0 < pop_r("residual", 1, "60")["hi"]
        and pop_r("residual", 1, "10")["est"] < pop_r("total", 1, "10")["lo"]
    ):
        stop("that the slow part is absent from the first component of what the model leaves")
    shared, left = R["share_of_area_shared"], R["tau_residual_over_observed_20"]
    by_lag = [R[f"share_shared_{a}s"] for a in ("1.5", "3", "5", "10", "20")]
    if not (
        shared["lo"] > 0
        and shared["hi"] < 0.5
        and by_lag[0]["hi"] < 0.5
        and by_lag[0]["est"] < by_lag[2]["est"] < by_lag[3]["est"]
    ):
        stop(
            "that the behaviour accounts for a minority of the autocorrelation, more at long lags"
        )
    if not (left["lo"] < 1 < left["hi"]):
        stop("that what the model leaves has the time constant of the rate")
    if not all(a < b for a, b in zip(from_lag, from_lag[1:], strict=False)):
        stop("that the time constant of the cell bodies grows with the first lag of the fit")
    if not (
        onsets_from[-1] <= onsets_from[0]
        and all(onsets["lo"] <= v <= onsets["hi"] for v in onsets_from)
    ):
        stop("that the time constant of the event onsets does not depend on the first lag")
    if few["n_with"] != 0 or halves["p"] < 0.05:
        stop("that no cell body has enough events for a time constant of its own")
    if not (over_speed["hi"] < 1 and over_heading["lo"] < 1 < over_heading["hi"]):
        stop("that the cell bodies are faster than speed and not different from heading")
    if not (R["r_ahv_1.5s"]["lo"] < 0 < R["r_ahv_1.5s"]["hi"]):
        stop("that signed angular head velocity is uncorrelated beyond 1 s")
    if not (
        J["left_at_10s"]["speed"] > 0.5
        and J["left_at_10s"]["cells"] < 0.25
        and R["r_speed_60s"]["lo"] > R["r_cells_60s"]["hi"]
    ):
        stop("that speed keeps a slow part which the cell bodies lack")
    for r, name in (
        (light, "the lights"),
        (state, "the movement state"),
        (types, "the cell type"),
    ):
        if not (r["lo"] < 1 < r["hi"]):
            stop(f"that the time constant does not differ with {name}")
    if not (R["celltype_tau"]["lo"] < 1 < R["celltype_tau"]["hi"]):
        stop("that the time constant does not differ with the cell type at lags to 60 s")
    if not (area_state["lo"] > 0 and area_light["lo"] < 0 < area_light["hi"]):
        stop("the text on the summed autocorrelation by movement state and lights")
    if not (area_types["est"] < 0 and area_types["p_shuffle"] > 0.05):
        stop("the text on the summed autocorrelation of the two cell types")

    # ---- tables
    def row(label: str, key: str, d: int) -> list[str]:
        return [label] + [num(R[f"r_{key}_{a}s"]["est"], d) for a in AT]

    lag_table = html_table(
        ["Autocorrelation at a lag of", *[f"{a} s" for a in AT]],
        [
            row("Spike rate of the cell bodies (mean over cells)", "cells", 3),
            row("Speed of the head", "speed", 2),
            row("Angular head velocity, unsigned", "abs_ahv", 2),
            row("Angular head velocity, signed", "ahv", 2),
            row("Heading (mean cosine of its change)", "heading", 2),
        ],
        first=1,
    )
    fit_table = html_table(
        ["Signal", "Lags fitted", "Time constant", "95 % interval", "R² of the fit"],
        [
            [
                name,
                lags,
                f"{n1(r['est'])} s",
                span(r["lo"], r["hi"], 1, 1, " s"),
                num(r.get("r2")),
            ]
            for name, lags, r in (
                ("Spike rate of the cell bodies", "1.5 to 20 s", cells),
                ("Spike rate of the cell bodies", "1.5 to 60 s", cells60),
                ("Onsets of their calcium events", "1.5 to 20 s", onsets),
                ("Onsets of their calcium events", "1.5 to 60 s", R["tau_onsets"]),
                ("Heading", "1.5 to 20 s", R["tau_heading_20"]),
                ("Heading", "1.5 to 60 s", R["tau_heading"]),
                ("Speed of the head", "1.5 to 60 s", R["tau_speed"]),
            )
        ],
    )
    first_table = html_table(
        ["Fit from a first lag of", "1.0 s", "1.5 s", "2.0 s", "3.0 s"],
        [
            ["Spike rate of the cell bodies", *[f"{n1(v)} s" for v in from_lag]],
            ["Onsets of their calcium events", *[f"{n1(v)} s" for v in onsets_from]],
        ],
        first=1,
    )

    def compared(label: str, r: dict, a: str, b: str, mice: str, p_extra: str = "") -> list[str]:
        return [
            label,
            f"{n1(r[a], 2)} s",
            f"{n1(r[b], 2)} s",
            num(r["est"]),
            span(r["lo"], r["hi"]),
            pt(r["p"]) + p_extra,
            mice,
        ]

    compare_table = html_table(
        ["Time constant", "First", "Second", "Ratio", "95 % interval", "p", "Mice"],
        [
            compared(
                "Lights on against off (lags to 20 s)",
                light,
                "tau_a",
                "tau_b",
                f"longer with the lights off in {light['mice_with_both'] - light['mice_above']} "
                f"of {light['mice_with_both']}",
            ),
            compared(
                "Still against moving (lags to 10 s)",
                state,
                "tau_a",
                "tau_b",
                f"longer when still in {state['mice_above']} of {state['mice_with_both']}",
            ),
            compared(
                "Penk⁻CamKII+ against Penk+ (lags to 20 s)",
                types,
                "tau_nonpenk",
                "tau_penk",
                f"{types['n_mice_nonpenk']} against {types['n_mice_penk']}",
                f"; cell types shuffled over mice {pt(types['p_shuffle'])}; "
                f"per mouse {pt(types['p_mouse'])}",
            ),
        ],
        first=1,
    )
    share_table = html_table(
        ["At a lag of", "1.5 s", "3 s", "5 s", "10 s", "20 s", "Summed, 1.5 to 10 s"],
        [
            ["Share in common with the prediction", *[pc(r["est"]) for r in (*by_lag, shared)]],
            [
                "95 % interval",
                *[span(r["lo"], r["hi"], 0, 100, " %") for r in (*by_lag, shared)],
            ],
        ],
        first=1,
    )
    predicted_at_10 = J["curves"]["model_predicted"][J["lags"].index(10.0)]
    pop_table = html_table(
        [
            "Component of",
            "Number",
            "Share of the variance",
            "1.5 s",
            "5 s",
            "10 s",
            "60 s",
            "Time constant",
            "95 % interval",
        ],
        [
            [
                "the rate" if kind == "total" else "what the model leaves",
                str(k),
                pc(pop[kind, k]["variance_share"]),
                *[num(pop_r(kind, k, a)["est"], 3) for a in ("1.5", "5", "10", "60")],
                f"{n1(pop[kind, k]['est'])} s",
                span(pop[kind, k]["lo"], pop[kind, k]["hi"], 1, 1, " s"),
            ]
            for kind in ("total", "residual")
            for k in (1, 2, 3)
        ],
    )
    stays = J["stays"]
    ten = stays["seconds"].index(10.0)
    stay_table = html_table(
        ["Movement state", "Complete stays", "Median stay", "95 % interval", "Longer than 10 s"],
        [
            [
                label,
                f"{stays['n'][key]:,}",
                f"{n1(R[f'stay_median_{key}']['est'])} s",
                span(R[f"stay_median_{key}"]["lo"], R[f"stay_median_{key}"]["hi"], 1, 1, " s"),
                pc(stays["longer"][key][ten]),
            ]
            for key, label in (
                ("still", "Still"),
                ("on_the_spot", "Moving on the spot"),
                ("travelling", "Travelling"),
            )
        ],
        first=1,
    )
    mice_table = html_table(
        ["Mouse", "Cell type", "Cell bodies", "Calcium events", "Time constant, lags to 20 s"],
        [
            [
                m["animal"],
                "Penk+" if m["celltype"] == "penk" else "Penk⁻CamKII+",
                str(m["n_cells"]),
                f"{m['n_events']:,}",
                f"{n1(m['tau_20_s'])} s"
                if m["enough_events"] and m["tau_20_s"] is not None
                else "too few events",
            ]
            for m in J["mice"]
        ],
    )

    # ---- text
    n = f"{J['n_cells']} cell bodies of {J['n_mice']} mice"
    html = f"""<section id="timescales">
<h2>The activity of cell bodies stays autocorrelated over about {n1(cells["est"], 0)} to {n1(onsets["est"], 0)} s, as long as heading and far shorter than the slow changes of speed (exploratory)</h2>
<p>How long does the activity of a cell body stay related to itself, and is that the time over which the behaviour changes? The autocorrelation of the spike rate was computed for every counted cell body ({n}, {J["n_recordings"]} recordings) within unbroken stretches of good frames, after the mean response over the light cycle had been subtracted. The spike inference smooths the rate in time (a Gaussian with a standard deviation of {n1(L["smoothing_sd_s"])} s), so the autocorrelation at lags below about a second is set by the method; an exponential with an offset is fitted from {n1(L["first_lag_s"])} s onwards. This is exploratory: it has not been repeated on independent data.</p>
<p>Averaged over the cell bodies, the autocorrelation is {num(R["r_cells_1.5s"]["est"], 3)} at {n1(L["first_lag_s"])} s ({iv(R["r_cells_1.5s"]["lo"], R["r_cells_1.5s"]["hi"], 3)}), {num(R["r_cells_5s"]["est"], 3)} at 5 s and {num(R["r_cells_10s"]["est"], 3)} at 10 s; about {pc(R["r_cells_60s"]["est"], 1)} of the variance is in changes slower than a minute. The fitted time constant is {sec(cells)} with lags to 20 s. The decay is not a single exponential: the time constant grows with the lag at which the fit starts, from {n1(from_lag[0])} s for 1.0 s to {n1(from_lag[-1])} s for 3.0 s, which it does not for simulated activity with one time constant. The onsets of the calcium events, which have no extent in time and so carry neither the smoothing nor the course of a single event, give {sec(onsets)} whatever the first lag. The calcium events of a cell body are therefore grouped in time over about {n1(onsets["est"], 0)} s; the faster part of the autocorrelation of the rate, between 1 and 3 s, cannot be told apart from the time course of a single event as the spike inference renders it.</p>
<p>A time constant cannot be given for a single cell. In simulated activity a cell needs about {L["min_events_cell"]} events for three fits in four to fall within a factor of two of the truth; the cell bodies have a median of {n1(few["median_events"], 0)} calcium events and at most {few["max_events"]}. In the recordings the time constant fitted to a cell in one half of its recording does not predict that of the other half (rank correlation {num(halves["est"])}, {halves["n_cells"]} cell bodies, {pt(halves["p"])}). All time constants here are those of the autocorrelation averaged over cells, with the interval from resampling mice and then cells and repeating the fit.</p>
<p>Of the behaviour, heading changes on the same scale: the mean cosine of its change falls with a time constant of {sec(R["tau_heading_20"])}, and per recording the time constant of the cell bodies is {num(over_heading["est"])} of it ({iv(over_heading["lo"], over_heading["hi"])}, {pt(over_heading["p"])}; {over_heading["n_recordings"]} recordings with {L["min_events_pooled"]:,} events or more). Signed angular head velocity is uncorrelated beyond 1 s. Speed is different. Half of its autocorrelation is gone within half a second ({num(R["r_speed_0.5s"]["est"])} at 0.5 s), but a slow part stays over tens of seconds: {num(R["r_speed_1.5s"]["est"])} at 1.5 s, {num(R["r_speed_10s"]["est"])} at 10 s and {num(R["r_speed_60s"]["est"])} at 60 s. Between 1.5 and 10 s the autocorrelation of speed keeps {pc(J["left_at_10s"]["speed"])} of its value, that of heading {pc(J["left_at_10s"]["heading"])} and that of the cell bodies {pc(J["left_at_10s"]["cells"], 1)}. The cell bodies have no slow part of that size ({num(R["r_cells_60s"]["est"], 3)} at 60 s), and their time constant is {num(over_speed["est"])} of the one fitted to speed ({iv(over_speed["lo"], over_speed["hi"])}, {pt(over_speed["p"])}).</p>
<p>How much of this autocorrelation does the behaviour account for? The model of each cell predicts its rate from the behaviour on time left out of the fit; over the cell bodies that prediction accounts for {pc(R["model_variance_explained"]["est"], 1)} of the variance of the rate per frame. The covariance between the rate and the prediction one lag apart is the part of the autocovariance of the rate that it has in common with the behaviour. It is {pc(by_lag[0]["est"])} of the autocovariance at 1.5 s ({iv(by_lag[0]["lo"], by_lag[0]["hi"], 0, 100, " %")}), {pc(by_lag[2]["est"])} at 5 s and {pc(by_lag[3]["est"])} at 10 s ({iv(by_lag[3]["lo"], by_lag[3]["hi"], 0, 100, " %")}); summed over lags of 1.5 to 10 s, {pc(shared["est"])} ({iv(shared["lo"], shared["hi"], 0, 100, " %")}; above zero in {shared["mice_above"]} of {shared["n_mice"]} mice). The behaviour, as the model reads it, therefore accounts for a minority of the autocorrelation over a few seconds and for a larger share at longer lags, where the prediction also holds the term of the model for slow drift over the recording. The predicted rate itself changes slowly, as speed does: its own autocorrelation is still {num(predicted_at_10)} at 10 s. What the model leaves has the time constant of the rate ({n1(left["tau_a"])} against {n1(left["tau_b"])} s; ratio {num(left["est"])}, {iv(left["lo"], left["hi"])}, {pt(left["p"])}). That is the time course of the activity the model does not explain, not an intrinsic timescale of the cells: whatever the model lacks stays in it.</p>
<p>The population was looked at through the first three components of the correlation between the cell bodies of a recording ({pop["total", 1]["n_recordings"]} recordings with three or more cell bodies, {pop["total", 1]["n_mice"]} mice). The first component, which holds {pc(pop["total", 1]["variance_share"])} of the variance of the activity in bins of a second, stays autocorrelated for longer than the single cell bodies: {num(pop_r("total", 1, "1.5")["est"], 3)} at 1.5 s, {num(pop_r("total", 1, "10")["est"], 3)} at 10 s ({iv(pop_r("total", 1, "10")["lo"], pop_r("total", 1, "10")["hi"], 3)}) and {num(pop_r("total", 1, "60")["est"], 3)} at 60 s, against {num(R["r_cells_10s"]["est"], 3)} and {num(R["r_cells_60s"]["est"], 3)} for single cell bodies. Summed over lags of 1.5 to 10 s its autocorrelation is {num(more["mean_a"])} s against {num(more["mean_b"])} s for the cell bodies of the same recordings (difference {num(more["est"])} s, {iv(more["lo"], more["hi"])}, {pt(more["p"])}; larger in {more["mice_above"]} of {more["n_mice"]} mice). The decay over seconds has the same time constant ({n1(same["tau_a"])} against {n1(same["tau_b"])} s; ratio {num(same["est"])}, {iv(same["lo"], same["hi"])}, {pt(same["p"])}): what the first component adds is a slow part over tens of seconds, as speed has. The second and third components do not have it ({num(pop_r("total", 2, "10")["est"], 3)} and {num(pop_r("total", 3, "10")["est"], 3)} at 10 s). In the first component of what the model leaves it is absent too ({num(pop_r("residual", 1, "10")["est"], 3)} at 10 s and {num(pop_r("residual", 1, "60")["est"], 3)} at 60 s, {iv(pop_r("residual", 1, "60")["lo"], pop_r("residual", 1, "60")["hi"], 3)}), while the time constant stays at {sec(pop["residual", 1])}. The slow changes of activity are therefore shared between the cell bodies and follow what the model predicts from the behaviour and from slow drift; the grouping of activity over seconds is found in single cells and in the population alike, and is mostly not explained by the behaviour.</p>
<p>The time constant is not shown to differ between lights on and off ({n1(light["tau_a"])} against {n1(light["tau_b"])} s; ratio {num(light["est"])}, {iv(light["lo"], light["hi"])}, {pt(light["p"])}), between still and moving ({n1(state["tau_a"])} against {n1(state["tau_b"])} s; ratio {num(state["est"])}, {iv(state["lo"], state["hi"])}, {pt(state["p"])}; {state["n_cells"]} cell bodies of the {state["n_recordings"]} recordings with stretches long enough) or between Penk⁻CamKII+ and Penk+ cell bodies ({n1(types["tau_nonpenk"], 2)} against {n1(types["tau_penk"], 2)} s; ratio {num(types["est"])}, {iv(types["lo"], types["hi"])}, {pt(types["p"])}). The autocorrelation summed over lags of 1.5 to 10 s, which needs no fit, is larger when the mouse is still ({num(area_state["mean_a"])} against {num(area_state["mean_b"])} s, {pt(area_state["p"])}; {area_state["mice_above"]} of {area_state["n_mice"]} mice) and smaller in Penk⁻CamKII+ cell bodies ({num(area_types["mean_nonpenk"])} against {num(area_types["mean_penk"])} s; {pt(area_types["p"])} over cells, {pt(area_types["p_shuffle"])} with the cell types shuffled over mice, {pt(area_types["p_mouse"])} per mouse). That sum rises with the time constant and also with the share of the variance that the slow part holds, so with no difference in time constant it is not a difference in timescale.</p>
<div class="grid">
<div class="card w7"><h3>Autocorrelation by lag</h3><p class="cap">Cell bodies: mean over {J["n_cells"]} cells. Behaviour: median over the {J["n_recordings"]} recordings. Lags below 1.5 s are left out for the cell bodies because the spike inference sets them.</p>{lag_table}</div>
<div class="card w5"><h3>Time constants</h3><p class="cap">Exponential with an offset fitted to the mean autocorrelation; interval from resampling mice and then cells (cell bodies) or recordings (behaviour). For speed the fit ranges from {n1(R["tau_speed"]["min"], 0)} to {n1(R["tau_speed"]["max"], 0)} s between recordings and is not a fair description.</p>{fit_table}</div>
<div class="card w6"><h3>The first lag of the fit</h3><p class="cap">With one time constant the result would not depend on where the fit starts. Lags to 20 s.</p>{first_table}</div>
<div class="card w6"><h3>How long a movement state lasts</h3><p class="cap">Stays that begin and end within good frames; median over recordings of the median stay.</p>{stay_table}</div>
<div class="card w12"><h3>What the behaviour accounts for</h3><p class="cap">Covariance between the spike rate and the rate the model of each cell predicts from the behaviour on held-out time, one lag apart, over the autocovariance of the spike rate at that lag: ratio of the means over {J["n_cells"]} cell bodies, interval from resampling mice and then cells.</p>{share_table}</div>
<div class="card w12"><h3>Population components</h3><p class="cap">First three components of the correlation between the cell bodies of a recording, for the rate and for what the model of each cell leaves of it; time course formed per frame. Share of the variance: median over recordings, in bins of a second. Autocorrelation: mean over {pop["total", 1]["n_recordings"]} recordings. Time constant: fit to the mean autocorrelation, lags of 1.5 to 20 s, interval from resampling mice and then recordings.</p>{pop_table}</div>
<div class="card w12"><h3>Conditions and cell types</h3><p class="cap">Time constant of the mean autocorrelation in each condition, from stretches cut to the same lengths, and in each cell type; ratio of the first to the second, tested against 1 by resampling mice and then cells.</p>{compare_table}</div>
<div class="card w12"><details><summary>Time constant per mouse</summary><p class="cap">Mean autocorrelation over the cell bodies of a mouse; given for mice with {L["min_events_pooled"]:,} calcium events or more.</p>{mice_table}</details></div>
</div>
</section>"""

    finding = (
        "The activity of cell bodies stays autocorrelated over about "
        f"{n1(cells['est'], 0)} to {n1(onsets['est'], 0)} s",
        f"Averaged over {n}, the autocorrelation of the spike rate is "
        f"{num(R['r_cells_1.5s']['est'], 3)} at 1.5 s, the first lag beyond the smoothing of the "
        f"spike inference, and {num(R['r_cells_10s']['est'], 3)} at 10 s; the fitted time constant "
        f"is {sec(cells)} and that of the onsets of the calcium events {sec(onsets)}. Heading "
        f"changes on the same scale ({n1(R['tau_heading_20']['est'])} s), while speed keeps a slow "
        f"part over tens of seconds ({num(R['r_speed_60s']['est'])} at 60 s) that the cell bodies "
        f"lack. A single cell body has too few calcium events (median "
        f"{n1(few['median_events'], 0)}) for a time constant of its own, and the time constant is "
        "not shown to differ with the lights, with movement or between the cell types. The "
        f"behaviour, as the model of each cell reads it, accounts for {pc(by_lag[0]['est'])} of the "
        f"autocovariance at 1.5 s and {pc(by_lag[3]['est'])} at 10 s, and what the model leaves "
        "has the same time constant. The first component of the population adds a slow part "
        f"over tens of seconds ({num(pop_r('total', 1, '10')['est'], 3)} at 10 s against "
        f"{num(R['r_cells_10s']['est'], 3)} in single cell bodies), which is absent from what "
        "the model leaves.",
        "expl",
        "timescales",
    )
    return {
        "id": "timescales",
        "nav": "Timescales",
        "html": html,
        "findings": [finding],
        "support": [],
        "limits": [
            f"<li>A single cell body has too few calcium events for a time constant of its own "
            f"(median {n1(few['median_events'], 0)}; about {L['min_events_cell']} are needed), so "
            "the time constants are those of the autocorrelation averaged over cells. They "
            f"start at {n1(L['first_lag_s'])} s because the spike inference smooths the rate; "
            f"a time constant below {n1(L['shortest_tau_s'], 0)} s would not be found.</li>",
            f"<li>Within one light condition the stretches last 60 s, from which time constants "
            f"up to about {n1(L['longest_tau_lags_to_20_s'], 0)} s can be recovered; stays in one "
            "movement state are shorter still, so the comparison of still and moving rests on "
            "few long stretches.</li>",
            f"<li>In {J['recordings_without_marked_tether']} of the {J['n_recordings']} "
            "recordings the periods in which the mouse was held by the tether are not marked. "
            "They count as still and add to the slow part of the autocorrelation of speed.</li>",
        ],
        "celltype": [
            (
                "Time constant of the autocorrelation of the spike rate (s)",
                {
                    "penk": types["tau_penk"],
                    "nonpenk": types["tau_nonpenk"],
                    "kind": "mean",
                    "p_cell": types["p"],
                    "p_shuffle": types["p_shuffle"],
                    "p_mouse": types["p_mouse"],
                },
                "Fitted to the mean autocorrelation over the cell bodies of each type, lags of "
                "1.5 to 20 s; a single cell has too few events for a value of its own.",
            ),
            (
                "Autocorrelation of the spike rate summed over lags of 1.5 to 10 s (s)",
                {
                    "penk": area_types["mean_penk"],
                    "nonpenk": area_types["mean_nonpenk"],
                    "kind": "mean",
                    "p_cell": area_types["p"],
                    "p_shuffle": area_types["p_shuffle"],
                    "p_mouse": area_types["p_mouse"],
                },
                "Mean over cells; it rises with the time constant and with the share of the "
                "variance in slow changes, and the time constant does not differ.",
            ),
        ],
    }
