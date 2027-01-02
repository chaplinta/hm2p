"""The section of the main-findings page on the strategy of exploration in the maze.

``section(J)`` takes the content of results/main-findings/data/strategy.json
(strategy/page_data.py) and returns the section and what belongs elsewhere on the page. It reads
no file and computes nothing. Where a sentence states a conclusion, the function stops
(SystemExit) when ``J`` no longer supports it. The charts are drawn by page/sections.js.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_io import n1, pt, span  # noqa: E402

RIGHT, LEFT, CORNER = "leaves the right side", "leaves the left side", "back: corner from stem"
CENTRE = "head back at the centre of the junction"


def stop(claim: str) -> None:
    raise SystemExit(f"Exploration strategy: {claim} no longer holds: revise it.")


def num(v, d: int = 2) -> str:
    """A number with a true minus sign; a dash where there is none."""
    return "–" if v is None else n1(v, d).replace("-", "−")


def pc(v, d: int = 0) -> str:
    return "–" if v is None else f"{num(100 * v, d)} %"


def points(r: dict, d: int = 0) -> str:
    """A difference of shares in percentage points, with its interval and p value."""
    return f"{num(100 * r['est'], d)} points, {span(r['lo'], r['hi'], d, 100)}, {pt(r['p'])}"


def pv(r: dict) -> str:
    """The p value alone, for a column headed p."""
    return pt(r["p"]).removeprefix("p = ").removeprefix("p ")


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
    n, bits, bias, rates, walks = J["n"], J["bits"], J["bias"], J["rates"], J["walks"]
    mice = n["mice"]

    def t(family: str, measure: str, contrast: str = "reference") -> dict:
        return J["tests"]["|".join((family, measure, contrast))]

    def c(measure: str, contrast: str = "all") -> dict:
        return J["choice"][f"{measure}|{contrast}"]

    def above(r: dict) -> str:
        k = r["mice_above"] if r["est"] > 0 else r["mice"] - r["mice_above"]
        return f"{k:.0f} of {r['mice']} mice"

    # ------------------------------------------------------- what the sentences state
    back, kind = c("turning back"), c("kind of step")
    everything, own = c("+ all"), c("own place")
    if not (back["lo"] > 0.2 and kind["lo"] > 0):
        stop("that the rate of turning back and the kind of step predict the choices")
    gain = bits["own all"] - bits["random"]
    simple = (bits["kind of step"] - bits["random"]) / gain
    if not (everything["est"] < 0.01 and own["est"] < 0.01 and simple > 0.95):
        stop("that memory and preferences add little to the prediction of a choice")
    alternate = bias["turns the other way than at the last stem"]
    if abs(alternate["mean"] - 0.5) > 0.03:
        stop("that left and right turns do not alternate")
    right, right_late = t("steps", RIGHT, "light"), t("steps", RIGHT, "light, first cycle out")
    left, corner = t("steps", LEFT, "light"), t("steps", CORNER, "light")
    if not (right["q"] < 0.05 and right["mice_above"] == right["mice"] and right_late["lo"] > 0):
        stop("that all mice leave the right side of the maze more often with the lights on")
    if not (left["lo"] < 0 < left["hi"] and corner["q"] < 0.05):
        stop("the effect of light at the left side and at the corners")
    if not all(v["est"] > 0.1 for v in J["orientation"].values()):
        stop("the effect of light on the right side in each orientation of the maze")
    first, second, third = (t("sequence", f"retrace {k}") for k in ("1st", "2nd", "3rd and later"))
    if not (first["hi"] < 0 and second["hi"] < 0 and third["lo"] < 0 < third["hi"]):
        stop("that the mice avoid retracing at the first two junctions and not later")
    both, distinct = t("sequence", "corner, 2 dead ends"), t("sequence", "distinct")
    later, triplets = t("sequence", "lag 4 to 10"), t("sequence", "triplets")
    cover, cover_early = t("sequence", "cover"), t("sequence", "cover, against early")
    if not (both["lo"] > 0 and distinct["lo"] > 0 and cover["hi"] < 0 and cover_early["hi"] < 0):
        stop("that the mice search a little better than a walk without memory")
    if not (later["lo"] < 0 < later["hi"] and triplets["lo"] < 0 < triplets["hi"]):
        stop("that dead ends entered 4 to 10 entries ago are not avoided and no route repeats")
    time = t("home base", "fidelity, time: first half to second half")
    time_marked = t("home base", "fidelity, time: first half to second half", "tether marked")
    other = t("home base", "fidelity, time: another mouse, maze")
    begin = t("home base", "start square, time")
    growth, pace = (t("home base", f"excursions, {k}") for k in ("growth", "pace_back_over_out"))
    if not (time["lo"] > 0 and other["lo"] < 0 < other["hi"] and begin["lo"] < 0 < begin["hi"]):
        stop("that each mouse keeps a place of its own, unrelated to other mice or the start")
    if not all(r["lo"] < 0 < r["hi"] for r in (growth, pace)):
        stop("that excursions neither grow nor end with a faster way back")
    t1, t2 = J["fidelity"]["fidelity, time|first half to second half"]
    peek, ahead, centre = (
        t("peek", "peeked arm taken", k) for k in ("reference", "went ahead", CENTRE)
    )
    if not (ahead["hi"] < -0.1 and centre["hi"] < -0.1):
        stop("that an arm is avoided after a peek into it")
    pause = t("hesitation", "pause, share, going ahead", "time")
    usual = t("hesitation", "less usual arm with long stay")
    if not pause["lo"] > 0:
        stop("that pauses become more frequent over a recording")
    typed = [r for k, r in J["tests"].items() if k.endswith("|type")]
    below, q_min = sum(r["p"] < 0.05 for r in typed), min(r["q"] for r in typed)
    if q_min < 0.05:
        stop("that no measure differs between the cell types after correction")
    spread = {k: c(f"share {k}", "spread over recordings") for k in ("left", "outer")}
    agree = {k: c(f"share {k}", "odd against even cycles") for k in ("left", "outer")}
    if any(r["p"] < 0.05 for r in agree.values()):
        stop("that the bias of a recording is not the same in odd and even light cycles")
    weight = {(r["term"], r["condition"]): r for r in J["weights"]}
    west = weight["maze_west", "light - dark"]
    if not west["lo"] > 0:
        stop("that the weight of the left side of the maze is larger with the lights on")

    # ------------------------------------------------------------------------ tables
    def gained(r):
        return f"{num(r['est'], 4)} ({span(r['lo'], r['hi'], 4)})"

    models = html_table(
        ["Model of the choice", "Uncertainty left (bits)", "Gain over the line it builds on",
         "p", "Mice with a gain"],
        [
            ["Random walk: three arms alike", num(-bits["random"], 3), "", "", ""],
            ["+ rate of turning back", num(-bits["turning back"], 3), gained(back),
             pv(back), above(back)],
            ["+ kind of junction and of step", num(-bits["kind of step"], 3), gained(kind),
             pv(kind), above(kind)],
            *(
                [f"&nbsp; + {label}, alike in all mice", num(-bits[f"+ {k}"], 3),
                 gained(c(f"+ {k}")), pv(c(f"+ {k}")),
                 f"{c(f'+ {k}')['mice_above']:.0f} of {mice} mice"]
                for k, label in (("turn", "left or right turn"), ("place", "place in the maze"),
                                 ("time since visit", "time since each arm was visited"),
                                 ("repeat turn", "turn at the last stem"), ("all", "all four"))
            ),
            *(
                [f"&nbsp;&nbsp; + {label}, own to the recording", num(-bits[f"own {k}"], 3),
                 gained(c(f"own {k}")), pv(c(f"own {k}")),
                 f"{c(f'own {k}')['mice_above']:.0f} of {mice} mice"]
                for k, label in (("turn", "left or right turn"), ("place", "place in the maze"),
                                 ("time since visit", "time since each arm was visited"),
                                 ("main square", "towards the square with most time"),
                                 ("all", "all"))
            ),
        ],
    )  # fmt: skip

    def search(label, key, d=2, scale=1.0, unit=""):
        r = t("sequence", key)
        w = [f"{num(scale * walks[k][key], d)}{unit}" for k in ("value", "own", "kinds", "random")]
        return [label, *w, f"{num(scale * r['est'], d)} ({span(r['lo'], r['hi'], d, scale)})",
                pv(r), above(r)]  # fmt: skip

    def retrace(label, key):
        r, v = t("sequence", key), walks
        cells = [f"{num(100 * v[k][f'{key}, share'], 0)} / {num(100 * v[k][f'{key}, expected'], 0)} %"
                 for k in ("value", "own", "kinds", "random")]  # fmt: skip
        return [label, *cells, f"{num(100 * r['est'], 1)} ({span(r['lo'], r['hi'], 1, 100)})",
                pv(r), above(r)]  # fmt: skip

    searching = html_table(
        ["", "Mice", "Own walk", "Walk of all mice", "Random walk", "Mice − own walk", "p",
         "Mice with this sign"],
        [
            retrace("Takes the way it came, 1st junction / expected", "retrace 1st"),
            retrace("&nbsp; 2nd junction", "retrace 2nd"),
            retrace("&nbsp; 3rd and later", "retrace 3rd and later"),
            search("Visits of a corner that enter no dead end", "corner, 0 dead ends", 0, 100, " %"),
            search("&nbsp; one", "corner, 1 dead ends", 0, 100, " %"),
            search("&nbsp; both", "corner, 2 dead ends", 0, 100, " %"),
            search("Different dead ends in 9 entries", "distinct"),
            search("Moves until all nine were entered", "cover", 0),
            search("Entries of a dead end entered 1 to 3 entries ago, each", "lag 1 to 3", 1, 100, " %"),
            search("&nbsp; 4 to 10 entries ago, each", "lag 4 to 10", 1, 100, " %"),
            search("Triplets of dead ends that occurred before", "triplets", 0, 100, " %"),
        ],
    )  # fmt: skip
    hes = J["hesitation"]
    places = ("corner from stem", "corner from bar", "side from stem", "side from bar",
              "centre from stem", "centre from bar")  # fmt: skip

    def cell(cond, key, d=0, scale=100.0):
        v = hes.get(cond, {}).get(key)
        return "–" if v is None else num(scale * v, d)

    hesitation = html_table(
        ["Junction, entered from", "Pause (%)", "Lights on / off", "First / last third",
         "Peek (%)", "Lights on / off", "Time in junction (s)", "Lights on / off"],
        [
            [
                s.replace(" from ", ", ").capitalize(),
                cell("all", f"pause, share: {s}"),
                f"{cell('light', f'pause, share: {s}')} / {cell('dark', f'pause, share: {s}')}",
                f"{cell('first third', f'pause, share: {s}')} / "
                f"{cell('last third', f'pause, share: {s}')}",
                cell("all", f"peek, share: {s}"),
                f"{cell('light', f'peek, share: {s}')} / {cell('dark', f'peek, share: {s}')}",
                cell("all", f"time in junction (s): {s}", 2, 1),
                f"{cell('light', f'time in junction (s): {s}', 2, 1)} / "
                f"{cell('dark', f'time in junction (s): {s}', 2, 1)}",
            ]
            for s in places
        ],
    )  # fmt: skip
    after = J["after_peek"]
    onward = 1 - after["same"] - after["back"]
    light, dark = rates["light"], rates["dark"]
    steady = [a for a, v in J["again"].items() if v["image"] > 0.2]
    turned = J["again"].get("1115465", {})
    if not (len(steady) == 3 and turned and turned["image"] > 0.2 > turned["maze"]):
        stop("the three mice that keep their place between recordings, one of them in the image")

    html = f"""<section id="strategy"><h2>Mice explore the maze almost like a random walk that avoids turning back, and light changes the way they take on its right side</h2>
<p>{n["passes"]:,} junction passes and {n["moves"]:,} moves between squares in {n["recordings"]} recordings of {mice} mice ({n["penk"]} Penk+, {n["nonpenk"]} Penk⁻CamKII+). One value per recording, resampled as recordings within mice. Exploratory: no measure was fixed beforehand.</p>
<p><b>Choices at a junction.</b> The mice go on through a junction in {pc(bias["goes forward, from the bar"]["mean"])} of passes that come from a bar arm and {pc(bias["goes forward, from the stem"]["mean"])} that come from the stem. That, and how often each kind of step is taken, carries {pc(simple)} of what any model here can predict about the next arm; left or right, place, time since the last visit and the previous turn add {num(everything["est"], 3)} bits ({pt(everything["p"])}) to {num(-bits["kind of step"], 2)}. Left and right turns do not alternate ({pc(alternate["mean"])} are to the other side than the last). Recordings range from {pc(spread["left"]["lo"])} to {pc(spread["left"]["hi"])} left turns from the stem, little more than equal probabilities give ({pt(spread["left"]["p"])}), and the bias of a recording in odd light cycles does not predict that in even ones (rank correlation {num(agree["left"]["est"])}, {pt(agree["left"]["p"])}).</p>
<p><b>Light.</b> Coming along the right side of the maze, the mice turn in towards the centre in {pc(light[RIGHT])} of passes with the lights on and {pc(dark[RIGHT])} in the dark ({points(right)}; {above(right)}). On the left side, its mirror image, the difference is not shown ({points(left)}). The effect on the right side remains without the first light cycle ({points(right_late)}) and is there in every orientation of the maze in the camera image, so it belongs to the maze and not to the image. With the lights on the mice also turn back more often at a corner without entering a dead end ({pc(light[CORNER])} against {pc(dark[CORNER])}; {points(corner)}; {above(corner)}), as they would if they saw from the junction that the arms end.</p>
<p><b>Memory.</b> After a dead end the mice avoid the way they came: at the first junction they take it {num(-100 * first["est"], 0)} percentage points less often than a walk with their own preferences and no memory ({above(first)}), at the second {num(-100 * second["est"], 0)} points, and from the third on not at all. They therefore visit both dead ends of a corner more often ({pc(walks["value"]["corner, 2 dead ends"])} against {pc(walks["own"]["corner, 2 dead ends"])} of visits). Dead ends entered 4 to 10 entries earlier are not avoided and routes do not repeat ({pt(later["p"])} and {pt(triplets["p"])}). All nine dead ends are entered after {num(walks["value"]["cover"], 0)} moves on average; following one wall would take 44 at most.</p>
<p><b>Home base.</b> The square with most time in the first half of a recording holds {pc(t1)} of the time of its kind of square in the second ({pc(t2)} expected by chance; {pt(time["p"])}; with the 15 recordings in which the periods held by the tether are marked, {pt(time_marked["p"])}). It is not the same square in different mice ({pt(other["p"])}), nor the square the mouse was put in ({pt(begin["p"])}). Excursions from it do not grow over a recording ({pt(growth["p"])}) and the way back is not faster than the way out ({pt(pace["p"])}), as they are around a home base. The mice have preferred places to stay, not a base they explore from.</p>
<p><b>Hesitation.</b> After a peek into one of the two arms ahead the mouse takes that arm in {pc(after["same"])} of cases, the other in {pc(onward)}, and turns back in {pc(after["back"])} ({after["n"]} peeks). Among those that went ahead it is {pc(ahead["a"])}, against {pc(ahead["b"])} without a peek ({above(ahead)}), and the same holds when the head had come back to the centre of the junction. A peek is thus followed like a visit: the mouse goes elsewhere. Pauses become more frequent over a recording ({num(100 * pause["est"], 0)} points from the first to the last third; {above(pause)}).</p>
<p><b>Cell types.</b> Of {len(typed)} measures {below} differ between Penk+ and Penk⁻CamKII+ mice at p &lt; 0.05 and none after correction (smallest q {num(q_min)}), so these behaviours do not explain differences between the cell types. With {n["nonpenk"]} Penk⁻CamKII+ mice only large differences could be seen.</p>
<div class="grid">
<div class="card w6"><h3>Right side: turns in towards the centre</h3><p class="cap">Share of passes through the right side junction from above or below. One line per mouse; black: median.</p><div id="st-right"></div></div>
<div class="card w6"><h3>Left side: turns in towards the centre</h3><p class="cap">The same on the left side.</p><div id="st-left"></div></div>
<div class="card w6"><h3>Corner: turns back without entering a dead end</h3><p class="cap">Share of entries of a corner junction from its corridor.</p><div id="st-corner"></div></div>
<div class="card w6"><h3>Entries of a dead end entered before</h3><p class="cap">Share of entries that are to the dead end entered so many entries earlier. Mean over recordings.</p><span id="st-lag-leg"></span><div id="st-lag"></div></div>
<div class="card w12"><h3>Where each mouse spent its time</h3><p class="cap">Share of the time in each square, one maze per recording, in maze coordinates; outlined: the square with most time. Mice 1115465 and 1117217 were recorded with the maze turned by 180° in the camera image in the recordings marked ↻. Of the five mice recorded more than once, {len(steady)} keep their place ({", ".join(steady)}); 1115465 keeps it in the camera image and not in the maze, as if the place were set by the room or by the pull of the tether.</p><div id="st-maps" class="st-maps"></div></div>
<div class="card w12"><h3>What predicts the next arm</h3><p class="cap">Uncertainty about the arm taken, in bits per choice; lower is better. Weights shared by all mice are fitted on the other mice; weights own to a recording are fitted on four fifths of its light cycles and scored on the rest. Conditional logit: McFadden 1974, “Conditional logit analysis of qualitative choice behavior”, in Zarembka (ed.), Frontiers in Econometrics, 105–142.</p>{models}</div>
<div class="card w12"><h3>Retracing and search, against walks without memory</h3><p class="cap">Own walk: the recording’s own probability of every step given the square it comes from. Walk of all mice: only the rates of each kind of step. Each simulated 100 times with the stretches of the recorded route. Retracing: share of junctions at which the mouse takes the arm by which it had come, and the share of its other passes from the same arm that take it; the difference of the two is compared.</p>{searching}</div>
<div class="card w12"><h3>Hesitation at junctions</h3><p class="cap">Passes in which the mouse went ahead; mean over recordings (time: of the medians). Stem: the corridor that meets the junction at a right angle; bar: one of the two arms in line.</p>{hesitation}</div>
<div class="card w12"><details><summary>Every test of this section</summary><p class="cap">Estimate: mean over recordings of the difference named in the second column. Shares as fractions. q: Benjamini–Hochberg over all tests of the same comparison.</p><div id="st-all"></div></details></div>
</div>
<p class="cap">The four turning rates follow Rosenberg et al. 2021, “Mice in a labyrinth show rapid learning, sudden insight, and efficient exploration”, eLife 10:e66175, doi:10.7554/eLife.66175. Their mice alternated left and right turns; these did not. Home base and excursions: Golani et al. 1993, “Some characteristics of the exploratory behaviour of rats: a home base and excursions from it”, Behav Brain Res 53:21–33, doi:10.1016/s0166-4328(05)80263-3; Tchernichovski et al. 1998, “The dynamics of long term exploration in the rat”, Biol Cybern 78:423–432, doi:10.1007/s004220050446. Head movement at the choice point: Redish 2016, “Vicarious trial and error”, Nat Rev Neurosci 17:147–159, doi:10.1038/nrn.2015.30. In the {n["recordings"] - n["marked"]} recordings in which the tether periods are not marked, the tether may add to the preference for a place. After a stay in the longest third of its kind the mouse takes the less usual arm {num(100 * usual["est"], 0)} points more often ({pt(usual["p"])}, q = {num(usual["q"])}): to be followed, not shown.</p>
</section>
"""
    findings = [
        (
            "Mice explore the maze almost like a random walk that avoids turning back",
            f"The rate of turning back and the kind of step carry {pc(simple)} of what can be "
            f"predicted about the next arm in {n['passes']:,} junction passes of {mice} mice. "
            f"Memory reaches back one or two junctions: after a dead end the mice take the way "
            f"they came {num(-100 * first['est'], 0)} percentage points less often than a walk "
            f"without memory ({above(first)}). Turns do not alternate, routes do not repeat.",
            "expl",
            "strategy",
        ),
        (
            "With the lights on, mice leave the right side of the maze more often",
            f"Coming along the right side they turn in towards the centre in {pc(light[RIGHT])} of "
            f"passes with the lights on and {pc(dark[RIGHT])} in the dark ({above(right)}; "
            f"{pt(right['p'])}), in every orientation of the maze in the camera image; on the "
            "left side no difference is shown. What they see there is not known.",
            "expl",
            "strategy",
        ),
    ]
    limits = [
        "<li>The measures of exploration strategy were chosen after looking at part of the same "
        "routes. The effects of light on the right side and at the corners were not predicted "
        "and need new recordings.</li>",
        "<li>The periods in which the tether held the mouse are not marked in "
        f"{n['recordings'] - n['marked']} of {n['recordings']} recordings; the tether can look "
        "like a preferred place.</li>",
    ]
    return {
        "id": "strategy",
        "nav": "Exploration strategy",
        "html": html,
        "findings": findings,
        "support": [],
        "limits": limits,
        "celltype": [],
    }
