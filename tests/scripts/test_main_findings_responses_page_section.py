"""Tests of scripts/main_findings/responses/page_section.py on a made-up data file."""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path

import pytest

# loaded by path under its own name: other analyses have a file of the same name
_path = Path(__file__).resolve().parents[2] / "scripts/main_findings/responses/page_section.py"
_spec = importlib.util.spec_from_file_location("responses_page_section", _path)
page_section = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(page_section)


def r(est: float, half: float, p: float = 0.001, **more) -> dict:
    return dict(
        est=est, lo=est - half, hi=est + half, p=p, n="200", mice="15", mice_above=12, **more
    )


NONE = r(0.0, 0.1, 0.9)
# the results the text depends on; every other test is NONE
KNOWN = {
    ("events", "freq", "light"): r(1.5, 0.1),
    ("events", "freq", "light, still"): r(1.5, 0.2),
    ("events", "freq", "light, moving"): r(1.4, 0.2),
    ("events", "freq", "movement"): r(3.0, 0.5),
    ("events", "amp", "light"): r(1.03, 0.01),
    ("events", "rise", "light"): r(1.0, 0.02, 0.9),
    ("events", "half_decay", "light"): r(1.0, 0.02, 0.9),
    ("events", "width", "light"): r(1.0, 0.02, 0.9),
    ("speed", "start of movement", "level"): r(0.5, 0.1),
    ("speed", "stop of movement", "level"): r(-0.5, 0.1),
    ("speed", "switch on, moving", "level"): r(0.4, 0.1),
    ("tuning", "share tuned, hd", "light"): r(0.07, 0.03),
    ("tuning", "mvl_x, equal events", "light"): r(0.02, 0.03, 0.14),
    ("controls", "share tuned, hd", "image movement out - other mouse"): r(0.13, 0.04),
    ("controls", "share tuned, place", "image movement out - other mouse"): r(0.15, 0.04),
    ("controls", "share tuned, hd: own", "level"): r(0.2, 0.04),
    ("controls", "share tuned, place: own", "level"): r(0.25, 0.04),
    ("controls", "share tuned, hd: other", "level"): r(0.05, 0.02),
    ("controls", "share tuned, place: other", "level"): r(0.05, 0.02),
    ("controls", "events per minute, downward", "light"): r(1.0, 0.1, 0.9),
    ("controls", "downward events for one upward", "down / up"): r(0.07, 0.03),
    ("controls", "lights on against off: image", "light"): r(1.2, 0.1),
    ("controls", "moving against still: image", "movement"): r(1.4, 0.1),
    ("controls", "switch off, raw, first", "level"): r(-0.005, 0.006, 0.2),
    ("controls", "switch on, raw, later", "level"): r(0.045, 0.01),
}
TYPED = dict(a=0.2, b=0.3, p_shuffle=0.03, n="[1442, 559]", mice="[11, 4]", q=0.4)


class MadeUpTests(dict):
    """Every test a section may ask for; a missing one is a test that found nothing."""

    def __missing__(self, key: str) -> dict:
        section, measure, signal, _, contrast = key.split("|")
        typed = contrast.endswith("type")
        value = dict(KNOWN.get((section, measure, contrast), NONE))
        if typed:
            value = {**r(-0.1, 0.05, 0.02), **TYPED}
            if signal == "events":
                value |= r(0.0, 0.1, 0.9) | TYPED
        return value


def made_up() -> dict:
    tests = MadeUpTests()
    for s in page_section.SIGNALS:  # those the function counts over
        for key in (f"speed|share up, rho_ahv|{s}|cells|type", f"tuning|x|{s}|cells|light x type"):
            tests[key] = tests[key]
    on_off = {"on": 0.4, "off": 0.5, "n": 25, "mice": 15, "type": [0.4, 0.5, -0.1, -0.3, 0.1, 0.4]}
    quiet = on_off | {"light": [0.0, -0.1, 0.1, 0.9]}
    names = ["share_still", "bouts_still", "bout_median_travel", "right_moving", "right_still"]
    names += ["speed_q50", "speed_q95", *(f"ahv_q{q}" for q in (25, 50, 75, 95))]
    behaviour = {k: dict(quiet) for k in names}
    for k in ("right_all", "bout_median_still"):
        behaviour[k] = on_off | {"light": [-0.06, -0.1, -0.02, 0.01]}
    return {
        "n": {"soma": 393, "dendrite": 616, "rejected_cell_like": 992},
        "mice": 15,
        "recordings": 23,
        "tests": tests,
        "behaviour": behaviour,
    }


def changed(key: str, value: dict) -> dict:
    J = made_up()
    J["tests"] = copy.copy(J["tests"])
    J["tests"][key] = value
    return J


def test_section_has_the_parts_the_page_needs() -> None:
    S = page_section.section(made_up())
    assert (S["id"], S["nav"]) == ("responses", "Events, speed, tuning")
    assert S["html"].startswith('<section id="responses"><h2>')
    assert S["html"].rstrip().endswith("</section>")
    assert {f[2] for f in S["findings"]} <= {"holds", "expl"} and len(S["findings"]) == 3
    assert all(f[3] == "responses" for f in S["findings"])
    assert {k for k, _ in S["support"]} == {"activity", "tuning"}
    assert all(x.startswith("<li>") and x.endswith("</li>") for x in S["limits"])
    assert S["celltype"][0][1]["penk"] == 0.2


def test_every_chart_of_the_script_has_its_place() -> None:
    html = page_section.section(made_up())["html"]
    script = (_path.parents[1] / "page" / "sections.js").read_text()
    used = set(re.findall(r'"#(rs-[a-z-]+)"', script))
    placed = set(re.findall(r'id="(rs-[a-z-]+)"', html))
    assert used == placed


def test_numbers_in_the_text() -> None:
    html = page_section.section(made_up())["html"]
    assert "2,001 in 23 recordings of 15 mice" in html
    assert "1.50 (1.40 to 1.60; p = 0.001) times as frequent" in html
    assert "Of 8 comparisons" in html and "4 of them on the effect of light" in html
    assert "control ROI" not in html and "nan" not in html.lower().replace("finance", "")
    assert html.count("<tr") == html.count("</tr>") and html.count("<td") == html.count("</td>")


@pytest.mark.parametrize(
    ("key", "value", "claim"),
    [
        ("events|freq|events|cells|light", r(1.1, 0.2), "number of events"),
        ("events|width|dff|cells|light", r(1.1, 0.05), "time course"),
        ("speed|start of movement|dff|cells|level", NONE, "starts"),
        ("speed|switch on, still|dff|cells|level", r(0.3, 0.1), "while still"),
        ("tuning|share tuned, hd|spikes|cells|light", NONE, "fewer ROIs are tuned"),
        ("tuning|mvl_x, equal events|events|cells|light", r(0.02, 0.01), "at equal events"),
        ("controls|share tuned, hd: other|dff|cells|level", r(0.12, 0.02), "about 5 %"),
        ("controls|events per minute, downward|events|cells|light", r(1.3, 0.1), "downward"),
        ("controls|lights on against off: image|dff|cells|light", NONE, "movement of the image"),
        ("controls|switch off, raw, first|dff|cells|level", r(-0.03, 0.01), "raw trace"),
        ("speed|share up, rho_ahv|dff|cells|type", {**NONE, **TYPED}, "angular head velocity"),
        ("tuning|x|dff|cells|light x type", {**NONE, **TYPED, "q": 0.01}, "after correction"),
    ],
)
def test_the_build_stops_when_a_claim_fails(key: str, value: dict, claim: str) -> None:
    with pytest.raises(SystemExit, match=claim):
        page_section.section(changed(key, value))


def test_the_build_stops_when_behaviour_changes() -> None:
    J = made_up()
    J["behaviour"]["ahv_q50"]["light"] = [0.1, 0.05, 0.15, 0.001]
    with pytest.raises(SystemExit, match="angular head velocity"):
        page_section.section(J)
    J = made_up()
    J["behaviour"]["right_all"]["light"] = [0.0, -0.1, 0.1, 0.9]
    with pytest.raises(SystemExit, match="to the right"):
        page_section.section(J)


def test_number_formats() -> None:
    assert page_section.num(None) == "–" and page_section.num(-0.5, 1) == "−0.5"
    assert page_section.est(r(1.0, 0.5), 1) == "1.0 (0.5 to 1.5; p = 0.001)"
    assert page_section.est(r(0.1, 0.05), 0, 100, " %", p=False) == "10 % (5 to 15 %)"
    t = page_section.html_table(["a", "b"], [["x", 1]])
    assert '<th class="n">b</th>' in t and "<td>x</td>" in t
