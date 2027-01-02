"""Tests of scripts/main_findings/strategy/page_section.py on a made-up data file."""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path

import pytest

# loaded by path under its own name: other analyses have a file of the same name
_path = Path(__file__).resolve().parents[2] / "scripts/main_findings/strategy/page_section.py"
_spec = importlib.util.spec_from_file_location("strategy_page_section", _path)
page_section = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(page_section)


def r(est: float, half: float, p: float = 0.001, **more) -> dict:
    return dict(est=est, lo=est - half, hi=est + half, p=p, n=25, mice=15, mice_above=12) | more


NONE = r(0.0, 0.1, 0.9)
# the results the text depends on; every other test is NONE
TESTS = {
    "steps|leaves the right side|light": r(0.2, 0.1, q=0.004, mice=14, mice_above=14),
    "steps|leaves the right side|light, first cycle out": r(0.2, 0.1),
    "steps|back: corner from stem|light": r(0.09, 0.04, q=0.004),
    "sequence|retrace 1st|reference": r(-0.07, 0.02, mice_above=0),
    "sequence|retrace 2nd|reference": r(-0.05, 0.03),
    "sequence|corner, 2 dead ends|reference": r(0.05, 0.03),
    "sequence|distinct|reference": r(0.17, 0.1),
    "sequence|cover|reference": r(-60, 20),
    "sequence|cover, against early|reference": r(-30, 20),
    "home base|fidelity, time: first half to second half|reference": r(0.13, 0.1),
    "peek|peeked arm taken|reference": r(-0.3, 0.1),
    "peek|peeked arm taken|went ahead": r(-0.2, 0.05, a=0.28, b=0.5, mice_above=1),
    "peek|peeked arm taken|head back at the centre of the junction": r(-0.3, 0.1),
    "hesitation|pause, share, going ahead|time": r(0.13, 0.05),
    "hesitation|less usual arm with long stay|reference": r(0.07, 0.06, q=0.07),
    "steps|x|type": r(0.01, 0.1, 0.8, q=0.99),
    "steps|y|type": r(0.01, 0.1, 0.04, q=0.99),
}
CHOICE = {
    "turning back|all": r(0.3, 0.05),
    "kind of step|all": r(0.08, 0.03),
    "+ all|all": r(0.003, 0.004, 0.14),
    "share left|spread over recordings": r(1.6, 0.1, 0.03) | dict(lo=0.29, hi=0.65),
}
WALK = ("value", "own", "kinds", "random")


class MadeUp(dict):
    """Every number a section may ask for; a missing one is ``default``."""

    def __init__(self, known, default):
        super().__init__(known)
        self.default = default

    def __missing__(self, key):
        return copy.deepcopy(self.default)


def rates(**known) -> dict:
    return {
        "leaves the right side": known["right"],
        "back: corner from stem": known["corner"],
    }


@pytest.fixture
def J() -> dict:
    bits = {"random": -1.585, "turning back": -1.275, "kind of step": -1.194, "own all": -1.186}
    return {
        "n": dict(recordings=25, mice=15, penk=11, nonpenk=4, marked=15, passes=6552, moves=13437),
        "tests": MadeUp(copy.deepcopy(TESTS), NONE),
        "choice": MadeUp(copy.deepcopy(CHOICE), NONE),
        "bits": MadeUp(bits, -1.19),
        "bias": MadeUp({}, dict(mean=0.5, sd=0.05, lo=0.4, hi=0.6)),
        "rates": {"light": rates(right=0.57, corner=0.2), "dark": rates(right=0.36, corner=0.1)},
        "walks": {w: MadeUp({}, 0.25) for w in WALK},
        "orientation": {"0": dict(est=0.18, n=9, up=8), "90": dict(est=0.27, n=6, up=6)},
        "fidelity": {"fidelity, time|first half to second half": [0.43, 0.3]},
        "weights": [dict(term="maze_west", condition="light - dark", est=0.4, lo=0.2, hi=0.6)],
        "after_peek": dict(n=644, same=0.19, back=0.33, back_without=0.04),
        "hesitation": {"all": {"pause, share: corner from stem": 0.15}},
        "again": {
            "1114356": dict(image=0.32, maze=0.32),
            "1115465": dict(image=0.36, maze=-0.03),
            "1116663": dict(image=0.30, maze=0.30),
            "1117646": dict(image=0.02, maze=0.02),
        },
    }


def test_section_is_whole(J):
    out = page_section.section(J)
    html = out["html"]
    assert html.startswith('<section id="strategy"><h2>') and html.rstrip().endswith("</section>")
    for tag in ("div", "table", "p", "h3", "details"):
        assert len(re.findall(f"<{tag}[ >]", html)) == html.count(f"</{tag}>"), tag
    assert "nan" not in re.sub(r"<[^>]+>", "", html).lower()
    assert {"id", "nav", "html", "findings", "support", "limits", "celltype"} == set(out)
    assert all(len(f) == 4 and f[3] == "strategy" for f in out["findings"])


def test_text_states_the_numbers(J):
    text = re.sub(r"<[^>]+>", "", page_section.section(J)["html"])
    assert "57 % of passes with the lights on and 36 % in the dark" in text
    assert "takes that arm in 19 % of cases, the other in 48 %, and turns back in 33 %" in text
    assert "Of 2 measures 1 differ" in text
    assert "10.7554/eLife.66175" in text


@pytest.mark.parametrize(
    "block, key, value, claim",
    [
        ("choice", "turning back|all", r(0.1, 0.05), "turning back"),
        ("choice", "+ all|all", r(0.05, 0.01), "memory and preferences"),
        ("choice", "share left|odd against even cycles", r(0.6, 0.1), "odd and even"),
        ("tests", "steps|leaves the right side|light", r(0.0, 0.1, q=0.9), "right side"),
        ("tests", "steps|leaves the left side|light", r(0.2, 0.1), "left side"),
        ("tests", "sequence|retrace 1st|reference", NONE, "avoid retracing"),
        ("tests", "sequence|cover|reference", NONE, "search a little better"),
        ("tests", "sequence|triplets|reference", r(0.3, 0.1), "no route repeats"),
        ("tests", "home base|start square, time|reference", r(0.3, 0.1), "place of its own"),
        ("tests", "home base|excursions, growth|reference", r(0.3, 0.1), "excursions"),
        ("tests", "peek|peeked arm taken|went ahead", NONE, "after a peek"),
        ("tests", "hesitation|pause, share, going ahead|time", NONE, "pauses"),
        ("tests", "steps|x|type", r(0.3, 0.1, q=0.01), "cell types"),
        ("bias", "turns the other way than at the last stem", dict(mean=0.7), "alternate"),
        ("orientation", "90", dict(est=-0.1, n=6, up=1), "orientation"),
        ("again", "1116663", dict(image=0.0, maze=0.0), "keep their place"),
    ],
)
def test_stops_when_a_statement_no_longer_holds(J, block, key, value, claim):
    J[block][key] = value
    with pytest.raises(SystemExit, match=claim):
        page_section.section(J)


def test_small_formatters():
    assert page_section.num(-0.5, 1) == "−0.5" and page_section.num(None) == "–"
    assert page_section.pc(0.256) == "26 %" and page_section.pc(None) == "–"
    assert page_section.points(r(0.2, 0.1)).startswith("20 points, 10 to 30, p")
    assert page_section.pv(dict(p=0.04)) == "0.040"
    assert page_section.html_table(["a", "b"], [[1, 2]]).count("class=n") == 2
