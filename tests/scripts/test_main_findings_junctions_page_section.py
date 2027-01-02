"""Tests of scripts/main_findings/junctions/page_section.py on a made-up data file."""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path

import pytest

# loaded by path under its own name: other analyses have a file of the same name
_path = Path(__file__).resolve().parents[2] / "scripts/main_findings/junctions/page_section.py"
_spec = importlib.util.spec_from_file_location("junctions_page_section", _path)
page_section = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(page_section)


def r(est: float, half: float, p: float = 0.001, **more) -> dict:
    return dict(est=est, lo=est - half, hi=est + half, p=p, q=0.5, n="2001", mice="15",
                mice_above=12.0) | more  # fmt: skip


NONE = r(0.0, 0.1, 0.9)
SIGNALS = ("events", "dff", "deconv", "spikes")
TYPE = "arm|all|after|held|dff|share|cells|type"
# contrast|subset|window, variant, measure, comparison -> result in every signal
FOUND = {
    ("arm of a peek|peeks|at", "held", "same arms", "level"): r(0.17, 0.08, mice="13"),
    ("arm of a peek|peeks|at", "held", "same arms", "above other"): r(0.15, 0.1),
    ("arm of a peek|peeks, arm not taken|at", "held", "same arms", "level"): r(0.16, 0.1),
    ("arm of a peek|entries|at", "held", "same arms", "level"): r(0.15, 0.08),
    ("arm|all|after", "held", "share", "level"): r(0.13, 0.03),
    ("arm|all|after", "other", "share", "level"): r(0.04, 0.03),
    ("arm|all|after", "held", "share", "above other"): r(0.09, 0.03),
    ("arm|all|after", "image", "repeat", "level"): r(0.07, 0.05),
    ("light, right side|all|at", "held", "difference", "level"): r(0.08, 0.05),
    ("light, left side|all|at", "held", "difference", "level"): r(0.10, 0.05),
    ("light, elsewhere|all|at", "held", "difference", "level"): r(0.05, 0.03),
    ("map|right - left|moving", "held", "lights on minus off", "side"): r(-0.03, 0.02),
}


class MadeUp(dict):
    """Every number a section may ask for; a missing one is ``default``."""

    def __init__(self, known, default):
        super().__init__(known)
        self.default = default

    def __missing__(self, key):
        return copy.deepcopy(self.default)


@pytest.fixture
def J() -> dict:
    tests = {
        f"{where}|{variant}|{s}|{measure}|cells|{comparison}": copy.deepcopy(v)
        for (where, variant, measure, comparison), v in FOUND.items()
        for s in SIGNALS
    }
    peek = "arm of a peek|peeks|at|{}|{}|same arms|{}|{}"
    tests[peek.format("held", "events", "cells", "level")] = r(0.08, 0.07, 0.04)
    tests[peek.format("held", "events", "cells", "above other")] = NONE
    tests[peek.format("image", "dff", "cells", "level")] = r(0.11, 0.06)
    tests[peek.format("held", "dff", "soma", "level")] = r(0.12, 0.08, 0.011)
    where = "arm of a peek|peeks, arm not taken|at|held|dff|same arms|cells|above other"
    tests[where] = r(0.15, 0.1)
    tests[TYPE] = r(-0.11, 0.05, 0.001, a=0.10, b=0.21, q=0.08)
    tests["arm, 60 trials|all|after|held|dff|share|cells|type"] = r(
        -0.01, 0.02, 0.17, a=0.07, b=0.08, q=0.7
    )
    return {
        "n": dict(recordings=23, mice=15, rois=2001, soma=393, dendrite=616,
                  rejected_cell_like=992),
        "passes": dict(penk=150.0, nonpenk=277.0),
        "trials": MadeUp({}, dict(one=1000, two=600, recordings=20, mice=14)),
        "tests": MadeUp(tests, NONE),
    }  # fmt: skip


def test_section_is_whole(J):
    out = page_section.section(J)
    html = out["html"]
    assert html.startswith('<section id="junctions"><h2>') and html.rstrip().endswith("</section>")
    for tag in ("div", "table", "p", "h3", "details", "b"):
        assert len(re.findall(f"<{tag}[ >]", html)) == html.count(f"</{tag}>"), tag
    assert "nan" not in re.sub(r"<[^>]+>", "", html).lower()
    assert {"id", "nav", "html", "findings", "support", "limits", "celltype"} == set(out)
    assert all(len(f) == 4 and f[3] == "junctions" for f in out["findings"])


def test_text_states_the_numbers(J):
    text = re.sub(r"<[^>]+>", "", page_section.section(J)["html"])
    assert (
        "0.17 of the variance between trials in dF/F0 (0.09 to 0.25; p = 0.001; 12 of 13" in text
    )
    assert "After the junction 13 % of ROIs differ" in text
    assert "(21 against 10 %, p = 0.001)" in text and "median 277 against 150" in text
    assert "Of 2 measures 1 differ" in text
    assert "10.1038/nn.4058" in text


def test_shares_above_the_control_are_bold(J):
    html = page_section.section(J)["html"]
    assert html.count("<b>13 / 4 %</b>") == 4 and "<td class=n>0 / 0 %</td>" in html


def key(where, measure, comparison="level", signal="dff", variant="held", group="cells"):
    return f"{where}|{variant}|{signal}|{measure}|{group}|{comparison}"


@pytest.mark.parametrize(
    "where, value, claim",
    [
        (key("arm of a peek|peeks|at", "same arms"), NONE, "in a peek resembles"),
        (key("arm of a peek|peeks|at", "same arms", "above other", "spikes"), NONE, "in a peek"),
        (key("arm of a peek|peeks|at", "same arms", signal="events"), NONE, "calcium events"),
        (key("arm of a peek|peeks|at", "same arms", "above other", "events"), r(0.2, 0.1),
         "not above the control"),
        (key("arm of a peek|peeks|at", "same arms", group="soma"), NONE, "in cell bodies"),
        (key("arm of a peek|peeks|at", "same arms", group="dendrite"), r(0.2, 0.1), "dendrites"),
        (key("arm of a peek|peeks, arm not taken|at", "same arms"), NONE, "not taken"),
        (key("arm of a peek|peeks, arm not taken|at", "same arms", "above other", "deconv"),
         r(0.2, 0.1), "not taken"),
        (key("arm of a peek|peeks|after", "same arms", "above other"), r(0.2, 0.1), "is back"),
        (key("arm of a peek|light - dark|at", "same arms", "light"), r(0.2, 0.1), "darkness"),
        (key("peek|all|at", "difference"), r(0.2, 0.1), "mean activity"),
        (key("way it came|all|at", "share", "above other"), r(0.2, 0.1), "had come"),
        (key("arm|all|after", "share", "above other"), NONE, "after a junction"),
        (key("arm|all|before", "share", "above other"), r(0.2, 0.1), "before a junction"),
        (key("light, elsewhere|all|at", "difference"), NONE, "higher with the lights on"),
        (key("light, right side|all|at", "difference", "side"), r(0.2, 0.1), "side junction"),
        (key("map|right - left|moving", "lights on minus off", "side", variant="late"),
         r(-0.2, 0.1), "first 20 s"),
        (key("arm, 60 trials|all|after", "share", "type"), r(0.2, 0.1, a=0.3, b=0.1), "equal"),
        (TYPE, r(-0.11, 0.05, a=0.10, b=0.21, q=0.01), "after correction"),
        (key("arm of a peek|peeks|at", "same arms", variant="image"), NONE, "movement of the"),
        (key("arm of a peek|peeks|at", "same arms", signal="spikes", variant="image"),
         r(0.2, 0.1), "dF/F0 only"),
        (key("arm|all|after", "repeat", variant="image"), NONE, "arm taken shows"),
    ],
)  # fmt: skip
def test_stops_when_a_statement_no_longer_holds(J, where, value, claim):
    J["tests"][where] = value
    with pytest.raises(SystemExit, match=claim):
        page_section.section(J)


def test_stops_without_more_passes_in_penk_negative_mice(J):
    J["passes"]["penk"] = 300.0
    with pytest.raises(SystemExit, match="more passes"):
        page_section.section(J)


def test_small_formatters():
    assert page_section.num(-0.5, 1) == "−0.5" and page_section.num(None) == "–"
    assert page_section.between([dict(est=0.2), dict(est=0.1)]) == "10 to 20 %"
    assert page_section.between([dict(est=0.101), dict(est=0.1)]) == "10 %"
    assert page_section.crosses(NONE) and not page_section.crosses(r(0.2, 0.1))
    assert page_section.html_table(["a", "b"], [[1, 2]]).count("class=n") == 2
