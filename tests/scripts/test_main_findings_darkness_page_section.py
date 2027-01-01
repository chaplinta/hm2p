"""Tests of scripts/main_findings/darkness/page_section.py on a made-up set of numbers."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

# loaded by path under its own name: other analyses have a file of the same name
_path = Path(__file__).resolve().parents[2] / "scripts/main_findings/darkness/page_section.py"
_spec = importlib.util.spec_from_file_location("darkness_page_section", _path)
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)

UNITS = {
    "frac_still": "share of time",
    "frac_spot": "share of time",
    "frac_travel": "share of time",
    "speed_moving": "cm/s",
    "ahv_moving": "deg/s",
    "midline_moving": "maze squares",
    "headbody_moving": "circular variance",
    "moves_per_min": "per min",
    "peeks_per_min": "per min",
    "dead_end_per_min": "per min",
    "choice_entropy": "bits",
    "peeks_per_moving_min": "per min of movement",
    "midline_spot": "maze squares",
}
DIFFERS = {
    "frac_still": (-0.05, -0.1, -0.01),
    "frac_travel": (0.05, 0.01, 0.1),
    "peeks_per_min": (0.6, 0.3, 0.9),
    "peeks_per_moving_min": (0.5, 0.1, 1.0),
    "midline_moving": (0.009, 0.001, 0.017),
}


def result(est, lo, hi):
    return {"est": est, "lo": lo, "hi": hi, "p": 0.02, "n_recordings": 25, "n_mice": 15,
            "mice_above": 3 if est < 0 else 12, "mice_below": 12 if est < 0 else 3}  # fmt: skip


def bins(n, value):
    return [{"est": value + 0.001 * i, "lo": value - 0.01, "hi": value + 0.01} for i in range(n)]


def made_up() -> dict:
    measures = {}
    for m, unit in UNITS.items():
        est, lo, hi = DIFFERS.get(m, (0.1, -0.2, 0.4))
        measures[m] = {
            **result(est, lo, hi),
            "label": m.replace("_", " "),
            "unit": unit,
            "light_mean": 0.4,
            "dark_mean": 0.3,
            "penk": est,
            "nonpenk": est / 2,
            "celltype_p": 0.5,
            "est_tether_known": None if m == "midline_spot" else est,
        }
    three = {"early_on": result(0.1, -0.1, 0.3), "early_off": result(0.0, -0.1, 0.1),
             "late": result(0.0, -0.1, 0.1)}  # fmt: skip
    contrasts = {m: copy.deepcopy(three) for m in ("frac_spot",)}
    contrasts["frac_still"] = {**copy.deepcopy(three), "early_on": result(-0.09, -0.13, -0.05)}
    contrasts["frac_travel"] = {**copy.deepcopy(three), "early_on": result(0.05, 0.02, 0.09)}
    contrasts["midline_moving"] = {**copy.deepcopy(three), "early_on": result(0.008, 0.001, 0.015)}
    course = {
        m: {k: {"light": bins(n, 0.3), "dark": bins(n, 0.3)} for k, n in (("s10", 6), ("s1", 10))}
        for m in (
            "frac_still",
            "frac_spot",
            "frac_travel",
            "midline_moving",
            "speed_moving",
            "ahv_moving",
        )  # fmt: skip
    }
    course["frac_still"]["s10"]["dark"] = bins(6, 0.41)
    course["frac_spot"]["s1"]["light"][:2] = bins(2, 0.5)
    events = {
        e: {"per_min": {"light": bins(6, 2.0), "dark": bins(6, 1.4), **copy.deepcopy(three)}}
        for e in ("moves", "peeks", "dead_end")
    }
    events["peeks"]["per_min"]["early_on"] = result(1.0, 0.4, 1.6)
    events["choice_entropy"] = {"passes": copy.deepcopy(three)}
    other = {"hd_still_sd_fused": result(-0.04, -0.2, 0.1)}
    tracking = {
        m: {
            "diff": result(0.2, -0.1, 0.5),
            "floor_diff": result(0.0, -0.1, 0.1),
            "diff_from_tracking": result(0.003, -0.001, 0.007),
            "floor_light": 0.51,
            "floor_dark": 0.48,
            "other": copy.deepcopy(other),
        }  # fmt: skip
        for m in ps.TRACKED
    }
    first = {
        m: {**result(est, lo, hi), "first_mean": 0.08, "dark_mean": 0.4, "light_mean": 0.36}
        for m, (est, lo, hi) in (
            ("frac_still", (-0.33, -0.42, -0.23)),
            ("moves_per_min", (24.5, 19.3, 29.9)),
        )  # fmt: skip
    }
    return {
        "n_recordings": 25, "n_mice": 15, "n_penk": 11, "n_nonpenk": 4, "n_tether_unknown": 10,
        "n_outside_analysis": 2, "n_measures": len(measures), "n_primary": 11,
        "primary": [m for m in measures if m not in ("peeks_per_moving_min", "midline_spot")],
        "periods": {"total": 754}, "measures": measures, "contrasts": contrasts,
        "timecourse": course, "events": events, "tracking": tracking,
        "tracking_after_switch": {"low_any": {"light": {"diff_mean": -0.004, "lo": -0.011,
                                                        "hi": 0.003}}},
        "first_minute": first,
        "derived": {"midline_mm": {"est": 0.64, "lo": 0.1, "hi": 1.21},
                    "moving_share": {"light": 0.641, "dark": 0.585},
                    "early_off": {"n": 24, "excluding_zero": 0}, "celltype_p_min": 0.28,
                    "first_s": 60.0},
    }  # fmt: skip


def test_section_has_every_part_and_takes_its_numbers_from_the_data():
    out = ps.section(made_up())
    assert set(out) == {"id", "nav", "html", "findings", "support", "limits", "celltype"}
    assert out["id"] == "darkness" and len(out["nav"].split()) <= 3
    html = out["html"]
    assert html.startswith('<section id="darkness"><h2>') and html.endswith("</section>")
    assert "first look" in html and "<script" not in html and "<svg" not in html
    # time still: 40.0 % against 30.0 %, 5 points less with the lights on, 12 of 15 mice
    assert "(−5.0 points, 95 % interval −10.0 to −1.0; 12 of 15 mice)" in html
    assert "0.6 mm further from the midline (0.1 to 1.2 mm" in html
    assert "none has an interval that excludes zero" in html and "of the 24 comparisons" in html
    assert html.count("<table>") == 7
    ((title, text, firm, where),) = out["findings"]
    assert firm == "expl" and where == "darkness" and "5.0 points less" in text
    assert {s for s, _ in out["support"]} == {"behaviour", "activity", "tuning", "model",
                                               "decoding"}  # fmt: skip
    assert all(li.startswith("<li>") and li.endswith("</li>") for li in out["limits"])
    label, row, how = out["celltype"][0]
    assert row["penk"] == -0.05 and row["nonpenk"] == -0.025 and row["p_mouse"] == 0.5
    assert row["p_cell"] is None and row["kind"] == "share"


def change(path, value):
    def apply(J):
        node = J
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return apply


@pytest.mark.parametrize(
    "mutation",
    [
        change(("measures", "frac_still", "hi"), 0.01),  # still: interval now includes zero
        change(("measures", "speed_moving", "lo"), 0.05),  # speed now differs
        change(("contrasts", "frac_still", "late", "hi"), -0.01),  # a lasting difference
        change(("derived", "early_off", "excluding_zero"), 1),  # something changes at lights-off
        change(("derived", "celltype_p_min"), 0.01),
        change(("measures", "peeks_per_min", "nonpenk"), -0.1),  # the groups go opposite ways
        change(("tracking", "ahv_moving", "diff_from_tracking", "hi"), 0.2),  # tracking matters
        change(("first_minute", "frac_still", "hi"), 0.1),
    ],
)
def test_section_stops_when_a_conclusion_no_longer_holds(mutation):
    J = made_up()
    mutation(J)
    with pytest.raises(SystemExit, match="^Darkness: .* no longer holds: revise it.$"):
        ps.section(J)


def test_num_sign_and_missing():
    assert ps.num(-0.052, 1, 100) == "−5.2" and ps.num(0.052, 1, 100, sign=True) == "+5.2"
    assert ps.num(-0.0001, 2, sign=True) == "0.00" and ps.num(None) == "–"
    assert ps.p_text(0.0004) == "&lt; 0.001" and ps.p_text(0.029) == "0.029"
    assert ps.p_text(0.5) == "0.50" and ps.p_text(None) == "–"
