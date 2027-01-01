"""Tests of scripts/main_findings/sampling/page_section.py on a small made-up dict."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

# loaded by path under its own name: other analyses have a file of the same name
_path = Path(__file__).resolve().parents[2] / "scripts/main_findings/sampling/page_section.py"
_spec = importlib.util.spec_from_file_location("sampling_page_section", _path)
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)

PAIRS = {
    "heading-square": 0.46,
    "heading-speed": 0.02,
    "heading-ahv": -0.0004,
    "heading-state": 0.006,
    "square-speed": 0.02,
    "square-ahv": 0.007,
    "square-state": 0.03,
    "speed-ahv": 0.08,
    "speed-state": 0.06,
    "ahv-state": 0.0,
}


def spread(median, lo, hi, n=6):
    return dict(median=median, min=lo, max=hi, n=n)


def condition(minutes, extra_state=0.0):
    """One condition; ``extra_state`` is added to the pairs with the movement state."""
    place = {
        k: dict(
            plugin=spread(v + 0.04, v, v + 0.08),
            shifts=spread(0.04, 0.02, 0.06),
            share=spread(v, v - 0.03, v + 0.03),
            bits=spread(bits, bits - 0.1, bits + 0.1),
        )
        for k, v, bits in (
            ("square", 0.09, 0.46),
            ("quarter", 0.161, 0.82),
            ("walls", 0.084, 0.43),
        )
    }
    return dict(
        minutes=spread(minutes, minutes - 8, minutes + 13),
        heading_entropy=spread(5.14, 5.09, 5.16),
        place=place,
        walls_of_square=spread(0.93, 0.79, 1.06),
        quadrants={
            "dead_end": dict(one=spread(0.72, 0.61, 0.86), two=spread(0.91, 0.83, 0.98)),
            "corridor": dict(one=spread(0.50, 0.39, 0.64), two=spread(0.81, 0.70, 0.87)),
            "t_junction": dict(one=spread(0.42, 0.35, 0.50), two=spread(0.70, 0.63, 0.74)),
        },
        dead_end=dict(
            into=spread(0.72, 0.61, 0.86),
            towards=spread(0.01, 0.0, 0.065),
            top_into=53,
            squares=54,
        ),
        counts=dict(squares_passes=spread(7, 2, 13)),
        mi={
            k: dict(
                corrected=spread(
                    v + (extra_state if k.endswith("state") else 0.0), v - 0.01, v + 0.3
                )
            )
            for k, v in PAIRS.items()
        },
    )


def light(measure, frames, on, off, lo, hi, p, dark_larger):
    return dict(
        measure=measure,
        frames=frames,
        light=on,
        dark=off,
        est=on - off,
        lo=lo,
        hi=hi,
        p=p,
        n_recordings=6.0,
        n_mice=5.0,
        mice_light_larger=5.0 - dark_larger,
        mice_dark_larger=float(dark_larger),
    )


def recording(exp_id, animal, celltype, minutes, squares):
    return dict(
        exp_id=exp_id,
        animal=animal,
        celltype=celltype,
        tether_marked=animal != "m2",
        minutes=minutes,
        squares_passes=float(squares),
        squares_passes_frames=float(squares + 6),
        entropy_left_quarter=0.84,
        estimable=squares >= 4,
    )


def made_up() -> dict:
    return dict(
        n_recordings=6,
        n_mice=5,
        n_mice_by_celltype=dict(penk=3, nonpenk=2),
        n_tether_unmarked=1,
        settings=dict(
            n_shifts=500,
            min_shift_s=60.0,
            edges=dict(speed=[2, 4, 6, 10], ahv=[-9, -4, -1, 1, 4, 9]),
        ),
        layout=dict(
            heading_bins=36,
            heading_bin_deg=10.0,
            heading_entropy_max=5.16993,
            squares=23,
            quarters=92,
            wall_configurations=9,
            dead_end=9,
            corridor=7,
            t_junction=7,
        ),
        criterion=dict(min_squares=4, min_quadrants=3, min_passes=5, min_left=0.5),
        simulation=dict(done=False),
        conditions=dict(moving=condition(17.0), all=condition(30.0, extra_state=0.4)),
        light_dark=[
            light("share_square", "all", 0.0905, 0.1002, -0.0199, 0.0006, 0.064, 3),
            light("share_quarter", "all", 0.157, 0.1635, -0.0165, 0.0044, 0.217, 3),
            light("share_walls", "all", 0.0873, 0.0951, -0.0187, 0.0026, 0.144, 3),
            light("squares_passes", "all", 3.87, 3.30, -0.45, 1.73, 0.289, 2),
            light("share_square", "moving", 0.0747, 0.0896, -0.0257, -0.0053, 0.0016, 4),
            light("share_quarter", "moving", 0.1227, 0.1359, -0.0254, -0.0029, 0.009, 4),
            light("share_walls", "moving", 0.0742, 0.0904, -0.026, -0.0068, 0.0006, 4),
            light("squares_passes", "moving", 3.78, 3.17, -0.28, 1.59, 0.194, 2),
        ],
        celltype=dict(
            penk=dict(share_square=spread(0.091, 0.069, 0.116, 3)),
            nonpenk=dict(share_square=spread(0.090, 0.086, 0.100, 2)),
        ),
        tether=dict(
            marked=dict(share_square=spread(0.091, 0.058, 0.116, 5)),
            unmarked=dict(share_square=spread(0.088, 0.068, 0.110, 1)),
        ),
        statement=dict(
            met=5,
            met_a=5,
            met_b=6,
            mice_with_a_recording_that_meets_it=4,
            entropy_left_quarter=spread(0.84, 0.81, 0.89),
            recordings=[
                recording("20210823_16_59_50_m1", "m1", "penk", 14.6, 7),
                recording("20210920_11_09_37_m2", "m2", "penk", 16.4, 5),
                recording("20210923_15_05_14_m2", "m2", "penk", 9.9, 4),
                recording("20220608_16_22_06_m3", "m3", "penk", 9.4, 2),
                recording("20220531_11_06_13_m4", "m4", "nonpenk", 25.0, 8),
                recording("20221115_13_27_42_m5", "m5", "nonpenk", 25.8, 11),
            ],
        ),
    )


def test_section_takes_its_numbers_from_the_json():
    out = ps.section(made_up())
    assert set(out) == {"id", "nav", "html", "findings", "support", "limits", "celltype"}
    assert out["id"] == "sampling" and len(out["nav"].split()) <= 3 and out["celltype"] == []
    html = out["html"]
    assert html.startswith('<section id="sampling"><h2>') and html.rstrip().endswith("</section>")
    assert "<script" not in html and "<svg" not in html
    assert "first look" in html and "were not simulated" in html
    assert "The maze square accounts for 9.0 % of it (6.0 to 12.0 % over recordings)" in html
    assert "a quarter of a square for 16.1 %" in html
    # light against dark is given as off minus on
    assert "a difference of 1.5 percentage points (95 % interval 0.5 to 2.6, p = 0.002" in html
    assert "larger in the dark in 4 of 5 mice" in html
    assert "the difference is 1.0 points (−0.1 to 2.0)" in html
    # a rounded zero has no sign and a negative value a true minus sign
    assert '<td>Heading and angular head velocity</td><td class="n">0.000</td>' in html
    assert '<td class="n">−0.6</td><td class="n">−1.6 to 0.3</td>' in html
    # the statement: one recording does not meet the criterion, and it is named
    assert "both hold in 5 of 6 recordings" in html
    assert "Not met: 2022-06-08 of mouse m3 (2 squares, 9.4 min moving)." in html
    assert html.count("<td>2022-06-08</td><td>m3</td><td>Penk+</td><td>yes</td>") == 1
    assert html.count("<td>Penk⁻CamKII+</td>") == 2
    ((title, text, firm, target),) = out["findings"]
    assert firm == "expl" and target == "sampling" and "9.0 %" in text and "72 %" in text
    assert [k for k, _ in out["support"]] == ["decoding", "tuning"]
    assert "0.82 bits" in out["support"][0][1] and "0.46 bits" in out["support"][0][1]
    assert all(li.startswith("<li>") and li.endswith("</li>") for li in out["limits"])


def flip_light(j):
    j["light_dark"][4]["hi"] = 0.001


def simulate(j):
    j["simulation"]["done"] = True


def fail_second_condition(j):
    j["statement"]["met_b"] = 5


def tie_speed_to_heading(j):
    j["conditions"]["moving"]["mi"]["heading-speed"]["corrected"]["median"] = 0.2


def unmet_with_much_movement(j):
    j["statement"]["recordings"][3]["minutes"] = 40.0


@pytest.mark.parametrize(
    "change",
    [flip_light, simulate, fail_second_condition, tie_speed_to_heading, unmet_with_much_movement],
)
def test_section_stops_when_a_conclusion_no_longer_holds(change):
    j = copy.deepcopy(made_up())
    change(j)
    with pytest.raises(SystemExit, match="Sampling: .* no longer holds"):
        ps.section(j)
