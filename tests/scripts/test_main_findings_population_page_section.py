"""Tests of scripts/main_findings/population/page_section.py on a small made-up dict."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

# loaded by path under its own name: other analyses have a file of the same name
_path = Path(__file__).resolve().parents[2] / "scripts/main_findings/population/page_section.py"
_spec = importlib.util.spec_from_file_location("population_page_section", _path)
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)

MINUS = "Penk+ minus Penk-negative CamKII+"


def result(section, measure, signal="", contrast="", group="soma", **values):
    row = dict(section=section, measure=measure, group=group)
    if signal:
        row["signal"] = signal
    if contrast:
        row["contrast"] = contrast
    base = dict(est=0.05, lo=0.03, hi=0.07, p=0.001, recordings=19.0, mice=13, mice_positive=13)
    return {**row, **base, **values}


def made_up() -> dict:
    """A dict shaped like data/population.json, with values that support the text."""
    none = dict(est=-0.002, lo=-0.03, hi=0.02, p=0.6, mice_positive=6)
    below = dict(est=-0.012, lo=-0.024, hi=-0.003, p=0.007, mice_positive=2)
    rows = []
    for s in ("total", "residual"):
        for g in ("soma", "control"):
            rows += [
                result("correlation", "median over pairs", s, group=g),
                result(
                    "correlation", "median over pairs of shifted series", s, group=g, est=-0.001
                ),
                result(
                    "correlation", "median over pairs minus that of shifted series", s, group=g
                ),
            ]
        rows += [
            result(
                "correlation", "cell bodies minus control ROIs at the same distances", s, **below
            ),
            result("distance", "rank correlation of r with distance", s, **none),
            result("dimension", "participation ratio of 9 cells", s, est=8.0, lo=7.3, hi=8.5),
            result("dimension", "participation ratio of 9 cells, shifted", s, est=8.9),
            result(
                "dimension",
                "participation ratio minus shifted",
                s,
                est=-0.9,
                lo=-1.6,
                hi=-0.4,
                mice=12,
                mice_positive=0,
            ),
            result("dimension", "eigenvalues above those of shifted cells", s, est=2.3),
            result("dimension", "the same through 1 dimension for shifted cells", s, est=-0.002),
            result(
                "dimension",
                "dimensions at which the held-out prediction stops improving",
                s,
                est=3.1,
            ),
            result("dimension", "the same for shifted cells", s, est=0.3),
            result(
                "cell types, over cells",
                f"median r of a cell with the others, {s}",
                "",
                MINUS,
                **none,
                p_shuffle=0.66,
                p_mouse=0.4,
                penk=0.055,
                nonpenk=0.048,
                cells="271 and 121",
                mice="11 and 4",
            ),
            result(
                "conditions, tether periods marked",
                "median r minus shifted",
                s,
                "light minus dark",
                **below,
                recordings=13.0,
            ),
        ]
        rows += [
            result(
                "dimension",
                f"held-out share of variance predicted through {k} dimensions",
                s,
                est=0.05 + 0.005 * k,
                median=0.03,
            )
            for k in range(1, 6)
        ]
        for measure in ("median r minus shifted", "participation ratio minus shifted"):
            rows += [
                result("conditions", measure, s, "light minus dark", **below),
                result(
                    "conditions",
                    measure,
                    s,
                    "moving minus still",
                    **none,
                    recordings=16.0,
                    mice=10,
                ),
                *[
                    result("conditions, levels", measure, s, c)
                    for c in ("dark", "light", "still", "moving")
                ],
            ]
    for measure in ("share of event bins minus shifted", "population events per minute"):
        rows += [
            result("conditions", measure, "", "light minus dark", **none),
            result("conditions", measure, "", "moving minus still", **none),
            *[
                result("conditions, levels", measure, "", c)
                for c in ("dark", "light", "still", "moving")
            ],
        ]
    rows += [
        result(
            "correlation", "median over pairs, total minus residual", est=0.017, lo=0.007, hi=0.026
        ),
        result(
            "correlation",
            "median over pairs, ranks of rate minus prediction (not used)",
            "residual",
            est=0.1,
        ),
        result("events", "population events per minute", est=0.41, lo=0.32, hi=0.49),
        result("events", "population events per minute, shifted", est=0.19, lo=0.15, hi=0.23),
        result(
            "events", "share of bins that are events minus shifted", est=0.0037, lo=0.002, hi=0.005
        ),
        result("events", "active cells of 9 in a population event", est=3.1),
        result("events", "threshold (active cells of 9)", est=1.99),
        dict(
            section="cell types, one value per mouse",
            measure="participation ratio of a set, total",
            group="soma",
            contrast=MINUS,
            est=0.44,
            p_mouse=0.37,
            penk=8.1,
            nonpenk=7.7,
            mice="8 and 4",
        ),
    ]
    edges = [15.0, 30.0, 160.0]
    distance = [
        dict(
            group=g,
            signal=s,
            under_30_px=under,
            um_from=lo,
            r_mean=0.055,
            pairs=100,
            **({} if under else {"um_to": hi, "null_mean": 0.054}),
        )
        for g in ("soma", "control")
        for s in ("total", "residual")
        for under, lo, hi in ((True, 0.0, None), (False, 15.0, 30.0), (False, 30.0, 160.0))
    ]
    return dict(
        n=dict(
            set_size=9,
            recordings_used=19,
            mice_used=13,
            mice_used_penk=9,
            mice_used_nonpenk=4,
            min_pairs=10,
            cells_used=384,
            pairs_used=3584,
            control_rois=1167,
            zero_share=0.25,
            max_pair_um=108.0,
            recordings_sets=17,
            mice_sets=12,
            mice_sets_penk=8,
            mice_sets_nonpenk=4,
            recordings_tether_marked=13,
            distance_edges_um=edges,
        ),
        extra=dict(
            event_share=0.0069,
            event_share_shifted=0.0032,
            most_active_cells=2,
            min_shift_all=[33, 60],
            min_shift_condition=[10, 54],
            near_pairs=[
                dict(px_from=0, px_to=15, pairs=72, median_total=0.091),
                dict(px_from=15, px_to=30, pairs=314, median_total=0.037),
            ],
        ),
        results=rows,
        distance=dict(mean=distance),
        event_counts=dict(
            mean=[
                dict(active_cells=k, share_of_bins=0.7 / (k + 1), share_shifted=0.6 / (k + 1))
                for k in range(10)
            ]
        ),
    )


def change(
    J: dict, measure: str, signal: str = "", contrast: str = "", section: str = "", **values
):
    """A copy of ``J`` with the values of the matching results replaced."""
    J = copy.deepcopy(J)
    hit = [
        r
        for r in J["results"]
        if r["measure"] == measure
        and r.get("signal", "") == signal
        and r.get("contrast", "") == contrast
        and r.get("group") == "soma"
        and (not section or r["section"] == section)
    ]
    assert hit
    for r in hit:
        r.update(values)
    return J


def test_section_is_built_from_the_dict_alone():
    J = made_up()
    before = copy.deepcopy(J)
    out = ps.section(J)
    assert before == J  # nothing is changed in place
    assert set(out) == {"id", "nav", "html", "findings", "support", "limits", "celltype"}
    assert out["id"] == "population" and len(out["nav"].split()) <= 3
    html = out["html"]
    assert html.startswith('<section id="population"><h2>') and html.rstrip().endswith(
        "</section>"
    )
    assert "3,584 pairs" in html and "19 recordings of 13 mice" in html
    assert "0.050 (95 % interval 0.030 to 0.070)" in html
    assert "0.012 below after the model (−0.024 to −0.003, p = 0.007)" in html
    assert "above them in 2 of 13 mice" in html
    assert "seen in 11 of 13 mice" in html  # lower with the lights on
    assert "<script" not in html and "<svg" not in html
    assert html.count("<table>") == 6 and html.count("<table>") == html.count("</table>")
    # the count table stops at the largest number of active cells that occurred
    assert "<td>2</td>" in html and "<td>3</td>" not in html
    assert all(len(f) == 4 and f[3] == "population" for f in out["findings"])
    assert {f[2] for f in out["findings"]} <= {
        "holds",
        "maybe",
        "none",
        "field",
        "expl",
        "weak",
        "mice",
    }
    titles = [f[0] for f in out["findings"]]
    assert "no more than control ROIs" in titles[0]  # a title states the result
    assert "less correlated with the lights on" in titles[1]
    assert out["support"][0][0] == "model"
    assert all(item.startswith("<li>") and item.endswith("</li>") for item in out["limits"])
    label, values, _ = out["celltype"][0]
    assert values == dict(
        penk=0.055, nonpenk=0.048, kind="mean", p_cell=0.6, p_shuffle=0.66, p_mouse=0.4
    )


def test_counts_may_be_held_as_text_or_floats():
    data = made_up()
    for r in data["results"]:
        if isinstance(r["mice"], int):
            r["mice"], r["mice_positive"] = str(r["mice"]), float(r["mice_positive"])
    assert ps.section(data)["html"] == ps.section(made_up())["html"]


def test_numbers_use_a_true_minus_and_no_negative_zero():
    assert ps.num(-0.0123) == "−0.012"
    assert ps.num(-0.0001) == "0.000"
    assert ps.num(None) == "–"


@pytest.mark.parametrize(
    ("kwargs", "says"),
    [
        (
            dict(
                measure="cell bodies minus control ROIs at the same distances",
                signal="total",
                est=0.02,
            ),
            "control ROIs",
        ),
        (
            dict(
                measure="median r minus shifted",
                signal="residual",
                contrast="light minus dark",
                section="conditions",
                hi=0.004,
            ),
            "lower with the lights on",
        ),
        (
            dict(
                measure="median r minus shifted",
                signal="total",
                contrast="moving minus still",
                lo=0.001,
            ),
            "still and moving",
        ),
        (
            dict(measure="rank correlation of r with distance", signal="total", hi=-0.01),
            "distance",
        ),
        (
            dict(
                measure="participation ratio minus shifted",
                signal="total",
                hi=0.1,
                section="dimension",
            ),
            "participation ratio",
        ),
        (
            dict(measure="participation ratio of a set, total", contrast=MINUS, p_mouse=0.01),
            "cell types",
        ),
        (
            dict(measure="median r of a cell with the others, total", contrast=MINUS, lo=0.001),
            "cell types",
        ),
    ],
)
def test_a_conclusion_the_numbers_no_longer_support_stops_the_build(kwargs, says):
    with pytest.raises(SystemExit, match=says):
        ps.section(change(made_up(), **kwargs))


def test_a_missing_result_stops_the_build():
    J = made_up()
    J["results"] = [
        r for r in J["results"] if r["measure"] != "population events per minute, shifted"
    ]
    with pytest.raises(SystemExit, match="one is expected"):
        ps.section(J)
