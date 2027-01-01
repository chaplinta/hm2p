"""Tests of scripts/main_findings/timescales/page_section.py on a made-up data file."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

# loaded by path under its own name: other analyses have a file of the same name
_path = Path(__file__).resolve().parents[2] / "scripts/main_findings/timescales/page_section.py"
_spec = importlib.util.spec_from_file_location("timescales_page_section", _path)
page_section = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(page_section)


def r(est, lo=None, hi=None, **more):
    """A result: estimate, interval (20 % either side unless given) and anything else."""
    return dict(
        est=est, lo=0.8 * est if lo is None else lo, hi=1.2 * est if hi is None else hi, **more
    )


def made_up() -> dict:
    results = {
        "tau_cells_20": r(2.0, r2=0.98),
        "tau_cells": r(2.5, r2=0.95),
        "tau_cells_20_from_1s": r(1.5),
        "tau_cells_20_from_2s": r(2.4),
        "tau_cells_20_from_3s": r(3.0),
        "tau_onsets_20": r(3.0, 2.0, 4.5, r2=0.7),
        "tau_onsets": r(3.4, 2.1, 5.5, r2=0.5),
        "tau_onsets_20_from_1s": r(3.3),
        "tau_onsets_20_from_2s": r(2.9),
        "tau_onsets_20_from_3s": r(2.5),
        "tau_heading_20": r(2.3, r2=0.98),
        "tau_heading": r(4.5, r2=0.9),
        "tau_speed": r(20.0, min=4.0, max=216.0, r2=0.8),
        "tau_cells_over_speed": r(0.23, 0.09, 0.37, p=0.001, n_recordings=10),
        "tau_cells_over_heading": r(0.85, 0.58, 1.27, p=0.25, n_recordings=11),
        "tau_light_over_dark_20": r(
            0.73, 0.5, 1.09, p=0.13, tau_a=1.5, tau_b=2.1, mice_above=3, mice_with_both=14
        ),
        "tau_still_over_moving_10": r(
            1.6,
            0.7,
            3.7,
            p=0.24,
            tau_a=1.8,
            tau_b=1.1,
            mice_above=6,
            mice_with_both=10,
            n_cells=249,
            n_recordings=15,
        ),
        "celltype_tau_20": r(
            1.0,
            0.5,
            1.6,
            p=0.98,
            p_shuffle=0.99,
            p_mouse=0.71,
            tau_nonpenk=1.74,
            tau_penk=1.73,
            n_mice_nonpenk=4,
            n_mice_penk=11,
        ),
        "celltype_tau": r(0.74, 0.38, 1.39, p=0.32),
        "area_still_minus_moving": r(
            0.15, 0.03, 0.24, p=0.024, mean_a=0.32, mean_b=0.17, mice_above=8, n_mice=10
        ),
        "area_light_minus_dark": r(-0.03, -0.07, 0.03, p=0.32),
        "celltype_area": r(
            -0.12,
            -0.22,
            -0.01,
            p=0.032,
            p_shuffle=0.057,
            p_mouse=0.11,
            mean_nonpenk=0.18,
            mean_penk=0.30,
        ),
        "single_cells_enough_events": dict(est=0.0, n_with=0, median_events=48.0, max_events=334),
        "single_cells_halves_all": dict(est=0.09, p=0.15, n_cells=243),
        "r_speed_0.5s": r(0.45),
        "model_variance_explained": r(0.029),
        "share_of_area_shared": r(0.34, 0.22, 0.42, p=0.001, mice_above=15, n_mice=15),
        "tau_residual_over_observed_20": r(1.04, 0.95, 1.14, p=0.34, tau_a=1.8, tau_b=1.7),
    }
    for kind, at_lags in (
        (
            "total",
            ((0.166, 0.075, 0.061, 0.033), (0.12, 0.04, 0.018, 0.012), (0.12, 0.03, 0.015, 0.013)),
        ),
        (
            "residual",
            (
                (0.096, 0.034, 0.015, 0.002),
                (0.1, 0.014, 0.006, 0.011),
                (0.12, 0.04, 0.026, -0.002),
            ),
        ),
    ):
        for k, values in enumerate(at_lags, start=1):
            results[f"tau_population_{kind}_{k}_20"] = r(
                1.9, 1.0, 4.5, variance_share=0.14 / k, n_recordings=20, n_mice=14
            )
            for at, v in zip(("1.5", "5", "10", "60"), values, strict=True):
                results[f"r_population_{kind}_{k}_{at}s"] = r(v, v - 0.02, v + 0.03)
    results["tau_population_over_cells_20"] = r(1.17, 0.69, 2.41, p=0.6, tau_a=1.9, tau_b=1.7)
    results["area_population_minus_cells"] = r(
        0.45, 0.11, 0.86, p=0.001, mean_a=0.71, mean_b=0.26, mice_above=11, n_mice=14
    )
    for at, v in (("1.5", 0.18), ("3", 0.29), ("5", 0.37), ("10", 0.64), ("20", 0.54)):
        results[f"share_shared_{at}s"] = r(v)
    for key, values in (
        ("cells", (0.104, 0.043, 0.027, 0.013, 0.013, 0.007)),
        ("speed", (0.27, 0.24, 0.21, 0.20, 0.18, 0.12)),
        ("abs_ahv", (0.06, 0.07, 0.06, 0.05, 0.04, 0.03)),
        ("ahv", (-0.001, 0.006, -0.001, -0.001, 0.003, -0.0004)),
        ("heading", (0.62, 0.38, 0.23, 0.12, 0.08, 0.05)),
    ):
        for at, v in zip(page_section.AT, values, strict=True):
            results[f"r_{key}_{at}s"] = r(v, v - 0.004, v + 0.004)
    return dict(
        n_cells=393,
        n_mice=15,
        n_recordings=23,
        recordings_without_marked_tether=9,
        parts=dict(residual=True, population=True),
        lags=[1.5, 10.0],
        curves=dict(model_predicted=[0.39, 0.22]),
        limits=dict(
            first_lag_s=1.5,
            min_events_cell=400,
            min_events_pooled=1000,
            shortest_tau_s=1.0,
            longest_tau_lags_to_20_s=10.0,
            smoothing_sd_s=0.2,
        ),
        left_at_10s=dict(cells=0.125, speed=0.72, abs_ahv=0.73, heading=0.2),
        results=results,
        stays=dict(
            seconds=[5.0, 10.0],
            longer={k: [0.2, 0.084] for k in ("still", "on_the_spot", "travelling")},
            n=dict(still=3352, on_the_spot=3938, travelling=4151),
        ),
        mice=[
            dict(
                animal="1115465",
                celltype="penk",
                n_cells=72,
                n_events=4373,
                enough_events=True,
                tau_20_s=2.24,
            ),
            dict(
                animal="1117788",
                celltype="nonpenk",
                n_cells=23,
                n_events=886,
                enough_events=False,
                tau_20_s=1.0,
            ),
        ],
    ) | {
        "results": results
        | {
            f"stay_median_{k}": r(v)
            for k, v in (("still", 1.3), ("on_the_spot", 1.0), ("travelling", 3.0))
        }
    }


def test_section_takes_its_numbers_from_the_data():
    out = page_section.section(made_up())
    assert out["id"] == "timescales" and len(out["nav"].split()) <= 3
    html = out["html"]
    assert html.startswith('<section id="timescales"><h2>') or html.startswith(
        '<section id="timescales">\n<h2>'
    )
    assert html.rstrip().endswith("</section>") and "first look" in html
    assert "2.0 s (95 % interval 1.6 to 2.4 s)" in html  # time constant of the cell bodies
    assert "longer with the lights off in 11 of 14" in html
    assert "<td>1117788</td><td>Penk⁻CamKII+</td>" in html and "too few events" in html
    assert "−0.00" in html and "-0.00" not in html  # minus signs as on the page
    assert "18 % of the autocovariance at 1.5 s (95 % interval 14 to 22 %)" in html  # part B
    assert "0.061 at 10 s (95 % interval 0.041 to 0.091)" in html  # first population component
    assert "<td>what the model leaves</td><td>3</td>" in html
    assert "<script" not in html and "<svg" not in html
    assert [f[2:] for f in out["findings"]] == [("expl", "timescales")]
    assert all(li.startswith("<li>") and li.endswith("</li>") for li in out["limits"])
    label, values, how = out["celltype"][0]
    assert values == dict(
        penk=1.73, nonpenk=1.74, kind="mean", p_cell=0.98, p_shuffle=0.99, p_mouse=0.71
    )
    assert out["support"] == []


@pytest.mark.parametrize(
    ("key", "change", "says"),
    [
        ("tau_cells_over_heading", dict(lo=1.1, hi=1.5), "not different from heading"),
        ("tau_light_over_dark_20", dict(hi=0.9), "the lights"),
        ("celltype_tau_20", dict(lo=1.2), "the cell type"),
        ("tau_cells_20_from_3s", dict(est=1.0), "grows with the first lag"),
        ("tau_onsets_20_from_3s", dict(est=9.0), "event onsets"),
        ("single_cells_enough_events", dict(n_with=3), "enough events"),
        ("area_still_minus_moving", dict(lo=-0.1), "summed autocorrelation"),
        ("r_ahv_1.5s", dict(lo=0.01), "angular head velocity"),
        ("share_shared_1.5s", dict(est=0.7, hi=0.8), "minority of the autocorrelation"),
        ("tau_residual_over_observed_20", dict(lo=1.1), "what the model leaves"),
        ("area_population_minus_cells", dict(lo=-0.1), "first population component"),
        ("r_population_total_2_10s", dict(est=0.05), "second and third components"),
        ("r_population_residual_1_60s", dict(lo=0.01), "absent from the first component"),
    ],
)
def test_section_stops_when_a_sentence_no_longer_holds(key, change, says):
    data = copy.deepcopy(made_up())
    data["results"][key].update(change)
    with pytest.raises(SystemExit, match=says):
        page_section.section(data)


def test_section_stops_when_the_parts_in_the_data_are_not_those_of_the_text():
    data = made_up()
    data["parts"]["population"] = False
    with pytest.raises(SystemExit, match="population components"):
        page_section.section(data)
