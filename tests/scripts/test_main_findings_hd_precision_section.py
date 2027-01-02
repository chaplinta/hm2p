"""Tests of scripts/main_findings/hd_precision/page_section.py on a small made-up dict."""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path

import pytest

# loaded by path under its own name: other analyses have a file of the same name
_path = Path(__file__).resolve().parents[2] / "scripts/main_findings/hd_precision/page_section.py"
_spec = importlib.util.spec_from_file_location("hd_precision_page_section", _path)
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)

BIN = dict(
    offset_mean_deg=-1.2,
    offset_sd_deg=11.0,
    gross45=0.004,
    gross90=0.0003,
    low_any=0.012,
    low_nose_tip=0.01,
    hd_missing=0.001,
)


def fake() -> dict:
    """A dict with the structure of data/hd_precision.json and made-up values."""
    stat = dict(median=1.0, q25=0.5, q75=1.5, min=0.5, max=2.0, n_recordings=2)
    names = {k for _, k, _ in ps.TERMS} | {
        "episode_median_s",
        "decode_floor_deg",
        "offset_heading_h2_peak_deg",
        *(f"mvl_factor_{s}" for s in ("tracking", "tracking_each", "spikes", "dff")),
        *(f"mvl_factor_{s}_ahv" for s in ("spikes", "dff")),
        *(f"turn_{s}_{q}_deg" for s in ("spikes", "dff") for q in ("median", "p90")),
    }
    measures = {k: dict(stat) for k in names}
    measures["offset_heading_h2_peak_deg"] |= dict(min=140.0, max=160.0)
    estimate = dict(
        distance_px=28.0,
        median_deg=4.0,
        circ_sd_deg=8.0,
        above45=0.0,
        derived_from_median_deg=6.0,
        derived_from_rms_deg=7.0,
        light_median_deg=5.0,
        dark_median_deg=4.0,
        light_minus_dark_p=0.2,
        mvl_factor=0.99,
    )

    def unit(k):
        share = k.startswith(("gross", "low", "hd_missing", "travel"))
        return "factor" if k.startswith("mvl") else "share of frames" if share else "deg"

    light_dark = [
        dict(measure=k, state=s, unit=unit(k), n_recordings=2, n_mice=2)
        | dict(light_median=1.0, dark_median=1.0, diff_mean=-0.04, lo=-0.2, hi=0.1, p=0.5)
        | dict(mice_higher_light=1, mice_higher_dark=1)
        for _, k, s in ps.LIGHT_ROWS
    ]
    for r in light_dark:
        if r["measure"] == "travel_opposite":
            r |= dict(diff_mean=-0.01, lo=-0.02, hi=-0.001, p=0.04)
    return dict(
        n=dict(recordings=2, mice=2, tether_not_marked=1),
        measures=measures,
        labels=dict(n_frames=20, n_recordings=2, n_light=8, n_dark=12)
        | dict(ears=dict(estimate), nose_head=dict(estimate))
        | {k: dict(median_px=2.5, rms_px=3.5) for k, _ in ps.KEYPOINTS},
        light_dark=light_dark,
        after_switch=[
            dict(measure=f"low_{k}", switch_to=to, first_s_median=0.01, rest_median=0.02)
            | dict(diff_mean=-0.01, lo=-0.02, hi=0.001, p=0.1)
            for k in ("any", *(k for k, _ in ps.KEYPOINTS))
            for to in ("dark", "light")
        ],
        recordings=[
            dict(exp_id="20220101_10_00_00_1", animal="1", celltype="penk", minutes=30.0)
            | {k: 0.5 for _, k, _ in ps.PER_RECORDING[1:]}
            | dict(travel_opposite=None)
        ],
        by_heading=dict(heading_deg=[5.0, 15.0], median=[1.0, None]),
        by_square=[dict(bin="0", cell=[0, 4]) | BIN],
        by_speed=[dict(bin=">20") | BIN],
        by_state=[dict(bin="still") | BIN],
        derived=dict(
            n_light_dark_tests=75,
            n_light_dark_below_005=1,
            gross90_fused_not_reported=0.7,
            loss_tracking=[0.01, 0.02],
            loss_spikes=0.04,
            loss_dff=0.1,
            mice_time_costs_more=dict(spikes=2, dff=2),
            label_two_errors_sd_deg=10.0,
            agree_robust_sd_deg=11.0,
        ),
    )


def test_section_has_the_parts_the_page_needs():
    s = ps.section(fake())
    assert s["id"] == "hd-precision" and len(s["nav"].split()) <= 3
    assert s["html"].startswith('<section id="hd-precision"><h2>Exploratory')
    assert s["html"].rstrip().endswith("</section>")
    assert "<script" not in s["html"] and "<svg" not in s["html"]
    assert s["findings"] == [] and s["celltype"] == []
    assert {sec for sec, _ in s["support"]} == {"tuning", "decoding"}
    assert all(li.startswith("<li>") and li.endswith("</li>") for li in s["limits"])


def test_numbers_are_taken_from_the_data_and_formatted_as_on_the_page():
    j = fake()
    j["labels"]["ears"]["median_deg"] = 6.5
    html = ps.section(j)["html"]
    assert "the ear vector lies 6.5° from" in html
    assert "scatter while still −0.04° (95 % interval −0.20 to 0.10°)" in html
    assert "<td>head speed above 20 cm/s</td>" in html  # no bare ">" in the text
    assert '<td class="n">–</td>' in html  # a recording without a value
    assert not re.search(r"[ (>]-\d", html)  # every minus sign is a proper one


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda j: j["light_dark"][2].update(lo=0.1, hi=0.5), "agree_sd"),
        (lambda j: j["derived"]["mice_time_costs_more"].update(dff=1), "in all mice"),
        (lambda j: j["derived"].update(n_light_dark_below_005=2), "one comparison"),
        (lambda j: j["derived"].update(loss_spikes=0.015), "costs more"),
        (lambda j: j["labels"]["ears"].update(dark_median_deg=9.0), "not larger in darkness"),
    ],
)
def test_a_sentence_the_data_no_longer_support_stops_the_build(change, message):
    j = copy.deepcopy(fake())
    change(j)
    with pytest.raises(SystemExit, match="Head-direction precision: .*" + message):
        ps.section(j)
