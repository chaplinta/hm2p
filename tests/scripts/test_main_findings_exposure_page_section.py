"""Tests of scripts/main_findings/exposure/page_section.py on a small made-up dict."""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path

import pytest

# loaded by path under its own name: other analyses have a file of the same name
_path = Path(__file__).resolve().parents[2] / "scripts/main_findings/exposure/page_section.py"
_spec = importlib.util.spec_from_file_location("exposure_page_section", _path)
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)

MEASURES = (
    "squares",
    "min_to_half",
    "min_to_90",
    "moves_per_min",
    "dead_entries_per_min",
    "return_share",
    "repeat_share",
    "directness",
    "back_share",
    "choice_entropy",
    "junction_entropy",
)
CENSORED = {"min_to_half": "half_censored", "min_to_90": "most_censored"}
FALL = ("moves_per_min", "dead_entries_per_min", "return_share")
RISE = ("repeat_share", "back_share")


def recording(animal, kind, rank, days, exposure, n):
    r = dict(
        exp_id=f"2022010{rank}_10_00_00_{animal}",
        animal=animal,
        celltype=kind,
        date_rank=rank,
        days_since_first=days,
        exposure=exposure,
        bad_times="?",
        bad_min=0.0,
        tether_note=None,
        n_recordings=n,
        route_min=25.0,
        half_censored=False,
        most_censored=False,
    )
    r.update(dict.fromkeys(MEASURES, 0.5))
    return r


def made_up() -> dict:
    """A dict with the keys of data/exposure.json and invented values."""
    recs = [
        recording(a, "penk", rank, 2.0 * (rank - 1), "first" if rank == 1 else "later", 2)
        for a in ("1", "2", "3", "4")
        for rank in (1, 2)
    ]
    recs += [
        recording("1117646", "nonpenk", 1, 0.0, "not known", 3),
        recording("1117646", "nonpenk", 2, 1.0, "later", 3),
        recording("1117646", "nonpenk", 3, 1.1, "later", 3),
    ]
    recs[-1].update(min_to_90=16.6, most_censored=True, moves_per_min=8.8)
    recs[-2].update(moves_per_min=41.5)
    each = {m: dict(median=0.5, min=0.1, max=0.9, n=len(recs)) for m in MEASURES}
    each["min_to_90"].update(not_reached=1, max_reached=0.8)
    for m, walk in (("choice_entropy", 1.2), ("junction_entropy", 0.51)):
        each[m].update(walk=dict(median=walk), below_walk=len(recs))
    within = []
    for m in MEASURES:
        if m in CENSORED:
            continue
        lo, hi = (-2.0, -0.5) if m in FALL else (0.5, 2.0) if m in RISE else (-0.1, 0.1)
        within.append(
            dict(
                measure=m,
                first_third=0.6,
                last_third=0.4,
                change=(lo + hi) / 2,
                lo=lo,
                hi=hi,
                p=0.01,
                mice_up=0 if m in FALL else 4,
                mice_down=5 if m in FALL else 1,
                n_mice=5,
                n_recordings=11,
            )
        )
    return dict(
        window_min=25.0,
        return_s=60.0,
        n_squares=23,
        all_squares=9,
        squares_needed=dict(min_to_half=12, min_to_90=21),
        passes_per_entropy=58,
        min_events=5,
        measures=[dict(key=m, label=m, unit="u", censored=CENSORED.get(m)) for m in MEASURES],
        n=dict(
            recordings=len(recs),
            mice=5,
            penk=4,
            nonpenk=1,
            recorded_more_than_once=5,
            excluded_for_imaging=1,
        ),
        recordings=recs,
        each=each,
        within=dict(test="The test.", third_min=dict(median=10.3), rows=within),
        courses=dict(
            animals=["1", "1117646", "2", "3", "4"],
            start_known_first=4,
            gap_hours_min=2.4,
            gap_days_max=2.0,
            direction=[
                dict(
                    measure=m,
                    up=1 if m == "moves_per_min" else 2,
                    down=4 if m == "moves_per_min" else 3,
                    median_change=-4.3,
                )
                for m in MEASURES
            ],
        ),
        first_by_exposure=dict(later=dict(n=2, penk=2, nonpenk=0)),
        celltype=dict(
            test="The other test.",
            delta=[-0.3, 0.4],
            p=[0.3, 1.0],
            rows=[
                dict(
                    measure=m,
                    penk_median=18.5,
                    penk_min=10.0,
                    penk_max=40.0,
                    nonpenk_median=23.2,
                    nonpenk_min=13.0,
                    nonpenk_max=33.0,
                    delta=-0.3,
                    p=0.85,
                )
                for m in MEASURES
            ],
        ),
        known_first=dict(
            penk=1, nonpenk=1, ranges_overlap=list(MEASURES), mice=[recs[0], recs[8]]
        ),
        tether=dict(
            states={"?": len(recs), "empty": 0, "periods given": 0},
            notes=[],
            repeated_mice_that_differ=0,
        ),
    )


def test_section_returns_the_parts_the_build_needs():
    out = ps.section(made_up())
    assert out["id"] == "exposure" and len(out["nav"].split()) <= 3
    assert out["html"].startswith('<section id="exposure"><h2>')
    assert out["html"].rstrip().endswith("</section>")
    assert out["findings"] == []
    assert out["support"][0][0] == "behaviour" and "5 of 5 mice" in out["support"][0][1]
    assert all(x.startswith("<li>") and x.endswith("</li>") for x in out["limits"])
    label, row, reading = out["celltype"][0]
    assert (row["penk"], row["nonpenk"], row["p_mouse"]) == (18.5, 23.2, 0.85)
    assert row["p_cell"] is None and row["p_shuffle"] is None
    assert "0.30" in reading


def test_section_formats_falls_signs_and_times_not_reached():
    html = ps.section(made_up())["html"]
    # a fall is given as a positive amount in the sentence, with its interval turned round
    assert "fell by 1.2 per minute (95 % interval 0.5 to 2.0; in 5 of 5 mice)" in html
    # and with a true minus sign in the table; no hyphen stands for a minus anywhere
    assert "−1.2" in html
    assert re.search(r"(?<![\w−])-\d", html) is None
    # the time that was not reached carries a greater-than sign
    assert "&gt;16.6" in html
    # the two recordings a few hours apart
    assert "41.5 and 8.8 moves per minute in two recordings 2.4 h apart" in html


def test_first_exposure_is_written_only_where_it_is_known():
    j = made_up()
    html = ps.section(j)["html"]
    known = sum(r["exposure"] == "first" for r in j["recordings"])
    assert html.count("<td>first exposure</td>") == known
    assert html.count("<td>not known</td>") == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda j: j["within"]["rows"][1].update(hi=0.3),  # moves no longer fall
        lambda j: j["within"]["rows"][5].update(lo=0.02),  # directness now changes
        lambda j: j["courses"]["direction"][4].update(up=0, down=5),  # all five mice
        lambda j: j["celltype"]["p"].__setitem__(0, 0.01),
        lambda j: j["first_by_exposure"]["later"].update(nonpenk=1),
        lambda j: j["known_first"]["ranges_overlap"].pop(),
        lambda j: j["each"]["choice_entropy"].update(below_walk=3),
        lambda j: j["courses"].update(gap_hours_min=30.0),  # the pair is not the closest
    ],
)
def test_section_stops_when_a_stated_conclusion_no_longer_holds(change):
    j = copy.deepcopy(made_up())
    change(j)
    with pytest.raises(SystemExit, match="Exposure: .* no longer holds"):
        ps.section(j)
