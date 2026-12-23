"""Tests for hm2p.qc.behaviour on synthetic head tracks."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hm2p.maze.route import RouteParams
from hm2p.maze.route_measures import MEASURES
from hm2p.maze.topology import build_rose_maze
from hm2p.qc import behaviour as B
from tests.maze.route_helpers import centre, kinematics, path

MAZE = build_rose_maze()


def _kin_route(seed: int = 0, n_steps: int = 60) -> dict:
    """A walk between square centres with one look into a dead end, as kinematics arrays."""
    rng = np.random.default_rng(seed)
    cells = [(1, 1), (1, 0)]
    pts = [centre((1, 1)), centre((1, 0)), (0.7, 0.5), centre((1, 0))]
    for _ in range(n_steps):
        nb = MAZE.adj[cells[-1]]
        cells.append(nb[rng.integers(len(nb))])
        pts.append(centre(cells[-1]))
    x, y = path(pts, frames_per_unit=8, hold=3)
    return kinematics(x, y)


def _entry(exp_id, animal, fibre, exclude=False, seed=0, summary=True):
    s = None
    if summary:
        s = B.summarise_behaviour(_kin_route(seed), {})
        s["sheet"] = {"fibre": fibre}
    return {"exp_id": exp_id, "animal": animal, "exclude": exclude, "summary": s}


def test_exposure_order_ranks_the_recordings_of_each_animal_by_date():
    ids = [
        "20220804_13_52_02_1117646",
        "20220802_15_06_53_1117646",
        "20220804_11_21_59_1117646",
        "20211216_14_36_39_1115816",
        "not-a-session",
    ]
    out = B.exposure_order(ids)
    assert set(out) == set(ids[:4])
    assert [out[i]["date_rank"] for i in ids[:4]] == [3, 1, 2, 1]
    assert out[ids[1]]["days_since_first"] == 0.0
    assert out[ids[2]]["days_since_first"] == pytest.approx(1.84, abs=0.01)
    assert B.exposure_order([]) == {}


def test_maze_layout_of_the_rose_maze():
    m = B.maze_layout()
    assert len(m["cells"]) == 23 and m["cells"][0] == [0, 0]
    assert m["types"].count("dead_end") == 9 and m["types"].count("t_junction") == 7
    assert len(m["edges"]) == 22  # the graph is a tree
    index = {tuple(c): i for i, c in enumerate(m["cells"])}
    walls = {tuple(sorted(w)) for w in m["walls"]}
    assert walls == {
        tuple(sorted((index[(2, 4)], index[(3, 4)]))),
        tuple(sorted((index[(3, 4)], index[(4, 4)]))),
    }
    assert sorted(m["order"]) == list(range(23)) and m["order"][0] == 0
    roles = {tuple(m["cells"][j["square"]]): j["role"] for j in m["junctions"]}
    assert roles[(3, 2)] == "centre" and roles[(1, 2)] == "side" and roles[(5, 4)] == "corner"
    centre_j = next(j for j in m["junctions"] if j["role"] == "centre")
    assert m["cells"][centre_j["stem"]] == [3, 3]
    assert m == B.maze_layout(MAZE)
    json.dumps(m)


def test_intervals_in_seconds_from_the_first_frame():
    t = 5.0 + np.arange(10) / 2.0
    mask = np.array([0, 1, 1, 0, 0, 0, 1, 1, 1, 1], dtype=bool)
    assert B._intervals(mask, t) == [[0.5, 1.5], [3.0, 4.5]]
    assert B._intervals(np.zeros(10, dtype=bool), t) == []


def test_nums_rounds_and_marks_missing():
    assert B._nums([1.2345, np.nan, 2.0], 2) == [1.23, None, 2.0]
    assert B._nums([]) == []


def test_summary_has_the_route_passes_and_blocks_and_is_json():
    kin = _kin_route()
    s = B.summarise_behaviour(kin, {"dlc_champion_id": b"dlc-x-snap1"})
    json.dumps(s, allow_nan=False)
    n = kin["frame_times"].size
    assert s["n_frames"] == n and s["fps"] == pytest.approx(30.0)
    assert s["duration_s"] == pytest.approx((n - 1) / 30.0, abs=0.01)
    assert s["champion_id"] == "dlc-x-snap1"
    assert s["params"] == {
        "margin": 0.15,
        "min_frames": 3,
        "gap_s": 1.0,
        "max_outside": 0.6,
        "max_head_body": 1.0,
        "peek_depth": 0.5,
    }
    assert s["fit"]["mm_per_square"] == pytest.approx([70.0, 70.0], abs=0.01)
    assert s["fit"]["exact_frac"] == 1.0
    st = s["stats"]
    r, p = s["route"], s["passes"]
    assert st["n_stays"] == len(r["square"]) and st["n_passes"] == len(p["junction"])
    assert st["n_peeks"] == len(s["peeks"]["t"]) >= 1
    assert st["route_frac"] == 1.0 and st["n_jump_breaks"] == 0
    assert all(len(r[k]) == st["n_stays"] for k in r)
    assert all(len(p[k]) == st["n_passes"] for k in p)
    assert r["start"][0] == 1 and sum(r["start"]) == 1 and r["t_in"][0] == 0.0
    assert r["t_in"][1:] == r["t_out"][:-1]  # stays follow each other without a gap
    assert s["peeks"]["from"][0] == MAZE.cell_to_idx[(1, 0)]
    assert s["peeks"]["into"][0] == MAZE.cell_to_idx[(0, 0)]
    assert set(p["choice"]) <= {0, 1, 2, 3} and set(p["third"]) <= {1, 2, 3}
    assert set(p["light"]) <= {0, 1}
    assert tuple(s["blocks"]) == ("all", "third1", "third2", "third3", "light", "dark")
    whole = s["blocks"]["all"]
    assert tuple(whole["measures"]) == MEASURES
    assert len(whole["occ_s"]) == 23 and sum(whole["occ_s"]) == pytest.approx(n / 30.0, abs=1.5)
    assert sum(m[2] for m in whole["moves"]) == st["n_stays"] - 1
    assert sum(sum(m[2] for m in s["blocks"][b]["moves"]) for b in ("light", "dark")) == sum(
        m[2] for m in whole["moves"]
    )
    dead = [MAZE.cell_to_idx[c] for c in MAZE.dead_ends]
    assert all(d["square"] in dead and d["min"] >= 0 for d in s["discovery_min"])
    assert s["dark"] and all(b > a for a, b in s["dark"])
    assert s["bad"] == []
    kin["bad_behav"][:30] = True
    assert B.summarise_behaviour(kin, {})["bad"] == [[0.0, 1.0]]


def test_summary_without_lights_and_with_other_settings():
    kin = _kin_route()
    for k in ("light_on", "move_state", "hd_deg", "bad_behav"):
        del kin[k]
    s = B.summarise_behaviour(kin, {}, params=RouteParams(peek_depth=0.2))
    json.dumps(s, allow_nan=False)
    assert s["champion_id"] is None and s["dark"] == [] and s["bad"] == []
    assert tuple(s["blocks"]) == ("all", "third1", "third2", "third3")
    assert s["stats"]["n_peeks"] == 0 and s["params"]["peek_depth"] == 0.2
    assert set(s["passes"]["light"]) <= {None}
    del kin["x_maze"]
    with pytest.raises(KeyError):
        B.summarise_behaviour(kin, {})


def test_overview_row_has_the_whole_recording_measures_and_the_sheet_entries():
    s = B.summarise_behaviour(_kin_route(), {})
    o = B.overview_row(s)
    assert set(MEASURES) <= set(o)
    assert o["moves_per_min"] == s["blocks"]["all"]["measures"]["moves_per_min"]
    assert o["duration_min"] == pytest.approx(s["duration_s"] / 60, abs=0.01)
    assert o["route_frac"] == 1.0 and o["filled_frac"] == 0.0
    assert o["date_rank"] is None and o["sheet_exposure"] is None
    s["sheet"] = {"date_rank": 2, "maze_session_num": 1, "days_since_first": 1.5, "fibre": "TFB"}
    o = B.overview_row(s)
    assert (o["date_rank"], o["sheet_exposure"], o["days_since_first"]) == (2, 1, 1.5)
    s["stats"]["n_visits"] = 0
    assert B.overview_row(s)["filled_frac"] is None


def test_across_recordings_pairs_blocks_within_animal_and_fibre():
    entries = [_entry(f"e{i}", f"a{i}", "SFB", seed=i) for i in range(6)]
    entries.append(_entry("e6", "a0", "SFB", seed=6))  # second recording of a unit: averaged
    entries.append(_entry("e7", "a0", "TFB", seed=7))  # same animal, other fibre: its own unit
    entries.append(_entry("e8", "a8", "SFB", exclude=True, seed=8))
    entries.append(_entry("e9", "a9", "SFB", summary=False))
    out = B.across_recordings(entries)
    json.dumps(out, allow_nan=False)
    assert out["n_recordings"] == 8
    names = [u["name"] for u in out["units"]]
    assert names == ["a0 SFB", "a0 TFB", "a1 SFB", "a2 SFB", "a3 SFB", "a4 SFB", "a5 SFB"]
    assert out["units"][0]["exp_ids"] == ["e0", "e6"]
    thirds, light = out["comparisons"]
    assert (thirds["key"], thirds["first"], thirds["second"]) == ("thirds", "third1", "third3")
    assert (light["key"], light["first"], light["second"]) == ("light", "light", "dark")
    measures = [r["measure"] for r in light["rows"]]
    assert "moves_per_min" in measures and "choice_entropy_bits" in measures
    assert not set(measures) & set(B.NOT_COMPARED)
    assert "choice_entropy_bits" not in [r["measure"] for r in thirds["rows"]]
    row = next(r for r in light["rows"] if r["measure"] == "moves_per_min")
    assert len(row["first"]) == len(row["second"]) == 7 and row["n"] == 7
    both = [e["summary"]["blocks"]["light"]["measures"]["moves_per_min"] for e in entries[:1]]
    both.append(entries[6]["summary"]["blocks"]["light"]["measures"]["moves_per_min"])
    assert row["first"][0] == pytest.approx(np.mean(both), abs=1e-3)
    assert row["median_first"] == pytest.approx(float(np.median(row["first"])), abs=1e-3)
    assert row["n_higher"] == sum(b > a for a, b in zip(row["first"], row["second"], strict=True))
    assert row["p"] is None or 0 <= row["p"] <= 1


def test_across_recordings_without_usable_recordings():
    out = B.across_recordings([_entry("e", "a", "SFB", summary=False)])
    assert out["n_recordings"] == 0 and out["units"] == []
    assert all(r["n"] == 0 and r["p"] is None for c in out["comparisons"] for r in c["rows"])
    no_fibre = _entry("e1", "a1", None)
    assert B.across_recordings([no_fibre])["units"][0]["name"] == "a1 ?"
