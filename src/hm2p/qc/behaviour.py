"""Summary of the route through the maze for the behaviour report page.

Turns the output of :func:`hm2p.maze.route_measures.analyse_session` into
JSON-serialisable values: the route as arrays, the junction passes, the
measures per block of the recording, and, over all recordings, paired
comparisons of the blocks.

Methods and references are in :mod:`hm2p.maze.route`,
:mod:`hm2p.maze.junctions` and :mod:`hm2p.maze.route_measures`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime
from typing import Any

import numpy as np

from hm2p.maze.junctions import CHOICES, junction_arms
from hm2p.maze.route import DEFAULT_PARAMS, RouteParams, route_stats
from hm2p.maze.route_measures import (
    MEASURES,
    analyse_session,
    paired_wilcoxon,
    recording_blocks,
    transition_counts,
)
from hm2p.maze.topology import RoseMaze, build_rose_maze
from hm2p.qc.common import fnum, mask_intervals

# block pairs compared over recordings: key, first block, second block, measures left out.
# Choice entropy is left out for the thirds: the last third has about half the passes of the
# first, and the estimate falls with the number of passes even after the correction.
COMPARISONS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("thirds", "third1", "third3", ("choice_entropy_bits",)),
    ("light", "light", "dark", ()),
)
# measures that are counts or belong to the whole recording: not compared between blocks
NOT_COMPARED = (
    "route_min",
    "passes",
    "stem_entries",
    "corner_stem_entries",
    "bar_entries",
    "least_recent_n",
    "min_to_5_dead_ends",
    "min_to_all_dead_ends",
)


def exposure_order(exp_ids: list[str]) -> dict[str, dict]:
    """Order of the recordings of each animal by date.

    Args:
        exp_ids: Session ids of the form ``YYYYMMDD_HH_MM_SS_<animal>``.

    Returns:
        Dict from session id to ``date_rank`` (1 for the first recording of
        the animal among those given) and ``days_since_first``. Ids that do
        not have that form are left out.
    """
    by_animal: dict[str, list[tuple[datetime, str]]] = {}
    for e in exp_ids:
        try:
            start = datetime.strptime(e[:17], "%Y%m%d_%H_%M_%S")
        except ValueError:
            continue
        by_animal.setdefault(e[18:], []).append((start, e))
    out: dict[str, dict] = {}
    for sessions in by_animal.values():
        sessions.sort()
        for rank, (start, e) in enumerate(sessions, 1):
            days = (start - sessions[0][0]).total_seconds() / 86400.0
            out[e] = {"date_rank": rank, "days_since_first": round(days, 2)}
    return out


def maze_layout(maze: RoseMaze | None = None) -> dict:
    """The maze graph as lists, for drawing.

    Returns:
        Dict with ``cells`` ([col, row] per square, in the order of the square
        indices), ``types`` (node type per square), ``edges`` (pairs of
        indices of connected squares), ``walls`` (pairs of indices of squares
        that touch but are not connected), ``junctions`` (per T-junction its
        index, role, stem and bar) and ``order`` (square indices along a
        depth-first walk of the graph, so that connected squares are close).
    """
    maze = build_rose_maze() if maze is None else maze
    cells = maze.cell_list
    index = maze.cell_to_idx
    edges = sorted({tuple(sorted((index[a], index[b]))) for a in cells for b in maze.adj[a]})
    walls = []
    for a in cells:
        for d in ((1, 0), (0, 1)):
            b = (a[0] + d[0], a[1] + d[1])
            if b in index and b not in maze.adj[a]:
                walls.append([index[a], index[b]])
    order: list[int] = []
    stack = [cells[0]]
    seen = {cells[0]}
    while stack:
        cell = stack.pop()
        order.append(index[cell])
        for nb in sorted(maze.adj[cell], reverse=True):
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return {
        "cells": [[int(c), int(r)] for c, r in cells],
        "types": [maze.node_types[c] for c in cells],
        "edges": [[int(a), int(b)] for a, b in edges],
        "walls": walls,
        "junctions": [
            {
                "square": index[j],
                "role": a.role,
                "stem": index[a.stem],
                "bar": [index[a.bar[0]], index[a.bar[1]]],
            }
            for j, a in junction_arms(maze).items()
        ],
        "order": order,
    }


def _nums(values: Any, nd: int = 2) -> list[float | None]:
    """Rounded list; NaN as None."""
    return [fnum(v, nd) for v in np.asarray(values, dtype=np.float64).ravel()]


def _intervals(mask: Any, t: np.ndarray) -> list[list[float | None]]:
    """Stretches where ``mask`` is set, as [start, end] in seconds from the first frame."""
    m = np.asarray(mask, dtype=bool).ravel()
    n, t0 = t.size, float(t[0])
    return [[fnum(t[a] - t0, 2), fnum(t[min(b, n - 1)] - t0, 2)] for a, b in mask_intervals(m)]


def summarise_behaviour(
    kin: Mapping[str, Any], attrs: Mapping[str, Any], params: RouteParams = DEFAULT_PARAMS
) -> dict:
    """Route, junction passes and measures of one recording, for the report page.

    Args:
        kin: Datasets of ``kinematics.h5`` at camera rate (see
            :func:`hm2p.maze.route_measures.analyse_session`).
        attrs: Root attributes of ``kinematics.h5``.
        params: Route settings.

    Returns:
        Dict with ``n_frames``, ``fps``, ``duration_s``, ``champion_id``,
        ``params``, ``fit`` (map from mm to maze units), ``stats`` (counts of
        :func:`hm2p.maze.route.route_stats` and the numbers of stays, peeks
        and passes), ``route`` (the route without peeks as arrays; times in
        seconds from the first frame), ``peeks``, ``passes``, ``blocks`` (per
        block the measures, the seconds per square and the moves between
        squares), ``discovery_min`` (minutes of route at the first entry of
        each dead end), ``dark`` (stretches with the lights off, seconds) and
        ``bad`` (stretches marked as bad behaviour, which the route leaves out).

    Raises:
        KeyError: If a needed dataset is missing.
        ValueError: If the map to maze units cannot be fitted.
    """
    s = analyse_session(kin, params)
    t = np.asarray(kin["frame_times"], dtype=np.float64).ravel()
    n, t0 = t.size, float(t[0])
    bad = kin.get("bad_behav")
    light = kin.get("light_on")
    n_sq = len(s.maze.cell_list)
    stats = {k: fnum(v, 4) for k, v in route_stats(s.built, bad=bad).items()}
    stats.update(n_stays=len(s.route), n_peeks=len(s.peeks), n_passes=len(s.passes))
    blocks = {}
    for name, mask in recording_blocks(n, light).items():
        occ = np.bincount(s.frame_square[mask & (s.frame_square >= 0)], minlength=n_sq) / s.fps
        moves = transition_counts(s.route, mask, n_sq)
        a, b = np.nonzero(moves)
        blocks[name] = {
            "measures": {k: fnum(s.measures.loc[name, k], 4) for k in MEASURES},
            "occ_s": _nums(occ, 1),
            "moves": [[int(i), int(j), int(moves[i, j])] for i, j in zip(a, b, strict=True)],
        }
    found = np.cumsum(s.frame_square >= 0) / s.fps / 60.0
    first = s.route[~s.route["filled"].astype(bool)].groupby("square")["frame_in"].min()
    dead = [s.maze.cell_to_idx[c] for c in s.maze.dead_ends]
    champion = attrs.get("dlc_champion_id")
    p = s.passes
    return {
        "n_frames": int(n),
        "fps": fnum(s.fps, 4),
        "duration_s": fnum(float(t[-1]) - t0, 2),
        "champion_id": champion.decode() if isinstance(champion, bytes) else champion,
        "params": asdict(params),
        "fit": {
            "max_residual": fnum(s.affine.max_residual, 6),
            "exact_frac": fnum(s.affine.exact_frac, 4),
            "mm_per_square": [fnum(v, 2) for v in s.affine.mm_per_square],
        },
        "stats": stats,
        "route": {
            "square": [int(v) for v in s.route["square"]],
            "t_in": _nums(s.route["t_in"] - t0),
            "t_out": _nums(s.route["t_out"] - t0),
            "start": [int(v != "") for v in s.route["break_before"]],
            "filled": [int(v) for v in s.route["filled"]],
        },
        "peeks": {
            "t": _nums(s.peeks["t_in"] - t0),
            "from": [int(v) for v in s.peeks["from_square"]],
            "into": [int(v) for v in s.peeks["square"]],
        },
        "passes": {
            "junction": [int(v) for v in p["junction"]],
            "arm_in": [int(v) for v in p["arm_in"]],
            "arm_out": [int(v) for v in p["arm_out"]],
            "choice": [CHOICES.index(v) for v in p["choice"]],
            "t": _nums(p["t_out"] - t0),
            "dwell": _nums(p["dwell_s"]),
            "third": [int(v) for v in p["third"]],
            "light": [None if not np.isfinite(v) else int(v) for v in p["light_out"]],
            "n_peeks": [int(v) for v in p["n_peeks"]],
            "peeks_other": [int(v) for v in p["peeks_into_other"]],
            "paused": [int(v) for v in p["paused"]],
        },
        "blocks": blocks,
        "discovery_min": [
            {"square": int(d), "min": fnum(found[int(first[d])], 3)}
            for d in dead
            if d in first.index
        ],
        "dark": [] if light is None else _intervals(~np.asarray(light, dtype=bool), t),
        "bad": [] if bad is None else _intervals(bad, t),
    }


def overview_row(s: dict) -> dict:
    """The numbers shown per recording in the cross-recording table."""
    st, sheet = s["stats"], s.get("sheet") or {}
    out = dict(s["blocks"]["all"]["measures"])
    out.update(
        duration_min=fnum((s["duration_s"] or 0.0) / 60.0, 2),
        route_frac=st["route_frac"],
        position_frac=st["position_frac"],
        n_gap_breaks=st["n_gap_breaks"],
        n_jump_breaks=st["n_jump_breaks"],
        filled_frac=fnum(st["n_filled"] / st["n_visits"], 4) if st["n_visits"] else None,
        n_peeks=st["n_peeks"],
        fit_exact_frac=s["fit"]["exact_frac"],
        date_rank=sheet.get("date_rank"),
        sheet_exposure=sheet.get("maze_session_num"),
        days_since_first=sheet.get("days_since_first"),
    )
    return out


def across_recordings(entries: list[dict]) -> dict:
    """Paired comparisons of blocks of the recording, over animals.

    The unit is an animal under one fibre: the values of the recordings of a
    unit are averaged. Recordings marked ``exclude`` and recordings without a
    summary are left out. Each comparison is a Wilcoxon signed-rank test over
    the units (:func:`hm2p.maze.route_measures.paired_wilcoxon`); the p-values
    are not corrected for the number of measures.

    Args:
        entries: Report entries, each with ``exp_id``, ``animal``, ``exclude``
            and ``summary`` (from :func:`summarise_behaviour`, with
            ``summary["sheet"]["fibre"]`` when known).

    Returns:
        Dict with ``n_recordings``, ``units`` (name and recordings of each
        unit) and ``comparisons``: per pair of blocks the rows of the test,
        one per measure, with the values per unit.
    """
    units: dict[str, list[dict]] = {}
    for e in entries:
        if e.get("summary") is None or e.get("exclude"):
            continue
        fibre = (e["summary"].get("sheet") or {}).get("fibre") or "?"
        units.setdefault(f"{e.get('animal', '?')} {fibre}", []).append(e)
    names = sorted(units)

    def unit_mean(name: str, block: str, measure: str) -> float:
        vals = [
            (e["summary"]["blocks"].get(block) or {}).get("measures", {}).get(measure)
            for e in units[name]
        ]
        got = [float(v) for v in vals if v is not None]
        return float(np.mean(got)) if got else float("nan")

    comparisons = []
    for key, first, second, left_out in COMPARISONS:
        rows = []
        for m in MEASURES:
            if m in NOT_COMPARED or m in left_out:
                continue
            a = [unit_mean(u, first, m) for u in names]
            b = [unit_mean(u, second, m) for u in names]
            test = paired_wilcoxon(a, b)
            rows.append(
                {
                    "measure": m,
                    "n": int(test["n"]),
                    "median_first": fnum(test["median_first"], 4),
                    "median_second": fnum(test["median_second"], 4),
                    "n_higher": int(test["n_higher"]),
                    "p": fnum(test["p"], 5),
                    "first": _nums(a, 4),
                    "second": _nums(b, 4),
                }
            )
        comparisons.append({"key": key, "first": first, "second": second, "rows": rows})
    return {
        "n_recordings": sum(len(v) for v in units.values()),
        "units": [{"name": u, "exp_ids": [e["exp_id"] for e in units[u]]} for u in names],
        "comparisons": comparisons,
    }
