"""Junction passes: every stay in a T-junction of the q-rose maze, with the arm in and the arm out.

Input is the route without peeks from :func:`hm2p.maze.route.remove_peeks`. A
junction pass is one stay in a T-junction square whose previous and next
squares are in the same route segment. Each pass records which arm the mouse
came from, which it left by, the turn that makes, how long the stay lasted,
whether the mouse paused or peeked, the lights, and how long ago each arm was
last visited.

Arms of a T-junction
--------------------
The two arms opposite each other are the bar, the third is the stem. The
q-rose maze has three kinds of junction:

* corner: both bar arms are dead ends;
* centre: nothing but a dead end lies beyond the stem;
* side: the others.

Left and right
--------------
Turns are named from the mouse's point of view, taking the video as an
unmirrored view from above. Maze units have x to the right and y down the
image in every recording, so with the way in ``(dx_in, dy_in)`` and the way
out ``(dx_out, dy_out)`` a positive ``dx_in * dy_out - dy_in * dx_out`` is a
right turn. :func:`hm2p.maze.analysis.classify_turn` uses the same convention
(it assumed y up until 2026-12-23).

The name describes the path through the squares. When the mouse comes out of
a dead end it has usually not turned to face the way out first, and its head
then turns the other way from the name (in about four of five such passes;
docs/maze-route.md). Along a corridor or up the stem the name is also the way
the head turns.

A junction pass corresponds to a "decision" at a T-junction in Rosenberg et
al. 2021. "Mice in a labyrinth show rapid learning, sudden insight, and
efficient exploration." eLife 10:e66175. doi:10.7554/eLife.66175
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from hm2p.kinematics.movement_states import STILL
from hm2p.maze.route import BREAK_NONE
from hm2p.maze.topology import RoseMaze

PAUSE_S = 0.5  # a pass with at least this much time still counts as paused
CHOICES = ("back", "left", "right", "straight")
PASS_COLUMNS = [
    "route_index",
    "junction",
    "role",
    "arm_in",
    "arm_out",
    "entry",
    "choice",
    "out_is",
    "out_type",
    "out_dx",
    "out_dy",
    "frame_in",
    "frame_out",
    "t_in",
    "t_out",
    "dwell_s",
    "third",
    "light_in",
    "light_out",
    "n_peeks",
    "peeks_into_out",
    "peeks_into_in",
    "peeks_into_other",
    "still_s",
    "paused",
    "head_sweep_deg",
    "since_out_s",
    "since_other_s",
    "chose_least_recent",
    "visits_before_out",
    "filled",
]

Cell = tuple[int, int]


@dataclass(frozen=True)
class JunctionArms:
    """Arms of one T-junction.

    Attributes:
        stem: The arm with no arm opposite it.
        bar: The two arms opposite each other.
        role: "corner", "side" or "centre" (see the module docstring).
    """

    stem: Cell
    bar: tuple[Cell, Cell]
    role: str


def _junction_beyond(maze: RoseMaze, junction: Cell, arm: Cell) -> bool:
    """Whether another junction can be reached through ``arm`` without passing ``junction``."""
    seen = {junction, arm}
    stack = [arm]
    while stack:
        cell = stack.pop()
        if maze.node_types[cell] in ("t_junction", "crossroads"):
            return True
        for nb in maze.adj[cell]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return False


def junction_arms(maze: RoseMaze) -> dict[Cell, JunctionArms]:
    """Stem, bar and role of every T-junction of the maze.

    Args:
        maze: Maze graph.

    Returns:
        Dict from junction cell to its arms. Cells with a number of neighbours
        other than three are left out.
    """
    out: dict[Cell, JunctionArms] = {}
    for j in sorted(maze.junctions):
        nb = maze.adj[j]
        if len(nb) != 3:
            continue
        # of three neighbours on a grid two are opposite each other; the third is the stem
        stem = next(a for a in nb if (2 * j[0] - a[0], 2 * j[1] - a[1]) not in nb)
        bar = sorted(a for a in nb if a != stem)
        if all(maze.node_types[b] == "dead_end" for b in bar):
            role = "corner"
        elif not _junction_beyond(maze, j, stem):
            role = "centre"
        else:
            role = "side"
        out[j] = JunctionArms(stem=stem, bar=(bar[0], bar[1]), role=role)
    return out


def turn_direction(arm_in: Cell, junction: Cell, arm_out: Cell) -> str:
    """Name of the turn from ``arm_in`` through ``junction`` to ``arm_out``.

    Args:
        arm_in: Cell the mouse came from.
        junction: The junction cell.
        arm_out: Cell the mouse left to.

    Returns:
        "back" (left by the arm it came in by), "straight", "left" or "right",
        from the mouse's point of view in an image with x to the right and y
        down (see the module docstring).
    """
    if arm_in == arm_out:
        return "back"
    din = (junction[0] - arm_in[0], junction[1] - arm_in[1])
    dout = (arm_out[0] - junction[0], arm_out[1] - junction[1])
    if din == dout:
        return "straight"
    return "right" if din[0] * dout[1] - din[1] * dout[0] > 0 else "left"


def head_sweep_deg(hd_deg: npt.ArrayLike) -> float:
    """Total change of head direction over a stretch, in degrees.

    The sum of the absolute frame-to-frame changes, each wrapped to
    [-180, 180), over the frames with a head direction.
    """
    h = np.asarray(hd_deg, dtype=np.float64).ravel()
    h = h[np.isfinite(h)]
    if h.size < 2:
        return 0.0
    return float(np.abs((np.diff(h) + 180.0) % 360.0 - 180.0).sum())


def junction_passes(
    maze: RoseMaze,
    route: pd.DataFrame,
    peeks: pd.DataFrame,
    t: npt.ArrayLike,
    fps: float,
    light_on: npt.ArrayLike | None = None,
    move_state: npt.ArrayLike | None = None,
    hd_deg: npt.ArrayLike | None = None,
    pause_s: float = PAUSE_S,
) -> pd.DataFrame:
    """One row per pass through a T-junction.

    Args:
        maze: Maze graph.
        route: Route without peeks (:func:`hm2p.maze.route.remove_peeks`).
        peeks: Peeks from the same call.
        t: (N,) frame times in seconds.
        fps: Frames per second, to turn frame counts into seconds.
        light_on: (N,) room lights on; the light columns are NaN without it.
        move_state: (N,) movement state codes; ``still_s`` is NaN and
            ``paused`` False without it.
        hd_deg: (N,) head direction in degrees; ``head_sweep_deg`` is NaN
            without it.
        pause_s: Time still, in seconds, from which a pass counts as paused.

    Returns:
        DataFrame with :data:`PASS_COLUMNS`. ``junction``, ``arm_in`` and
        ``arm_out`` are indices into ``maze.cell_list``; ``route_index`` is the
        row of ``route``. ``entry`` and ``out_is`` are "stem" or "bar".
        ``third`` is the third of the recording (1 to 3) the pass ended in.
        ``since_out_s`` is the time since the mouse last left the arm it now
        takes, ``since_other_s`` the same for the arm it does not take (NaN
        when never visited). ``chose_least_recent`` is 1 when the arm taken
        was left longer ago than the other (or never visited when the other
        was), 0 for the reverse, NaN when the mouse went back or the two do
        not differ. ``visits_before_out`` is the number of earlier stays in
        the arm taken. ``peeks_into_*`` count the peeks made during the pass
        by the arm they went into.
    """
    ta = np.asarray(t, dtype=np.float64).ravel()
    n = ta.size
    light = None if light_on is None else np.asarray(light_on, dtype=bool).ravel()
    state = None if move_state is None else np.asarray(move_state).ravel()
    hd = None if hd_deg is None else np.asarray(hd_deg, dtype=np.float64).ravel()
    arms = junction_arms(maze)
    cells = maze.cell_list
    seq = route.to_dict("records")
    peeks_at: dict[int, list[int]] = {}
    for p in peeks.to_dict("records"):
        peeks_at.setdefault(int(p["route_index"]), []).append(int(p["square"]))
    last_left: dict[int, float] = {}
    n_stays: dict[int, int] = {}
    rows: list[dict] = []
    for i, v in enumerate(seq):
        sq = int(v["square"])
        j = cells[sq]
        a, b = int(v["frame_in"]), max(int(v["frame_out"]), int(v["frame_in"]) + 1)
        t_out = float(ta[min(b, n - 1)])
        inner = (
            j in arms
            and 0 < i < len(seq) - 1
            and v["break_before"] == BREAK_NONE
            and not v["segment_end"]
            and seq[i + 1]["break_before"] == BREAK_NONE
        )
        if inner:
            arm_in, arm_out = cells[int(seq[i - 1]["square"])], cells[int(seq[i + 1]["square"])]
            if arm_in in maze.adj[j] and arm_out in maze.adj[j]:
                info = arms[j]
                since = {
                    o: t_out - last_left[maze.cell_to_idx[o]]
                    if maze.cell_to_idx[o] in last_left
                    else np.inf
                    for o in maze.adj[j]
                }
                other = [o for o in maze.adj[j] if o not in (arm_in, arm_out)]
                least = np.nan
                if arm_out != arm_in and len(other) == 1 and since[arm_out] != since[other[0]]:
                    least = float(since[arm_out] > since[other[0]])
                into = [cells[p] for p in peeks_at.get(i, [])]
                still_s = np.nan if state is None else float((state[a:b] == STILL).sum() / fps)
                since_other = since[other[0]] if len(other) == 1 else np.inf
                rows.append(
                    {
                        "route_index": i,
                        "junction": sq,
                        "role": info.role,
                        "arm_in": maze.cell_to_idx[arm_in],
                        "arm_out": maze.cell_to_idx[arm_out],
                        "entry": "stem" if arm_in == info.stem else "bar",
                        "choice": turn_direction(arm_in, j, arm_out),
                        "out_is": "stem" if arm_out == info.stem else "bar",
                        "out_type": maze.node_types[arm_out],
                        "out_dx": arm_out[0] - j[0],
                        "out_dy": arm_out[1] - j[1],
                        "frame_in": a,
                        "frame_out": b,
                        "t_in": float(ta[a]),
                        "t_out": t_out,
                        "dwell_s": t_out - float(ta[a]),
                        "third": min(3 * (b - 1) // n, 2) + 1,
                        "light_in": np.nan if light is None else float(light[a]),
                        "light_out": np.nan if light is None else float(light[min(b, n) - 1]),
                        "n_peeks": len(into),
                        "peeks_into_out": sum(p == arm_out for p in into),
                        "peeks_into_in": sum(p == arm_in and p != arm_out for p in into),
                        "peeks_into_other": sum(p not in (arm_in, arm_out) for p in into),
                        "still_s": still_s,
                        "paused": bool(np.isfinite(still_s) and still_s >= pause_s),
                        "head_sweep_deg": np.nan if hd is None else head_sweep_deg(hd[a:b]),
                        "since_out_s": since[arm_out] if np.isfinite(since[arm_out]) else np.nan,
                        "since_other_s": since_other if np.isfinite(since_other) else np.nan,
                        "chose_least_recent": least,
                        "visits_before_out": n_stays.get(maze.cell_to_idx[arm_out], 0),
                        "filled": bool(v["filled"]),
                    }
                )
        last_left[sq] = t_out
        n_stays[sq] = n_stays.get(sq, 0) + 1
    return pd.DataFrame(rows, columns=PASS_COLUMNS)
