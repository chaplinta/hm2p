"""Measures of a route through the maze, for a recording and for parts of it.

:func:`analyse_session` runs the whole chain on the arrays of one
``kinematics.h5``: head position in maze units, the route
(:mod:`hm2p.maze.route`), junction passes (:mod:`hm2p.maze.junctions`) and a
table of measures for the whole recording, its thirds, and the frames with the
room lights on and off.

Measures (one value per block of frames)
----------------------------------------
``route_min``
    Minutes of the block inside the route.
``moves_per_min``, ``peeks_per_min``, ``passes_per_min``,
``dead_end_entries_per_min``
    Moves between squares, peeks, junction passes and entries of a dead end
    (filled-in squares left out) per minute of route.
``squares_1s``
    Squares occupied for at least one second.
``occupancy_entropy_bits``
    Entropy of the time per square.
``time_dead_end``, ``time_junction``, ``time_corridor``
    Share of route time by type of square.
``time_left``, ``time_middle``, ``time_right``
    Share of route time in the left three columns of squares, the middle one
    and the right three.
``dead_ends_entered``
    Number of different dead ends entered.
``passes``, ``back_share``
    Junction passes, and the share in which the mouse left by the arm it came
    in by.
``stem_entries``, ``left_share_from_stem``
    Passes that came in by the stem and turned left or right, and the share
    that turned left. ``corner_stem_entries`` and ``left_share_corner`` are
    the same for corner junctions only.
``bar_entries``, ``straight_share_from_bar``
    Passes that came in by a bar arm and did not go back, and the share that
    went straight on (the alternative is the turn into the stem).
``least_recent_n``, ``least_recent_share``
    Passes in which the two arms on offer were last left at different times,
    and the share in which the mouse took the one left longer ago.
``pass_with_peek_share``, ``pass_paused_share``, ``pass_dwell_median_s``
    Share of passes with a peek, with a pause, and the median time in the
    junction.
``choice_entropy_bits``
    Entropy of the arm out given the junction and the arm in, weighted over
    the ways in. A random walk gives log2(3) = 1.585 bits.
``min_to_5_dead_ends``, ``min_to_all_dead_ends``
    Minutes of route until five, and all, dead ends had been entered (whole
    recording only).

Entropies use the Miller-Madow correction for the downward bias of the
plug-in estimate with few samples:

Miller 1955. "Note on the bias of information estimates." In: Information
Theory in Psychology: Problems and Methods II-B, ed. H. Quastler, Free Press,
pp. 95-100 (book chapter, no DOI).
Paninski 2003. "Estimation of entropy and mutual information." Neural
Computation 15(6):1191-1253. doi:10.1162/089976603321780272

The conditional entropy of the arm out at a junction follows the analysis of
turning decisions in Rosenberg et al. 2021. "Mice in a labyrinth show rapid
learning, sudden insight, and efficient exploration." eLife 10:e66175.
doi:10.7554/eLife.66175

Paired comparisons use the Wilcoxon signed-rank test (Wilcoxon 1945.
"Individual comparisons by ranking methods." Biometrics Bulletin 1(6):80-83.
doi:10.2307/3001968), as implemented in ``scipy.stats.wilcoxon``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from hm2p.maze.junctions import junction_passes
from hm2p.maze.route import (
    BREAK_NONE,
    DEFAULT_PARAMS,
    MazeAffine,
    Route,
    RouteParams,
    build_route,
    fit_maze_affine,
    remove_peeks,
)
from hm2p.maze.topology import RoseMaze, build_rose_maze

BLOCKS = ("all", "third1", "third2", "third3", "light", "dark")
MIN_PASSES_FOR_ENTROPY = 30
MIN_UNITS_FOR_TEST = 6
MEASURES = (
    "route_min",
    "moves_per_min",
    "peeks_per_min",
    "squares_1s",
    "occupancy_entropy_bits",
    "time_dead_end",
    "time_junction",
    "time_corridor",
    "time_left",
    "time_middle",
    "time_right",
    "dead_end_entries_per_min",
    "dead_ends_entered",
    "passes",
    "passes_per_min",
    "back_share",
    "stem_entries",
    "left_share_from_stem",
    "corner_stem_entries",
    "left_share_corner",
    "bar_entries",
    "straight_share_from_bar",
    "least_recent_n",
    "least_recent_share",
    "pass_with_peek_share",
    "pass_paused_share",
    "pass_dwell_median_s",
    "choice_entropy_bits",
    "min_to_5_dead_ends",
    "min_to_all_dead_ends",
)


def entropy_bits(counts: npt.ArrayLike) -> float:
    """Entropy of a set of counts in bits, with the Miller-Madow correction.

    The plug-in estimate plus ``(k - 1) / (2 n ln 2)``, where ``k`` is the
    number of categories with a count and ``n`` the total (Miller 1955;
    Paninski 2003; see the module docstring).

    Args:
        counts: Counts per category; zeros are allowed.

    Returns:
        Entropy in bits; NaN when the total is zero.
    """
    c = np.asarray(counts, dtype=np.float64).ravel()
    n = c.sum()
    if n <= 0:
        return float("nan")
    p = c[c > 0] / n
    return float(-(p * np.log2(p)).sum() + (p.size - 1) / (2.0 * n * np.log(2.0)))


def choice_entropy_bits(passes: pd.DataFrame, min_passes: int = MIN_PASSES_FOR_ENTROPY) -> float:
    """Entropy of the arm out given the junction and the arm in.

    The entropy of the arm out is computed for every (junction, arm in) and
    averaged with the number of passes as weight.

    Args:
        passes: Junction passes (columns ``junction``, ``arm_in``, ``arm_out``).
        min_passes: With fewer passes the result is NaN.

    Returns:
        Entropy in bits; log2(3) for a walk that takes every arm equally often.
    """
    n = len(passes)
    if n < max(1, min_passes):
        return float("nan")
    total = 0.0
    for _, grp in passes.groupby(["junction", "arm_in"]):
        total += len(grp) / n * entropy_bits(grp["arm_out"].value_counts().to_numpy())
    return float(total)


def route_frame_squares(route: pd.DataFrame, n_frames: int) -> np.ndarray:
    """Square of the route in every frame.

    Args:
        route: Route without peeks (columns ``square``, ``frame_in``,
            ``frame_out``). The time of a peek belongs to the square it was
            made from.
        n_frames: Number of frames of the recording.

    Returns:
        (n_frames,) int32 index into ``maze.cell_list``; -1 outside the route.
    """
    sq = np.full(n_frames, -1, dtype=np.int32)
    for s, a, b in zip(route["square"], route["frame_in"], route["frame_out"], strict=True):
        sq[int(a) : int(b)] = int(s)
    return sq


def recording_blocks(
    n_frames: int, light_on: npt.ArrayLike | None = None
) -> dict[str, np.ndarray]:
    """Frame masks of the blocks the measures are computed for.

    Args:
        n_frames: Number of frames of the recording.
        light_on: (n_frames,) room lights on; without it there are no "light"
            and "dark" blocks.

    Returns:
        Dict from block name to boolean mask: "all", "third1" to "third3"
        (thirds of the frames) and, with ``light_on``, "light" and "dark".
    """
    third = np.minimum(3 * np.arange(n_frames) // max(n_frames, 1), 2)
    blocks = {
        "all": np.ones(n_frames, dtype=bool),
        "third1": third == 0,
        "third2": third == 1,
        "third3": third == 2,
    }
    if light_on is not None:
        lo = np.asarray(light_on, dtype=bool).ravel()
        blocks["light"], blocks["dark"] = lo, ~lo
    return blocks


def dead_end_discovery(
    maze: RoseMaze, route: pd.DataFrame, frame_square: npt.ArrayLike, fps: float
) -> np.ndarray:
    """Minutes of route at the first entry of every dead end that was entered.

    Args:
        maze: Maze graph.
        route: Route without peeks.
        frame_square: Output of :func:`route_frame_squares`.
        fps: Frames per second.

    Returns:
        Sorted array with one value per dead end entered (filled-in squares do
        not count as an entry).
    """
    sq = np.asarray(frame_square)
    route_min = np.cumsum(sq >= 0) / fps / 60.0
    real = route[~route["filled"].astype(bool)]
    first = real.groupby("square")["frame_in"].min()
    dead = [maze.cell_to_idx[c] for c in maze.dead_ends]
    return np.sort([float(route_min[int(first[d])]) for d in dead if d in first.index])


def transition_counts(route: pd.DataFrame, mask: npt.ArrayLike, n_squares: int) -> np.ndarray:
    """Number of moves from each square to each other square.

    Args:
        route: Route without peeks.
        mask: (n_frames,) frames of the block; a move counts when the frame it
            was made in is in the block.
        n_squares: Number of maze squares.

    Returns:
        (n_squares, n_squares) int array, row = square left, column = square
        entered.
    """
    m = np.asarray(mask, dtype=bool)
    out = np.zeros((n_squares, n_squares), dtype=np.int64)
    sq = route["square"].to_numpy()
    moved = (route["break_before"] == BREAK_NONE).to_numpy()
    fin = route["frame_in"].to_numpy()
    for i in np.flatnonzero(moved):
        if i > 0 and m[int(fin[i])]:
            out[int(sq[i - 1]), int(sq[i])] += 1
    return out


def _share(num: float, den: float) -> float:
    """``num / den``, NaN when ``den`` is zero."""
    return float(num / den) if den else float("nan")


def block_measures(
    maze: RoseMaze,
    route: pd.DataFrame,
    peeks: pd.DataFrame,
    passes: pd.DataFrame,
    frame_square: npt.ArrayLike,
    mask: npt.ArrayLike,
    fps: float,
) -> dict[str, float]:
    """Measures of the route in one block of frames (see the module docstring).

    Route time and occupancy are counted over the frames of the block. A move,
    a peek and an entry of a dead end belong to the block of the frame they
    began in, a junction pass to the block of its last frame.

    Args:
        maze: Maze graph.
        route: Route without peeks.
        peeks: Peeks.
        passes: Junction passes.
        frame_square: Output of :func:`route_frame_squares`.
        mask: (n_frames,) frames of the block.
        fps: Frames per second.

    Returns:
        Dict with every name in :data:`MEASURES` except the two times to the
        dead ends, which belong to the whole recording.
    """
    sq = np.asarray(frame_square)
    m = np.asarray(mask, dtype=bool)
    n = sq.size
    in_block = m & (sq >= 0)
    minutes = float(in_block.sum() / fps / 60.0)
    occ = np.bincount(sq[in_block], minlength=len(maze.cell_list)).astype(np.float64)
    p = occ / occ.sum() if occ.sum() else occ
    types = np.array([maze.node_types[c] for c in maze.cell_list])
    cols = np.array([c[0] for c in maze.cell_list])
    mid = (min(cols) + max(cols)) / 2.0

    r_in = route[m[route["frame_in"].to_numpy(dtype=int)]] if len(route) else route
    moves = int((r_in["break_before"] == BREAK_NONE).sum())
    dead = r_in[(r_in["type"] == "dead_end") & ~r_in["filled"].astype(bool)]
    n_peeks = int(m[peeks["frame_in"].to_numpy(dtype=int)].sum()) if len(peeks) else 0
    last = np.minimum(passes["frame_out"].to_numpy(dtype=int), n) - 1
    pp = passes[m[last]] if len(passes) else passes
    back = pp["choice"] == "back"
    stem = pp[(pp["entry"] == "stem") & pp["choice"].isin(["left", "right"])]
    corner = stem[stem["role"] == "corner"]
    bar = pp[(pp["entry"] == "bar") & ~back]
    ranked = pp[pp["chose_least_recent"].notna()]
    return {
        "route_min": minutes,
        "moves_per_min": _share(moves, minutes),
        "peeks_per_min": _share(n_peeks, minutes),
        "squares_1s": float((occ >= fps).sum()),
        "occupancy_entropy_bits": entropy_bits(occ),
        "time_dead_end": float(p[types == "dead_end"].sum()),
        "time_junction": float(p[types == "t_junction"].sum()),
        "time_corridor": float(p[types == "corridor"].sum()),
        "time_left": float(p[cols < mid].sum()),
        "time_middle": float(p[cols == mid].sum()),
        "time_right": float(p[cols > mid].sum()),
        "dead_end_entries_per_min": _share(len(dead), minutes),
        "dead_ends_entered": float(dead["square"].nunique()),
        "passes": float(len(pp)),
        "passes_per_min": _share(len(pp), minutes),
        "back_share": _share(int(back.sum()), len(pp)),
        "stem_entries": float(len(stem)),
        "left_share_from_stem": _share(int((stem["choice"] == "left").sum()), len(stem)),
        "corner_stem_entries": float(len(corner)),
        "left_share_corner": _share(int((corner["choice"] == "left").sum()), len(corner)),
        "bar_entries": float(len(bar)),
        "straight_share_from_bar": _share(int((bar["choice"] == "straight").sum()), len(bar)),
        "least_recent_n": float(len(ranked)),
        "least_recent_share": _share(float(ranked["chose_least_recent"].sum()), len(ranked)),
        "pass_with_peek_share": _share(int((pp["n_peeks"] > 0).sum()), len(pp)),
        "pass_paused_share": _share(int(pp["paused"].astype(bool).sum()), len(pp)),
        "pass_dwell_median_s": float(pp["dwell_s"].median()) if len(pp) else float("nan"),
        "choice_entropy_bits": choice_entropy_bits(pp),
    }


def measures_table(
    maze: RoseMaze,
    route: pd.DataFrame,
    peeks: pd.DataFrame,
    passes: pd.DataFrame,
    n_frames: int,
    fps: float,
    light_on: npt.ArrayLike | None = None,
) -> pd.DataFrame:
    """Measures for the whole recording, its thirds, and light and dark.

    Args:
        maze: Maze graph.
        route: Route without peeks.
        peeks: Peeks.
        passes: Junction passes.
        n_frames: Number of frames of the recording.
        fps: Frames per second.
        light_on: (n_frames,) room lights on.

    Returns:
        DataFrame with one row per block (index: block name) and the columns
        of :data:`MEASURES`. The two times to the dead ends are filled for the
        block "all" only.
    """
    sq = route_frame_squares(route, n_frames)
    found = dead_end_discovery(maze, route, sq, fps)
    rows = {}
    for name, mask in recording_blocks(n_frames, light_on).items():
        rec = block_measures(maze, route, peeks, passes, sq, mask, fps)
        whole = name == "all"
        rec["min_to_5_dead_ends"] = float(found[4]) if whole and found.size >= 5 else float("nan")
        rec["min_to_all_dead_ends"] = (
            float(found[-1]) if whole and found.size == len(maze.dead_ends) else float("nan")
        )
        rows[name] = rec
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(MEASURES))


def paired_wilcoxon(
    first: npt.ArrayLike, second: npt.ArrayLike, min_units: int = MIN_UNITS_FOR_TEST
) -> dict[str, float]:
    """Wilcoxon signed-rank test of paired values, with the numbers to report beside it.

    Args:
        first: Value per unit in the first condition.
        second: Value per unit in the second condition, in the same order.
        min_units: With fewer complete pairs no p-value is given.

    Returns:
        Dict with ``n`` (pairs with both values), ``median_first``,
        ``median_second``, ``n_higher`` (pairs in which the second value is
        higher) and ``p`` (two-sided; NaN with too few pairs or when no pair
        differs).
    """
    from scipy.stats import wilcoxon

    a = np.asarray(first, dtype=np.float64).ravel()
    b = np.asarray(second, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    out = {
        "n": float(a.size),
        "median_first": float(np.median(a)) if a.size else float("nan"),
        "median_second": float(np.median(b)) if b.size else float("nan"),
        "n_higher": float((b > a).sum()),
        "p": float("nan"),
    }
    if a.size >= min_units and np.any(a != b):
        out["p"] = float(wilcoxon(a, b).pvalue)
    return out


@dataclass
class SessionRoute:
    """Everything :func:`analyse_session` computes for one recording.

    Attributes:
        maze: Maze graph the route is on.
        params: Route settings used.
        fps: Frames per second.
        affine: Map from mm to maze units.
        head_x: (N,) head x in maze units, not clipped.
        head_y: (N,) head y in maze units, not clipped.
        built: Visits with peeks and the per-frame arrays.
        route: Route without peeks.
        peeks: Peeks.
        passes: Junction passes.
        measures: Measures per block.
        frame_square: (N,) square of the route in every frame.
    """

    maze: RoseMaze
    params: RouteParams
    fps: float
    affine: MazeAffine
    head_x: np.ndarray
    head_y: np.ndarray
    built: Route
    route: pd.DataFrame
    peeks: pd.DataFrame
    passes: pd.DataFrame
    measures: pd.DataFrame
    frame_square: np.ndarray


def frame_rate(frame_times: npt.ArrayLike) -> float:
    """Mean frame rate over the recording: ``(n - 1) / (t[-1] - t[0])``.

    Raises:
        ValueError: With fewer than two frames or times that do not increase.
    """
    t = np.asarray(frame_times, dtype=np.float64).ravel()
    if t.size < 2 or not np.isfinite(t[[0, -1]]).all() or t[-1] <= t[0]:
        raise ValueError("frame times do not give a frame rate")
    return float((t.size - 1) / (t[-1] - t[0]))


def analyse_session(
    kin: Mapping[str, Any],
    params: RouteParams = DEFAULT_PARAMS,
    maze: RoseMaze | None = None,
    fps: float | None = None,
) -> SessionRoute:
    """Route, junction passes and measures from the arrays of one ``kinematics.h5``.

    The head position in maze units is not stored by stage 3. It is obtained
    by fitting the map from mm to maze units on the body centre, which is
    stored in both frames, and applying it to the head position in mm
    (:func:`hm2p.maze.route.fit_maze_affine`).

    Args:
        kin: Datasets at camera rate. Needed: ``frame_times``, ``x_head_mm``,
            ``y_head_mm``, ``x_body_mm``, ``y_body_mm``, ``x_maze``,
            ``y_maze``. Used when present: ``bad_behav``, ``light_on``,
            ``move_state``, ``hd_deg``.
        params: Route settings.
        maze: Maze graph; the q-rose maze when not given.
        fps: Frames per second; from the frame times when not given.

    Returns:
        The route, the junction passes and the measures.

    Raises:
        KeyError: If a needed dataset is missing.
        ValueError: If the map to maze units cannot be fitted.
    """
    maze = build_rose_maze() if maze is None else maze
    t = np.asarray(kin["frame_times"], dtype=np.float64).ravel()
    rate = frame_rate(t) if fps is None else float(fps)
    affine = fit_maze_affine(kin["x_body_mm"], kin["y_body_mm"], kin["x_maze"], kin["y_maze"])
    head_x, head_y = affine.apply(kin["x_head_mm"], kin["y_head_mm"])
    body_x, body_y = affine.apply(kin["x_body_mm"], kin["y_body_mm"])
    light = kin.get("light_on")
    state = kin.get("move_state")
    built = build_route(
        maze,
        t,
        head_x,
        head_y,
        body_x,
        body_y,
        bad=kin.get("bad_behav"),
        light_on=light,
        move_state=state,
        params=params,
    )
    route, peeks = remove_peeks(built.visits, params.peek_depth)
    passes = junction_passes(
        maze, route, peeks, t, rate, light_on=light, move_state=state, hd_deg=kin.get("hd_deg")
    )
    return SessionRoute(
        maze=maze,
        params=params,
        fps=rate,
        affine=affine,
        head_x=head_x,
        head_y=head_y,
        built=built,
        route=route,
        peeks=peeks,
        passes=passes,
        measures=measures_table(maze, route, peeks, passes, t.size, rate, light_on=light),
        frame_square=route_frame_squares(route, t.size),
    )
