"""Route of the head through the squares of the q-rose maze.

The maze graph of :mod:`hm2p.maze.topology` has one node per 1 x 1 square.
Assigning every camera frame to the square the tracked point lies in gives a
sequence with many brief there-and-back steps at the doorways between squares,
from tracking jitter and from a head held at a doorway. This module builds the
sequence of squares with a margin at every doorway and a minimum stay, so that
a move from one square to the next is counted once.

Rule
----
Positions are in maze units: x to the right and y down the image, one unit per
square, square ``(col, row)`` covering ``[col, col + 1) x [row, row + 1)``.

* A frame has a position when the head lies in a maze square, or within
  ``max_outside`` squares of one (it is then given the nearest square: the head
  reaches over walls), the body centre is tracked and lies within
  ``max_head_body`` squares of the head (further apart means keypoints placed
  off the mouse), and the frame is not marked as bad behaviour.
* The head is "well inside" a square when it is in it and at least ``margin``
  squares from every doorway of that square.
* The route moves to a square once the head has been well inside it for
  ``min_frames`` frames in a row. The move is timed at the frame the head first
  crossed into that square on that run.
* A move to a square two steps away has the square between filled in (entered
  when the head last left the square before) and marked ``filled``.
* A move further than two steps, or a stretch without position longer than
  ``gap_s``, ends the route segment; a new segment starts at the next square.

A peek is a there-and-back visit in which the head went less than
``peek_depth`` of a square past the doorway. :func:`remove_peeks` takes the
peeks out of the route and lists them with the square they were made from.

The tracked point is the head, not the body centre: the body centre rarely
reaches the end square of a dead end, the head does.

The division of a maze into squares and of a session into a sequence of nodes
follows Rosenberg et al. 2021. "Mice in a labyrinth show rapid learning,
sudden insight, and efficient exploration." eLife 10:e66175.
doi:10.7554/eLife.66175 (code: https://github.com/markusmeister/Rosenberg-2021-Repository).
The doorway margin, the minimum stay and the peek definition are specific to
this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from hm2p.kinematics.movement_states import ON_THE_SPOT, STILL, TRAVELLING
from hm2p.maze.topology import RoseMaze

BREAK_NONE = ""
BREAK_FIRST = "first"
BREAK_GAP = "gap"
BREAK_JUMP = "jump"
MAX_DEPTH = 1.5  # depth past a doorway is reported up to this many squares

VISIT_COLUMNS = [
    "segment",
    "square",
    "col",
    "row",
    "type",
    "frame_in",
    "frame_out",
    "t_in",
    "t_out",
    "dwell_s",
    "from_square",
    "to_square",
    "returns",
    "filled",
    "break_before",
    "segment_end",
    "depth",
    "body_entered",
    "light_at_entry",
    "frac_light",
    "frac_still",
    "frac_on_spot",
    "frac_travel",
]
ROUTE_COLUMNS = [
    "segment",
    "square",
    "col",
    "row",
    "type",
    "frame_in",
    "frame_out",
    "t_in",
    "t_out",
    "break_before",
    "segment_end",
    "filled",
    "n_peeks",
]
PEEK_COLUMNS = ["route_index", "from_square", "square", "frame_in", "frame_out", "t_in", "depth"]


@dataclass(frozen=True)
class RouteParams:
    """Settings of the route rule (see the module docstring).

    Attributes:
        margin: Distance from every doorway, in squares, for the head to count
            as well inside a square.
        min_frames: Consecutive frames well inside a square before the route
            moves to it.
        gap_s: A stretch without position longer than this ends the segment.
        max_outside: A head position up to this many squares outside the maze
            squares is given the nearest square.
        max_head_body: Head and body centre further apart than this many
            squares count as no position.
        peek_depth: A there-and-back visit with the head less than this many
            squares past the doorway is a peek.
    """

    margin: float = 0.15
    min_frames: int = 3
    gap_s: float = 1.0
    max_outside: float = 0.6
    max_head_body: float = 1.0
    peek_depth: float = 0.5


DEFAULT_PARAMS = RouteParams()


@dataclass(frozen=True)
class MazeAffine:
    """Affine map from the mm frame of stage 3 to maze units.

    Attributes:
        cx: ``x_maze = cx[0] * x_mm + cx[1] * y_mm + cx[2]``.
        cy: The same for ``y_maze``.
        max_residual: Largest distance (squares) between fitted and stored
            position over the frames the fit was made on.
        exact_frac: Fraction of frames with a position that the map reproduces
            to within the tolerance (the others were moved by the polygon clip).
    """

    cx: np.ndarray
    cy: np.ndarray
    max_residual: float
    exact_frac: float

    def apply(self, x_mm: npt.ArrayLike, y_mm: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Positions in maze units (not clipped to the maze outline)."""
        x = np.asarray(x_mm, dtype=np.float64)
        y = np.asarray(y_mm, dtype=np.float64)
        return (
            self.cx[0] * x + self.cx[1] * y + self.cx[2],
            self.cy[0] * x + self.cy[1] * y + self.cy[2],
        )

    @property
    def mm_per_square(self) -> tuple[float, float]:
        """Side of a maze square in mm along the maze x and y axes."""
        return (
            float(1.0 / np.hypot(self.cx[0], self.cx[1])),
            float(1.0 / np.hypot(self.cy[0], self.cy[1])),
        )


@dataclass
class Route:
    """Result of :func:`build_route`.

    Attributes:
        visits: One row per stay in a square, peeks included
            (:data:`VISIT_COLUMNS`).
        square: Per frame, the square the head is in (index into
            ``maze.cell_list``); -1 for a frame without position.
        inside: Per frame, whether the head is well inside that square.
        gap_segment: Per frame, the number of stretches without position longer
            than ``gap_s`` that came before it.
        n_gap_breaks: Segment starts after a stretch without position.
        n_jump_breaks: Segment starts after a move of more than two squares.
    """

    visits: pd.DataFrame
    square: np.ndarray
    inside: np.ndarray
    gap_segment: np.ndarray
    n_gap_breaks: int
    n_jump_breaks: int


def fit_maze_affine(
    x_mm: npt.ArrayLike,
    y_mm: npt.ArrayLike,
    x_maze: npt.ArrayLike,
    y_maze: npt.ArrayLike,
    tol: float = 1e-3,
    n_iter: int = 20,
) -> MazeAffine:
    """Affine map from mm to maze units, from a point stored in both frames.

    ``kinematics.h5`` holds the body centre in mm (``x_body_mm``) and in maze
    units (``x_maze``), the latter clipped to the maze outline. The two are
    related by one affine map in every frame the clip left unchanged. The map
    is fitted by least squares, repeatedly keeping the frames it reproduces
    best, and can then be applied to any other point in mm, such as the head.

    Args:
        x_mm: (N,) x of the point in mm.
        y_mm: (N,) y of the point in mm.
        x_maze: (N,) x of the same point in maze units.
        y_maze: (N,) y of the same point in maze units.
        tol: Residual (squares) below which a frame counts as reproduced.
        n_iter: Number of refits.

    Returns:
        The fitted map.

    Raises:
        ValueError: If there are too few frames, the points lie on one line,
            or fewer than half of the frames are reproduced to within ``tol``.
    """
    xm = np.asarray(x_mm, dtype=np.float64).ravel()
    ym = np.asarray(y_mm, dtype=np.float64).ravel()
    xz = np.asarray(x_maze, dtype=np.float64).ravel()
    yz = np.asarray(y_maze, dtype=np.float64).ravel()
    ok = np.isfinite(xm) & np.isfinite(ym) & np.isfinite(xz) & np.isfinite(yz)
    if int(ok.sum()) < 3:
        raise ValueError("fewer than three frames with a position in both frames")
    a = np.column_stack([xm[ok], ym[ok], np.ones(int(ok.sum()))])
    bx, by = xz[ok], yz[ok]
    keep = np.ones(len(a), dtype=bool)
    cx: np.ndarray = np.zeros(3)
    cy: np.ndarray = np.zeros(3)
    res: np.ndarray = np.zeros(len(a))
    for _ in range(max(1, n_iter)):
        cx, _, rank, _ = np.linalg.lstsq(a[keep], bx[keep], rcond=None)
        cy = np.linalg.lstsq(a[keep], by[keep], rcond=None)[0]
        if rank < 3:
            raise ValueError("positions lie on one line: the map to maze units is not determined")
        res = np.hypot(a @ cx - bx, a @ cy - by)
        keep = res <= max(tol, float(np.median(res)))
    if float(np.median(res)) > tol:
        raise ValueError(
            "position in mm and in maze units are not related by one affine map "
            f"(median residual {float(np.median(res)):.4f} squares)"
        )
    return MazeAffine(
        cx=cx, cy=cy, max_residual=float(res[keep].max()), exact_frac=float((res < tol).mean())
    )


def nearest_square(
    maze: RoseMaze, x: npt.ArrayLike, y: npt.ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest maze square to each point and the distance to it.

    Args:
        maze: Maze graph.
        x: (N,) x in maze units.
        y: (N,) y in maze units.

    Returns:
        ``(square, distance)``: index into ``maze.cell_list`` (-1 for a missing
        point) and distance to that square in squares (0 inside it, NaN for a
        missing point).
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    cells = np.asarray(maze.cell_list, dtype=np.float64)
    idx = np.full(xa.size, -1, dtype=np.int32)
    dist = np.full(xa.size, np.nan)
    ok = np.isfinite(xa) & np.isfinite(ya)
    if ok.any():
        xv, yv = xa[ok][:, None], ya[ok][:, None]
        dx = np.maximum(np.maximum(cells[None, :, 0] - xv, xv - (cells[None, :, 0] + 1)), 0)
        dy = np.maximum(np.maximum(cells[None, :, 1] - yv, yv - (cells[None, :, 1] + 1)), 0)
        d = np.hypot(dx, dy)
        idx[ok] = d.argmin(axis=1)
        dist[ok] = d.min(axis=1)
    return idx, dist


def doorway_depth(
    maze: RoseMaze, x: npt.ArrayLike, y: npt.ArrayLike, square: int, other: int
) -> np.ndarray:
    """Distance of points from the doorway between two neighbouring squares.

    Positive on the side of ``square``, negative on the side of ``other``.

    Args:
        maze: Maze graph.
        x: (N,) x in maze units.
        y: (N,) y in maze units.
        square: Index of the square the depth is measured into.
        other: Index of a neighbouring square.

    Returns:
        (N,) depth in squares.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    (c, r), (c2, r2) = maze.cell_list[square], maze.cell_list[other]
    if c2 > c:
        return (c + 1) - xa
    if c2 < c:
        return xa - c
    if r2 > r:
        return (r + 1) - ya
    return ya - r


def doorway_clearance(
    maze: RoseMaze, x: npt.ArrayLike, y: npt.ArrayLike, square: npt.ArrayLike
) -> np.ndarray:
    """Distance of each point from the nearest doorway of the square it is in.

    Args:
        maze: Maze graph.
        x: (N,) x in maze units.
        y: (N,) y in maze units.
        square: (N,) index of the square of each point; -1 for none.

    Returns:
        (N,) distance in squares; NaN where ``square`` is -1.
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    sq = np.asarray(square).ravel()
    out = np.full(xa.size, np.nan)
    for i, cell in enumerate(maze.cell_list):
        m = sq == i
        if m.any():
            depths = [
                doorway_depth(maze, xa[m], ya[m], i, maze.cell_to_idx[nb]) for nb in maze.adj[cell]
            ]
            out[m] = np.min(depths, axis=0)
    return out


def gap_segments(valid: npt.ArrayLike, t: npt.ArrayLike, gap_s: float) -> np.ndarray:
    """Per frame, the number of long stretches without position before it.

    Args:
        valid: (N,) whether the frame has a position.
        t: (N,) frame times in seconds.
        gap_s: A stretch without position counts when the time from the frame
            before it to the frame after it is longer than this.

    Returns:
        (N,) int32 segment number, constant between long stretches.
    """
    v = np.asarray(valid, dtype=bool).ravel()
    ta = np.asarray(t, dtype=np.float64).ravel()
    n = v.size
    step = np.zeros(n + 1, dtype=np.int32)
    inv = np.flatnonzero(~v)
    if inv.size:
        starts = inv[np.r_[True, np.diff(inv) > 1]]
        ends = inv[np.r_[np.diff(inv) > 1, True]]
        long_gap = ta[np.minimum(ends + 1, n - 1)] - ta[np.maximum(starts - 1, 0)] > gap_s
        np.add.at(step, ends[long_gap] + 1, 1)
    return np.cumsum(step)[:n].astype(np.int32)


def frame_squares(
    maze: RoseMaze,
    t: npt.ArrayLike,
    head_x: npt.ArrayLike,
    head_y: npt.ArrayLike,
    body_x: npt.ArrayLike,
    body_y: npt.ArrayLike,
    bad: npt.ArrayLike | None = None,
    params: RouteParams = DEFAULT_PARAMS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Square of the head in every frame, before the route rule is applied.

    Args:
        maze: Maze graph.
        t: (N,) frame times in seconds.
        head_x: (N,) head x in maze units, not clipped.
        head_y: (N,) head y in maze units, not clipped.
        body_x: (N,) body centre x in maze units.
        body_y: (N,) body centre y in maze units.
        bad: (N,) frames to treat as without position (``bad_behav``).
        params: Route settings.

    Returns:
        ``(square, inside, gap_segment)``: the square of each frame (-1 without
        position), whether the head is well inside it, and the output of
        :func:`gap_segments`.
    """
    hx = np.asarray(head_x, dtype=np.float64).ravel()
    hy = np.asarray(head_y, dtype=np.float64).ravel()
    bx = np.asarray(body_x, dtype=np.float64).ravel()
    by = np.asarray(body_y, dtype=np.float64).ravel()
    is_bad = np.zeros(hx.size, dtype=bool) if bad is None else np.asarray(bad, dtype=bool).ravel()
    square, dist = nearest_square(maze, hx, hy)
    apart = np.hypot(hx - bx, hy - by)
    with np.errstate(invalid="ignore"):
        # a missing body position makes `apart` NaN, which fails the comparison
        valid = (
            (square >= 0)
            & (dist <= params.max_outside)
            & ~is_bad
            & (apart <= params.max_head_body)
        )
    square = np.where(valid, square, -1).astype(np.int32)
    with np.errstate(invalid="ignore"):
        inside = valid & (doorway_clearance(maze, hx, hy, square) >= params.margin)
    return square, inside, gap_segments(valid, t, params.gap_s)


def _entry_frame(
    square: np.ndarray, gap_segment: np.ndarray, frame: int, target: int, floor: int
) -> int:
    """First frame of the run on which the head came into ``target``.

    Walks back from ``frame`` over frames in ``target`` and over frames without
    position in the same segment, not past ``floor``, then forward to the first
    frame that is in ``target``.
    """
    f = frame
    while f - 1 >= floor and (
        square[f - 1] == target
        or (square[f - 1] == -1 and gap_segment[f - 1] == gap_segment[frame])
    ):
        f -= 1
    while square[f] != target:
        f += 1
    return f


def _commit_events(
    square: np.ndarray, inside: np.ndarray, min_frames: int
) -> list[tuple[int, int]]:
    """``(frame, square)`` once the head was well inside a square for ``min_frames`` frames."""
    key = np.where(inside, square, -1)
    n = key.size
    if n == 0:
        return []
    change = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    lengths = np.diff(np.r_[change, n])
    return [
        (int(s + min_frames - 1), int(key[s]))
        for s, ln in zip(change, lengths, strict=True)
        if key[s] >= 0 and ln >= min_frames
    ]


def _find_visits(
    maze: RoseMaze,
    square: np.ndarray,
    inside: np.ndarray,
    gap_segment: np.ndarray,
    min_frames: int,
) -> list[dict]:
    """Visits in order: dicts with square, frames, break_before, segment_end and filled."""
    n = square.size
    visits: list[dict] = []
    cur, cur_seg = -1, -1
    for fc, c in _commit_events(square, inside, min_frames):
        s = int(gap_segment[fc])
        floor = visits[-1]["frame_in"] + 1 if visits else 0
        if cur == -1 or s != cur_seg:
            brk = BREAK_FIRST if cur == -1 else BREAK_GAP
            visits.append(_visit(c, _entry_frame(square, gap_segment, fc, c, floor), s, brk))
            cur, cur_seg = c, s
            continue
        if c == cur:
            continue
        hops = int(maze.dist[cur, c])
        f_in = _entry_frame(square, gap_segment, fc, c, floor)
        if hops > 2:
            visits.append(_visit(c, f_in, s, BREAK_JUMP))
            cur = c
            continue
        if hops == 2:
            path = maze.path(maze.cell_list[cur], maze.cell_list[c])
            assert path is not None  # the maze graph is connected
            # the square between is entered when the head last left the square before it
            was = np.flatnonzero(square[floor:f_in] == cur)
            f_mid = int(floor + was[-1] + 1) if was.size else floor
            f_mid = min(max(f_mid, floor), f_in)
            visits.append(_visit(maze.cell_to_idx[path[1]], f_mid, s, BREAK_NONE, filled=True))
            f_in = max(f_in, f_mid)
        visits.append(_visit(c, f_in, s, BREAK_NONE))
        cur = c
    has_pos = np.flatnonzero(square >= 0)
    for i, v in enumerate(visits):
        nxt = visits[i + 1] if i + 1 < len(visits) else None
        if nxt is not None and nxt["break_before"] == BREAK_NONE:
            v["frame_out"], v["segment_end"] = nxt["frame_in"], False
            continue
        hi = nxt["frame_in"] if nxt is not None else n
        last = has_pos[
            (has_pos >= v["frame_in"])
            & (has_pos < hi)
            & (gap_segment[has_pos] == v["gap_segment"])
        ]
        v["frame_out"] = int(last[-1]) + 1 if last.size else v["frame_in"] + 1
        v["segment_end"] = True
    return visits


def _visit(square: int, frame_in: int, gap_segment: int, brk: str, filled: bool = False) -> dict:
    """One visit record as used inside :func:`_find_visits`."""
    return {
        "square": int(square),
        "frame_in": int(frame_in),
        "gap_segment": int(gap_segment),
        "break_before": brk,
        "filled": filled,
    }


def build_route(
    maze: RoseMaze,
    t: npt.ArrayLike,
    head_x: npt.ArrayLike,
    head_y: npt.ArrayLike,
    body_x: npt.ArrayLike,
    body_y: npt.ArrayLike,
    bad: npt.ArrayLike | None = None,
    light_on: npt.ArrayLike | None = None,
    move_state: npt.ArrayLike | None = None,
    params: RouteParams = DEFAULT_PARAMS,
) -> Route:
    """Sequence of squares the head visited (see the module docstring for the rule).

    Args:
        maze: Maze graph.
        t: (N,) frame times in seconds.
        head_x: (N,) head x in maze units, not clipped to the outline.
        head_y: (N,) head y in maze units, not clipped to the outline.
        body_x: (N,) body centre x in maze units.
        body_y: (N,) body centre y in maze units.
        bad: (N,) frames to treat as without position (``bad_behav``).
        light_on: (N,) room lights on; the light columns are NaN without it.
        move_state: (N,) movement state codes of
            :mod:`hm2p.kinematics.movement_states`; the state columns are NaN
            without it.
        params: Route settings.

    Returns:
        The visits and the per-frame arrays they were made from.

    Visit columns: ``segment`` (rises by one at every break), ``square``
    (index into ``maze.cell_list``), ``col``, ``row``, ``type`` (node type),
    ``frame_in`` and ``frame_out`` (half-open), ``t_in``, ``t_out``,
    ``dwell_s``, ``from_square`` and ``to_square`` (-1 at a segment start or
    end), ``returns`` (left to the square it came from), ``filled``,
    ``break_before`` ("first", "gap", "jump" or ""), ``segment_end``,
    ``depth`` (how far past the doorway it came in by the head went, squares,
    up to 1.5; NaN at a segment start), ``body_entered`` (the body centre was
    in the square at some frame of the visit), ``light_at_entry``,
    ``frac_light``, ``frac_still``, ``frac_on_spot``, ``frac_travel``.
    """
    ta = np.asarray(t, dtype=np.float64).ravel()
    hx = np.asarray(head_x, dtype=np.float64).ravel()
    hy = np.asarray(head_y, dtype=np.float64).ravel()
    n = ta.size
    square, inside, gap_segment = frame_squares(
        maze, ta, hx, hy, body_x, body_y, bad=bad, params=params
    )
    raw = _find_visits(maze, square, inside, gap_segment, params.min_frames)
    body_sq, _ = nearest_square(maze, body_x, body_y)
    light = None if light_on is None else np.asarray(light_on, dtype=bool).ravel()
    state = None if move_state is None else np.asarray(move_state).ravel()
    rows: list[dict] = []
    segment = -1
    for i, v in enumerate(raw):
        a, b = v["frame_in"], max(v["frame_out"], v["frame_in"] + 1)
        start = v["break_before"] != BREAK_NONE
        segment += int(start)
        prev = -1 if start else raw[i - 1]["square"]
        nxt = -1 if v["segment_end"] else raw[i + 1]["square"]
        depth = np.nan
        if prev >= 0:
            dd = doorway_depth(maze, hx[a:b], hy[a:b], v["square"], prev)
            dd = dd[np.isfinite(dd) & (square[a:b] >= 0)]
            if dd.size:
                depth = float(np.clip(dd.max(), 0.0, MAX_DEPTH))
        col, row = maze.cell_list[v["square"]]
        t_out = float(ta[min(b, n - 1)])
        rows.append(
            {
                "segment": segment,
                "square": v["square"],
                "col": int(col),
                "row": int(row),
                "type": maze.node_types[(col, row)],
                "frame_in": a,
                "frame_out": b,
                "t_in": float(ta[a]),
                "t_out": t_out,
                "dwell_s": t_out - float(ta[a]),
                "from_square": prev,
                "to_square": nxt,
                "returns": bool(prev >= 0 and prev == nxt),
                "filled": bool(v["filled"]),
                "break_before": v["break_before"],
                "segment_end": bool(v["segment_end"]),
                "depth": depth,
                "body_entered": bool((body_sq[a:b] == v["square"]).any()),
                "light_at_entry": np.nan if light is None else float(light[a]),
                "frac_light": np.nan if light is None else float(light[a:b].mean()),
                "frac_still": np.nan if state is None else float((state[a:b] == STILL).mean()),
                "frac_on_spot": (
                    np.nan if state is None else float((state[a:b] == ON_THE_SPOT).mean())
                ),
                "frac_travel": (
                    np.nan if state is None else float((state[a:b] == TRAVELLING).mean())
                ),
            }
        )
    return Route(
        visits=pd.DataFrame(rows, columns=VISIT_COLUMNS),
        square=square,
        inside=inside,
        gap_segment=gap_segment,
        n_gap_breaks=sum(v["break_before"] == BREAK_GAP for v in raw),
        n_jump_breaks=sum(v["break_before"] == BREAK_JUMP for v in raw),
    )


def remove_peeks(
    visits: pd.DataFrame, peek_depth: float = DEFAULT_PARAMS.peek_depth
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Take the peeks out of a route.

    A peek is a visit that left to the square it came from (``returns``), is
    not a filled-in square, and in which the head went less than ``peek_depth``
    of a square past the doorway. The stay in the square the peek was made
    from carries on through the peek, and the return to it is joined to that
    stay.

    Args:
        visits: Visits from :func:`build_route`.
        peek_depth: Depth below which a there-and-back visit is a peek.

    Returns:
        ``(route, peeks)``. ``route`` has one row per stay in a square
        (:data:`ROUTE_COLUMNS`), with ``n_peeks`` made during the stay.
        ``peeks`` has one row per peek (:data:`PEEK_COLUMNS`); ``route_index``
        is the row of ``route`` it was made from.
    """
    out: list[dict] = []
    peeks: list[dict] = []
    after_peek = False
    for r in visits.to_dict("records"):
        continues = bool(out) and r["break_before"] == BREAK_NONE
        if continues and after_peek and out[-1]["square"] == r["square"]:
            # the return from a peek: the same stay carries on
            out[-1]["frame_out"], out[-1]["t_out"] = r["frame_out"], r["t_out"]
            out[-1]["segment_end"] = r["segment_end"]
            after_peek = False
            continue
        is_peek = (
            continues
            and r["returns"]
            and not r["filled"]
            and np.isfinite(r["depth"])
            and r["depth"] < peek_depth
        )
        if is_peek:
            peeks.append(
                {
                    "route_index": len(out) - 1,
                    "from_square": out[-1]["square"],
                    "square": r["square"],
                    "frame_in": r["frame_in"],
                    "frame_out": r["frame_out"],
                    "t_in": r["t_in"],
                    "depth": r["depth"],
                }
            )
            out[-1]["frame_out"], out[-1]["t_out"] = r["frame_out"], r["t_out"]
            out[-1]["n_peeks"] += 1
            after_peek = True
            continue
        after_peek = False
        out.append({**{k: r[k] for k in ROUTE_COLUMNS if k != "n_peeks"}, "n_peeks": 0})
    return pd.DataFrame(out, columns=ROUTE_COLUMNS), pd.DataFrame(peeks, columns=PEEK_COLUMNS)


def route_stats(route: Route, bad: npt.ArrayLike | None = None) -> dict[str, float]:
    """Counts that describe how the route rule behaved on one recording.

    Args:
        route: Result of :func:`build_route`.
        bad: (N,) frames marked as bad behaviour; the frame fractions are over
            the other frames.

    Returns:
        Dict with ``n_visits``, ``n_moves`` (visits that are not a segment
        start), ``n_segments``, ``n_gap_breaks``, ``n_jump_breaks``,
        ``n_filled``, ``position_frac`` (frames with a position),
        ``route_frac`` (frames inside a visit), ``n_returns``,
        ``n_returns_under_half_s``, ``n_squares``, ``median_dwell_s``,
        ``body_entered_dead_end`` and ``body_entered_other`` (share of visits
        the body centre also entered).
    """
    v = route.visits
    n = route.square.size
    good = np.ones(n, dtype=bool) if bad is None else ~np.asarray(bad, dtype=bool).ravel()
    in_route = np.zeros(n, dtype=bool)
    for a, b in zip(v["frame_in"], v["frame_out"], strict=True):
        in_route[a:b] = True
    dead = (v["type"] == "dead_end").to_numpy()
    entered = v["body_entered"].to_numpy(dtype=bool)
    returns = v["returns"].to_numpy(dtype=bool)
    dwell = v["dwell_s"].to_numpy(dtype=np.float64)

    def share(mask: np.ndarray) -> float:
        return float(entered[mask].mean()) if mask.any() else float("nan")

    return {
        "n_visits": float(len(v)),
        "n_moves": float((v["break_before"] == BREAK_NONE).sum()),
        "n_segments": float((v["break_before"] != BREAK_NONE).sum()),
        "n_gap_breaks": float(route.n_gap_breaks),
        "n_jump_breaks": float(route.n_jump_breaks),
        "n_filled": float(v["filled"].sum()),
        "position_frac": float((route.square >= 0)[good].mean()) if good.any() else float("nan"),
        "route_frac": float(in_route[good].mean()) if good.any() else float("nan"),
        "n_returns": float(returns.sum()),
        "n_returns_under_half_s": float((returns & (dwell < 0.5)).sum()),
        "n_squares": float(v["square"].nunique()),
        "median_dwell_s": float(np.median(dwell)) if len(v) else float("nan"),
        "body_entered_dead_end": share(dead),
        "body_entered_other": share(~dead),
    }
