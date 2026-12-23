"""Synthetic head tracks through the maze, for the route tests (tests only)."""

from __future__ import annotations

import numpy as np

FPS = 30.0
# mm = MM_PER_SQUARE * maze + offset, the inverse of the map stage 3 applies
MM_PER_SQUARE = 70.0
MM_OFFSET = (40.0, 25.0)


def centre(cell: tuple[int, int]) -> tuple[float, float]:
    """Centre of a maze square in maze units."""
    return (cell[0] + 0.5, cell[1] + 0.5)


def path(
    points: list[tuple[float, float]], frames_per_unit: int = 10, hold: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Positions along straight lines between ``points``, ``frames_per_unit`` frames per square.

    The track stays ``hold`` extra frames at every point.
    """
    xs = [points[0][0]] * (hold + 1)
    ys = [points[0][1]] * (hold + 1)
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:], strict=True):
        n = max(1, round(frames_per_unit * (abs(x1 - x0) + abs(y1 - y0))))
        for k in range(1, n + 1):
            xs.append(x0 + (x1 - x0) * k / n)
            ys.append(y0 + (y1 - y0) * k / n)
        xs += [x1] * hold
        ys += [y1] * hold
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def walk(
    cells: list[tuple[int, int]], frames_per_unit: int = 10, hold: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Track through the centres of ``cells`` in order."""
    return path([centre(c) for c in cells], frames_per_unit, hold)


def times(n: int, fps: float = FPS) -> np.ndarray:
    """Frame times of ``n`` frames."""
    return np.arange(n) / fps


def kinematics(x: np.ndarray, y: np.ndarray, fps: float = FPS) -> dict:
    """Arrays like those of ``kinematics.h5`` for a head track in maze units.

    The body centre trails the head by 0.2 squares along x and its position
    is given in mm and, clipped to the maze box, in maze units.
    """
    n = x.size
    bx, by = x - 0.2, y.copy()
    to_mm = lambda v, o: MM_PER_SQUARE * v + o  # noqa: E731
    t = times(n, fps)
    return {
        "frame_times": t,
        "x_head_mm": to_mm(x, MM_OFFSET[0]),
        "y_head_mm": to_mm(y, MM_OFFSET[1]),
        "x_body_mm": to_mm(bx, MM_OFFSET[0]),
        "y_body_mm": to_mm(by, MM_OFFSET[1]),
        "x_maze": np.clip(bx, 0.0, 7.0).astype(np.float32),
        "y_maze": np.clip(by, 0.0, 5.0).astype(np.float32),
        "light_on": (t // 2).astype(int) % 2 == 0,
        "bad_behav": np.zeros(n, dtype=bool),
        "move_state": np.full(n, 2, dtype=np.uint8),
        "hd_deg": np.zeros(n),
    }
