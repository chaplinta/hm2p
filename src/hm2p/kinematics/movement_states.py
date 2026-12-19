"""Movement state per camera frame: still, moving on the spot, or travelling.

The frame-by-frame speed of stage 3 (:func:`hm2p.kinematics.compute.compute_speed_from_position`)
is the gradient of a position that has only passed a 3-point median filter. At
the pose rate of about 33 frames per second, tracking jitter of 1 to 2 mm per
frame is then 3 to 6 cm/s of speed, so a threshold on that speed changes state
every few frames. This module classifies movement from two smoother measures:

- **head speed**: speed of the head position after a Savitzky-Golay filter
  (:data:`MovementStateParams.smooth_window_s`). The head moves whenever the
  animal does anything, so a low head speed means the animal is still.
- **net displacement**: the distance between the body positions half a
  displacement window before and after the frame. Movement that does not take
  the animal anywhere (head scanning, turning, shuffling) has a small net
  displacement whatever its speed.

Rule, per frame:

==============  ==========================================================  ====
state           definition                                                  code
==============  ==========================================================  ====
still           head speed below ``still_head_speed_cm_s``                  0
on the spot     not still, net displacement below ``travel_displacement``   1
travelling      not still, net displacement at or above it                  2
unknown         head or body position missing near the frame                255
==============  ==========================================================  ====

Runs of one state shorter than ``min_duration_s`` are then given to the state
before them, so that states are not interrupted by single frames.

The boundary between still and not still follows head speed and is located to
about the smoothing window. The boundary between on the spot and travelling
follows net displacement and is located to about half the displacement window.

The default limits were chosen on 2026-12-19 from 108 video half-clips of
1.5 s (four sessions, both fibres and both cell types) labelled by eye as
still, head or posture movement, turning on the spot, or travelling. With head
or posture movement and turning merged as "on the spot", the state of most
frames of a half-clip equals its label in 85 of 107 half-clips (79 %; one
half-clip has no known state). The limits were chosen on the same clips, so
this is not a held-out figure; agreement is 76 to 79 % for still limits of 1.0
to 1.75 cm/s and travel limits of 1.25 to 2.0 cm, and 69 to 73 % with a
displacement window of 1 s. A Gaussian hidden Markov model on the same
measures agreed in 68 % and did not separate head movement from turning; see
``docs/qc-reports.md``, "Movement states".

The inputs are the head and body positions of stage 3, which are 1-D arrays
derived from several keypoints and no longer part of the ``movement`` pose
dataset, so ``scipy.signal.savgol_filter`` is applied to them directly.

References
----------
Savitzky & Golay. 1964. "Smoothing and differentiation of data by simplified
least squares procedures." Analytical Chemistry 36:1627-1639.
doi:10.1021/ac60214a047 (``scipy.signal.savgol_filter``)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace

import numpy as np
import numpy.typing as npt
from scipy.signal import savgol_filter

__all__ = [
    "DEFAULT_PARAMS",
    "ON_THE_SPOT",
    "STATE_NAMES",
    "STILL",
    "TRAVELLING",
    "UNKNOWN",
    "MovementStateParams",
    "bout_table",
    "classify_frames",
    "enforce_min_duration",
    "fill_short_gaps",
    "movement_states",
    "net_displacement",
    "params_from_mapping",
    "smoothed_speed",
    "state_fractions",
]

STILL = 0
ON_THE_SPOT = 1
TRAVELLING = 2
UNKNOWN = 255
STATE_NAMES: dict[int, str] = {
    STILL: "still",
    ON_THE_SPOT: "on_the_spot",
    TRAVELLING: "travelling",
    UNKNOWN: "unknown",
}


@dataclass(frozen=True)
class MovementStateParams:
    """Limits of the movement-state rule.

    Attributes
    ----------
    smooth_window_s
        Length of the Savitzky-Golay window applied to positions.
    smooth_polyorder
        Order of the Savitzky-Golay polynomial.
    displacement_window_s
        Time span over which net displacement of the body is measured.
    still_head_speed_cm_s
        Head speed below which a frame is still.
    travel_displacement_cm
        Net displacement at or above which a frame that is not still is
        travelling.
    min_duration_s
        Shortest run of one state that is kept.
    max_gap_s
        Longest stretch of missing position that is bridged by linear
        interpolation; frames near longer gaps are unknown.
    """

    smooth_window_s: float = 0.33
    smooth_polyorder: int = 2
    displacement_window_s: float = 2.0
    still_head_speed_cm_s: float = 1.5
    travel_displacement_cm: float = 1.5
    min_duration_s: float = 0.5
    max_gap_s: float = 0.5

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if name != "smooth_polyorder" and not value > 0:
                raise ValueError(f"{name} must be positive; got {value}")
        if self.smooth_polyorder < 1:
            raise ValueError(f"smooth_polyorder must be at least 1; got {self.smooth_polyorder}")


DEFAULT_PARAMS = MovementStateParams()


def params_from_mapping(
    values: Mapping[str, object] | None, base: MovementStateParams = DEFAULT_PARAMS
) -> MovementStateParams:
    """Limits from a mapping of field names to values (configuration file).

    Fields that are not named keep their value in *base*.

    Raises
    ------
    ValueError
        For a name that is not a field of :class:`MovementStateParams`, a
        value that is not a number (``smooth_polyorder``: a whole number), or
        a value that is not above 0.
    """
    if not values:
        return base
    known = {f.name for f in fields(base)}
    changes: dict[str, float | int] = {}
    for name, value in values.items():
        if name not in known:
            raise ValueError(
                f"unknown movement-state limit {name!r}; known limits: {', '.join(sorted(known))}"
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"movement-state limit {name} must be a number, got {value!r}")
        if name == "smooth_polyorder":
            if value != int(value):
                raise ValueError(f"smooth_polyorder must be a whole number, got {value!r}")
            changes[name] = int(value)
        else:
            changes[name] = float(value)
    return replace(base, **changes)  # type: ignore[arg-type]


def _frame_interval(frame_times: npt.ArrayLike) -> float:
    """Mean interval between frames (s); frame times must increase."""
    t = np.asarray(frame_times, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2:
        raise ValueError("frame_times must be 1-D with at least two entries")
    if not np.all(np.diff(t) > 0):
        raise ValueError("frame_times must be strictly increasing")
    return float((t[-1] - t[0]) / (len(t) - 1))


def _window_frames(window_s: float, dt: float, polyorder: int) -> int:
    """Odd number of frames closest to ``window_s``, at least ``polyorder + 2``."""
    n = max(int(round(window_s / dt)), polyorder + 2)
    return n if n % 2 else n + 1


def fill_short_gaps(
    values: npt.ArrayLike, max_gap_frames: int
) -> tuple[np.ndarray, npt.NDArray[np.bool_]]:
    """Interpolate over missing values and report which frames lie in long gaps.

    Parameters
    ----------
    values : (n,) float
        Signal with NaN where it is missing.
    max_gap_frames : int
        Longest run of missing frames that counts as bridged.

    Returns
    -------
    filled : (n,) float64
        Signal with every gap linearly interpolated (edges held constant). All
        NaN if the signal has no finite value.
    long_gap : (n,) bool
        True for frames inside a run of missing values longer than
        ``max_gap_frames``.
    """
    v = np.asarray(values, dtype=np.float64).copy()
    missing = ~np.isfinite(v)
    long_gap = np.zeros(len(v), dtype=bool)
    if not missing.any():
        return v, long_gap
    if missing.all():
        return v, np.ones(len(v), dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[0, missing.astype(np.int8), 0]) != 0)
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if stop - start > max_gap_frames:
            long_gap[start:stop] = True
    good = np.flatnonzero(~missing)
    v[missing] = np.interp(np.flatnonzero(missing), good, v[good])
    return v, long_gap


def smoothed_speed(
    x_mm: npt.ArrayLike,
    y_mm: npt.ArrayLike,
    frame_times: npt.ArrayLike,
    window_s: float = DEFAULT_PARAMS.smooth_window_s,
    polyorder: int = DEFAULT_PARAMS.smooth_polyorder,
) -> np.ndarray:
    """Speed (cm/s) of a position smoothed with a Savitzky-Golay filter.

    The positions are smoothed, then differentiated against the frame times
    with ``np.gradient``, so unequal frame intervals are handled. The inputs
    must not contain NaN (see :func:`fill_short_gaps`).

    Returns
    -------
    (n,) float64
    """
    t = np.asarray(frame_times, dtype=np.float64)
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    if not (len(x) == len(y) == len(t)):
        raise ValueError("x_mm, y_mm and frame_times differ in length")
    window = _window_frames(window_s, _frame_interval(t), polyorder)
    if len(t) < window:
        raise ValueError(f"need at least {window} frames; got {len(t)}")
    xs = savgol_filter(x, window, polyorder)
    ys = savgol_filter(y, window, polyorder)
    return np.hypot(np.gradient(xs, t), np.gradient(ys, t)) / 10.0


def net_displacement(
    x_mm: npt.ArrayLike,
    y_mm: npt.ArrayLike,
    frame_times: npt.ArrayLike,
    window_s: float = DEFAULT_PARAMS.displacement_window_s,
    smooth_window_s: float = DEFAULT_PARAMS.smooth_window_s,
    polyorder: int = DEFAULT_PARAMS.smooth_polyorder,
) -> np.ndarray:
    """Distance (cm) between the smoothed positions half a window before and after.

    At the ends of the recording the window is cut at the first or last frame,
    so the displacement there is measured over less time.

    Returns
    -------
    (n,) float64
    """
    t = np.asarray(frame_times, dtype=np.float64)
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    if not (len(x) == len(y) == len(t)):
        raise ValueError("x_mm, y_mm and frame_times differ in length")
    dt = _frame_interval(t)
    window = _window_frames(smooth_window_s, dt, polyorder)
    if len(t) < window:
        raise ValueError(f"need at least {window} frames; got {len(t)}")
    xs = savgol_filter(x, window, polyorder)
    ys = savgol_filter(y, window, polyorder)
    half = max(1, int(round(window_s / 2.0 / dt)))
    idx = np.arange(len(t))
    before = np.clip(idx - half, 0, len(t) - 1)
    after = np.clip(idx + half, 0, len(t) - 1)
    return np.hypot(xs[after] - xs[before], ys[after] - ys[before]) / 10.0


def classify_frames(
    head_speed_cm_s: npt.ArrayLike,
    displacement_cm: npt.ArrayLike,
    params: MovementStateParams = DEFAULT_PARAMS,
) -> npt.NDArray[np.uint8]:
    """State code per frame from head speed and net displacement.

    Frames where either measure is NaN are :data:`UNKNOWN`.
    """
    speed = np.asarray(head_speed_cm_s, dtype=np.float64)
    disp = np.asarray(displacement_cm, dtype=np.float64)
    if speed.shape != disp.shape:
        raise ValueError("head_speed_cm_s and displacement_cm differ in shape")
    state = np.full(speed.shape, ON_THE_SPOT, dtype=np.uint8)
    state[disp >= params.travel_displacement_cm] = TRAVELLING
    state[speed < params.still_head_speed_cm_s] = STILL
    state[~np.isfinite(speed) | ~np.isfinite(disp)] = UNKNOWN
    return state


def _runs(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and stop (exclusive) indices of the runs of equal values."""
    change = np.flatnonzero(np.diff(states) != 0) + 1
    return np.r_[0, change], np.r_[change, len(states)]


def enforce_min_duration(states: npt.ArrayLike, min_frames: int) -> npt.NDArray[np.uint8]:
    """Give runs shorter than ``min_frames`` to the state before them.

    Runs are handled from the shortest up, one at a time, and the runs are
    found again after each change, so two short neighbours merge into their
    surroundings instead of swapping. A short run at the start is given to the
    state after it. :data:`UNKNOWN` runs are kept whatever their length and do
    not take over short runs beside them; a short run between two unknown runs
    is kept.
    """
    out = np.asarray(states, dtype=np.uint8).copy()
    if min_frames <= 1 or len(out) == 0:
        return out
    while True:
        start, stop = _runs(out)
        length = stop - start
        short = np.flatnonzero((length < min_frames) & (out[start] != UNKNOWN))
        target = -1
        for i in short[np.argsort(length[short], kind="stable")]:
            before = out[start[i] - 1] if i > 0 else UNKNOWN
            after = out[stop[i]] if i < len(start) - 1 else UNKNOWN
            new = before if before != UNKNOWN else after
            if new != UNKNOWN:
                out[start[i] : stop[i]] = new
                target = int(i)
                break
        if target < 0:
            return out


def movement_states(
    x_body_mm: npt.ArrayLike,
    y_body_mm: npt.ArrayLike,
    x_head_mm: npt.ArrayLike,
    y_head_mm: npt.ArrayLike,
    frame_times: npt.ArrayLike,
    params: MovementStateParams = DEFAULT_PARAMS,
) -> dict[str, np.ndarray]:
    """Movement state and the measures it is based on, per camera frame.

    Parameters
    ----------
    x_body_mm, y_body_mm, x_head_mm, y_head_mm : (n,) float
        Body and head position in mm; NaN where not reported.
    frame_times : (n,) float
        Frame times in seconds, strictly increasing.
    params : MovementStateParams

    Returns
    -------
    dict
        ``"move_state"`` (n,) uint8 state codes;
        ``"speed_head_smooth_cm_s"``, ``"speed_body_smooth_cm_s"``,
        ``"net_displacement_cm"`` (n,) float32, NaN where the state is unknown.
    """
    t = np.asarray(frame_times, dtype=np.float64)
    dt = _frame_interval(t)
    max_gap = int(round(params.max_gap_s / dt))
    filled = []
    unknown = np.zeros(len(t), dtype=bool)
    for arr in (x_body_mm, y_body_mm, x_head_mm, y_head_mm):
        if len(np.asarray(arr)) != len(t):
            raise ValueError("positions and frame_times differ in length")
        values, long_gap = fill_short_gaps(arr, max_gap)
        filled.append(values)
        unknown |= long_gap
    nan = np.full(len(t), np.nan, dtype=np.float32)
    if unknown.all():
        return {
            "move_state": np.full(len(t), UNKNOWN, dtype=np.uint8),
            "speed_head_smooth_cm_s": nan,
            "speed_body_smooth_cm_s": nan.copy(),
            "net_displacement_cm": nan.copy(),
        }
    xb, yb, xh, yh = filled
    smooth = (params.smooth_window_s, params.smooth_polyorder)
    head = smoothed_speed(xh, yh, t, *smooth)
    body = smoothed_speed(xb, yb, t, *smooth)
    disp = net_displacement(xb, yb, t, params.displacement_window_s, *smooth)
    # a frame is unknown if a long gap lies inside the windows it was computed from
    reach = max(
        _window_frames(params.smooth_window_s, dt, params.smooth_polyorder) // 2,
        int(round(params.displacement_window_s / 2.0 / dt)),
    )
    near_gap = np.convolve(unknown.astype(np.float64), np.ones(2 * reach + 1), mode="same") > 0
    for arr in (head, body, disp):
        arr[near_gap] = np.nan
    state = classify_frames(head, disp, params)
    state = enforce_min_duration(state, int(round(params.min_duration_s / dt)))
    return {
        "move_state": state,
        "speed_head_smooth_cm_s": head.astype(np.float32),
        "speed_body_smooth_cm_s": body.astype(np.float32),
        "net_displacement_cm": disp.astype(np.float32),
    }


def bout_table(states: npt.ArrayLike, frame_times: npt.ArrayLike) -> dict[str, np.ndarray]:
    """Runs of one state as a table.

    Returns
    -------
    dict
        ``"state"`` (m,) uint8, ``"start_frame"`` and ``"stop_frame"`` (m,)
        int64 (stop exclusive), ``"start_s"`` and ``"duration_s"`` (m,)
        float64. The duration of a run is the time from its first frame to the
        first frame of the next run (to the last frame for the final run).
    """
    s = np.asarray(states, dtype=np.uint8)
    t = np.asarray(frame_times, dtype=np.float64)
    if len(s) != len(t):
        raise ValueError("states and frame_times differ in length")
    if len(s) == 0:
        empty = np.empty(0)
        return {
            "state": empty.astype(np.uint8),
            "start_frame": empty.astype(np.int64),
            "stop_frame": empty.astype(np.int64),
            "start_s": empty.astype(np.float64),
            "duration_s": empty.astype(np.float64),
        }
    start, stop = _runs(s)
    end_time = t[np.minimum(stop, len(t) - 1)]
    return {
        "state": s[start],
        "start_frame": start.astype(np.int64),
        "stop_frame": stop.astype(np.int64),
        "start_s": t[start],
        "duration_s": end_time - t[start],
    }


def state_fractions(states: npt.ArrayLike) -> dict[str, float]:
    """Share of frames in each state, by name (0.0 for an empty array)."""
    s = np.asarray(states)
    return {
        name: float(np.mean(s == code)) if len(s) else 0.0 for code, name in STATE_NAMES.items()
    }
