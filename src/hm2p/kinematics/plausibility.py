"""Rules under which stage 3 does not report head direction or position.

The tracker fails in a few recurring situations (checked against the video,
docs/qc-reports.md, "Implausible speeds"): head and tail exchanged on a
stretched animal, head keypoints placed on the body, the animal partly out
of view at the edge of the arena, behind a wall or under the cable, curled
postures. In those frames the keypoints pass the likelihood cut-off and lie
on the animal, so neither the cut-off nor the filter for keypoints off the
animal removes them, and head direction and position jump.

These rules do not correct such frames. They set the affected value to NaN
where the evidence for it is weak, and record why:

1. Agreement (:func:`robust_circular_fusion`): head direction is the mean of
   the estimates that agree with each other. Where two or more estimates
   exist in a frame, at least two must agree. Where only one exists (mostly
   frames with the nose hidden) it is reported as it is: there is nothing to
   compare it with.
2. Excursion (:func:`excursion_mask`): a jump of head direction that is
   reversed within a few seconds marks the frames in between.
3. Support: body position needs at least two body keypoints (applied in
   ``hm2p.kinematics.compute``). Head position is reported from one of its
   three estimates by default (``min_head_estimates``).
4. Speed gate (:func:`gate_until_clear`): what is still faster than a limit
   is removed with a few frames either side, and the limit is applied again
   to the speed recomputed without those frames.

The defaults were chosen on a trial over all 26 sessions (2026-12-04,
docs/qc-reports.md, "Implausible speeds"). Requiring two estimates in every
frame for head direction and for head position removed the same fast frames
but about twice as many frames in the sessions with a hidden nose, so a lone
estimate is accepted by default.

No published method is implemented here; the rules are simple consistency
checks on the tracker output.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

REASON_OK = 0
REASON_TOO_FEW = 1  # too few keypoints or estimates
REASON_DISAGREE = 2  # head-direction estimates do not agree
REASON_EXCURSION = 3  # head-direction jump that is reversed within a few seconds
REASON_SPEED = 4  # faster than the limit, with padding
REASON_NAMES: dict[int, str] = {
    REASON_OK: "ok",
    REASON_TOO_FEW: "too_few",
    REASON_DISAGREE: "disagree",
    REASON_EXCURSION: "excursion",
    REASON_SPEED: "speed",
}


@dataclass(frozen=True)
class PlausibilityLimits:
    """Limits of the stage 3 plausibility rules.

    Attributes:
        hd_max_dev_deg: An estimate further than this from the mean of the
            kept estimates does not agree with them.
        hd_min_agree: Fewest agreeing estimates for head direction to be
            reported.
        hd_allow_single: Report head direction also where exactly one
            estimate is usable in a frame (nothing to compare it with).
        excursion_jump_deg: Change of head direction that counts as a jump.
        excursion_jump_frames: A jump happens within this many frames.
        excursion_return_deg: Head direction is "back" when it is within this
            of its value before the jump.
        excursion_max_s: Longest excursion that is removed.
        min_body_keypoints: Fewest body keypoints for a body position.
        min_head_estimates: Fewest head-position estimates for a head position.
        max_body_speed_cm_s: Speed limit of the body position.
        max_head_speed_cm_s: Speed limit of the head position.
        max_ahv_deg_s: Limit of the angular head velocity.
        gate_pad_frames: Frames removed either side of a frame over a limit.
    """

    hd_max_dev_deg: float = 30.0
    hd_min_agree: int = 2
    hd_allow_single: bool = True
    excursion_jump_deg: float = 100.0
    excursion_jump_frames: int = 3
    excursion_return_deg: float = 60.0
    excursion_max_s: float = 3.0
    min_body_keypoints: int = 2
    min_head_estimates: int = 1
    max_body_speed_cm_s: float = 100.0
    max_head_speed_cm_s: float = 150.0
    max_ahv_deg_s: float = 1500.0
    gate_pad_frames: int = 2


DEFAULT_LIMITS = PlausibilityLimits()

# limits that may be 0 (all other numeric limits must be above 0)
_MAY_BE_ZERO = frozenset({"gate_pad_frames"})


def limits_from_mapping(
    values: Mapping[str, object] | None, base: PlausibilityLimits = DEFAULT_LIMITS
) -> PlausibilityLimits:
    """Limits from a mapping of field names to values (configuration, command line).

    Fields that are not named keep their value in *base*.

    Args:
        values: ``{field name: value}``; None or empty returns *base*.
        base: Limits the named fields are changed in.

    Returns:
        The limits with the named fields replaced.

    Raises:
        ValueError: For a name that is not a field of
            :class:`PlausibilityLimits`, a value of the wrong kind (a switch
            that is not true or false, a count that is not a whole number),
            or a limit that is not above 0 (``gate_pad_frames`` may be 0).
    """
    if not values:
        return base
    kinds = {f.name: type(getattr(base, f.name)) for f in fields(base)}
    changes: dict[str, bool | int | float] = {}
    for name, value in values.items():
        if name not in kinds:
            raise ValueError(
                f"unknown plausibility limit {name!r}; known limits: {', '.join(sorted(kinds))}"
            )
        kind = kinds[name]
        if kind is bool:
            if not isinstance(value, bool):
                raise ValueError(f"plausibility limit {name} must be true or false, got {value!r}")
            changes[name] = value
            continue
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"plausibility limit {name} must be a number, got {value!r}")
        number = float(value)
        if not np.isfinite(number) or number < 0 or (number == 0 and name not in _MAY_BE_ZERO):
            raise ValueError(f"plausibility limit {name} must be above 0, got {value!r}")
        if kind is int:
            if number != int(number):
                raise ValueError(
                    f"plausibility limit {name} must be a whole number, got {value!r}"
                )
            changes[name] = int(number)
        else:
            changes[name] = number
    return replace(base, **changes)  # type: ignore[arg-type]


def wrap_deg(a: npt.ArrayLike) -> np.ndarray:
    """Angles in degrees wrapped to [-180, 180)."""
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _weighted_circular_mean(est_rad: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted circular mean in degrees over axis 0; NaN where the weights sum to 0."""
    s = np.sum(w * np.sin(est_rad), axis=0)
    c = np.sum(w * np.cos(est_rad), axis=0)
    mean = np.degrees(np.arctan2(s, c))
    mean[np.sum(w, axis=0) <= 0] = np.nan
    return mean


def robust_circular_fusion(
    estimates: npt.ArrayLike,
    weights: npt.ArrayLike,
    max_dev_deg: float = DEFAULT_LIMITS.hd_max_dev_deg,
    min_agree: int = DEFAULT_LIMITS.hd_min_agree,
    allow_single: bool = DEFAULT_LIMITS.hd_allow_single,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean of the angle estimates that agree with each other, per frame.

    Starting from all usable estimates (finite, weight above 0), the estimate
    furthest from the weighted circular mean is dropped while it is more than
    *max_dev_deg* from that mean, until *min_agree* estimates are left. The
    result is the weighted circular mean of the kept estimates, reported when
    at least *min_agree* of them lie within *max_dev_deg* of it.

    Two cases are not reported although two estimates agree: the dropped
    estimates agree with each other as well and are as many as the kept ones
    (a tie, which this function cannot decide).

    When fewer than *min_agree* estimates are usable in any frame at all (a
    tracker without the keypoints), the requirement is lowered to that
    number, so that data with one estimate are still reported.

    Args:
        estimates: (K, N) angles in degrees (any wrapping), NaN where missing.
        weights: (K, N) weights; an estimate with weight <= 0 is not used.
        max_dev_deg: Largest distance from the mean for an estimate to agree.
        min_agree: Fewest agreeing estimates for a frame to be reported.
        allow_single: Report a frame with exactly one usable estimate as that
            estimate. Frames with two or more usable estimates still need
            *min_agree* of them to agree.

    Returns:
        Tuple of

        - fused: (N,) float64 in [0, 360), NaN where not reported
        - n_agree: (N,) int8, number of estimates the mean was taken from
        - reason: (N,) uint8, ``REASON_OK``, ``REASON_TOO_FEW`` (fewer usable
          estimates than required) or ``REASON_DISAGREE``
    """
    est = np.asarray(estimates, dtype=np.float64)
    w0 = np.asarray(weights, dtype=np.float64)
    if est.ndim != 2 or est.shape != w0.shape:
        raise ValueError(f"estimates and weights must both be (K, N), got {est.shape}, {w0.shape}")
    if not max_dev_deg > 0:
        raise ValueError(f"max_dev_deg must be positive, got {max_dev_deg}")
    k, n = est.shape
    usable = np.isfinite(est) & np.isfinite(w0) & (w0 > 0)
    w0 = np.where(usable, w0, 0.0)
    rad = np.deg2rad(np.where(usable, est, 0.0))
    n_usable = usable.sum(axis=0)
    need = min(int(min_agree), int(usable.any(axis=1).sum())) if n else int(min_agree)
    need = max(need, 1)

    w = w0.copy()
    cols = np.arange(n)
    for _ in range(max(k - need, 0)):
        mean = _weighted_circular_mean(rad, w)
        dev = np.abs(wrap_deg(est - mean))
        dev[w <= 0] = -np.inf
        dev[:, ~np.isfinite(mean)] = -np.inf
        worst = np.argmax(dev, axis=0)
        drop = (dev[worst, cols] > max_dev_deg) & ((w > 0).sum(axis=0) > need)
        w[worst[drop], cols[drop]] = 0.0

    mean = _weighted_circular_mean(rad, w)
    kept = w > 0
    agree = kept & (np.abs(wrap_deg(est - mean)) <= max_dev_deg)
    n_agree = agree.sum(axis=0)
    ok = n_agree >= need

    # a tie: the dropped estimates agree with each other and are as many
    dropped = usable & ~kept
    w_drop = np.where(dropped, w0, 0.0)
    mean_drop = _weighted_circular_mean(rad, w_drop)
    agree_drop = dropped & (np.abs(wrap_deg(est - mean_drop)) <= max_dev_deg)
    n_drop_agree = agree_drop.sum(axis=0)
    tie = ok & (n_drop_agree >= n_agree) & (n_drop_agree >= 2)
    ok &= ~tie
    if allow_single:
        single = n_usable == 1
        ok |= single
        n_agree = np.where(single, 1, n_agree)

    fused = np.where(ok, mean % 360.0, np.nan)
    reason = np.full(n, REASON_OK, dtype=np.uint8)
    reason[~ok] = REASON_DISAGREE
    reason[(n_usable < need) & ~ok] = REASON_TOO_FEW
    return fused, np.where(ok, n_agree, 0).astype(np.int8), reason


def _circular_mean_deg(values: np.ndarray) -> float:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return float("nan")
    r = np.deg2rad(v)
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def excursion_mask(
    hd_deg: npt.ArrayLike,
    max_frames: int,
    jump_deg: float = DEFAULT_LIMITS.excursion_jump_deg,
    return_deg: float = DEFAULT_LIMITS.excursion_return_deg,
    jump_frames: int = DEFAULT_LIMITS.excursion_jump_frames,
) -> np.ndarray:
    """Frames between a jump of head direction and the jump that reverses it.

    A jump is a change of more than *jump_deg* within *jump_frames* frames.
    Where head direction, after a jump, is back within *return_deg* of its
    value before the jump no more than *max_frames* frames later, and comes
    back by a jump, the frames from the first jump to the end of the second
    are marked. A jump that is not reversed in that time is left alone: it
    cannot be decided which side of it is wrong, or whether it is a turn.

    Args:
        hd_deg: (N,) head direction in degrees (wrapped or not), NaN allowed.
        max_frames: Longest excursion, in frames, that is marked.
        jump_deg: Smallest change that counts as a jump.
        return_deg: Largest distance from the value before the jump for head
            direction to count as back.
        jump_frames: Largest number of frames a jump takes.

    Returns:
        (N,) bool mask of the frames to remove.
    """
    hd = np.asarray(hd_deg, dtype=np.float64).ravel()
    n = hd.size
    mask = np.zeros(n, dtype=bool)
    if n <= jump_frames or max_frames < 1:
        return mask
    is_jump = np.zeros(n, dtype=bool)
    for lag in range(1, int(jump_frames) + 1):
        with np.errstate(invalid="ignore"):
            d = np.abs(wrap_deg(hd[lag:] - hd[:-lag])) > jump_deg  # NaN compares False
        is_jump[lag:] |= d
    edges = np.diff(np.r_[0, is_jump.astype(np.int8), 0])
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)  # exclusive
    if starts.size == 0:
        return mask
    # value before each jump (frames that no comparison of the jump reaches
    # back to) and after it
    before = np.array(
        [
            _circular_mean_deg(hd[max(0, s - jump_frames - 2) : max(1, s - jump_frames + 1)])
            for s in starts.tolist()
        ]
    )
    after = np.array([_circular_mean_deg(hd[max(0, e - 1) : e + 2]) for e in ends.tolist()])

    i = 0
    while i < starts.size:
        ref = before[i]
        if not np.isfinite(ref):
            i += 1
            continue
        first = max(0, starts[i] - jump_frames + 1)
        # the jump itself ends where it began: a glitch of a few frames
        if np.isfinite(after[i]) and abs(wrap_deg(after[i] - ref)) < return_deg:
            mask[first : ends[i]] = True
            i += 1
            continue
        closed = False
        j = i + 1
        while j < starts.size and starts[j] - ends[i] <= max_frames:
            if np.isfinite(after[j]) and abs(wrap_deg(after[j] - ref)) < return_deg:
                mask[first : ends[j]] = True
                i = j + 1
                closed = True
                break
            j += 1
        if not closed:
            i += 1
    return mask


def pad_mask(mask: npt.ArrayLike, pad: int) -> np.ndarray:
    """Mask widened by *pad* frames on both sides."""
    m = np.asarray(mask, dtype=bool).ravel()
    if pad <= 0 or m.size == 0:
        return m.copy()
    out = m.copy()
    for shift in range(1, min(int(pad), m.size - 1) + 1):
        out[shift:] |= m[:-shift]
        out[:-shift] |= m[shift:]
    return out


def over_limit(values: npt.ArrayLike, limit: float, pad: int) -> np.ndarray:
    """Frames whose absolute value exceeds *limit*, widened by *pad* frames."""
    v = np.asarray(values, dtype=np.float64).ravel()
    with np.errstate(invalid="ignore"):
        return pad_mask(np.abs(v) > limit, pad)


def gate_until_clear(
    compute: Callable[[np.ndarray], npt.ArrayLike],
    n: int,
    limit: float,
    pad: int,
    max_passes: int = 3,
) -> np.ndarray:
    """Frames to remove so that a derived signal no longer exceeds *limit*.

    Speed and angular velocity are smoothed differences of a signal whose
    gaps are bridged. Removing the frames over the limit therefore changes
    the derived signal at the edges of the new gaps, where it can exceed the
    limit again. The limit is applied to the recomputed signal until no
    further frame exceeds it, at most *max_passes* times.

    Args:
        compute: Function of an (n,) bool mask that returns the derived
            signal (n,) with the masked frames removed from its input.
        n: Number of frames.
        limit: Largest absolute value that is kept.
        pad: Frames removed either side of a frame over the limit.
        max_passes: Largest number of times the limit is applied.

    Returns:
        (n,) bool mask of the frames to remove.
    """
    mask = np.zeros(int(n), dtype=bool)
    for _ in range(max(int(max_passes), 1)):
        new = over_limit(compute(mask), limit, pad) & ~mask
        if not new.any():
            break
        mask |= new
    return mask


def reason_fractions(reason: npt.ArrayLike) -> dict[str, float]:
    """Fraction of frames per reason code, keyed by ``REASON_NAMES``."""
    r = np.asarray(reason).ravel()
    n = max(r.size, 1)
    return {name: float(np.sum(r == code) / n) for code, name in REASON_NAMES.items()}
