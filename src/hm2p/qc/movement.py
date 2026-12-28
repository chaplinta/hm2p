"""Movement-metric (kinematics.h5) quality summary for one session.

Checks the Stage 3 outputs rather than the tracker: frame timing, gaps left
after confidence filtering and interpolation, physically implausible speed
and angular head velocity (AHV), agreement between the separate
head-direction estimators stored for QC (ears, nose-head, nose-neck,
head-neck), head vs body speed, and how far filtering moved the position
away from the raw tracker output.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import stats

from hm2p.kinematics.movement_states import STATE_NAMES, STILL, UNKNOWN
from hm2p.qc.common import (
    bin_reduce,
    circ_diff_deg,
    encode_i16,
    finite,
    fnum,
    hist,
    mask_intervals,
    quantiles,
    rounded,
    run_lengths,
    span_fps,
)

HD_ESTIMATORS = ("hd_nose_head", "hd_nose_neck", "hd_head_neck")
MAX_PLAUSIBLE_SPEED_CM_S = 100.0
MAX_PLAUSIBLE_AHV_DEG_S = 1500.0
GAP_FACTOR = 2.0
EXCERPT_S = 120.0
EXCERPT_HZ = 15.0
TIMELINE_BIN_S = 10.0
OCC_BINS = 40
HD_CONFIDENCE_MAX = 4.0  # sum of up to four per-estimator mean keypoint likelihoods
TRAJ_STEP = 3  # trajectory asset keeps every 3rd frame (10 Hz at 30 fps)
BOUT_LOG_RANGE = (-2.0, 2.5)  # log10 seconds: 10 ms to ~5 min
BOUT_BINS = 45
HEAD_FAR_MM = 100.0  # head position farther than this from body position is off the mouse
AXIS_MIN_MM = 5.0  # body-to-head vector shorter than this has no usable direction
TRAVEL_MIN_CM_S = 10.0  # body speed above which the direction of travel is used
TRAVEL_WIN_S = 0.5  # displacement over this window gives the direction of travel


def clean_attrs(attrs: dict) -> dict:
    """Scalar HDF5 attributes as JSON-friendly Python values (others dropped)."""
    out: dict = {}
    for k, v in attrs.items():
        if isinstance(v, bytes):
            out[k] = v.decode(errors="replace")
        elif isinstance(v, str):
            out[k] = v
        elif isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = fnum(v, 6)
    return out


def _f(d: dict, k: str) -> np.ndarray | None:
    return None if k not in d else np.asarray(d[k], dtype=np.float64).ravel()


def _b(d: dict, k: str, n: int) -> np.ndarray:
    if k not in d:
        return np.zeros(n, dtype=bool)
    return np.asarray(d[k]).astype(bool).ravel()[:n]


def _split(
    x: np.ndarray, light: np.ndarray, good: np.ndarray, lo: float, hi: float, nb: int
) -> dict:
    return {
        "light": hist(x[good & light], lo, hi, nb),
        "dark": hist(x[good & ~light], lo, hi, nb),
    }


def summarise_movement(d: dict[str, npt.ArrayLike], attrs: dict | None = None) -> dict:
    """JSON-ready kinematics-quality summary of one session.

    Parameters
    ----------
    d
        Datasets read from ``kinematics.h5`` (``frame_times``, ``hd_deg``,
        ``speed_cm_s``, ``ahv_deg_s`` ... any missing optional key is skipped).
    attrs
        Root attributes of ``kinematics.h5``.
    """
    attrs = attrs or {}
    t = _f(d, "frame_times")
    if t is None or t.size < 3:
        raise ValueError("frame_times missing or too short")
    n = t.size
    dt = np.diff(t)
    med_dt = float(np.median(dt))
    fps = span_fps(t)  # median dt is biased by the 30/30/40 ms subsampling steps
    light = _b(d, "light_on", n)
    bad = _b(d, "bad_behav", n)
    good = ~bad
    out: dict = {
        "n_frames": int(n),
        "fps": fnum(fps, 3),
        "duration_min": fnum((t[-1] - t[0]) / 60.0, 2),
        "timing": {
            "median_dt_ms": fnum(med_dt * 1e3, 3),
            "max_dt_ms": fnum(dt.max() * 1e3, 2),
            "n_gaps": int((dt > GAP_FACTOR * med_dt).sum()),
            "non_monotonic": int((dt <= 0).sum()),
        },
        "frac_light": fnum(light.mean()),
        "frac_bad_behav": fnum(bad.mean()),
        "bad_intervals_s": [
            [fnum(t[a] - t[0], 1), fnum(t[b - 1] - t[0], 1)] for a, b in mask_intervals(bad)
        ],
        "attrs": clean_attrs(attrs),
    }

    nan_keys = ("hd_deg", "x_mm", "y_mm", "speed_cm_s", "ahv_deg_s", "x_head_mm", "x_maze")
    out["nan_frac"] = {
        k: fnum(np.mean(~np.isfinite(np.asarray(d[k], dtype=np.float64))))
        for k in nan_keys
        if k in d
    }

    speed = _f(d, "speed_cm_s")
    if speed is not None:
        out["speed"] = {
            "hist": _split(speed, light, good, 0.0, 60.0, 60),
            "q": quantiles(speed[good]),
            "frac_implausible": fnum(np.mean(finite(speed) > MAX_PLAUSIBLE_SPEED_CM_S)),
            "max": fnum(np.nanmax(speed) if np.isfinite(speed).any() else np.nan, 2),
        }
    sh = _f(d, "speed_head_cm_s")
    sb = _f(d, "speed_body_cm_s")
    if sh is not None and sb is not None:
        ok = np.isfinite(sh) & np.isfinite(sb) & good
        rho = stats.spearmanr(sh[ok], sb[ok]).statistic if ok.sum() > 10 else np.nan
        out["head_vs_body_speed"] = {
            "spearman": fnum(rho),
            "ratio_q": quantiles(sh[ok] / np.maximum(sb[ok], 0.5)),
        }

    ahv = _f(d, "ahv_deg_s")
    if ahv is not None:
        out["ahv"] = {
            "hist": _split(ahv, light, good, -800.0, 800.0, 80),
            "abs_q": quantiles(np.abs(ahv[good])),
            "frac_implausible": fnum(np.mean(np.abs(finite(ahv)) > MAX_PLAUSIBLE_AHV_DEG_S)),
        }

    hd = _f(d, "hd_deg")
    if hd is not None:
        wrapped = np.mod(hd, 360.0)
        out["hd_occupancy"] = _split(wrapped, light, good, 0.0, 360.0, 36)
        out["hd_agreement"] = _hd_agreement(d, light, good)
        conf = _f(d, "hd_confidence")
        if conf is not None:
            out["hd_confidence"] = {
                "hist": _split(conf, light, good, 0.0, HD_CONFIDENCE_MAX, 40),
                "median_light": fnum(np.nanmedian(conf[good & light]))
                if (good & light).any()
                else None,
                "median_dark": fnum(np.nanmedian(conf[good & ~light]))
                if (good & ~light).any()
                else None,
            }

    if "move_state" in d:
        state = np.asarray(d["move_state"]).ravel().astype(np.int64)
        out["states"] = state_shares(state, light, good)
        out["bouts"] = bout_lengths(state != STILL, light, bad | (state == UNKNOWN), fps)
    out["raw_vs_filtered"] = _raw_vs_filtered(d, good)
    out["head_body"] = _head_body(d, t, good)
    out["occupancy"] = _occupancy(d, good)
    out["timeline"] = _timeline(d, t, fps, light)
    out["excerpt"] = _excerpt(d, t, fps, light)
    return out


def _hd_agreement(d: dict, light: np.ndarray, good: np.ndarray) -> dict:
    """Circular difference of each alternative HD estimator from the ear-based HD."""
    ref = _f(d, "hd_ears")
    res: dict = {}
    if ref is None:
        return res
    for k in HD_ESTIMATORS:
        other = _f(d, k)
        if other is None:
            continue
        diff = circ_diff_deg(other, ref)
        ok = np.isfinite(diff) & good
        a = np.abs(diff[ok])
        res[k] = {
            "hist": hist(diff[ok], -180.0, 180.0, 72),
            "median_abs": fnum(np.median(a), 2) if a.size else None,
            "frac_gt45": fnum(np.mean(a > 45.0)) if a.size else None,
            "frac_gt90": fnum(np.mean(a > 90.0)) if a.size else None,
            "median_abs_light": fnum(np.median(np.abs(diff[ok & light])), 2)
            if (ok & light).any()
            else None,
            "median_abs_dark": fnum(np.median(np.abs(diff[ok & ~light])), 2)
            if (ok & ~light).any()
            else None,
        }
    fused = _f(d, "hd_deg")
    if fused is not None:
        diff = circ_diff_deg(fused, ref)
        ok = np.isfinite(diff) & good
        res["hd_deg"] = {
            "hist": hist(diff[ok], -180.0, 180.0, 72),
            "median_abs": fnum(np.median(np.abs(diff[ok])), 2) if ok.any() else None,
            "frac_gt45": fnum(np.mean(np.abs(diff[ok]) > 45.0)) if ok.any() else None,
        }
    return res


def axis_agreement(
    hd_deg: npt.ArrayLike, vx: npt.ArrayLike, vy: npt.ArrayLike, mask: npt.ArrayLike
) -> dict:
    """How head direction relates to the direction of a vector in the position frame.

    The vector direction is ``theta = degrees(atan2(vy, vx))``. Head direction
    and position are stored in one session frame, so ``hd - theta`` should
    cluster around a fixed offset. If the two were built with opposite
    handedness (one mirrored), ``hd + theta`` clusters instead. Both are
    tested: ``frame`` is ``"direct"`` or ``"mirrored"``, whichever has the
    larger mean resultant length ``r`` (0 to 1); ``offset_deg`` is the circular
    mean of that difference. ``frac_within45`` and ``frac_opposite`` are the
    fractions of frames within 45 degrees of the offset and more than 135
    degrees from it. The same frame and offset are expected in every session.
    """
    hd = np.asarray(hd_deg, dtype=np.float64).ravel()
    x = np.asarray(vx, dtype=np.float64).ravel()
    y = np.asarray(vy, dtype=np.float64).ravel()
    ok = np.asarray(mask).ravel().astype(bool) & np.isfinite(hd) & np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    out: dict = {
        "n": n,
        "frame": None,
        "offset_deg": None,
        "r": None,
        "r_other": None,
        "frac_within45": None,
        "frac_opposite": None,
    }
    if n < 10:
        return out
    theta = np.degrees(np.arctan2(y[ok], x[ok]))
    best: tuple[float, str, np.ndarray, complex] | None = None
    rs = {}
    for name, diff in (("direct", hd[ok] - theta), ("mirrored", hd[ok] + theta)):
        zc = complex(np.exp(1j * np.radians(diff)).mean())
        rs[name] = abs(zc)
        if best is None or rs[name] > best[0]:
            best = (rs[name], name, diff, zc)
    assert best is not None
    r, name, diff, zbest = best
    offset = float(np.degrees(np.angle(zbest)))
    dev = np.abs(circ_diff_deg(diff, np.full(diff.size, offset)))
    out.update(
        frame=name,
        offset_deg=fnum(offset, 1),
        r=fnum(r, 3),
        r_other=fnum(rs["mirrored" if name == "direct" else "direct"], 3),
        frac_within45=fnum(np.mean(dev < 45.0)),
        frac_opposite=fnum(np.mean(dev > 135.0)),
    )
    return out


def _head_body(d: dict, t: np.ndarray, good: np.ndarray) -> dict:
    """Stage 3 head position against body position, and head direction against both.

    ``head_far_frac``: frames in which the head position lies more than
    ``HEAD_FAR_MM`` from the body position, which a mouse cannot do; these are
    keypoints placed off the animal that passed the stage 3 likelihood cut-off.
    ``body_axis``: head direction against the body-to-head vector.
    ``travel``: head direction against the direction of travel of the body
    while it moves faster than ``TRAVEL_MIN_CM_S`` (see :func:`axis_agreement`).
    ``travel_maze``: the same with the direction of travel taken in maze
    coordinates (``x_maze``, ``y_maze``), which shows how head direction is
    oriented relative to the maze frame.
    """
    keys = ("x_head_mm", "y_head_mm", "x_body_mm", "y_body_mm")
    hd = _f(d, "hd_deg")
    if any(k not in d for k in keys) or hd is None:
        return {}
    xh, yh, xb, yb = (np.asarray(d[k], dtype=np.float64).ravel() for k in keys)
    dist = np.hypot(xh - xb, yh - yb)
    fin = np.isfinite(dist)
    out: dict = {
        "head_far_frac": fnum(np.mean(fin & (dist > HEAD_FAR_MM))),
        "head_body_q": quantiles(dist[fin & good]),
        "body_axis": axis_agreement(
            hd, xh - xb, yh - yb, good & fin & (dist > AXIS_MIN_MM) & (dist <= HEAD_FAR_MM)
        ),
    }
    fps = span_fps(t)
    k = max(1, round(TRAVEL_WIN_S * fps / 2))
    dx, dy = _displacement(xb, k), _displacement(yb, k)
    speed = np.hypot(dx, dy) / 10.0 / (2 * k / fps)  # cm/s over the window
    moving = good & np.isfinite(speed) & (speed > TRAVEL_MIN_CM_S)
    out["travel"] = axis_agreement(hd, dx, dy, moving)
    if "x_maze" in d and "y_maze" in d:
        # same frames, direction of travel in maze coordinates
        xm = np.asarray(d["x_maze"], dtype=np.float64).ravel()
        ym = np.asarray(d["y_maze"], dtype=np.float64).ravel()
        out["travel_maze"] = axis_agreement(hd, _displacement(xm, k), _displacement(ym, k), moving)
    return out


def _displacement(x: np.ndarray, k: int) -> np.ndarray:
    """``x[i + k] - x[i - k]`` for each frame (NaN within *k* frames of either end)."""
    out = np.full(x.size, np.nan)
    if x.size > 2 * k:
        out[k:-k] = x[2 * k :] - x[: -2 * k]
    return out


def _raw_vs_filtered(d: dict, good: np.ndarray) -> dict:
    """Distance between filtered and raw maze-coordinate body position."""
    keys = ("x_maze", "y_maze", "x_maze_raw", "y_maze_raw")
    if any(k not in d for k in keys):
        return {}
    x, y, xr, yr = (np.asarray(d[k], dtype=np.float64).ravel() for k in keys)
    dist = np.hypot(x - xr, y - yr)
    ok = np.isfinite(dist) & good
    return {
        "q": quantiles(dist[ok]),
        "frac_raw_nan": fnum(np.mean(~np.isfinite(xr))),
        "frac_filtered_nan": fnum(np.mean(~np.isfinite(x))),
        "units": "maze cells",
    }


def _occupancy(d: dict, good: np.ndarray) -> dict:
    x = _f(d, "x_mm")
    y = _f(d, "y_mm")
    if x is None or y is None:
        return {}
    ok = np.isfinite(x) & np.isfinite(y) & good
    if ok.sum() < 10:
        return {}
    xe = np.linspace(np.quantile(x[ok], 0.001), np.quantile(x[ok], 0.999), OCC_BINS + 1)
    ye = np.linspace(np.quantile(y[ok], 0.001), np.quantile(y[ok], 0.999), OCC_BINS + 1)
    h, _, _ = np.histogram2d(x[ok], y[ok], bins=[xe, ye])
    return {
        "x_edges": rounded(xe, 1),
        "y_edges": rounded(ye, 1),
        "counts": h.T.astype(int).tolist(),  # rows = y
    }


def _timeline(d: dict, t: np.ndarray, fps: float, light: np.ndarray) -> dict:
    per_bin = max(1, round(TIMELINE_BIN_S * fps))
    tl: dict = {
        "bin_s": TIMELINE_BIN_S,
        "t_min": rounded(bin_reduce((t - t[0]) / 60.0, per_bin), 3),
        "light": rounded(bin_reduce(light.astype(float), per_bin), 2),
    }
    for k, how in (("speed_cm_s", "median"), ("hd_confidence", "median")):
        v = _f(d, k)
        if v is not None:
            tl[k] = rounded(bin_reduce(v, per_bin, how), 3)
    hd = _f(d, "hd_deg")
    if hd is not None:
        tl["nan_frac"] = rounded(bin_reduce((~np.isfinite(hd)).astype(float), per_bin), 3)
    ahv = _f(d, "ahv_deg_s")
    if ahv is not None:
        tl["abs_ahv"] = rounded(bin_reduce(np.abs(ahv), per_bin, "median"), 1)
    return tl


def _excerpt(d: dict, t: np.ndarray, fps: float, light: np.ndarray) -> dict:
    """Two minutes from the middle of the session, downsampled, int16-encoded.

    The window is placed to include a light transition when one exists near
    the middle, so both conditions appear in the excerpt.
    """
    n = t.size
    win = min(n, round(EXCERPT_S * fps))
    step = max(1, round(fps / EXCERPT_HZ))
    mid = n // 2
    switches = np.flatnonzero(np.diff(light.astype(np.int8)) != 0)
    if switches.size:
        mid = int(switches[np.argmin(np.abs(switches - n // 2))])
    a = int(np.clip(mid - win // 2, 0, n - win))
    sl = slice(a, a + win, step)
    ex: dict = {"t0_s": fnum(t[a] - t[0], 2), "dt_s": fnum(step / fps, 4)}
    for k in (
        "hd_deg",
        "hd_ears",
        "hd_nose_neck",
        "speed_cm_s",
        "speed_head_cm_s",
        "ahv_deg_s",
        "hd_confidence",
    ):
        v = _f(d, k)
        if v is None:
            continue
        if k.startswith("hd_") and k != "hd_confidence":
            v = np.mod(v, 360.0)
        ex[k] = encode_i16(v[sl])
    ex["light"] = encode_i16(light[sl].astype(float))
    return ex


def off_animal_removed_max(attrs: dict) -> float | None:
    """Largest per-keypoint fraction of frames removed by the stage 3 off-animal filter.

    None when ``kinematics.h5`` has no ``off_animal_rejected_frac_*`` attribute
    (written before the filter existed, or the filter was switched off).
    """
    vals = [
        float(v)
        for k, v in attrs.items()
        if k.startswith("off_animal_rejected_frac_") and v is not None
    ]
    return max(vals) if vals else None


# Reasons for which stage 3 does not report a value in a frame, in the order
# of hm2p.kinematics.plausibility.REASON_NAMES (without "ok").
NOT_REPORTED_REASONS: tuple[str, ...] = ("too_few", "disagree", "excursion", "speed")


def not_reported_fractions(attrs: dict) -> dict[str, dict[str, float]] | None:
    """Fraction of frames stage 3 does not report, per signal and reason.

    Read from the ``<signal>_reason_frac_<reason>`` attributes of
    ``kinematics.h5`` (signals ``hd``, ``head``, ``body``), which stage 3
    writes together with the per-frame reasons.

    Returns:
        ``{signal: {reason: fraction, ..., "total": sum}}`` for the signals
        whose attributes are all present; None when none is (a file written
        before the rules existed).
    """
    out: dict[str, dict[str, float]] = {}
    for signal in ("hd", "head", "body"):
        fracs = {
            r: float(v)
            for r in NOT_REPORTED_REASONS
            if (v := attrs.get(f"{signal}_reason_frac_{r}")) is not None
        }
        if len(fracs) < len(NOT_REPORTED_REASONS):
            continue
        fracs["total"] = float(sum(fracs.values()))
        out[signal] = fracs
    return out or None


def overview_row(s: dict) -> dict:
    """The few numbers shown per session in the cross-session table."""
    agr = s.get("hd_agreement", {})
    attrs = s.get("attrs") or {}
    nr = not_reported_fractions(attrs) or {}
    return {
        "plausibility": attrs.get("plausibility"),
        "hd_too_few": (nr.get("hd") or {}).get("too_few"),
        "hd_disagree": (nr.get("hd") or {}).get("disagree"),
        "hd_excursion": (nr.get("hd") or {}).get("excursion"),
        "hd_speed": (nr.get("hd") or {}).get("speed"),
        "head_not_reported": (nr.get("head") or {}).get("total"),
        "body_not_reported": (nr.get("body") or {}).get("total"),
        "maze_inside_frac": attrs.get("maze_inside_frac"),
        "off_removed_max": off_animal_removed_max(attrs),
        "fps": s["fps"],
        "n_gaps": s["timing"]["n_gaps"],
        "frac_bad_behav": s["frac_bad_behav"],
        "hd_nan": s["nan_frac"].get("hd_deg"),
        "pos_nan": s["nan_frac"].get("x_mm"),
        "speed_q95": (s.get("speed") or {}).get("q", {}).get("q95"),
        "speed_implausible": (s.get("speed") or {}).get("frac_implausible"),
        "ahv_implausible": (s.get("ahv") or {}).get("frac_implausible"),
        "hd_nose_neck_mad": (agr.get("hd_nose_neck") or {}).get("median_abs"),
        "hd_nose_neck_gt45": (agr.get("hd_nose_neck") or {}).get("frac_gt45"),
        **{
            name: ((s.get("states") or {}).get("all") or {}).get(name)
            for name in STATE_NAMES.values()
        },
        "head_far_frac": (s.get("head_body") or {}).get("head_far_frac"),
        "axis_frame": ((s.get("head_body") or {}).get("body_axis") or {}).get("frame"),
        "axis_offset_deg": ((s.get("head_body") or {}).get("body_axis") or {}).get("offset_deg"),
        "axis_r": ((s.get("head_body") or {}).get("body_axis") or {}).get("r"),
        "travel_frame": ((s.get("head_body") or {}).get("travel") or {}).get("frame"),
        "travel_offset_deg": ((s.get("head_body") or {}).get("travel") or {}).get("offset_deg"),
        "travel_opposite": ((s.get("head_body") or {}).get("travel") or {}).get("frac_opposite"),
        "maze_frame": ((s.get("head_body") or {}).get("travel_maze") or {}).get("frame"),
        "maze_offset_deg": ((s.get("head_body") or {}).get("travel_maze") or {}).get("offset_deg"),
    }


def state_shares(
    state: npt.ArrayLike, light: npt.ArrayLike, good: npt.ArrayLike
) -> dict[str, dict[str, float | None]]:
    """Share of the *good* frames in each movement state: all, lights on, lights off.

    *state* is ``move_state`` of ``kinematics.h5`` (``hm2p.kinematics.movement_states``).
    """
    s = np.asarray(state).ravel()
    lt = np.asarray(light, dtype=bool).ravel()
    g = np.asarray(good, dtype=bool).ravel()
    return {
        name: {
            label: fnum(np.mean(s[sel] == code)) if sel.any() else None
            for code, label in STATE_NAMES.items()
        }
        for name, sel in (("all", g), ("light", g & lt), ("dark", g & ~lt))
    }


def bout_lengths(
    moving: npt.ArrayLike,
    light: npt.ArrayLike,
    bad: npt.ArrayLike,
    fps: float,
) -> dict:
    """Durations of moving and still bouts, lights on vs off.

    A bout is a maximal run of frames that are all *moving* or all not, in the
    same light state and outside *bad*. Bouts that touch a light switch,
    a *bad* interval or the start or end of the session are censored
    (their true length is unknown) and are counted but left out of the
    distributions.

    Returns ``{"moving"|"still": {"light"|"dark": {"hist", "median_s",
    "n", "n_censored"}}}`` with histograms over log10(duration in s).
    """
    a = np.asarray(moving, dtype=bool).ravel()
    lt = np.asarray(light, dtype=bool).ravel()
    bd = np.asarray(bad, dtype=bool).ravel()
    n = a.size
    if lt.size != n or bd.size != n:
        raise ValueError("moving, light and bad must have the same length")
    if fps <= 0:
        raise ValueError("fps must be > 0")
    # state code per frame: -1 bad, else 2 * light + moving
    code = np.where(bd, -1, 2 * lt.astype(np.int64) + a.astype(np.int64))
    vals, starts, lengths = run_lengths(code)
    prev = np.concatenate([[-2], vals[:-1]])  # -2 = session edge
    nxt = np.concatenate([vals[1:], [-2]])

    # censored unless both neighbours are the other activity state in the same light state
    def clean(v: np.ndarray, nb: np.ndarray) -> np.ndarray:
        return (nb >= 0) & (nb // 2 == v // 2)

    ok = clean(vals, prev) & clean(vals, nxt)
    lo, hi = BOUT_LOG_RANGE
    out: dict = {"log10_range": [lo, hi], "fps": fnum(fps, 3)}
    for act_name, act in (("moving", 1), ("still", 0)):
        out[act_name] = {}
        for light_name, lv in (("light", 1), ("dark", 0)):
            sel = vals == 2 * lv + act
            dur = lengths[sel & ok] / fps
            out[act_name][light_name] = {
                "hist": hist(np.log10(dur), lo, hi, BOUT_BINS),
                "median_s": fnum(np.median(dur), 3) if dur.size else None,
                "n": int(dur.size),
                "n_censored": int((sel & ~ok).sum()),
                "frac_single_frame": fnum(np.mean(lengths[sel & ok] == 1)) if dur.size else None,
            }
    return out


def trajectory_asset(d: dict[str, npt.ArrayLike], step: int = TRAJ_STEP) -> dict:
    """Every *step*-th frame of the position, speed, HD, light and bad_behav traces.

    Positions are maze coordinates (cells; x 0-7, y 0-5): the stage 3
    filtered body position (``x_maze``) and the raw unweighted centroid of the
    unfiltered keypoints (``x_maze_raw``) when present. Traces are int16
    encoded; NaN stays NaN.
    """
    if step < 1:
        raise ValueError("step must be >= 1")
    t = _f(d, "frame_times")
    if t is None:
        raise ValueError("frame_times missing")
    sl = slice(0, t.size, step)
    out: dict = {"step": step, "t_s": encode_i16(t[sl] - t[0])}
    for k in ("x_maze", "y_maze", "x_maze_raw", "y_maze_raw", "speed_cm_s"):
        v = _f(d, k)
        if v is not None:
            out[k] = encode_i16(v[sl])
    hd = _f(d, "hd_deg")
    if hd is not None:
        out["hd_deg"] = encode_i16(np.mod(hd[sl], 360.0))
    n = t.size
    out["light"] = encode_i16(_b(d, "light_on", n)[sl].astype(float))
    out["bad"] = encode_i16(_b(d, "bad_behav", n)[sl].astype(float))
    return out
