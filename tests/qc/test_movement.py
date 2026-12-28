"""Tests for hm2p.qc.movement (synthetic kinematics only)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hm2p.qc.common import decode_i16
from hm2p.qc.movement import (
    _displacement,
    _head_body,
    axis_agreement,
    bout_lengths,
    clean_attrs,
    off_animal_removed_max,
    overview_row,
    state_shares,
    summarise_movement,
    trajectory_asset,
)


def _kin(n: int = 6000, fps: float = 30.0, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fps
    hd = np.cumsum(rng.normal(0, 2, n))
    speed = np.abs(rng.normal(5, 3, n))
    x = np.cumsum(rng.normal(0, 1, n))
    y = np.cumsum(rng.normal(0, 1, n))
    light = (t // 60).astype(int) % 2 == 0
    return {
        "frame_times": t,
        "hd_deg": hd,
        "hd_ears": np.mod(hd, 360),
        "hd_nose_head": np.mod(hd + rng.normal(0, 5, n), 360),
        "hd_nose_neck": np.mod(hd + rng.normal(0, 10, n), 360),
        "hd_head_neck": np.mod(hd + 180, 360),  # deliberately opposite
        "hd_confidence": rng.uniform(0.3, 1.0, n),
        "speed_cm_s": speed,
        "speed_head_cm_s": speed * 1.1,
        "speed_body_cm_s": speed,
        "ahv_deg_s": np.gradient(hd) * fps,
        "x_mm": x,
        "y_mm": y,
        "x_maze": x / 50,
        "y_maze": y / 50,
        "x_maze_raw": x / 50 + 0.01,
        "y_maze_raw": y / 50,
        "move_state": np.where(speed > 4, 2, np.where(speed > 2, 1, 0)).astype(np.uint8),
        "light_on": light,
        "bad_behav": np.zeros(n, bool),
    }


def test_clean_attrs():
    a = clean_attrs(
        {
            "s": b"x",
            "f": np.float32(0.25),
            "i": np.int64(3),
            "b": np.bool_(True),
            "arr": np.zeros(3),
        }
    )
    assert a == {"s": "x", "f": 0.25, "i": 3, "b": True}


def test_summary_basic_fields():
    d = _kin()
    s = summarise_movement(
        d, {"dlc_champion_id": "dlc-x-snap1", "speed_active_threshold_cm_s": 0.5}
    )
    json.dumps(s)
    assert s["fps"] == pytest.approx(30.0)
    assert s["timing"]["n_gaps"] == 0 and s["timing"]["non_monotonic"] == 0
    assert s["frac_light"] == pytest.approx(0.6, abs=0.01)
    agr = s["hd_agreement"]
    assert agr["hd_nose_head"]["median_abs"] < agr["hd_nose_neck"]["median_abs"]
    assert agr["hd_head_neck"]["frac_gt90"] == pytest.approx(1.0)
    assert s["raw_vs_filtered"]["q"]["q50"] == pytest.approx(0.01, abs=1e-6)
    assert len(s["occupancy"]["counts"]) == 40
    row = overview_row(s)
    assert row["speed_implausible"] == 0.0


def test_excerpt_decodes_and_spans_two_minutes():
    s = summarise_movement(_kin())
    ex = s["excerpt"]
    sp = decode_i16(ex["speed_cm_s"])
    assert sp.size == 1800  # 120 s at 15 Hz
    li = decode_i16(ex["light"])
    assert set(np.unique(np.round(li))) == {0.0, 1.0}  # excerpt crosses a light switch


def test_gap_and_bad_behav_detection():
    d = _kin()
    d["frame_times"] = d["frame_times"].copy()
    d["frame_times"][3000:] += 1.0
    d["bad_behav"] = np.zeros(6000, bool)
    d["bad_behav"][100:200] = True
    s = summarise_movement(d)
    assert s["timing"]["n_gaps"] == 1
    assert s["frac_bad_behav"] == pytest.approx(100 / 6000, abs=1e-4)
    assert len(s["bad_intervals_s"]) == 1


def test_hd_confidence_histogram_spans_four_estimators():
    d = _kin()
    d["hd_confidence"] = np.full(6000, 3.2)
    h = summarise_movement(d)["hd_confidence"]["hist"]["light"]
    assert h["hi"] == 4.0 and h["above"] == 0


def test_missing_optional_keys_and_errors():
    d = {k: v for k, v in _kin().items() if k in ("frame_times", "speed_cm_s")}
    s = summarise_movement(d)
    assert "hd_agreement" not in s and s["raw_vs_filtered"] == {}
    with pytest.raises(ValueError):
        summarise_movement({"frame_times": np.zeros(2)})


# --- bout lengths and trajectory asset ---------------------------------------


def test_bout_lengths_censoring_and_durations():
    # light on for 40 frames then off for 40; bouts of 5 moving / 5 still frames
    a = np.tile(np.r_[np.ones(5), np.zeros(5)], 8).astype(bool)
    light = np.r_[np.ones(40), np.zeros(40)].astype(bool)
    out = bout_lengths(a, light, np.zeros(80, bool), fps=10.0)
    al = out["moving"]["light"]
    # the first moving bout touches the session start
    assert al["n"] == 3 and al["n_censored"] == 1 and al["median_s"] == pytest.approx(0.5)
    il = out["still"]["light"]
    assert il["n"] == 3 and il["n_censored"] == 1  # the light switch at frame 40 cuts one
    ad = out["moving"]["dark"]
    assert ad["n"] == 3 and ad["n_censored"] == 1  # ... and the bout after it
    idk = out["still"]["dark"]
    assert idk["n"] == 3 and idk["n_censored"] == 1  # the last bout touches the session end
    assert sum(idk["hist"]["counts"]) == 3
    assert ad["frac_single_frame"] == 0.0


def test_bout_lengths_bad_behav_censors_neighbours():
    a = np.r_[np.zeros(3), np.ones(4), np.zeros(3), np.ones(4), np.zeros(3)].astype(bool)
    bad = np.zeros(17, bool)
    bad[10:14] = True  # the second moving bout is bad_behav
    out = bout_lengths(a, np.ones(17, bool), bad, fps=1.0)
    assert out["moving"]["light"]["n"] == 1  # only the first moving bout is uncensored
    assert out["still"]["light"]["n"] == 0  # all three still bouts are censored
    assert out["still"]["light"]["median_s"] is None


def test_bout_lengths_errors():
    with pytest.raises(ValueError):
        bout_lengths(np.ones(3, bool), np.ones(2, bool), np.zeros(3, bool), 30.0)
    with pytest.raises(ValueError):
        bout_lengths(np.ones(3, bool), np.ones(3, bool), np.zeros(3, bool), 0.0)


def test_summary_includes_bouts():
    s = summarise_movement(_kin(n=3000))
    assert set(s["bouts"]) >= {"moving", "still", "log10_range"}
    shares = s["states"]["all"]
    assert sum(shares.values()) == pytest.approx(1.0, abs=0.01) and shares["unknown"] == 0
    assert overview_row(s)["travelling"] == shares["travelling"]
    json.dumps(s)


def test_state_shares_and_unknown_frames():
    state = np.array([0, 0, 1, 2, 2, 2, 255, 255])
    light = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    s = state_shares(state, light, np.ones(8, bool))
    assert s["all"] == {"still": 0.25, "on_the_spot": 0.125, "travelling": 0.375, "unknown": 0.25}
    assert s["dark"]["travelling"] == 0.5 and s["light"]["still"] == 0.5
    assert state_shares(state, light, np.zeros(8, bool))["all"]["still"] is None
    # frames of unknown state belong to no bout
    d = _kin(n=3000)
    d["move_state"][:] = 255
    b = summarise_movement(d)["bouts"]
    assert all(b[k][lt]["n"] == 0 for k in ("moving", "still") for lt in ("light", "dark"))


def test_trajectory_asset_subsamples_and_encodes():
    d = _kin(n=300)
    d["bad_behav"][30:60] = True
    a = trajectory_asset(d, step=3)
    assert a["step"] == 3 and a["t_s"]["n"] == 100
    np.testing.assert_allclose(decode_i16(a["t_s"]), d["frame_times"][::3], atol=1e-3)
    np.testing.assert_allclose(decode_i16(a["x_maze"]), d["x_maze"][::3], atol=1e-3)
    hd = decode_i16(a["hd_deg"])
    assert hd.min() >= 0 and hd.max() < 360.01
    bad = decode_i16(a["bad"]) > 0.5
    assert bad[10:20].all() and not bad[:10].any() and not bad[20:].any()
    assert "x_maze_raw" in a and "speed_cm_s" in a
    json.dumps(a)


def test_trajectory_asset_nan_and_errors():
    d = _kin(n=30)
    d["x_maze"][3] = np.nan
    assert np.isnan(decode_i16(trajectory_asset(d)["x_maze"])[1])
    with pytest.raises(ValueError):
        trajectory_asset({"x_maze": np.zeros(3)})
    with pytest.raises(ValueError):
        trajectory_asset(d, step=0)


def test_displacement_central_difference():
    x = np.arange(10.0) ** 2
    d = _displacement(x, 2)
    assert np.isnan(d[:2]).all() and np.isnan(d[-2:]).all()
    assert d[4] == x[6] - x[2]
    assert np.isnan(_displacement(np.arange(3.0), 2)).all()


def test_axis_agreement_direct_mirrored_and_too_few():
    rng = np.random.default_rng(0)
    theta = rng.uniform(-180, 180, 2000)
    vx, vy = np.cos(np.radians(theta)), np.sin(np.radians(theta))
    mask = np.ones(theta.size, bool)
    # head direction = vector direction + 30 degrees
    d = axis_agreement(theta + 30 + rng.normal(0, 5, theta.size), vx, vy, mask)
    assert d["frame"] == "direct" and d["offset_deg"] == pytest.approx(30, abs=1)
    assert d["r"] > 0.95 and d["r_other"] < 0.2 and d["frac_within45"] > 0.99
    assert d["frac_opposite"] == 0.0 and d["n"] == 2000
    # head direction = 180 - vector direction: the two frames have opposite handedness
    m = axis_agreement(180 - theta, vx, vy, mask)
    assert m["frame"] == "mirrored" and abs(abs(m["offset_deg"]) - 180) < 1 and m["r"] > 0.99
    # a tenth of the frames point the other way
    hd = theta.copy()
    hd[:200] += 180
    back = axis_agreement(hd, vx, vy, mask)
    assert back["frac_opposite"] == pytest.approx(0.1, abs=0.005)
    # masked and non-finite frames are left out; fewer than 10 gives no result
    few = axis_agreement(theta, vx, vy, np.arange(theta.size) < 5)
    assert few["n"] == 5 and few["frame"] is None and few["offset_deg"] is None
    hd_nan = theta.copy()
    hd_nan[:1000] = np.nan
    assert axis_agreement(hd_nan, vx, vy, mask)["n"] == 1000
    json.dumps(d)


def _walking(n: int = 3000, fps: float = 30.0) -> dict:
    """A mouse walking round a circle at 20 cm/s, head 30 mm ahead of the body."""
    t = np.arange(n) / fps
    ang = t * 0.4  # rad/s on a 500 mm circle: 200 mm/s
    xb, yb = 500 * np.cos(ang), 500 * np.sin(ang)
    heading = np.degrees(ang) + 90  # tangent, in the atan2(dy, dx) convention
    xh = xb + 30 * np.cos(np.radians(heading))
    yh = yb + 30 * np.sin(np.radians(heading))
    return {
        "frame_times": t,
        "hd_deg": heading,
        "x_body_mm": xb,
        "y_body_mm": yb,
        "x_head_mm": xh,
        "y_head_mm": yh,
        "x_maze": yb / 100,  # maze frame = position frame with the axes exchanged
        "y_maze": xb / 100,
    }


def test_head_body_checks():
    d = _walking()
    good = np.ones(d["frame_times"].size, bool)
    hb = _head_body(d, d["frame_times"], good)
    assert hb["head_far_frac"] == 0.0 and hb["head_body_q"]["q50"] == pytest.approx(30, abs=0.1)
    for k in ("body_axis", "travel"):
        assert hb[k]["frame"] == "direct" and abs(hb[k]["offset_deg"]) < 2 and hb[k]["r"] > 0.99
    # exchanging the axes mirrors the frame: hd + theta_maze = 90 degrees
    assert hb["travel_maze"]["frame"] == "mirrored"
    assert hb["travel_maze"]["offset_deg"] == pytest.approx(90, abs=2)
    # head placed 300 mm away for a tenth of the frames
    far = {k: v.copy() for k, v in d.items()}
    far["x_head_mm"][:300] += 300
    hb2 = _head_body(far, far["frame_times"], good)
    assert hb2["head_far_frac"] == pytest.approx(0.1, abs=0.002)
    assert hb2["body_axis"]["n"] == 2700  # the far frames give no body axis
    # a standing mouse has no direction of travel
    still = {k: v.copy() for k, v in d.items()}
    still["x_body_mm"][:] = 0.0
    still["y_body_mm"][:] = 0.0
    assert _head_body(still, still["frame_times"], good)["travel"]["frame"] is None
    assert _head_body({"hd_deg": d["hd_deg"]}, d["frame_times"], good) == {}
    no_maze = {k: v for k, v in d.items() if "maze" not in k}
    assert "travel_maze" not in _head_body(no_maze, d["frame_times"], good)


def test_summary_and_overview_carry_head_body():
    d = {**_kin(n=3000), **{k: v for k, v in _walking().items() if k != "frame_times"}}
    s = summarise_movement(d, {})
    json.dumps(s)
    row = overview_row(s)
    assert row["head_far_frac"] == 0.0 and row["axis_frame"] == "direct"
    assert abs(row["axis_offset_deg"]) < 2 and row["axis_r"] > 0.99
    assert row["travel_frame"] == "direct" and row["travel_opposite"] == 0.0
    assert row["maze_frame"] == "mirrored" and row["maze_offset_deg"] == pytest.approx(90, abs=2)
    bare = overview_row(summarise_movement(_kin(n=600), {}))
    assert (
        bare["head_far_frac"] is None and bare["axis_frame"] is None and bare["maze_frame"] is None
    )


def test_not_reported_fractions_and_overview_columns():
    from hm2p.qc.movement import NOT_REPORTED_REASONS, not_reported_fractions

    attrs = {"plausibility": "on", "plausibility_max_ahv_deg_s": 1500.0}
    for signal, vals in {
        "hd": (0.02, 0.01, 0.004, 0.001),
        "head": (0.03, 0.0, 0.0, 0.002),
        "body": (0.001, 0.0, 0.0, 0.0005),
    }.items():
        attrs[f"{signal}_reason_frac_ok"] = 1.0 - sum(vals)
        for name, v in zip(NOT_REPORTED_REASONS, vals, strict=True):
            attrs[f"{signal}_reason_frac_{name}"] = v
    nr = not_reported_fractions(attrs)
    assert set(nr) == {"hd", "head", "body"}
    assert nr["hd"]["disagree"] == 0.01 and nr["hd"]["total"] == pytest.approx(0.035)
    assert nr["body"]["total"] == pytest.approx(0.0015)
    row = overview_row(summarise_movement(_kin(n=600), attrs))
    assert row["plausibility"] == "on"
    assert (row["hd_too_few"], row["hd_disagree"]) == (0.02, 0.01)
    assert (row["hd_excursion"], row["hd_speed"]) == (0.004, 0.001)
    assert row["head_not_reported"] == pytest.approx(0.032)
    assert row["body_not_reported"] == pytest.approx(0.0015)
    # a signal with an attribute missing is left out; a file without any gives None
    del attrs["head_reason_frac_speed"]
    assert set(not_reported_fractions(attrs)) == {"hd", "body"}
    assert not_reported_fractions({"maze_inside_frac": 0.9}) is None
    bare = overview_row(summarise_movement(_kin(n=600)))
    assert bare["plausibility"] is None and bare["hd_too_few"] is None
    assert bare["head_not_reported"] is None and bare["body_not_reported"] is None


def test_overview_carries_stage3_filter_and_outline_attributes():
    attrs = {
        "off_animal_rejected_frac_nose_tip": 0.031,
        "off_animal_rejected_frac_tail_base": 0.108,
        "maze_inside_frac": 0.992,
        "max_dist_from_centre_mm": 100.0,
    }
    assert off_animal_removed_max(attrs) == 0.108
    assert off_animal_removed_max({"maze_inside_frac": 0.9}) is None
    row = overview_row(summarise_movement(_kin(n=600), attrs))
    assert row["off_removed_max"] == 0.108 and row["maze_inside_frac"] == 0.992
    # a file written before the attributes existed
    bare = overview_row(summarise_movement(_kin(n=600), {}))
    assert bare["off_removed_max"] is None and bare["maze_inside_frac"] is None
