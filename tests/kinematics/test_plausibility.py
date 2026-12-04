"""Tests for hm2p.kinematics.plausibility (synthetic arrays only)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.kinematics.plausibility import (
    DEFAULT_LIMITS,
    REASON_DISAGREE,
    REASON_NAMES,
    REASON_OK,
    REASON_TOO_FEW,
    PlausibilityLimits,
    excursion_mask,
    gate_until_clear,
    limits_from_mapping,
    over_limit,
    pad_mask,
    reason_fractions,
    robust_circular_fusion,
    wrap_deg,
)


def _fuse(cols, weights=None, **kw):
    est = np.array(cols, dtype=float).T  # one column per frame
    w = np.ones_like(est) if weights is None else np.array(weights, dtype=float).T
    return robust_circular_fusion(est, w, **kw)


def test_limits_defaults_and_wrap():
    assert PlausibilityLimits() == DEFAULT_LIMITS
    assert DEFAULT_LIMITS.hd_max_dev_deg == 30.0 and DEFAULT_LIMITS.hd_min_agree == 2
    assert DEFAULT_LIMITS.max_ahv_deg_s == 1500.0 and DEFAULT_LIMITS.max_body_speed_cm_s == 100.0
    # a lone estimate is accepted by default (trial of 2026-12-04)
    assert DEFAULT_LIMITS.hd_allow_single is True and DEFAULT_LIMITS.min_head_estimates == 1
    assert DEFAULT_LIMITS.min_body_keypoints == 2
    np.testing.assert_allclose(wrap_deg([0, 180, 190, -190, 540]), [0, -180, -170, 170, -180])
    assert set(REASON_NAMES.values()) == {"ok", "too_few", "disagree", "excursion", "speed"}


def test_limits_from_mapping():
    assert limits_from_mapping(None) is DEFAULT_LIMITS
    assert limits_from_mapping({}) is DEFAULT_LIMITS
    lim = limits_from_mapping(
        {"hd_allow_single": False, "min_head_estimates": 2.0, "max_ahv_deg_s": 1200}
    )
    assert lim.hd_allow_single is False
    assert lim.min_head_estimates == 2 and isinstance(lim.min_head_estimates, int)
    assert lim.max_ahv_deg_s == 1200.0 and isinstance(lim.max_ahv_deg_s, float)
    assert lim.hd_max_dev_deg == DEFAULT_LIMITS.hd_max_dev_deg
    # a second mapping is applied on top of the first
    assert limits_from_mapping({"gate_pad_frames": 0}, base=lim).max_ahv_deg_s == 1200.0
    assert limits_from_mapping({"gate_pad_frames": 0}).gate_pad_frames == 0


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({"no_such_limit": 1}, "unknown plausibility limit"),
        ({"hd_allow_single": 1}, "true or false"),
        ({"hd_allow_single": "true"}, "true or false"),
        ({"max_ahv_deg_s": True}, "must be a number"),
        ({"max_ahv_deg_s": "fast"}, "must be a number"),
        ({"max_ahv_deg_s": 0}, "above 0"),
        ({"hd_max_dev_deg": -5.0}, "above 0"),
        ({"excursion_max_s": float("nan")}, "above 0"),
        ({"min_body_keypoints": 0}, "above 0"),
        ({"min_body_keypoints": 1.5}, "whole number"),
    ],
)
def test_limits_from_mapping_rejects(values, match):
    with pytest.raises(ValueError, match=match):
        limits_from_mapping(values)


def test_fusion_agreeing_estimates_give_their_mean():
    fused, n, reason = _fuse([[10, 20, 30, 40]])
    assert fused[0] == pytest.approx(25.0) and n[0] == 4 and reason[0] == REASON_OK
    # across the 0/360 seam
    fused, n, _ = _fuse([[350, 10, 355, 5]])
    assert abs(wrap_deg(fused[0])) < 1e-6 and n[0] == 4


def test_fusion_drops_one_or_two_outliers():
    # one estimate 120 degrees off: dropped, mean of the other three
    fused, n, reason = _fuse([[10, 20, 30, 140]])
    assert fused[0] == pytest.approx(20.0) and n[0] == 3 and reason[0] == REASON_OK
    # two unrelated outliers: the agreeing pair is reported
    fused, n, reason = _fuse([[10, 20, 150, 260]])
    assert fused[0] == pytest.approx(15.0) and n[0] == 2 and reason[0] == REASON_OK


def test_fusion_does_not_report_ties_or_scatter():
    # two against two (head and tail exchanged in two of four estimates)
    fused, n, reason = _fuse([[10, 20, 190, 200]])
    assert np.isnan(fused[0]) and n[0] == 0 and reason[0] == REASON_DISAGREE
    # four estimates all over the circle
    fused, _, reason = _fuse([[0, 90, 180, 270]])
    assert np.isnan(fused[0]) and reason[0] == REASON_DISAGREE
    # two estimates 80 degrees apart
    fused, _, reason = _fuse([[10, 90, np.nan, np.nan]])
    assert np.isnan(fused[0]) and reason[0] == REASON_DISAGREE
    # two estimates 50 degrees apart agree (each 25 degrees from their mean)
    fused, n, reason = _fuse([[10, 60, np.nan, np.nan]])
    assert fused[0] == pytest.approx(35.0) and n[0] == 2 and reason[0] == REASON_OK


def test_fusion_too_few_estimates_and_weights():
    # frame 0: one usable estimate; frame 1: none; frame 2: two that agree
    cols = [[10, np.nan, np.nan, np.nan], [np.nan] * 4, [100, 110, np.nan, np.nan]]
    fused, n, reason = _fuse(cols, allow_single=False)
    assert np.isnan(fused[:2]).all() and reason[:2].tolist() == [REASON_TOO_FEW, REASON_TOO_FEW]
    assert fused[2] == pytest.approx(105.0) and reason[2] == REASON_OK and n.tolist() == [0, 0, 2]
    # weight 0 makes an estimate unusable; weights shift the mean
    fused, n, _ = _fuse([[0, 20, 200, 200]], weights=[[1, 3, 0, 0]])
    assert fused[0] == pytest.approx(15.0, abs=0.2) and n[0] == 2
    assert fused.dtype == np.float64 and n.dtype == np.int8 and reason.dtype == np.uint8


def test_fusion_with_one_estimator_in_the_data_reports_it():
    # a pose file with ears only: one estimator has values, the others never do
    est = np.full((4, 5), np.nan)
    est[0] = [10, 20, 30, np.nan, 50]
    fused, n, reason = robust_circular_fusion(est, np.ones_like(est))
    np.testing.assert_allclose(fused[[0, 1, 2, 4]], [10, 20, 30, 50])
    assert np.isnan(fused[3]) and reason[3] == REASON_TOO_FEW and n.tolist() == [1, 1, 1, 0, 1]


def test_fusion_allow_single_reports_a_lone_estimate_only():
    cols = [
        [10, np.nan, np.nan, np.nan],  # one estimate: reported with allow_single
        [10, 90, np.nan, np.nan],  # two that disagree: still not reported
        [np.nan] * 4,  # none
        [100, 110, np.nan, np.nan],  # two that agree
    ]
    fused, n, reason = _fuse(cols)  # the default accepts a lone estimate
    assert fused[0] == pytest.approx(10.0) and n[0] == 1 and reason[0] == REASON_OK
    assert np.isnan(fused[1]) and reason[1] == REASON_DISAGREE
    assert np.isnan(fused[2]) and reason[2] == REASON_TOO_FEW
    assert fused[3] == pytest.approx(105.0) and n[3] == 2
    same, _, _ = _fuse(cols, allow_single=True)
    np.testing.assert_array_equal(same, fused)
    strict, _, reason = _fuse(cols, allow_single=False)
    assert np.isnan(strict[0]) and reason[0] == REASON_TOO_FEW
    np.testing.assert_array_equal(strict[1:], fused[1:])


def test_fusion_errors_and_empty():
    with pytest.raises(ValueError, match="K, N"):
        robust_circular_fusion(np.zeros(4), np.zeros(4))
    with pytest.raises(ValueError, match="max_dev_deg"):
        robust_circular_fusion(np.zeros((4, 2)), np.ones((4, 2)), max_dev_deg=0)
    fused, n, reason = robust_circular_fusion(np.zeros((4, 0)), np.zeros((4, 0)))
    assert fused.size == 0 and n.size == 0 and reason.size == 0


def test_excursion_out_and_back_is_marked():
    hd = np.full(120, 40.0)
    hd[50:70] = 220.0  # 20 frames turned by 180 degrees
    mask = excursion_mask(hd, max_frames=90)
    assert mask[50:70].all() and not mask[:45].any() and not mask[76:].any()
    # too long to be an excursion: nothing is marked
    assert not excursion_mask(hd, max_frames=10).any()


def test_excursion_single_jump_and_slow_turn_are_left():
    step = np.r_[np.full(60, 40.0), np.full(60, 200.0)]
    assert not excursion_mask(step, max_frames=90).any()
    # a 180 degree turn over one second at 30 fps: 6 degrees per frame
    slow = np.r_[np.full(30, 0.0), np.linspace(0, 180, 30), np.full(30, 180.0)]
    assert not excursion_mask(slow, max_frames=90).any()
    assert not excursion_mask(np.full(3, 10.0), max_frames=90).any()
    assert not excursion_mask(np.full(50, np.nan), max_frames=90).any()


def test_excursion_glitch_of_two_frames_and_nan_gaps():
    hd = np.full(60, 300.0)
    hd[30:32] = 100.0
    mask = excursion_mask(hd, max_frames=90)
    assert mask[30:32].all() and mask.sum() <= 9 and not mask[:27].any() and not mask[38:].any()
    # NaN frames inside an excursion do not hide it
    hd = np.full(120, 40.0)
    hd[50:70] = 220.0
    hd[58:62] = np.nan
    mask = excursion_mask(hd, max_frames=90)
    assert mask[50:58].all() and mask[62:70].all()


def test_excursion_crossing_the_seam_is_not_a_jump():
    # 350 -> 10 degrees is a change of 20 degrees
    hd = np.r_[np.full(30, 350.0), np.full(30, 10.0), np.full(30, 350.0)]
    assert not excursion_mask(hd, max_frames=90).any()


def test_pad_mask_and_over_limit():
    m = np.zeros(10, bool)
    m[4] = True
    assert pad_mask(m, 2).tolist() == [False] * 2 + [True] * 5 + [False] * 3
    assert pad_mask(m, 0).tolist() == m.tolist() and pad_mask(m, 50).all()
    assert pad_mask(np.zeros(0, bool), 2).size == 0
    edge = np.zeros(5, bool)
    edge[0] = True
    assert pad_mask(edge, 1).tolist() == [True, True, False, False, False]
    v = np.array([0.0, 5.0, -200.0, np.nan, 3.0, 2.0, 1.0])
    assert over_limit(v, 100.0, 1).tolist() == [False, True, True, True, False, False, False]
    assert not over_limit(np.full(4, np.nan), 1.0, 2).any()


def test_reason_fractions():
    r = np.array([0, 0, 1, 2, 2, 3, 4, 4, 4, 0], dtype=np.uint8)
    f = reason_fractions(r)
    assert f == {"ok": 0.3, "too_few": 0.1, "disagree": 0.2, "excursion": 0.1, "speed": 0.3}
    assert reason_fractions(np.zeros(0))["ok"] == 0.0


@given(
    seed=st.integers(0, 10_000),
    n=st.integers(1, 60),
    shift=st.floats(-720, 720),
    max_dev=st.floats(5.0, 90.0),
    single=st.booleans(),
)
@settings(max_examples=80, deadline=None)
def test_fusion_properties(seed, n, shift, max_dev, single):
    rng = np.random.default_rng(seed)
    est = rng.uniform(0, 360, (4, n))
    est[rng.random((4, n)) < 0.2] = np.nan
    w = rng.uniform(0.1, 1.0, (4, n))
    fused, n_agree, reason = robust_circular_fusion(
        est, w, max_dev_deg=max_dev, allow_single=single
    )
    ok = np.isfinite(fused)
    assert ((fused[ok] >= 0) & (fused[ok] < 360)).all()
    assert (reason[ok] == REASON_OK).all() and (reason[~ok] != REASON_OK).all()
    # two estimates are needed, or one where only one estimator has any value
    # or, with allow_single, where the frame has exactly one estimate
    need = np.full(n, min(2, int(np.isfinite(est).any(axis=1).sum())))
    if single:
        need[np.isfinite(est).sum(axis=0) == 1] = 1
    assert (n_agree[ok] >= need[ok]).all() and (n_agree[~ok] == 0).all()
    # that many estimates lie within the limit of every reported value
    close = np.abs(wrap_deg(est - fused)) <= max_dev + 1e-9
    assert (close.sum(axis=0)[ok] >= need[ok]).all()
    # turning all estimates turns the result and changes nothing else
    fused2, n2, reason2 = robust_circular_fusion(
        est + shift, w, max_dev_deg=max_dev, allow_single=single
    )
    same = (reason2 == reason) & (n2 == n_agree)
    assert same.mean() > 0.95  # a value within rounding of the limit may fall either way
    both = ok & np.isfinite(fused2) & same
    assert np.abs(wrap_deg(fused2[both] - fused[both] - shift)).max(initial=0.0) < 1e-6


@given(seed=st.integers(0, 10_000), n=st.integers(0, 200), max_frames=st.integers(1, 120))
@settings(max_examples=60, deadline=None)
def test_excursion_properties(seed, n, max_frames):
    rng = np.random.default_rng(seed)
    hd = np.cumsum(rng.normal(0, 8, n)) % 360  # a random walk without jumps of 100 degrees
    assert not excursion_mask(hd, max_frames).any()
    hd2 = rng.uniform(0, 360, n)
    hd2[rng.random(n) < 0.1] = np.nan
    mask = excursion_mask(hd2, max_frames)
    assert mask.shape == (n,) and mask.dtype == bool
    # a constant turn of the whole series does not change the mask
    np.testing.assert_array_equal(excursion_mask(hd2 + 77.0, max_frames), mask)


def test_gate_until_clear_applies_the_limit_to_the_recomputed_signal():
    calls = []

    def compute(gone):
        # removing frames 8..12 raises the value at the new edge (frame 13);
        # removing that edge as well leaves nothing over the limit
        calls.append(gone.copy())
        v = np.zeros(30)
        if not gone[10]:
            v[10] = 200.0
        elif not gone[13]:
            v[13] = 150.0
        return v

    mask = gate_until_clear(compute, 30, limit=100.0, pad=2)
    assert np.flatnonzero(mask).tolist() == list(range(8, 16))
    assert len(calls) == 3 and not calls[0].any() and calls[1][8:13].all()
    # one pass only: the frame at the new edge stays
    assert np.flatnonzero(gate_until_clear(compute, 30, 100.0, 2, max_passes=1)).tolist() == [
        8,
        9,
        10,
        11,
        12,
    ]
    # nothing over the limit: one evaluation, empty mask
    calls.clear()
    assert not gate_until_clear(lambda gone: np.full(5, 3.0), 5, 100.0, 2).any()
    assert not gate_until_clear(lambda gone: np.full(0, 3.0), 0, 100.0, 2).any()
