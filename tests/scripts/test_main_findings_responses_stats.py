"""Tests for ``scripts/main_findings/responses_stats.py`` on small synthetic arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))

import cell_level as c  # noqa: E402
import responses_stats as r  # noqa: E402

N_BOOT = 3000


def _data(effect: float = 0.0, n_mice: int = 8, n_rois: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    a = np.repeat([f"m{i}" for i in range(n_mice)], n_rois)
    mouse = np.repeat(rng.normal(0, 0.3, n_mice), n_rois)
    return effect + mouse + rng.normal(0, 1, a.size), a


# ---------------------------------------------------------------- tests over ROIs


def test_mean_test_agrees_with_cell_level() -> None:
    v, a = _data(0.3)
    fast, slow = r.mean_test(v, a, n_boot=N_BOOT), c.cell_test(v, a, np.mean, n_boot=N_BOOT)
    assert fast["est"] == pytest.approx(slow["est"])
    assert fast["lo"] == pytest.approx(slow["lo"], abs=0.05)
    assert fast["hi"] == pytest.approx(slow["hi"], abs=0.05)
    assert fast["p"] == pytest.approx(slow["p"], abs=0.03)
    assert (fast["n_rois"], fast["n_mice"]) == (96, 8)


def test_ratio_test_agrees_with_cell_level() -> None:
    v, a = _data(5.0)
    w, _ = _data(4.0, seed=1)
    fast, slow = r.ratio_test(v, w, a, n_boot=N_BOOT), c.ratio_test(v, w, a, n_boot=N_BOOT)
    assert fast["est"] == pytest.approx(slow["est"])
    assert fast["lo"] == pytest.approx(slow["lo"], abs=0.03)
    assert fast["hi"] == pytest.approx(slow["hi"], abs=0.03)


def test_type_test_agrees_with_cell_level() -> None:
    v, a = _data(0.0, n_mice=7)
    g = np.where(np.isin(a, ["m0", "m1", "m2"]), "penk", "nonpenk")
    v = v + (g == "penk") * 0.8
    fast = r.type_test(v, a, g, n_boot=N_BOOT, n_boot_shuffle=500)
    slow = c.group_difference_test(v, a, g, "penk", n_boot=N_BOOT)
    check = c.group_shuffle_check(v, a, g, "penk", n_boot=500)
    assert fast["est"] == pytest.approx(slow["est"])
    assert fast["lo"] == pytest.approx(slow["lo"], abs=0.08)
    assert fast["p_shuffle"] == pytest.approx(check["p_shuffle"], abs=0.06)
    assert fast["n_mice"] == [3, 4] and fast["n_rois"] == [36, 48]
    assert np.isnan(r.type_test(v, a, g, n_boot=100, n_boot_shuffle=0)["p_shuffle"])


def test_tests_leave_out_missing_values_and_need_two_mice() -> None:
    v, a = _data()
    v[:5] = np.nan
    assert r.mean_test(v, a, n_boot=100)["n_rois"] == 91
    with pytest.raises(ValueError, match="two mice"):
        r.mean_test([1.0, 2.0], ["x", "x"], n_boot=100)
    with pytest.raises(ValueError, match="two mice"):
        r.ratio_test([1.0, 2.0], [1.0, 2.0], ["x", "x"], n_boot=100)
    with pytest.raises(ValueError, match="two mice"):
        r.type_test([1.0, 2.0, 3.0], ["x", "y", "z"], ["penk", "nonpenk", "nonpenk"], n_boot=100)


def test_group_test_uses_mice_that_hold_both_groups() -> None:
    v, a = _data(1.0)
    w, b = _data(0.0, n_mice=6, seed=2)
    got = r.group_test(v, a, w, b, n_boot=N_BOOT)
    assert got["n_mice"] == 6 and got["n_rois"] == [72, 72]
    assert got["lo"] < got["est"] < got["hi"] and got["p"] < 0.05
    with pytest.raises(ValueError, match="both groups"):
        r.group_test([1.0], ["x"], [1.0], ["y"], n_boot=50)


def test_two_sided_and_bh() -> None:
    assert r.two_sided(np.ones(99), 0.0) == pytest.approx(0.02)
    assert np.isnan(r.two_sided(np.array([np.nan]), 0.0))
    q = r.bh([0.01, 0.04, np.nan, 0.03])
    assert q[0] == pytest.approx(0.03) and np.isnan(q[2]) and q[1] == pytest.approx(0.04)
    assert np.isnan(r.bh([np.nan])).all()


@given(st.lists(st.floats(0, 1), min_size=1, max_size=30))
def test_bh_is_never_below_p(p) -> None:
    q = r.bh(p)
    assert (q >= np.array(p) - 1e-12).all() and (q <= 1).all()


# ---------------------------------------------------------------- traces


def test_runs_and_cond_mean() -> None:
    s, e = r.runs([0, 1, 1, 0, 1])
    assert s.tolist() == [1, 4] and e.tolist() == [3, 5]
    x = np.array([[1.0, 2.0, 3.0]])
    assert r.cond_mean(x, np.array([True, False, True]))[0] == 2
    assert np.isnan(r.cond_mean(x, np.array([True, False, False]), 2)[0])


def test_bin_means() -> None:
    m, n = r.bin_means(np.array([[1.0, 3.0, 5.0, 9.0]]), np.array([0, 0, 2, -1]), 3)
    assert m[0, 0] == 2 and np.isnan(m[0, 1]) and m[0, 2] == 5
    assert n.tolist() == [2, 0, 1]


def test_noise_sd_ignores_a_slow_drift() -> None:
    x = np.random.default_rng(0).normal(0, 0.5, 20000) + np.linspace(0, 50, 20000)
    assert r.noise_sd(x, np.ones(x.size, bool)) == pytest.approx(0.5, rel=0.05)
    assert np.isnan(r.noise_sd(x, np.zeros(x.size, bool)))


def test_aligned_interpolates_and_marks_the_ends() -> None:
    t = np.arange(10.0)
    got = r.aligned(2 * t, t, np.array([4.5, 9.0]), np.array([-1.0, 0.0, 1.0]))
    assert got[0].tolist() == [7, 9, 11] and np.isnan(got[1]).all()


def test_decay_half_time() -> None:
    g = np.arange(0, 5, 0.01)
    assert r.decay_half_time(np.exp(-g), g) == pytest.approx(np.log(2), abs=0.01)
    assert np.isnan(r.decay_half_time(np.ones(5), np.arange(5.0)))
    assert np.isnan(r.decay_half_time(np.full(5, np.nan), np.arange(5.0)))


def test_isolated() -> None:
    assert r.isolated(np.array([0.0, 5.0, 6.0, 20.0]), 2, 3).tolist() == [True, False, False, True]
    assert r.isolated(np.array([]), 2, 3).size == 0


# ---------------------------------------------------------------- behaviour


def test_state_changes_need_both_sides_held() -> None:
    s = np.array([0, 0, 0, 1, 1, 1, 0, 1, 1, 1])
    assert r.state_changes(s == 0, s == 1, 3).tolist() == [3]
    assert r.state_changes(s == 0, s == 1, 1).tolist() == [3, 7]


def test_time_in_state() -> None:
    got = r.time_in_state(np.array([0, 0, 1, 1, 1, 0]), np.arange(6) * 0.5)
    assert got.tolist() == [0, 0.5, 0, 0.5, 1.0, 0]


def test_rank_shift_test_finds_a_relation_and_keeps_its_level() -> None:
    rng = np.random.default_rng(3)
    v = np.convolve(rng.normal(size=1200), np.ones(10), "same")
    x = np.vstack([v + rng.normal(0, 1, v.size), np.zeros(v.size)])
    rho, p = r.rank_shift_test(x, v, 40)
    assert rho[0] > 0.8 and p[0] < 0.01 and np.isnan(rho[1]) and np.isnan(p[1])
    other = np.array([np.convolve(q, np.ones(10), "same") for q in rng.normal(size=(200, 1200))])
    assert (r.rank_shift_test(other, v, 40)[1] < 0.05).mean() < 0.12
    assert np.isnan(r.rank_shift_test(x[:, :50], v[:50], 40)[0]).all()


def test_partial_ranks_of_sparse_traces_do_not_correlate_through_the_regressors() -> None:
    rng = np.random.default_rng(1)
    reg = rng.normal(size=(2000, 3))
    x = (rng.random((40, 2000)) < 0.03).astype(float)  # independent of each other and of reg
    z = r.partial_ranks(x, reg)
    cc = (z @ z.T / 2000)[np.triu_indices(40, 1)]
    assert abs(cc.mean()) < 0.01
    assert np.abs(z @ r.ranks_z(reg.T).T / 2000).max() < 1e-6
    shared = reg[:, 0] + rng.normal(0, 0.3, (2, 2000))  # two traces that follow a regressor
    raw, held = r.ranks_z(shared), r.partial_ranks(shared, reg)
    assert raw[0] @ raw[1] / 2000 > 0.8 and abs(held[0] @ held[1] / 2000) < 0.1
    assert np.isnan(r.partial_ranks(np.zeros((1, 2000)), reg)).all()


def test_rank_residual_takes_out_the_dependence() -> None:
    v = np.random.default_rng(0).normal(size=500)
    assert np.abs(r.rank_residual(np.exp(v), v)).max() < 1e-6


# ---------------------------------------------------------------- tuning


@given(st.floats(-720, 720), st.floats(-720, 720))
@settings(max_examples=50)
def test_circular_difference_is_between_0_and_180(a, b) -> None:
    d = r.circular_difference(a, b)
    assert 0 <= d <= 180 and d == pytest.approx(r.circular_difference(b, a), abs=1e-6)


def test_circular_difference_across_zero() -> None:
    assert r.circular_difference(350, 20) == pytest.approx(30)


def test_field_measures() -> None:
    m = np.zeros((6, 6))
    m[0, :3] = 2.0
    m[4:, 4:] = 1.5
    m[2, 2] = 1.0  # one bin: in the share, not a patch
    m[5, 0] = np.nan
    share, n = r.field_measures(m)
    assert share == pytest.approx(8 / 35) and n == 2
    assert np.isnan(r.field_measures(np.zeros((2, 2)))[0])
