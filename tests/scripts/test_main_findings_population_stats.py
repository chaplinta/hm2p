"""Tests of scripts/main_findings/population_stats.py on small synthetic arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import population_stats as ps  # noqa: E402


def test_rank_z_gives_spearman_and_zero_for_a_flat_row():
    rng = np.random.default_rng(0)
    x = rng.gamma(0.3, size=(3, 400))
    x[1] += 0.5 * x[0]
    x[2] = 4.0
    z = ps.rank_z(x)
    assert (z @ z.T / 400)[0, 1] == pytest.approx(spearmanr(x[0], x[1])[0])
    assert np.all(z[2] == 0)
    assert z[:2].mean(axis=1) == pytest.approx([0, 0])
    assert z[:2].std(axis=1) == pytest.approx([1, 1])


def test_rank_residual_removes_what_the_predictions_share():
    """Two sparse cells that follow one prediction and are otherwise independent."""
    rng = np.random.default_rng(1)
    n = 6000
    drive = np.repeat([0.02, 0.2], n // 2)[rng.permutation(n)]  # shared prediction
    mu = np.vstack([drive, drive * 1.5])
    y = rng.poisson(mu).astype(float)
    plain = ps.rank_z(y - mu)
    assert (plain @ plain.T / n)[0, 1] > 0.2  # ranks of y - mu: the prediction itself
    z = ps.rank_residual(y, mu)
    assert abs((z @ z.T / n)[0, 1]) < 0.04
    # activity the two cells share beyond the prediction stays
    extra = rng.random(n) < 0.05
    z = ps.rank_residual(y + extra, mu)
    assert (z @ z.T / n)[0, 1] > 0.1


def test_roll_rows_and_shift_corr():
    z = np.arange(12.0).reshape(2, 6)
    assert np.array_equal(ps.roll_rows(z, [1, -2])[0], np.roll(z[0], 1))
    assert np.array_equal(ps.roll_rows(z, [1, -2])[1], np.roll(z[1], -2))
    rng = np.random.default_rng(2)
    a = rng.normal(size=300)
    u = ps.rank_z(np.vstack([a, np.roll(a, 7)]))
    c = ps.shift_corr(u, [0, 7, 50])
    assert c.shape == (3, 2, 2)
    assert c[0, 0, 0] == pytest.approx(1.0)
    assert c[1, 0, 1] == pytest.approx(1.0)  # row 0 shifted by 7 is row 1
    assert abs(c[2, 0, 1]) < 0.2


def test_allowed_shifts_leave_out_short_shifts_and_those_that_keep_the_light_phase():
    phase = np.arange(600.0) % 120.0
    ok = ps.allowed_shifts(phase, 120.0, min_shift=60, tol=5.0)
    assert not ok[:60].any() and not ok[541:].any()
    assert ok[60] and ok[100] and ok[300] and ok[540]
    for s in (118, 120, 125, 240, 357, 480):
        assert not ok[s]
    assert ok[126] and ok[114]
    assert np.array_equal(ok[1:], ok[1:][::-1])  # a shift and its reverse pair the same bins


def test_independent_shifts_keep_every_pair_allowed():
    phase = np.arange(900.0) % 120.0
    ok = ps.allowed_shifts(phase, 120.0, min_shift=30, tol=5.0)
    rng = np.random.default_rng(3)
    for _ in range(20):
        s = ps.independent_shifts(10, ok, rng)
        d = (s[:, None] - s[None, :]) % 900
        assert ok[d[~np.eye(10, dtype=bool)]].all()
    with pytest.raises(ValueError):
        ps.independent_shifts(10, ps.allowed_shifts(phase[:200], 120.0, 60, 5.0), rng)


def test_spaced_subsample():
    xy = np.column_stack([np.arange(12) * 10.0, np.zeros(12)])
    dist = np.abs(xy[:, None, 0] - xy[None, :, 0])
    rng = np.random.default_rng(4)
    s = ps.spaced_subsample(dist, 4, 30.0, rng)
    assert s.size == 4 and np.diff(xy[s, 0]).min() >= 30.0
    assert ps.spaced_subsample(dist, 5, 30.0, rng) is None  # 0, 30, 60, 90: four at most


def test_distance_profile_bins_and_identity_null():
    # four cells on a line at 0, 10, 20, 100: correlation falls with distance
    pos = np.array([0.0, 10.0, 20.0, 100.0])
    dist = np.abs(pos[:, None] - pos[None, :])
    corr = np.exp(-dist / 20.0)
    out = ps.distance_profile(corr, dist, [5.0, 15.0, 50.0, 150.0], 200, np.random.default_rng(5))
    assert out["n"].tolist() == [2, 1, 3]
    assert out["mean"] == pytest.approx(
        [np.exp(-0.5), np.exp(-1.0), np.exp([-5.0, -4.5, -4.0]).mean()]
    )
    assert out["rho"] == pytest.approx(-1.0)
    assert out["null_mean"].shape == (200, 3)
    assert out["null_rho"].mean() > -0.5  # exchanged cells: no relation on average
    # a pair whose distance is NaN is left out of the bins
    far = np.where(dist == 10.0, np.nan, dist)
    assert ps.distance_profile(corr, far, [5.0, 15.0, 50.0, 150.0], 1, np.random.default_rng(5))[
        "n"
    ].tolist() == [0, 1, 3]


def test_participation_ratio_of_known_covariances():
    assert ps.participation_ratio(np.ones(7)) == pytest.approx(7.0)
    assert ps.participation_ratio([5.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert ps.participation_ratio([4.0, 1.0, 1.0, 1.0, 1.0]) == pytest.approx(64.0 / 20.0)
    # n cells with the same correlation c between all pairs: one eigenvalue 1 + (n - 1) c
    n, c = 10, 0.2
    eig = np.linalg.eigvalsh(np.full((n, n), c) + (1 - c) * np.eye(n))
    assert ps.participation_ratio(eig) == pytest.approx(n**2 / (n + n * (n - 1) * c**2))


def test_n_above_null_stops_at_the_first_eigenvalue_that_is_not_above():
    null = np.tile([1.5, 1.2, 1.0, 0.8], (50, 1))
    assert ps.n_above_null([3.0, 2.0, 0.9, 0.85], null) == 2  # the last is above but comes late
    assert ps.n_above_null([1.0, 1.0, 1.0, 1.0], null) == 0
    assert ps.n_above_null([9.0, 8.0, 7.0, 6.0], null) == 4


def test_holdout_recovers_the_rank_of_a_low_rank_population():
    rng = np.random.default_rng(6)
    cells, bins, rank = 12, 2400, 3
    load = rng.normal(size=(cells, rank))
    z = load @ rng.normal(size=(rank, bins)) + rng.normal(size=(cells, bins))
    fold = (np.arange(bins) // 200) % 4
    scores = ps.holdout_scores(z, fold, range(1, 7))
    assert ps.first_peak(scores) == rank
    assert scores[rank - 1] > 0.3
    # cells without anything shared: no dimension is found
    alone = rng.normal(size=(cells, bins))
    assert ps.first_peak(ps.holdout_scores(alone, fold, range(1, 4))) == 0


def test_first_peak():
    assert ps.first_peak([0.1, 0.2, 0.15, 0.3]) == 2
    assert ps.first_peak([-0.01, 0.2]) == 0
    assert ps.first_peak([0.1, 0.2, 0.3]) == 3


def test_population_events_are_found_and_the_null_stays_at_its_level():
    rng = np.random.default_rng(7)
    cells, bins = 10, 1500
    active = rng.random((cells, bins)) < 0.05
    planted = np.arange(100, 1500, 140)
    active[:6, planted] = True
    ok = ps.allowed_shifts(np.arange(bins) % 120.0, 120.0, 40, 5.0)
    shifts = np.array([ps.independent_shifts(cells, ok, rng) for _ in range(100)])
    out = ps.population_events(active, shifts)
    assert out["event"][planted].all()
    assert out["event"].sum() <= planted.size + 3
    assert out["null_share"].mean() <= 0.01
    assert out["null_count"].shape == (100, bins)
    assert np.array_equal(out["count"], active.sum(axis=0))
