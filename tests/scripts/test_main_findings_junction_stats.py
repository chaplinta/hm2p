"""Tests of scripts/main_findings/junction_stats.py on small made-up trials."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import junction_stats as js  # noqa: E402

RNG = np.random.default_rng(3)
N = 240
STRATA = RNG.integers(0, 4, N)
LABEL = RNG.random(N) < 0.4
HALF = np.arange(N) // 20 % 2 == 0


def noise(k=6, seed=0):
    return np.random.default_rng(seed).normal(size=(N, k))


def test_window_means():
    x = np.arange(20.0).reshape(2, 10)
    mid, good = np.arange(10) + 0.5, np.ones(10, bool)
    m = js.window_means(x, mid, [0, 2, 8], [3, 4, 9], good)
    np.testing.assert_allclose(m[:2], [[1, 11], [2.5, 12.5]])
    assert np.isnan(m[2]).all()  # one frame only
    good[1:3] = False
    m = js.window_means(x, mid, [0, 2], [3, 6], good)
    assert np.isnan(m[0]).all()
    np.testing.assert_allclose(m[1], [4, 14])


def test_codes_and_demean():
    s = js.codes([1, 1, 2, 2], ["a", "b", "a", "a"])
    assert len(set(s[:3])) == 3 and s[2] == s[3]
    v = js.demean(np.array([[1.0], [5.0], [2.0], [4.0]]), s)
    np.testing.assert_allclose(v[:, 0], [0, 0, -1, 1])
    assert js.demean(np.array([1.0, 3.0]), np.zeros(2, int)).tolist() == [-1, 1]


def test_both_kinds():
    k = js.both_kinds([0, 0, 1, 1, 1], [True, False, True, True, True])
    assert k.tolist() == [True, True, False, False, False]
    assert not js.both_kinds([0, 0, 0], [True, False, False], 2).any()
    assert js.both_kinds(np.zeros(0, int), np.zeros(0, bool)).size == 0


def test_with_lags():
    x = np.arange(4.0)[:, None]
    assert js.with_lags(x, (0, 1, -1)).T.tolist() == [[0, 1, 2, 3], [0, 0, 1, 2], [1, 2, 3, 3]]


def test_permutations_stay_in_strata():
    o = js.permutations(STRATA, 20, np.random.default_rng(0))
    assert all((STRATA[q] == STRATA).all() for q in o)
    assert all(sorted(q) == list(range(N)) for q in o)
    assert not (o[0] == o[1]).all()


def test_two_kinds_finds_a_difference_and_ignores_strata():
    y = noise() + STRATA[:, None] * 5
    y[:, 0] += 1.5 * LABEL
    r = js.two_kinds(y, LABEL, STRATA, HALF)
    assert r["d"][0] == pytest.approx(1.5, abs=0.3)
    assert r["p"][0] < 0.01 and (r["p"][1:] > 0.01).all()
    assert r["cv"][0] > 0.5 and np.abs(r["cv"][1:]).max() < 0.2
    assert r["n1"] + r["n0"] == N


def test_two_kinds_share_without_an_effect():
    r = js.two_kinds(noise(400, 12), LABEL, STRATA, HALF)
    assert 0.02 < (r["p"] < 0.05).mean() < 0.09
    assert abs(r["cv"].mean()) < 0.01


def test_two_kinds_without_trials():
    r = js.two_kinds(noise(2), np.ones(N, bool), STRATA, HALF)
    assert np.isnan(r["d"]).all() and r["n0"] == 0
    flat = js.two_kinds(np.zeros((N, 1)), LABEL, STRATA, HALF)
    assert np.isnan(flat["p"]).all() and flat["d"][0] == 0


def test_stratum_differences():
    y = np.array([[1.0], [3.0], [5.0], [7.0]])
    d, w = js.stratum_differences(y, [True, False, True, True], [0, 0, 1, 1], [0, 1])
    assert d[:, 0].tolist() == [-2, 0] and w.tolist() == [0.5, 0]


def test_agreement():
    d = np.array([[1.0, 1.0], [-1.0, 2.0]])
    a = js.agreement(d, np.ones(2), d, np.ones(2))
    np.testing.assert_allclose(a, [1, 2.5])
    assert np.isnan(js.agreement(d, np.zeros(2), d, np.ones(2))).all()


def test_any_sign_finds_opposite_signs():
    sign = np.array([1, -1, 1, -1])[STRATA]
    y = noise()
    y[:, 0] += 1.2 * LABEL * sign
    r = js.any_sign(y, LABEL, STRATA, HALF, n_perm=200)
    assert r["p"][0] < 0.01 and (r["p"][1:] > 0.01).all()
    assert r["cv"][0] > 0.4 and np.abs(r["cv"][1:]).max() < 0.25
    assert js.two_kinds(y, LABEL, STRATA, HALF)["cv"][0] < 0.3
    assert np.isnan(js.any_sign(y, np.ones(N, bool), STRATA, HALF)["p"]).all()


def test_any_sign_share_without_an_effect():
    r = js.any_sign(noise(200, 11), LABEL, STRATA, HALF, n_perm=200)
    assert 0.01 < (r["p"] < 0.05).mean() < 0.1
    assert abs(r["cv"].mean()) < 0.01


def test_shared_difference():
    sign = np.array([1, -1, 1, -1])[STRATA]
    effect = (LABEL * sign)[:, None] * np.array([[1.0, 0.0]])
    a, b = noise(2, 1) + effect, noise(2, 2) + effect
    r = js.shared_difference((a, LABEL, STRATA), (b, LABEL, STRATA))
    assert r[0] > 0.4 and abs(r[1]) < 0.15
    opposite = js.shared_difference((a, LABEL, STRATA), (b - 2 * effect, LABEL, STRATA))
    assert opposite[0] < -0.4
    none = js.shared_difference((a, LABEL, STRATA), (b, LABEL, STRATA + 10))
    assert np.isnan(none).all()
