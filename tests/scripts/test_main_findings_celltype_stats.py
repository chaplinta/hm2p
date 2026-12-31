"""Tests of scripts/main_findings/celltype_stats.py on small synthetic arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import celltype_stats as cs  # noqa: E402


def test_interval_cv_regular_random_and_bursty():
    rng = np.random.default_rng(0)
    assert cs.interval_cv(np.arange(50.0)) == pytest.approx(0.0)
    assert cs.interval_cv(np.cumsum(rng.exponential(1.0, 5000))) == pytest.approx(1.0, abs=0.06)
    bursts = np.concatenate([b * 100.0 + np.arange(5) * 0.2 for b in range(40)])
    assert cs.interval_cv(bursts) > 1.5
    assert np.isnan(cs.interval_cv([1.0, 2.0, 3.0]))
    assert cs.interval_cv([5.0, 1.0, 3.0, 2.0, 4.0, 0.0]) == pytest.approx(0.0)  # order is free


def test_near_share():
    t = np.array([0.0, 0.5, 10.0, 10.4, 10.9, 30.0])
    assert cs.near_share(t, 1.0) == pytest.approx(3 / 5)
    assert cs.near_share(t, 0.1) == 0.0
    assert np.isnan(cs.near_share(t[:4], 1.0))


def test_fano():
    rng = np.random.default_rng(1)
    assert cs.fano(rng.poisson(4.0, 20000)) == pytest.approx(1.0, abs=0.05)
    assert cs.fano(np.r_[np.zeros(90), np.full(10, 40.0)]) > 10
    assert np.isnan(cs.fano(np.zeros(10))) and np.isnan(cs.fano([]))


def test_top_share():
    assert cs.top_share(np.ones(100), 0.1) == pytest.approx(0.1)
    x = np.zeros(100)
    x[:5] = 2.0
    assert cs.top_share(x, 0.1) == pytest.approx(1.0)
    assert cs.top_share(np.r_[np.full(10, 9.0), np.ones(90)], 0.1) == pytest.approx(0.5)
    assert np.isnan(cs.top_share(np.zeros(20))) and np.isnan(cs.top_share([]))


def test_autocorr_at():
    rng = np.random.default_rng(2)
    slow = np.repeat(rng.normal(size=200), 10)  # steps of 10 samples
    assert cs.autocorr_at(slow, 2) > 0.7
    assert abs(cs.autocorr_at(slow, 40)) < 0.15
    assert abs(cs.autocorr_at(rng.normal(size=5000), 3)) < 0.05
    assert np.isnan(cs.autocorr_at(np.ones(50), 2)) and np.isnan(cs.autocorr_at(slow[:4], 3))
    assert np.isnan(cs.autocorr_at(slow, 0))


def test_coupling_finds_the_rows_that_follow_the_others():
    rng = np.random.default_rng(3)
    common = rng.gamma(2.0, 1.0, size=600)
    x = np.vstack([rng.poisson(common * 3) for _ in range(6)] + [rng.poisson(3.0, size=(2, 600))])
    c = cs.coupling(x.astype(float))
    assert (c[:6] > 0.3).all() and (np.abs(c[6:]) < 0.2).all()
    assert np.isnan(cs.coupling(x[:2].astype(float))).all()  # too few rows
    y = x.astype(float)
    y[0] = 1.0
    assert np.isnan(cs.coupling(y)[0]) and np.isfinite(cs.coupling(y)[1])


def test_coupling_does_not_let_one_bright_row_stand_for_the_rest():
    rng = np.random.default_rng(4)
    a = rng.poisson(5.0, 500).astype(float)
    x = np.vstack([a * 1000, rng.poisson(5.0, size=(4, 500)).astype(float)])
    assert abs(cs.coupling(x)[1]) < 0.2  # row 1 does not follow the bright row 0


def test_switch_response():
    x = np.ones((3, 200))
    x[0, 50:60] = 3.0  # rises at frame 50
    x[1, 40:50] = 3.0  # falls at frame 50
    x[0, 150:160] = 3.0
    x[1, 140:150] = 3.0
    size, rose = cs.switch_response(x, [50, 150], 10, 10)
    assert size[0] > 0 and size[1] < 0 and size[2] == 0.0
    assert rose[0] == 1.0 and rose[1] == 0.0 and np.isnan(rose[2])
    assert size[0] == pytest.approx(2.0 / x[0].mean())
    size, rose = cs.switch_response(x, [5, 195], 10, 10)  # too close to the ends
    assert np.isnan(size).all() and np.isnan(rose).all()
    size, _ = cs.switch_response(np.zeros((1, 100)), [50], 10, 10)
    assert np.isnan(size[0])
