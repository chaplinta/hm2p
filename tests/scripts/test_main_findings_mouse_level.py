"""Tests for ``scripts/main_findings/mouse_level.py``."""

from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))

import mouse_level as m  # noqa: E402


def test_complete_separation_in_one_stratum() -> None:
    values = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]
    group = ["a", "a", "a", "b", "b", "b"]
    r = m.stratified_permutation(values, group, ["s"] * 6, "b")
    assert r["delta"] == 1.0
    assert r["p"] == pytest.approx(2 / comb(6, 3))  # the two most extreme of 20 splits
    assert r["n"] == 6


def test_sign_follows_the_positive_group() -> None:
    values = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]
    group = ["a", "a", "a", "b", "b", "b"]
    assert m.stratified_permutation(values, group, ["s"] * 6, "a")["delta"] == -1.0


def test_strata_are_ranked_separately() -> None:
    """A shift between strata does not count as a difference between groups."""
    values = [1.0, 2.0, 3.0, 4.0, 101.0, 102.0, 103.0, 104.0]
    group = ["a", "b", "a", "b", "a", "b", "a", "b"]
    strata = ["x"] * 4 + ["y"] * 4
    separate = m.stratified_permutation(values, group, strata, "b")
    assert separate["delta"] == pytest.approx(0.5)
    # 36 splits; the observed statistic is reached or passed in both tails by 16 of them
    assert separate["p"] == pytest.approx(16 / 36)
    confounded = m.stratified_permutation(values, ["a"] * 4 + ["b"] * 4, ["s"] * 8, "b")
    assert confounded["delta"] == 1.0
    assert m.stratified_permutation(values, ["a"] * 4 + ["b"] * 4, strata, "b")["p"] is None


def test_leaves_out_non_finite_values_and_one_sided_strata() -> None:
    values = [1.0, np.nan, 3.0, 4.0, 5.0, 6.0]
    group = ["a", "b", "a", "b", "b", "b"]
    strata = ["x", "x", "x", "x", "y", "y"]
    r = m.stratified_permutation(values, group, strata, "b")
    assert r["n"] == 3  # stratum y holds one group only; one value of x is missing
    assert r["delta"] == 1.0
    assert r["p"] == pytest.approx(2 / 3)


def test_no_difference_gives_a_large_p() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=14)
    group = np.array(["a", "b"] * 7)
    strata = np.array(["x"] * 8 + ["y"] * 6)
    r = m.stratified_permutation(values, group, strata, "b")
    assert 0.0 < r["p"] <= 1.0
    assert -1.0 <= r["delta"] <= 1.0
    flipped = m.stratified_permutation(-values, group, strata, "b")
    assert flipped["p"] == pytest.approx(r["p"])
    assert flipped["delta"] == pytest.approx(-r["delta"])
