"""Tests for ``scripts/main_findings/cell_level.py``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))

import cell_level as c  # noqa: E402

N_BOOT = 400


def _mice(n_mice: int, n_cells: int) -> np.ndarray:
    """Animal label of each cell: ``n_cells`` cells in each of ``n_mice`` mice."""
    return np.repeat([f"m{i}" for i in range(n_mice)], n_cells)


# ---------------------------------------------------------------- labels


def test_animal_of_strips_the_fibre() -> None:
    got = c.animal_of(["1117646-SFB", "1117646 TFB", "1114353-SFB"])
    assert got.tolist() == ["1117646", "1117646", "1114353"]


def test_animal_of_accepts_plain_ids() -> None:
    assert c.animal_of([1117646, "1118020"]).tolist() == ["1117646", "1118020"]


# ---------------------------------------------------------------- tests over cells


def test_cell_test_keys_and_counts() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(1.0, 0.2, 60)
    values[:3] = np.nan
    r = c.cell_test(values, _mice(6, 10), n_boot=N_BOOT)
    assert set(r) == {"est", "lo", "hi", "p", "n_cells", "n_mice"}
    assert r["n_cells"] == 57
    assert r["n_mice"] == 6
    assert r["lo"] <= r["est"] <= r["hi"]
    assert r["est"] == pytest.approx(np.nanmedian(values))
    json.dumps(r, allow_nan=False)


def test_cell_test_shift_changes_p_not_the_estimate() -> None:
    rng = np.random.default_rng(1)
    values = rng.normal(0.5, 0.1, 80)
    clear = c.cell_test(values, _mice(8, 10), n_boot=N_BOOT)
    at_null = c.cell_test(values, _mice(8, 10), null_value=0.5, n_boot=N_BOOT)
    assert clear["est"] == at_null["est"]
    assert clear["p"] < 0.05 < at_null["p"]


def test_ratio_of_means() -> None:
    v = np.array([[2.0, 1.0], [4.0, 1.0], [0.0, 2.0]])
    assert c.ratio_of_means(v) == pytest.approx(6.0 / 4.0)
    assert not np.isfinite(c.ratio_of_means(np.array([[1.0, 0.0], [2.0, 0.0]])))


def test_ratio_test_recovers_a_ratio() -> None:
    rng = np.random.default_rng(2)
    b = rng.uniform(0.5, 2.0, 90)
    a = 1.5 * b * rng.uniform(0.95, 1.05, 90)
    r = c.ratio_test(a, b, _mice(9, 10), n_boot=N_BOOT)
    assert r["est"] == pytest.approx(1.5, abs=0.05)
    assert r["lo"] <= r["est"] <= r["hi"]
    assert r["p"] < 0.05


def test_ratio_test_no_effect() -> None:
    rng = np.random.default_rng(3)
    a, b = rng.uniform(0.5, 2.0, (2, 120))
    r = c.ratio_test(a, b, _mice(8, 15), n_boot=N_BOOT)
    assert r["lo"] < 1.0 < r["hi"]
    assert r["p"] > 0.05


def test_ratio_test_leaves_out_cells_without_both_values() -> None:
    a = np.r_[np.full(5, np.nan), np.full(40, 2.0)]
    b = np.r_[np.full(5, 1.0), np.full(40, 1.0)]
    mice = np.r_[_mice(5, 1), _mice(5, 8)]
    r = c.ratio_test(a, b, mice, n_boot=N_BOOT)
    assert r["n_cells"] == 40
    assert r["n_mice"] == 5
    assert r["est"] == pytest.approx(2.0)


def test_ratio_test_holds_with_sparse_events() -> None:
    """Cells with all of their few events in one condition do not make the ratio infinite."""
    rng = np.random.default_rng(9)
    events = rng.poisson(2.0, 300)  # few events per cell
    in_a = rng.binomial(events, 2 / 3)  # twice as likely in condition a
    a, b = in_a.astype(float), (events - in_a).astype(float)
    assert ((b == 0) & (a > 0)).mean() > 0.2  # many cells have an infinite ratio of their own
    r = c.ratio_test(a, b, _mice(10, 30), n_boot=N_BOOT)
    assert r["est"] == pytest.approx(2.0, abs=0.4)
    assert np.isfinite([r["lo"], r["hi"]]).all()
    assert r["p"] < 0.05


def test_ratio_test_one_mouse_does_not_carry_it() -> None:
    """An effect in one mouse of six gives an interval that includes no effect."""
    rng = np.random.default_rng(4)
    b = rng.uniform(0.8, 1.2, 120)
    a = b * rng.uniform(0.9, 1.1, 120)
    a[:60] = 3.0 * b[:60]  # half of the cells, all in the first mouse
    mice = np.r_[np.repeat("big", 60), _mice(5, 12)]
    r = c.ratio_test(a, b, mice, n_boot=N_BOOT)
    assert r["est"] > 1.5
    assert r["lo"] < 1.05
    assert r["p"] > 0.05


def test_share_test_against_chance() -> None:
    rng = np.random.default_rng(5)
    mice = _mice(10, 30)
    at_chance = c.share_test(rng.random(300) < 0.05, mice, 0.05, n_boot=N_BOOT)
    above = c.share_test(rng.random(300) < 0.30, mice, 0.05, n_boot=N_BOOT)
    assert at_chance["p"] > 0.05
    assert above["p"] < 0.05
    assert above["est"] == pytest.approx(0.30, abs=0.08)
    assert 0.0 <= above["lo"] <= above["hi"] <= 1.0


def test_mean_difference_test_is_the_difference_of_shares() -> None:
    rng = np.random.default_rng(6)
    a, b = rng.random(200) < 0.4, rng.random(200) < 0.1
    r = c.mean_difference_test(a, b, _mice(10, 20), n_boot=N_BOOT)
    assert r["est"] == pytest.approx(a.mean() - b.mean())
    assert r["p"] < 0.05
    same = c.mean_difference_test(a, a, _mice(10, 20), n_boot=N_BOOT)
    assert same["est"] == 0.0
    assert same["p"] == 1.0


def test_seed_makes_the_result_repeatable() -> None:
    rng = np.random.default_rng(7)
    values = rng.normal(0.1, 1.0, 60)
    first = c.cell_test(values, _mice(6, 10), n_boot=N_BOOT, seed=3)
    again = c.cell_test(values, _mice(6, 10), n_boot=N_BOOT, seed=3)
    other = c.cell_test(values, _mice(6, 10), n_boot=N_BOOT, seed=4)
    assert first == again
    assert (first["lo"], first["hi"]) != (other["lo"], other["hi"])


# ---------------------------------------------------------------- bits per event


def _bits_rows(scores: dict[str, tuple[float, float]], n_rows: int = 4) -> np.ndarray:
    """Rows with, per condition, a data score and a null score per event (10 events a row)."""
    row = []
    for cond in c.BITS_CONDITIONS:
        data, null = scores[cond]
        row += [10 * data, 10.0, 10 * null, 10.0]
    return np.tile(row, (n_rows, 1))


def test_bits_columns_order() -> None:
    assert c.BITS_COLUMNS[:4] == ["m_sWL", "m_nWL", "null_sWL", "null_nWL"]
    assert c.BITS_COLUMNS[-4:] == ["m_sCD", "m_nCD", "null_sCD", "null_nCD"]
    assert len(c.BITS_COLUMNS) == 16


def test_pooled_bits_subtracts_the_null() -> None:
    v = _bits_rows({"WL": (0.5, 0.1), "WD": (0.3, 0.1), "CL": (0.2, 0.0), "CD": (0.1, -0.1)})
    assert c.pooled_bits(v) == pytest.approx([0.4, 0.2, 0.2, 0.2])
    assert c.bits_light_minus_dark(v) == pytest.approx(0.2)
    assert c.bits_own_minus_other(v) == pytest.approx(0.1)


def test_pooled_bits_weights_rows_by_their_events() -> None:
    few = [1.0, 1.0, 0.0, 1.0] * 4  # one event at 1 bit in every condition
    many = [0.0, 9.0, 0.0, 9.0] * 4  # nine events at 0 bits
    assert c.pooled_bits(np.array([few, many])) == pytest.approx([0.1] * 4)


@settings(max_examples=25, deadline=None)
@given(st.integers(1, 6), st.floats(-1.0, 1.0), st.floats(-1.0, 1.0))
def test_pooled_bits_does_not_depend_on_the_number_of_equal_rows(
    n_rows: int, own: float, other: float
) -> None:
    v = _bits_rows(
        {"WL": (own, 0.0), "WD": (own, 0.0), "CL": (other, 0.0), "CD": (other, 0.0)}, n_rows
    )
    assert c.bits_own_minus_other(v) == pytest.approx(own - other, abs=1e-9)
    assert c.bits_light_minus_dark(v) == pytest.approx(0.0, abs=1e-9)


def test_bits_statistics_work_with_the_bootstrap() -> None:
    rng = np.random.default_rng(8)
    v = _bits_rows(
        {"WL": (0.5, 0.0), "WD": (0.5, 0.0), "CL": (0.1, 0.0), "CD": (0.1, 0.0)}, n_rows=60
    )
    v[:, 0::4] += rng.normal(0.0, 0.5, (60, 4))  # noise on the summed data scores
    own = c.cell_test(v, _mice(6, 10), statistic=c.bits_own_minus_other, n_boot=N_BOOT)
    light = c.cell_test(v, _mice(6, 10), statistic=c.bits_light_minus_dark, n_boot=N_BOOT)
    assert own["est"] == pytest.approx(0.4, abs=0.05)
    assert own["p"] < 0.05
    assert light["p"] > 0.05


# ---------------------------------------------------------------- two groups of mice


def _two_groups(rng, n_mice: int, n_cells: int, shift: float, mouse_sd: float):
    """Cells of two groups of ``n_mice`` mice; the second group is higher by ``shift``."""
    animals = np.r_[_mice(n_mice, n_cells), np.char.add("b", _mice(n_mice, n_cells))]
    group = np.repeat(["a", "b"], n_mice * n_cells)
    offset = np.repeat(rng.normal(0, mouse_sd, 2 * n_mice), n_cells)
    values = rng.normal(0, 1, animals.size) + offset + np.where(group == "b", shift, 0.0)
    return values, animals, group


def test_group_difference_estimate_and_counts() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, np.nan])
    animals = np.array(["m1", "m1", "m2", "m2", "m3", "m3", "m4", "m4"])
    group = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])
    r = c.group_difference_test(values, animals, group, "b", n_boot=N_BOOT)
    assert r["est"] == pytest.approx(11.0 - 2.5)
    assert r["n_cells"] == [3, 4] and r["n_mice"] == [2, 2]
    assert r["lo"] <= r["est"] <= r["hi"]
    json.dumps(r, allow_nan=False)


def test_group_difference_finds_a_clear_difference() -> None:
    values, animals, group = _two_groups(np.random.default_rng(0), 6, 20, 2.0, 0.2)
    r = c.group_difference_test(values, animals, group, "b", n_boot=N_BOOT)
    assert r["est"] == pytest.approx(2.0, abs=0.4)
    assert r["lo"] > 0 and r["p"] < 0.02


def test_group_difference_sign_follows_the_positive_group() -> None:
    values, animals, group = _two_groups(np.random.default_rng(1), 5, 10, 1.5, 0.1)
    up = c.group_difference_test(values, animals, group, "b", n_boot=N_BOOT)
    down = c.group_difference_test(values, animals, group, "a", n_boot=N_BOOT)
    assert up["est"] == pytest.approx(-down["est"])
    assert up["n_cells"] == down["n_cells"][::-1]


def test_group_difference_differences_between_mice_widen_the_interval() -> None:
    rng = np.random.default_rng(2)
    alike, animals, group = _two_groups(rng, 5, 40, 0.0, 0.0)
    spread, _, _ = _two_groups(rng, 5, 40, 0.0, 2.0)
    a = c.group_difference_test(alike, animals, group, "b", n_boot=N_BOOT)
    b = c.group_difference_test(spread, animals, group, "b", n_boot=N_BOOT)
    assert (b["hi"] - b["lo"]) > 3 * (a["hi"] - a["lo"])
    assert a["lo"] < 0 < a["hi"]


def test_group_difference_needs_two_mice_per_group() -> None:
    values = np.arange(6.0)
    animals = np.array(["m1", "m1", "m2", "m2", "m3", "m3"])
    group = np.array(["a", "a", "a", "a", "b", "b"])
    with pytest.raises(ValueError, match="two mice"):
        c.group_difference_test(values, animals, group, "b", n_boot=N_BOOT)


def test_labellings_lists_every_choice_with_the_true_one_first() -> None:
    rng = np.random.default_rng(0)
    every = c._labellings(6, 2, 100, rng)
    assert every[0] == (0, 1) and len(every) == 15 and len(set(every)) == 15
    part = c._labellings(15, 4, 50, rng)
    assert part[0] == (0, 1, 2, 3) and len(part) == 50 and len(set(part)) == 50
    assert all(len(set(q)) == 4 and max(q) < 15 for q in part)


def test_shuffle_check_agrees_with_the_bootstrap_on_the_true_labels() -> None:
    for seed, shift, spread in ((0, 0.0, 0.5), (1, 0.6, 0.5), (2, 3.0, 0.3)):
        values, animals, group = _two_groups(np.random.default_rng(seed), 6, 15, shift, spread)
        ref = c.group_difference_test(values, animals, group, "b", n_boot=N_BOOT)
        r = c.group_shuffle_check(values, animals, group, "b", n_boot=1000, max_shuffles=20)
        assert r["p_boot"] == pytest.approx(ref["p"], abs=0.07)
        assert np.sign(r["z"]) == np.sign(ref["est"])


def test_shuffle_check_finds_a_clear_difference() -> None:
    values, animals, group = _two_groups(np.random.default_rng(3), 5, 20, 4.0, 0.2)
    r = c.group_shuffle_check(values, animals, group, "b", n_boot=500)
    assert r["n_shuffles"] == 251  # 10 mice, 5 in the group: 252 labellings
    # only the true labels and their mirror image separate the groups fully
    assert r["p_shuffle"] == pytest.approx(2 / 252)
    assert r["p_boot"] < 0.01
    json.dumps(r, allow_nan=False)


def test_shuffle_check_without_a_difference() -> None:
    values, animals, group = _two_groups(np.random.default_rng(4), 6, 30, 0.0, 1.0)
    r = c.group_shuffle_check(values, animals, group, "b", n_boot=500, max_shuffles=300)
    assert r["n_shuffles"] == 299
    assert 0.0 <= r["false_positive"] <= 0.3
    assert r["p_shuffle"] > 0.05


def test_shuffle_check_constant_values_and_missing_values() -> None:
    animals = np.repeat(["m1", "m2", "m3", "m4", "m5"], 4)
    group = np.repeat(["a", "a", "a", "b", "b"], 4)
    r = c.group_shuffle_check(np.ones(20), animals, group, "b", n_boot=200)
    assert r["z"] == 0.0 and r["p_boot"] == 1.0
    assert r["false_positive"] == 0.0 and r["p_shuffle"] == 1.0 and r["n_shuffles"] == 9
    values = np.arange(20.0)
    values[[0, 7]] = np.nan
    assert c.group_shuffle_check(values, animals, group, "b", n_boot=200)["n_shuffles"] == 9


def test_shuffle_check_needs_two_mice_per_group() -> None:
    animals = np.array(["m1", "m1", "m2", "m2", "m3", "m3"])
    group = np.array(["a", "a", "a", "a", "b", "b"])
    with pytest.raises(ValueError, match="two mice"):
        c.group_shuffle_check(np.arange(6.0), animals, group, "b", n_boot=100)
