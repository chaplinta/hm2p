"""Tests for hm2p.patching.adaptation (synthetic spike trains)."""

from __future__ import annotations

import numpy as np
import pytest

from hm2p.patching.adaptation import (
    _early_late_rate_ratio,
    cell_adaptation,
    sweep_adaptation,
)


def _regular(n: int, isi: float, start: float = 0.05) -> list[float]:
    return [start + k * isi for k in range(n)]


def _adapting(n: int, first_isi: float, growth: float, start: float = 0.05) -> list[float]:
    t, isi, out = start, first_isi, []
    for _ in range(n):
        out.append(t)
        t += isi
        isi *= growth
    return out


def test_regular_vs_adapting() -> None:
    reg = sweep_adaptation(np.array(_regular(10, 0.05)))
    ada = sweep_adaptation(np.array(_adapting(10, 0.02, 1.3)))
    assert abs(reg["adaptation_index"]) < 1e-9 and reg["sfa_ratio"] == pytest.approx(1.0)
    assert ada["adaptation_index"] > 0.1 and ada["sfa_ratio"] > 5
    assert ada["early_late_rate_ratio"] > reg["early_late_rate_ratio"]
    assert reg["isi_cv"] < 1e-9 and reg["first_isi_ms"] == pytest.approx(50.0)


def test_sweep_adaptation_few_spikes() -> None:
    out = sweep_adaptation(np.array([0.1, 0.2]))
    assert np.isnan(out["adaptation_index"]) and out["first_isi_ms"] == pytest.approx(100.0)
    assert np.isnan(sweep_adaptation(np.zeros(0))["isi_cv"])


def test_early_late_ratio_edge_cases() -> None:
    assert np.isnan(_early_late_rate_ratio(np.array([0.1, 0.2, 0.3])))
    assert np.isnan(_early_late_rate_ratio(np.full(8, 0.5)))


def test_cell_adaptation_selects_sweeps() -> None:
    stim = np.array([0.0, 50.0, 100.0, 150.0])
    trains = [[], _regular(3, 0.1), _regular(7, 0.08), _adapting(12, 0.02, 1.2)]
    out = cell_adaptation(trains, stim, target_spikes=6)
    assert out["max_n_spikes"] == 12 and out["max_adaptation_index"] > 0.05
    assert out["matched_current"] == 100.0 and out["matched_n_spikes"] == 7
    assert np.isnan(out["fi_slope_spikes_per_pa"])  # only three steps fire


def test_fi_slope_ignores_depolarisation_block() -> None:
    stim = np.arange(0.0, 500.0, 50.0)
    counts = [0, 0, 2, 4, 6, 8, 8, 5, 2, 1]
    out = cell_adaptation([_regular(n, 0.05) for n in counts], stim)
    assert out["fi_slope_spikes_per_pa"] == pytest.approx(2 / 50)


def test_cell_adaptation_no_spikes_and_bad_shape() -> None:
    out = cell_adaptation([[], [], []], np.array([0.0, 10.0, 20.0]))
    assert np.isnan(out["matched_current"]) and np.isnan(out["max_adaptation_index"])
    assert np.isnan(out["fi_slope_spikes_per_pa"])
    with pytest.raises(ValueError):
        cell_adaptation([[], [], []], np.array([0.0]))
