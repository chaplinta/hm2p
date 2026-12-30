"""Tests for ``scripts/main_findings/roi_groups.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))

import roi_groups as g  # noqa: E402


def test_rejected_group_three_ways() -> None:
    got = g.rejected_group(
        snr=[8.0, 8.0, np.nan, 8.0, 2.0, 8.0],
        tau_s=[0.4, 0.4, np.nan, 0.1, 0.4, 5.0],
        n_events=[20, 3, 0, 20, 20, 20],
    )
    assert got.tolist() == [
        "rejected_cell_like",  # clear events with the decay of a cell
        "control",  # too few events
        "rejected_no_event",
        "control",  # decay too fast
        "control",  # events too small against the noise
        "control",  # decay too slow
    ]


def test_rejected_group_edges_are_inclusive() -> None:
    lo, hi = g.TAU_RANGE_S
    got = g.rejected_group([g.MIN_SNR] * 2, [lo, hi], [g.MIN_EVENTS] * 2)
    assert got.tolist() == ["rejected_cell_like"] * 2
    assert g.rejected_group([g.MIN_SNR], [lo], [g.MIN_EVENTS - 1]).tolist() == ["control"]


def test_missing_values_are_not_cell_like() -> None:
    got = g.rejected_group([np.nan, 9.0], [0.5, np.nan], [10, 10])
    assert got.tolist() == ["control", "control"]


@given(
    st.floats(0, 50) | st.just(float("nan")),
    st.floats(0, 10) | st.just(float("nan")),
    st.integers(0, 200),
)
def test_rejected_group_is_one_of_three(snr: float, tau: float, n: int) -> None:
    (got,) = g.rejected_group([snr], [tau], [n])
    assert got in ("rejected_cell_like", "rejected_no_event", "control")
    assert (got == "rejected_no_event") == (n == 0)


def test_roi_groups_uses_type_and_keep() -> None:
    types = np.array([0, 0, 1, 1, 2, 2, 2])
    keep = np.array([1, 0, 1, 0, 0, 1, 0], dtype=bool)
    snr = np.array([9.0, 9.0, 9.0, 9.0, 9.0, 9.0, np.nan])
    tau = np.full(7, 0.5)
    n = np.array([30, 30, 30, 30, 30, 2, 0])
    got = g.roi_groups(types, keep, snr, tau, n)
    assert got.tolist() == [
        "soma",
        "",  # a soma that is not counted
        "dendrite",
        "",
        "rejected_cell_like",  # the keep flag does not apply to rejected ROIs
        "control",
        "rejected_no_event",
    ]
    assert set(got) - {""} <= set(g.GROUPS)


def test_read_groups(tmp_path: Path) -> None:
    path = tmp_path / "sync.h5"
    with h5py.File(path, "w") as h:
        h["roi_types"] = np.array([0, 2, 2, 2], dtype=np.uint8)
        h["roi_keep"] = np.array([True, False, False, False])
        h["roi_qc/snr_event"] = np.array([10.0, 6.0, 6.0, np.nan], dtype=np.float32)
        h["roi_qc/decay_tau_s"] = np.array([0.4, 0.4, 0.05, np.nan], dtype=np.float32)
        h["transients_roi/count"] = np.array([40, 12, 12, 0], dtype=np.int32)
    with h5py.File(path) as h:
        got = g.read_groups(h)
    assert got.tolist() == ["soma", "rejected_cell_like", "control", "rejected_no_event"]


def test_constants() -> None:
    assert pytest.approx(3.0) == g.MIN_SNR
    assert g.TAU_RANGE_S == (0.2, 4.0)
    assert g.MIN_EVENTS == 5
