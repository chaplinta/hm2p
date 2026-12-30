"""Tests for ``scripts/main_findings/signals.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))

import signals as s  # noqa: E402

EXP = "20220101_10_00_00_1234567"


@pytest.fixture
def sync(tmp_path: Path) -> Path:
    """A small synchronised file: 3 ROIs, 6 frames."""
    path = tmp_path / "sync.h5"
    with h5py.File(path, "w") as h:
        h["spikes"] = np.arange(18, dtype=np.float32).reshape(3, 6) / 10
        h["dff"] = -np.arange(18, dtype=np.float32).reshape(3, 6)
        h["transient_masks"] = np.array(
            [[0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=bool
        )
        h["transients/roi"] = np.array([0, 2, 2, 2, 5], dtype=np.int32)
        h["transients/onset_frame"] = np.array([1.0, 0.0, 3.2, 3.4, 2.0])
    return path


def test_deconv_path(tmp_path: Path) -> None:
    assert s.deconv_path(tmp_path, EXP) == (
        tmp_path / "results" / "main-findings" / "deconv" / f"{EXP}.npy"
    )


def test_without_a_deconvolved_file(sync: Path, tmp_path: Path) -> None:
    with h5py.File(sync) as h:
        got = s.load_signals(h, tmp_path, EXP)
    assert list(got) == ["spikes", "dff", "events"]
    assert all(v.shape == (3, 6) and v.dtype == float for v in got.values())
    assert got["events"].tolist()[0] == [0, 1, 1, 0, 0, 0]
    assert got["dff"][2, 5] == -17.0


def test_with_a_deconvolved_file_and_a_selection(sync: Path, tmp_path: Path) -> None:
    path = s.deconv_path(tmp_path, EXP)
    path.parent.mkdir(parents=True)
    np.save(path, np.full((3, 6), 2.0, dtype=np.float32) * np.arange(3)[:, None])
    with h5py.File(sync) as h:
        by_index = s.load_signals(h, tmp_path, EXP, rois=np.array([2, 0]))
        by_mask = s.load_signals(h, tmp_path, EXP, rois=np.array([True, False, True]))
    assert list(by_index) == list(s.SIGNALS)  # the order in which results are shown
    assert by_index["deconv"][:, 0].tolist() == [4.0, 0.0]
    assert by_index["spikes"][0, 0] == pytest.approx(1.2)
    assert by_mask["deconv"][:, 0].tolist() == [0.0, 4.0]
    assert by_mask["events"].shape == (2, 6)


def test_positive_signals_are_a_subset() -> None:
    assert set(s.POSITIVE) - {"onsets"} < set(s.SIGNALS)
    assert "dff" not in s.POSITIVE


def test_event_onsets_counts_per_frame(sync: Path) -> None:
    with h5py.File(sync) as h:
        got = s.event_onsets(h)
    assert got.shape == (3, 6)
    assert got[0].tolist() == [0, 1, 0, 0, 0, 0]
    assert got[1].sum() == 0
    assert got[2].tolist() == [
        1,
        0,
        0,
        2,
        0,
        0,
    ]  # two events start in frame 3; ROI 5 does not exist


def test_onsets_only_on_request(sync: Path, tmp_path: Path) -> None:
    with h5py.File(sync) as h:
        plain = s.load_signals(h, tmp_path, EXP)
        with_onsets = s.load_signals(h, tmp_path, EXP, rois=np.array([2]), onsets=True)
    assert "onsets" not in plain
    assert list(with_onsets)[-1] == "onsets"
    assert with_onsets["onsets"].tolist() == [[1, 0, 0, 2, 0, 0]]
    assert "onsets" in s.POSITIVE
    assert "onsets" not in s.SIGNALS
