"""Tests for hm2p.anatomy.register. brainreg itself is never run."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hm2p.anatomy import register as reg


@pytest.fixture
def brains(tmp_path: Path) -> Path:
    """The layout of the sorted-brains folder, with empty files."""
    folder = tmp_path / "brains-sorted"
    (folder / "green").mkdir(parents=True)
    for name in ("ds_A_ch03_chan_3_green", "ds_B_ch03_chan_3_green"):
        (folder / f"{name}.tif").touch()
        (folder / "green" / f"{name}.tif").touch()
    (folder / "ds_A_ch02_chan_2_red.tif").touch()
    (folder / "green_notes.txt").touch()
    return folder


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record the commands instead of running them."""
    seen: list[list[str]] = []
    monkeypatch.setattr(reg.subprocess, "run", lambda cmd, check: seen.append(cmd))
    return seen


def test_find_signal_channels_skips_the_copies_in_the_subfolder(brains: Path) -> None:
    found = reg.find_signal_channels(brains)
    assert found == [
        brains / "ds_A_ch03_chan_3_green.tif",
        brains / "ds_B_ch03_chan_3_green.tif",
    ]
    assert [p.name for p in reg.find_signal_channels(brains, "red")] == [
        "ds_A_ch02_chan_2_red.tif"
    ]


def test_run_brainreg_command(brains: Path, tmp_path: Path, calls: list[list[str]]) -> None:
    signal = brains / "ds_A_ch03_chan_3_green.tif"
    out = tmp_path / "out" / "A"
    assert reg.run_brainreg(signal, out) == out
    assert out.is_dir()
    assert calls == [
        ["brainreg", str(signal), str(out), "-v", "25.0", "25.0", "25.0"]
        + ["--orientation", "psl", "--atlas", "allen_mouse_25um", "--save-original-orientation"]
    ]


def test_run_brainreg_additional_channel(
    brains: Path, tmp_path: Path, calls: list[list[str]]
) -> None:
    red = brains / "ds_A_ch02_chan_2_red.tif"
    green = brains / "ds_A_ch03_chan_3_green.tif"
    reg.run_brainreg(red, tmp_path / "out", additional=[green])
    assert calls[0][-2:] == ["--additional", str(green)]


def test_run_brainreg_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        reg.run_brainreg(tmp_path / "none.tif", tmp_path / "out")


def test_batch_register_continues_after_a_failure(
    brains: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(cmd: list[str], check: bool) -> None:
        if "ds_A" in cmd[1]:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(reg.subprocess, "run", fake_run)
    results = reg.batch_register(brains, tmp_path / "out")
    assert [r["status"] for r in results] == ["error", "success"]
    assert "error" in results[0]
    assert results[1]["output_dir"].endswith("ds_B_ch03_chan_3_green")


def test_batch_register_empty_folder(tmp_path: Path) -> None:
    assert reg.batch_register(tmp_path, tmp_path / "out") == []
