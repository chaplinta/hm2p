"""Tests for ``scripts/patching/run_patching.py`` (synthetic metadata, no recordings)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "patching"))

import run_patching as rp  # noqa: E402


@pytest.fixture()
def config_path(tmp_path: Path) -> Path:
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "animals.csv").write_text(
        "animal_id,date_slice,date_confocal\nA,220121,220124\nB,220307,220309\n"
    )
    (meta / "cells.csv").write_text(
        "cell_index,animal_id,slice_id,cell_slice_id,ephys_id,cell_type,hemisphere,good_morph\n"
        "1,A,S1,1,SW0001,penkpos,L,1\n2,A,S1,2,,penkpos,L,0\n3,B,S1,1,SW0001,penkneg,R,0\n"
    )
    (tmp_path / "ephys" / "220121" / "SW0001").mkdir(parents=True)
    path = tmp_path / "patching.yaml"
    path.write_text(
        f"metadata_dir: {meta}\nephys_dir: {tmp_path / 'ephys'}\nmorph_dir: {tmp_path / 'm'}\n"
        f"processed_dir: {tmp_path / 'p'}\nanalysis_dir: {tmp_path / 'out'}\n"
    )
    return path


def test_dry_run_lists_folders(config_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert rp.main(["--config", str(config_path), "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "ephys found  morphology MISSING" in lines[0]
    assert "ephys none  morphology none" in lines[1]
    assert "ephys MISSING" in lines[2]
    assert not (config_path.parent / "out").exists()


def test_one_animal_saves_nothing(
    config_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def fake(config: object, metadata: pd.DataFrame, save: bool) -> pd.DataFrame:
        seen.update(animals=set(metadata["animal_id"]), save=save)
        return pd.DataFrame({"cell_index": [3], "ephys_passive_RMP": [-70.0]})

    monkeypatch.setattr(rp, "run_pipeline", fake)
    assert rp.main(["--config", str(config_path), "--animal", "B"]) == 0
    assert seen == {"animals": {"B"}, "save": False}
    assert "-70" in capsys.readouterr().out


def test_unknown_animal(config_path: Path) -> None:
    assert rp.main(["--config", str(config_path), "--animal", "Z"]) == 1


def test_stats_and_pca_run_on_request(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(rp, "run_pipeline", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(rp, "run_statistics", lambda *a: calls.append("stats"))
    monkeypatch.setattr(rp, "run_pca_analysis", lambda *a: calls.append("pca"))
    assert rp.main(["--config", str(config_path)]) == 0
    assert calls == []
    assert rp.main(["--config", str(config_path), "--stats"]) == 0
    assert calls == ["stats", "pca"]
