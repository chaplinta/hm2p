"""Tests for ``scripts/main_findings/stage_paths.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))

import stage_paths as sp

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def no_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HM2P_ROOT", raising=False)
    monkeypatch.delenv("HM2P_STAGE_ROOT", raising=False)


def test_defaults_are_the_folders_the_page_was_first_built_from():
    assert sp.repo_root() == REPO
    assert sp.stage_root() == REPO / "results/rerun-2026-12-26"
    assert sp.timestamps_root() == REPO / "data/s3/hm2p-derivatives/movement"
    assert sp.stage1_root() == REPO / "results/stage1/full-2026-12-18"


def test_hm2p_root_moves_the_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("HM2P_ROOT", str(tmp_path))
    assert sp.repo_root() == tmp_path
    assert sp.stage_root() == tmp_path / "results/rerun-2026-12-26"
    assert sp.timestamps_root() == tmp_path / "data/s3/hm2p-derivatives/movement"
    assert sp.stage1_root() == tmp_path / "results/stage1/full-2026-12-18"


def test_stage_root_variable_gives_one_folder_with_the_keys_of_the_bucket(monkeypatch, tmp_path):
    monkeypatch.setenv("HM2P_STAGE_ROOT", str(tmp_path))
    assert sp.stage_root() == tmp_path
    assert sp.timestamps_root() == tmp_path / "movement"
    assert sp.stage1_root() == tmp_path / "ca_extraction"


def test_a_relative_stage_root_is_taken_from_the_repository_root(monkeypatch, tmp_path):
    monkeypatch.setenv("HM2P_STAGE_ROOT", "results/stage-outputs")
    assert sp.stage_root() == REPO / "results/stage-outputs"
    monkeypatch.setenv("HM2P_ROOT", str(tmp_path))
    assert sp.stage_root() == tmp_path / "results/stage-outputs"
    assert sp.stage1_root() == tmp_path / "results/stage-outputs/ca_extraction"


def test_an_empty_stage_root_variable_counts_as_not_set(monkeypatch):
    monkeypatch.setenv("HM2P_STAGE_ROOT", "")
    assert sp.stage_root() == REPO / "results/rerun-2026-12-26"
