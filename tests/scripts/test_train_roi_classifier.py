"""Tests for the output-folder check of ``scripts/train_roi_classifier.py``.

The model search itself is not run (it needs optuna and the Suite2p outputs).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from hm2p.extraction import roi_classifier_fit as fit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import train_roi_classifier as trc  # noqa: E402


def _no_data():
    pytest.fail("the training data were read")


def test_two_output_names_are_those_of_model_files_in_use() -> None:
    assert {fit.META_FILE, fit.MEDIANS_FILE} <= set(trc.OUTPUT_FILES)


def test_docstring_names_the_script_in_use() -> None:
    first_paragraphs = trc.__doc__.split("\n\n")[:2]
    assert "Not the script in use" in first_paragraphs[0]
    assert "scripts/fit_roi_classifier.py`` is the script in use" in first_paragraphs[1]


def test_out_dir_has_no_default() -> None:
    with pytest.raises(SystemExit) as stop:
        trc.build_parser().parse_args([])
    assert stop.value.code == 2
    assert trc.build_parser().parse_args(["--out-dir", "x"]).out_dir == Path("x")


def test_output_paths_in_a_folder_without_the_files(tmp_path) -> None:
    out_dir = tmp_path / "search"
    paths = trc.output_paths(out_dir)
    assert set(paths) == set(trc.OUTPUT_FILES)
    assert all(path == out_dir / name for name, path in paths.items())
    assert not out_dir.exists()  # the check creates nothing


@pytest.mark.parametrize("name", trc.OUTPUT_FILES)
def test_output_paths_stops_at_an_existing_file(tmp_path, name) -> None:
    (tmp_path / name).write_bytes(b"model in use")
    with pytest.raises(SystemExit, match="not writing over existing file"):
        trc.output_paths(tmp_path)
    assert (tmp_path / name).read_bytes() == b"model in use"


def test_main_without_out_dir_stops_before_the_data_are_read(monkeypatch) -> None:
    monkeypatch.setattr(trc, "load_all_sessions", _no_data)
    with pytest.raises(SystemExit) as stop:
        trc.main([])
    assert stop.value.code == 2


def test_main_stops_at_existing_model_files_before_the_data_are_read(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(trc, "load_all_sessions", _no_data)
    for name in (fit.META_FILE, fit.MEDIANS_FILE):
        (tmp_path / name).write_bytes(b"model in use")
    with pytest.raises(SystemExit, match="scripts/fit_roi_classifier.py"):
        trc.main(["--out-dir", str(tmp_path)])
    for name in (fit.META_FILE, fit.MEDIANS_FILE):
        assert (tmp_path / name).read_bytes() == b"model in use"
