"""The labelling scripts carry their own environment and do not move label folders."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "labelling"
NAMES = [
    "build_pca_cache",
    "check_training_labels",
    "find_duplicate_labels",
    "find_similar_labels",
    "interactive_label",
    "prepare_retrain_frames",
    "render_labeled_frames",
    "restore_labeled_pngs",
    "select_frames_image_clustering",
    "select_labelling_frames",
    "upload_dlc_labels",
]


def metadata(name: str) -> dict:
    """The inline metadata block of a script (PEP 723)."""
    text = (SCRIPTS / f"{name}.py").read_text()
    block = re.search(r"^# /// script$\n((?:^#(?: .*)?$\n)+)^# ///$", text, re.M)
    assert block is not None, f"{name} has no metadata block"
    return tomllib.loads("".join(line[2:] for line in block[1].splitlines(keepends=True)))


@pytest.mark.parametrize("name", NAMES)
def test_script_names_its_packages(name: str) -> None:
    meta = metadata(name)
    assert meta["requires-python"]
    assert isinstance(meta["dependencies"], list)


@pytest.mark.parametrize("name", ["interactive_label", "prepare_retrain_frames"])
def test_labelling_window_is_among_the_packages(name: str) -> None:
    assert any(d.startswith("deeplabcut[gui]") for d in metadata(name)["dependencies"])


def test_preparing_frames_leaves_the_other_sessions_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import interactive_label
    import prepare_retrain_frames

    for name in ("rec_a", "rec_b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "CollectedData_tristan.h5").write_bytes(name.encode())
    seen = []

    def fake_window(folder: Path) -> None:
        seen.append((folder.name, sorted(p.name for p in tmp_path.iterdir())))

    monkeypatch.setattr(interactive_label, "label_session", fake_window)
    prepare_retrain_frames.open_labeller(tmp_path / "rec_a")
    assert seen == [("rec_a", ["rec_a", "rec_b"])]
    assert (tmp_path / "rec_b" / "CollectedData_tristan.h5").read_bytes() == b"rec_b"
    assert "interactive_label" in sys.modules


def test_no_labelling_script_moves_folders_to_tmp() -> None:
    for name in ("interactive_label", "prepare_retrain_frames"):
        text = (SCRIPTS / f"{name}.py").read_text()
        assert "shutil.move" not in text
        assert "rmtree" not in text
