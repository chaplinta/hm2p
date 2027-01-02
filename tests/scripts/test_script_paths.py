"""Every script that code, a Dockerfile or a document names by its path exists there."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
NAMED = re.compile(r"(?<![\w/:])(?:/opt/[\w./-]+?/)?(scripts/[\w./-]+\.(?:py|sh))\b")
# named as removed, or as part of the legacy code in hm2p-analysis
NOT_HERE = {
    "scripts/mov/mov_crop.py",
    "scripts/mov/mov_undistort.py",
    "scripts/save_champion_model.py",
    "scripts/train_roi_classifier.py",
}


def named_scripts(text: str) -> set[str]:
    """Paths below ``scripts/`` named in a text, without those given at a git tag."""
    return set(NAMED.findall(text))


def test_named_scripts_reads_the_usual_forms() -> None:
    text = "python scripts/a/b.py --x; /opt/hm2p/repo/scripts/c.py; "
    text += "tests/scripts/d.py tag:scripts/e.py"
    assert named_scripts(text) == {"scripts/a/b.py", "scripts/c.py"}


@pytest.mark.parametrize("folder", ["src", "scripts", "docker", "docs", ".github", "README.md"])
def test_named_scripts_exist(folder: str) -> None:
    listed = subprocess.run(
        ["git", "ls-files", folder], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    missing = {}
    for name in listed:
        path = REPO / name
        if path.suffix in {".csv", ".png", ".json", ".ico"} or not path.is_file():
            continue
        gone = {s for s in named_scripts(path.read_text(errors="ignore")) if s not in NOT_HERE}
        gone = {s for s in gone if not (REPO / s).is_file()}
        if gone:
            missing[name] = sorted(gone)
    assert missing == {}
