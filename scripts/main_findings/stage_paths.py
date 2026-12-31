"""Where the main-findings scripts read the stage outputs from.

Without ``HM2P_STAGE_ROOT`` the three folders are those of the machine the page
was first built on, under the repository root (or ``HM2P_ROOT``):

    stage outputs   results/rerun-2026-12-26/            kinematics/, kin-flat/, calcium/,
                                                         analysis/, syllables/
    DAQ times       data/s3/hm2p-derivatives/movement/   <sub>/<ses>/timestamps.h5
    stage 1         results/stage1/full-2026-12-18/      <sub>/<ses>/suite2p/plane0/

With ``HM2P_STAGE_ROOT`` set, all three are read from that one folder, which has
the keys of ``s3://hm2p-derivatives`` and is filled by
``scripts/fetch_stage_outputs.py``: the stage outputs from the folder itself, the
DAQ times from ``movement/`` and stage 1 from ``ca_extraction/`` in it. A relative
path is taken from the repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_STAGE = Path("results") / "rerun-2026-12-26"
DEFAULT_TIMESTAMPS = Path("data") / "s3" / "hm2p-derivatives" / "movement"
DEFAULT_STAGE1 = Path("results") / "stage1" / "full-2026-12-18"


def repo_root() -> Path:
    """The repository root, or ``HM2P_ROOT`` when it is set."""
    return Path(os.environ.get("HM2P_ROOT", str(REPO)))


def _fetched_root() -> Path | None:
    """``HM2P_STAGE_ROOT`` as a path (None when it is not set or empty)."""
    value = os.environ.get("HM2P_STAGE_ROOT", "")
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else repo_root() / path


def stage_root() -> Path:
    """Folder with ``kinematics/``, ``kin-flat/``, ``calcium/``, ``analysis/``, ``syllables/``."""
    return _fetched_root() or repo_root() / DEFAULT_STAGE


def timestamps_root() -> Path:
    """Folder with ``<sub>/<ses>/timestamps.h5`` (stage 0)."""
    root = _fetched_root()
    return root / "movement" if root else repo_root() / DEFAULT_TIMESTAMPS


def stage1_root() -> Path:
    """Folder with ``<sub>/<ses>/suite2p/plane0/`` (stage 1)."""
    root = _fetched_root()
    return root / "ca_extraction" if root else repo_root() / DEFAULT_STAGE1
