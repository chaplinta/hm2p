"""Look up the front-to-back position of the injection site for an experiment.

``metadata/injection_ap.csv`` has one row per animal:

* ``animal_id``;
* ``ap_mm`` - centre of the painted injection site along the AP axis of the Allen
  CCFv3 atlas, in mm from the front edge of the atlas volume. Larger values are
  further back. It is not a distance from bregma. Empty if no site was painted;
* ``notes``.

The value is the position of the injection, not of the two-photon field, whose
position within the site was not recorded. All experiments of an animal share it.

References
----------
Wang et al. 2020. "The Allen Mouse Brain Common Coordinate Framework: A 3D
Reference Atlas." Cell. doi:10.1016/j.cell.2020.04.007
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hm2p.session import parse_session_id


def load_injection_ap(csv_path: Path) -> pd.Series:
    """Read the AP position of each animal.

    Args:
        csv_path: Path to ``injection_ap.csv``.

    Returns:
        AP position in atlas space (mm), indexed by animal ID (string). NaN for an
        animal without a painted site.

    Raises:
        ValueError: If an animal is listed more than once.
    """
    table = pd.read_csv(csv_path, dtype={"animal_id": str, "ap_mm": float})
    repeated = table.loc[table["animal_id"].duplicated(), "animal_id"].tolist()
    if repeated:
        raise ValueError(f"Animals listed more than once in {csv_path}: {repeated}")
    return table.set_index("animal_id")["ap_mm"]


def injection_ap_for_session(session_id: str, injection_ap: pd.Series) -> float:
    """AP position of the injection site of the animal in one experiment.

    Args:
        session_id: Experiment ID, for example ``"20220804_13_52_02_1117646"``.
        injection_ap: Result of :func:`load_injection_ap`.

    Returns:
        AP position in atlas space (mm); NaN if no site was painted.

    Raises:
        ValueError: If *session_id* is not a valid experiment ID.
        KeyError: If the animal is not in the table.
    """
    animal_id = parse_session_id(session_id)["animal_id"]
    if animal_id not in injection_ap.index:
        raise KeyError(f"No injection AP entry for animal {animal_id}")
    return float(injection_ap[animal_id])
