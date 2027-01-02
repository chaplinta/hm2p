"""Location and size of the injection site, per animal and per experiment.

These are measurements made from the serial-2P volumes, not metadata, so they are
kept out of ``animals.csv``. Two files hold one row per animal, keyed by
``animal_id``. Both are written by ``scripts/anatomy/make_injection_report.py --save-sites``;
only their ``notes`` column is edited by hand.

``injection_ap.csv``:

* ``ap_mm`` - AP position of the centre of the painted site.

``injection_sites.csv``, for the ``painted`` site and for the ``expression``
measured around it (see ``docs/injection-sites.md``):

* ``painted_side`` - hemisphere of the painted site, ``L`` or ``R``;
* ``*_ap_mm``, ``*_ml_mm``, ``*_dv_mm`` - centre in the Allen CCFv3 atlas, in mm from
  the front, right and top edges of the atlas volume. They are not distances from
  bregma, and ML is not mirrored;
* ``*_from_midline_mm`` - distance from the midline, for pooling both hemispheres;
* ``*_volume_mm3`` - volume. The painted volume depends on how much of the site was
  painted; the expression volume is the measure of size;
* ``expression_diameter_um`` - diameter of a sphere of the expression volume.

Values are empty if no site was painted, and those of the expression also if it is
not a closed spot. They describe the injection, not the two-photon field, whose
position within the site was not recorded. All experiments of an animal share them.

References
----------
Wang et al. 2020. "The Allen Mouse Brain Common Coordinate Framework: A 3D
Reference Atlas." Cell. doi:10.1016/j.cell.2020.04.007
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hm2p.anatomy.injection import MIDLINE_ML_MM
from hm2p.session import parse_session_id

AP_FILE = "injection_ap.csv"
SITES_FILE = "injection_sites.csv"


def _load_by_animal(csv_path: Path) -> pd.DataFrame:
    """Read a table with one row per animal, indexed by animal ID (string).

    Raises:
        ValueError: If an animal is listed more than once.
    """
    table = pd.read_csv(csv_path, dtype={"animal_id": str})
    repeated = table.loc[table["animal_id"].duplicated(), "animal_id"].tolist()
    if repeated:
        raise ValueError(f"Animals listed more than once in {csv_path}: {repeated}")
    return table.set_index("animal_id")


def _animal_of(session_id: str, known: pd.Index) -> str:
    """Animal of an experiment.

    Raises:
        ValueError: If *session_id* is not a valid experiment ID.
        KeyError: If the animal is not in *known*.
    """
    animal_id = parse_session_id(session_id)["animal_id"]
    if animal_id not in known:
        raise KeyError(f"No injection entry for animal {animal_id}")
    return animal_id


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
    return _load_by_animal(csv_path)["ap_mm"].astype(float)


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
    return float(injection_ap[_animal_of(session_id, injection_ap.index)])


def load_injection_sites(csv_path: Path) -> pd.DataFrame:
    """Read the location and volume of the injection site of each animal.

    Args:
        csv_path: Path to ``injection_sites.csv``.

    Returns:
        The columns described in the module docstring, indexed by animal ID (string).

    Raises:
        ValueError: If an animal is listed more than once.
    """
    return _load_by_animal(csv_path)


def injection_site_for_session(session_id: str, injection_sites: pd.DataFrame) -> pd.Series:
    """Location and volume of the injection site of the animal in one experiment.

    Args:
        session_id: Experiment ID, for example ``"20220804_13_52_02_1117646"``.
        injection_sites: Result of :func:`load_injection_sites`.

    Returns:
        The row of the animal.

    Raises:
        ValueError: If *session_id* is not a valid experiment ID.
        KeyError: If the animal is not in the table.
    """
    return injection_sites.loc[_animal_of(session_id, injection_sites.index)]


def _text(values: pd.Series, decimals: int) -> list[str]:
    """Numbers with a fixed number of decimals; empty for missing values."""
    return ["" if pd.isna(v) else f"{v:.{decimals}f}" for v in values.astype(float)]


def _notes(csv_path: Path, animal_ids: list[str]) -> list[str]:
    """Notes already in a file, in the order of *animal_ids*.

    Raises:
        ValueError: If the file lists an animal that is not in *animal_ids*, which
            would be lost if the file was written again.
    """
    if not csv_path.exists():
        return [""] * len(animal_ids)
    notes = _load_by_animal(csv_path)["notes"].fillna("")
    lost = sorted(set(notes.index) - set(animal_ids))
    if lost:
        raise ValueError(f"{csv_path} lists animals that are not in the new table: {lost}")
    return [str(notes.get(a, "")) for a in animal_ids]


def write_site_files(table: pd.DataFrame, folder: Path) -> tuple[Path, Path]:
    """Write ``injection_ap.csv`` and ``injection_sites.csv``.

    Notes in existing files are kept.

    Args:
        table: Table of ``scripts/anatomy/make_injection_report.py``, one row per animal.
        folder: Folder of the two files.

    Returns:
        Paths of the AP file and of the site file.

    Raises:
        ValueError: If an existing file lists an animal that is not in *table*.
    """
    ids = table["animal_id"].astype(str).tolist()
    ap_path, sites_path = folder / AP_FILE, folder / SITES_FILE
    ap_notes, site_notes = _notes(ap_path, ids), _notes(sites_path, ids)

    sites = pd.DataFrame({"animal_id": ids})
    sites["painted_side"] = table["hemisphere"].fillna("").tolist()
    closed = table["expr_distinct"].eq(True)
    for name, prefix in (("painted", ""), ("expression", "expr_")):
        part = table if name == "painted" else table.where(closed)
        ml = part[f"{prefix}center_ml_mm"].astype(float)
        for axis in ("ap", "ml", "dv"):
            sites[f"{name}_{axis}_mm"] = _text(part[f"{prefix}center_{axis}_mm"], 4)
        sites[f"{name}_from_midline_mm"] = _text((ml - MIDLINE_ML_MM).abs(), 4)
        sites[f"{name}_volume_mm3"] = _text(part[f"{prefix}volume_mm3"], 5)
    diameter = table["expr_equiv_diameter_um"].where(closed)
    sites["expression_diameter_um"] = _text(diameter, 0)

    ap = pd.DataFrame({"animal_id": ids, "ap_mm": sites["painted_ap_mm"], "notes": ap_notes})
    ap.to_csv(ap_path, index=False)
    sites.assign(notes=site_notes).to_csv(sites_path, index=False)
    return ap_path, sites_path
