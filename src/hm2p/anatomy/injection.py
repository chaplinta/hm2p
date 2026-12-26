"""Injection sites from brainglobe-segmentation output.

Each animal's serial-2P volume is registered to the Allen CCFv3 atlas with
brainreg, and the injection site is painted by hand in the brainglobe-segmentation
napari plugin. The plugin writes, under
``<brainreg output>/segmentation/atlas_space/regions/``:

* ``summary.csv`` - one row per painted region: volume, bounding box and centre;
* ``<region>.csv`` - the volume of that region in each atlas structure;
* ``<region>.tiff`` - the painted label volume in atlas space.

This module reads the two CSV files. It does not read image volumes; the
image-based checks are in :mod:`hm2p.anatomy.site_qc`.

Atlas space (BrainGlobe ``allen_mouse_25um``, orientation ``asr``):

* axis 0 - anterior to posterior (AP);
* axis 1 - superior to inferior (DV);
* axis 2 - right to left (ML), so a larger value is further to the animal's left.

Coordinates in ``summary.csv`` are voxel indices times the voxel size, in
micrometres. The atlas is symmetric and 456 voxels wide, so the midline lies
between voxels 227 and 228, at index 227.5 = 5.6875 mm. The bounding-box maximum
is exclusive (one voxel past the last painted voxel), so ``max - min`` is the
extent of the region.

Left and right are those of the registered volume. They are correct only if the
volume was stored in the orientation given to brainreg (``psl``): brainreg cannot
detect a mirrored brain.

References
----------
Tyson et al. 2022. "Accurate determination of marker location within
whole-brain microscopy images." Scientific Reports.
doi:10.1038/s41598-021-04676-9
https://github.com/brainglobe/brainreg
https://github.com/brainglobe/brainglobe-segmentation

Wang et al. 2020. "The Allen Mouse Brain Common Coordinate Framework: A 3D
Reference Atlas." Cell. doi:10.1016/j.cell.2020.04.007
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import structlog

logger = structlog.get_logger(__name__)

#: Voxel size of the ``allen_mouse_25um`` atlas, in micrometres.
ATLAS_RESOLUTION_UM: float = 25.0

#: Shape of the ``allen_mouse_25um`` atlas volume (AP, DV, ML), in voxels.
ATLAS_SHAPE: tuple[int, int, int] = (528, 320, 456)

#: Midline on the ML axis, in mm, in the index-times-voxel-size coordinates that
#: brainglobe-segmentation writes.
MIDLINE_ML_MM: float = (ATLAS_SHAPE[2] - 1) / 2.0 * ATLAS_RESOLUTION_UM / 1000.0

# "Retrosplenial area, dorsal part, layer 2/3" -> area, layer
_LAYER_RE = re.compile(r"^(?P<area>.*?),? layer (?P<layer>\S+)$", re.IGNORECASE)

# Area names of the three retrosplenial parts in the Allen structure list.
_RSP_PARTS = {
    "rspd": "Retrosplenial area, dorsal part",
    "rspv": "Retrosplenial area, ventral part",
    "rspagl": "Retrosplenial area, lateral agranular part",
}


def animal_id_from_name(name: str, animal_ids: Iterable[str | int]) -> str | None:
    """Find which known animal ID a brain file or folder name contains.

    The names carry the animal ID at different positions and with different
    suffixes (``ds_TC_CX_1116663_...``, ``ds_sample_11180207f06_...``,
    ``ds_TC_1115816-8f_...``), so the ID is found by searching the name for each
    known ID.

    Args:
        name: File or folder name.
        animal_ids: Known animal IDs.

    Returns:
        The matching ID as a string, or ``None`` if no known ID is in the name.

    Raises:
        ValueError: If more than one known ID is in the name.
    """
    matches = sorted({str(a) for a in animal_ids if str(a) in name})
    if len(matches) > 1:
        raise ValueError(f"More than one animal ID in {name!r}: {matches}")
    return matches[0] if matches else None


def hemisphere_from_ml(ml_mm: float, midline_mm: float = MIDLINE_ML_MM) -> str:
    """Return the hemisphere of an atlas ML coordinate.

    Args:
        ml_mm: Coordinate on atlas axis 2 (right to left), in mm.
        midline_mm: Position of the midline on that axis, in mm.

    Returns:
        ``"L"`` if the coordinate is beyond the midline, otherwise ``"R"``.
    """
    return "L" if ml_mm > midline_mm else "R"


def mirror_to_right_hemisphere(
    ap_mm: float,
    dv_mm: float,
    ml_mm: float,
    midline_mm: float = MIDLINE_ML_MM,
) -> tuple[float, float, float]:
    """Reflect a left-hemisphere atlas coordinate onto the right hemisphere.

    Points in the right hemisphere (``ml_mm <= midline_mm``) are returned
    unchanged.

    Args:
        ap_mm: Anterior-posterior coordinate (mm).
        dv_mm: Dorsal-ventral coordinate (mm).
        ml_mm: Coordinate on atlas axis 2, right to left (mm).
        midline_mm: Position of the midline on that axis (mm).

    Returns:
        ``(ap_mm, dv_mm, ml_mirrored_mm)``.
    """
    if ml_mm > midline_mm:
        ml_mm = 2.0 * midline_mm - ml_mm
    return ap_mm, dv_mm, ml_mm


def _radius_from_volume(volume_mm3: float) -> float:
    """Radius (mm) of the sphere with the given volume (mm^3).

    Args:
        volume_mm3: Volume in cubic millimetres. Must be >= 0.

    Returns:
        Radius in millimetres.

    Raises:
        ValueError: If the volume is negative.
    """
    if volume_mm3 < 0.0:
        raise ValueError(f"Volume must be >= 0, got {volume_mm3}")
    return (3.0 * volume_mm3 / (4.0 * math.pi)) ** (1.0 / 3.0)


def _regions_dir(brainreg_output_dir: Path) -> Path:
    """Folder that brainglobe-segmentation writes atlas-space regions into."""
    return brainreg_output_dir / "segmentation" / "atlas_space" / "regions"


def extract_injection_sites(brainreg_output_dir: Path) -> list[dict]:
    """Read the painted regions of one brain from ``summary.csv``.

    Coordinates are converted from micrometres to millimetres and are **not**
    mirrored: ``center_ml_mm`` is the position in the atlas, and ``hemisphere``
    says which side it is on. Use :func:`mirror_to_right_hemisphere` to pool
    animals injected on different sides.

    Args:
        brainreg_output_dir: Output folder of one brainreg registration (the
            folder that holds ``segmentation/``).

    Returns:
        One dict per region, with keys:

        * ``region`` - region name as painted (``str``).
        * ``volume_mm3`` - painted volume.
        * ``center_ap_mm``, ``center_dv_mm``, ``center_ml_mm`` - centre in the
          atlas.
        * ``hemisphere`` - ``"L"`` or ``"R"``, from ``center_ml_mm``.
        * ``ml_from_midline_mm`` - distance of the centre from the midline.
        * ``extent_ap_um``, ``extent_dv_um``, ``extent_ml_um`` - bounding-box
          size.
        * ``radius_mm`` - radius of the sphere of the same volume.

        The list is empty if the brain has no segmentation.
    """
    csv_path = _regions_dir(brainreg_output_dir) / "summary.csv"
    if not csv_path.exists():
        logger.warning("summary_csv_missing", path=str(csv_path))
        return []

    df = pd.read_csv(csv_path)
    if df.empty:
        logger.warning("summary_csv_empty", path=str(csv_path))
        return []

    sites: list[dict] = []
    for _, row in df.iterrows():
        ml_mm = float(row["axis_2_center_um"]) / 1000.0
        volume_mm3 = float(row["volume_mm3"])
        sites.append(
            {
                "region": str(row["region"]),
                "volume_mm3": volume_mm3,
                "center_ap_mm": float(row["axis_0_center_um"]) / 1000.0,
                "center_dv_mm": float(row["axis_1_center_um"]) / 1000.0,
                "center_ml_mm": ml_mm,
                "hemisphere": hemisphere_from_ml(ml_mm),
                "ml_from_midline_mm": abs(ml_mm - MIDLINE_ML_MM),
                "extent_ap_um": float(row["axis_0_max_um"] - row["axis_0_min_um"]),
                "extent_dv_um": float(row["axis_1_max_um"] - row["axis_1_min_um"]),
                "extent_ml_um": float(row["axis_2_max_um"] - row["axis_2_min_um"]),
                "radius_mm": _radius_from_volume(volume_mm3),
            }
        )

    logger.info(
        "extracted_injection_sites",
        n_sites=len(sites),
        output_dir=str(brainreg_output_dir),
    )
    return sites


def split_structure_name(structure_name: str) -> tuple[str, str]:
    """Split an Allen structure name into area and cortical layer.

    Args:
        structure_name: For example ``"Retrosplenial area, dorsal part, layer 2/3"``.

    Returns:
        ``(area, layer)``, for example ``("Retrosplenial area, dorsal part", "2/3")``.
        The layer is ``""`` for a structure without one.
    """
    match = _LAYER_RE.match(structure_name.strip())
    if match is None:
        return structure_name.strip(), ""
    return match.group("area"), match.group("layer")


def read_site_composition(brainreg_output_dir: Path, region: str = "region_0") -> pd.DataFrame:
    """Read the volume of one painted region in each atlas structure.

    Args:
        brainreg_output_dir: Output folder of one brainreg registration.
        region: Region name, as in ``summary.csv``.

    Returns:
        DataFrame with columns ``structure_name``, ``area``, ``layer``,
        ``left_volume_mm3``, ``right_volume_mm3`` and ``total_volume_mm3``. It is
        empty (with those columns) if the file does not exist.
    """
    columns = [
        "structure_name",
        "area",
        "layer",
        "left_volume_mm3",
        "right_volume_mm3",
        "total_volume_mm3",
    ]
    csv_path = _regions_dir(brainreg_output_dir) / f"{region}.csv"
    if not csv_path.exists():
        logger.warning("region_csv_missing", path=str(csv_path))
        return pd.DataFrame(columns=columns)

    df = pd.read_csv(csv_path)
    parts = [split_structure_name(str(name)) for name in df["structure_name"]]
    df["area"] = [p[0] for p in parts]
    df["layer"] = [p[1] for p in parts]
    return df[columns]


def summarise_composition(composition: pd.DataFrame, volume_mm3: float) -> dict[str, float]:
    """Summarise where a painted region lies.

    The per-structure table lists only voxels that carry an atlas label, so the
    part of the painted volume that it does not account for lies outside the
    atlas brain. That happens when the region was painted beyond the tissue or
    when the registered brain surface does not meet the atlas surface.

    Args:
        composition: Table from :func:`read_site_composition`.
        volume_mm3: Painted volume of the region, from ``summary.csv``.

    Returns:
        Dict with ``frac_in_brain`` (labelled volume / painted volume) and, as
        fractions of the labelled volume: ``frac_rspd``, ``frac_rspv``,
        ``frac_rspagl``, ``frac_other_area``, ``frac_layer1``, ``frac_layer23``,
        ``frac_layer5`` and ``frac_layer6``. All values are NaN if the table is
        empty or the volumes are zero.
    """
    keys = [
        "frac_in_brain",
        "frac_rspd",
        "frac_rspv",
        "frac_rspagl",
        "frac_other_area",
        "frac_layer1",
        "frac_layer23",
        "frac_layer5",
        "frac_layer6",
    ]
    labelled = float(composition["total_volume_mm3"].sum()) if len(composition) else 0.0
    if labelled <= 0.0 or volume_mm3 <= 0.0:
        return dict.fromkeys(keys, float("nan"))

    vol = composition["total_volume_mm3"].astype(float)
    out: dict[str, float] = {"frac_in_brain": labelled / volume_mm3}
    in_rsp = 0.0
    for key, area in _RSP_PARTS.items():
        frac = float(vol[composition["area"] == area].sum()) / labelled
        out[f"frac_{key}"] = frac
        in_rsp += frac
    out["frac_other_area"] = max(0.0, 1.0 - in_rsp)

    layer = composition["layer"].astype(str)
    out["frac_layer1"] = float(vol[layer == "1"].sum()) / labelled
    out["frac_layer23"] = float(vol[layer == "2/3"].sum()) / labelled
    out["frac_layer5"] = float(vol[layer == "5"].sum()) / labelled
    out["frac_layer6"] = float(vol[layer.str.startswith("6")].sum()) / labelled
    return out


def find_brainreg_dir(brainreg_base_dir: Path, animal_id: str) -> Path | None:
    """Find the brainreg output folder of one animal.

    Args:
        brainreg_base_dir: Folder that holds one brainreg output folder per brain.
        animal_id: Animal ID to look for in the folder names.

    Returns:
        The folder, or ``None`` if there is none.

    Raises:
        RuntimeError: If more than one folder name contains the ID.
    """
    matching = sorted(
        p for p in brainreg_base_dir.iterdir() if p.is_dir() and str(animal_id) in p.name
    )
    if len(matching) > 1:
        raise RuntimeError(
            f"Multiple brainreg directories found for animal {animal_id}: {matching}"
        )
    return matching[0] if matching else None


def build_site_table(brainreg_base_dir: Path, animals: pd.DataFrame) -> pd.DataFrame:
    """Tabulate the injection site of every animal in the animal sheet.

    Args:
        brainreg_base_dir: Folder that holds one brainreg output folder per brain.
        animals: The animal sheet. Needs ``animal_id``; ``celltype`` and
            ``hemisphere`` are copied if present.

    Returns:
        One row per animal with: ``animal_id``, ``celltype``,
        ``hemisphere_sheet``, ``brain_dir`` (folder name, ``""`` if not
        registered), ``n_regions`` (painted regions; the first is used), the keys
        of :func:`extract_injection_sites` and :func:`summarise_composition`,
        ``equiv_diameter_um`` and ``hemisphere_agrees`` (sheet label equals the
        registered side; NA when either is unknown).
    """
    rows: list[dict] = []
    for _, animal in animals.iterrows():
        animal_id = str(animal["animal_id"])
        sheet = str(animal.get("hemisphere", "")).strip().upper()
        row: dict = {
            "animal_id": animal_id,
            "celltype": animal.get("celltype", ""),
            "hemisphere_sheet": sheet,
            "brain_dir": "",
            "n_regions": 0,
        }
        brain_dir = find_brainreg_dir(brainreg_base_dir, animal_id)
        if brain_dir is not None:
            row["brain_dir"] = brain_dir.name
            sites = extract_injection_sites(brain_dir)
            row["n_regions"] = len(sites)
            if sites:
                site = sites[0]
                row.update(site)
                row["equiv_diameter_um"] = 2000.0 * site["radius_mm"]
                row.update(
                    summarise_composition(
                        read_site_composition(brain_dir, site["region"]),
                        site["volume_mm3"],
                    )
                )
        registered = row.get("hemisphere")
        row["hemisphere_agrees"] = (
            sheet == registered if sheet in ("L", "R") and registered in ("L", "R") else pd.NA
        )
        rows.append(row)
    return pd.DataFrame(rows)


def get_injection_coords_for_animal(
    brainreg_base_dir: Path,
    animal_id: str,
) -> dict | None:
    """Injection coordinates of one animal, as stored in ``animals.csv``.

    ``animals.csv`` holds the centre of the first painted region, with ``inj_ml``
    reflected onto the right hemisphere so that all animals can be plotted
    together. The side the site was found on is returned as ``hemisphere``.

    Args:
        brainreg_base_dir: Folder that holds one brainreg output folder per brain.
        animal_id: Animal ID to look for.

    Returns:
        Dict with ``inj_ap``, ``inj_ml``, ``inj_dv`` (mm, atlas coordinates,
        ``inj_ml`` mirrored) and ``hemisphere``, or ``None`` if the animal has no
        registered brain or no segmentation.

    Raises:
        RuntimeError: If more than one folder name contains the ID.
    """
    brain_dir = find_brainreg_dir(brainreg_base_dir, animal_id)
    if brain_dir is None:
        logger.warning(
            "no_brainreg_dir_for_animal",
            animal_id=animal_id,
            base_dir=str(brainreg_base_dir),
        )
        return None

    sites = extract_injection_sites(brain_dir)
    if not sites:
        logger.warning("no_injection_sites_for_animal", animal_id=animal_id)
        return None
    if len(sites) > 1:
        logger.warning("several_regions_first_used", animal_id=animal_id, n_regions=len(sites))

    first = sites[0]
    ap, dv, ml = mirror_to_right_hemisphere(
        first["center_ap_mm"], first["center_dv_mm"], first["center_ml_mm"]
    )
    return {"inj_ap": ap, "inj_ml": ml, "inj_dv": dv, "hemisphere": first["hemisphere"]}


def load_brainreg_volumes(brainreg_output_dir: Path) -> pd.DataFrame | None:
    """Load brain region volumes from brainreg ``volumes.csv``.

    brainreg writes this file at registration. It holds the left, right and
    total volume of every atlas region in the sample.

    Args:
        brainreg_output_dir: Output folder of one brainreg registration.

    Returns:
        DataFrame with columns ``structure_name``, ``left_volume_mm3``,
        ``right_volume_mm3``, ``total_volume_mm3``, or ``None`` if the file does
        not exist or is empty.
    """
    vol_path = brainreg_output_dir / "volumes.csv"
    if not vol_path.exists():
        logger.warning("volumes_csv_missing", path=str(vol_path))
        return None

    df = pd.read_csv(vol_path)
    if df.empty:
        logger.warning("volumes_csv_empty", path=str(vol_path))
        return None

    logger.info(
        "loaded_brainreg_volumes",
        n_regions=len(df),
        output_dir=str(brainreg_output_dir),
    )
    return df


def get_rsp_volume(volumes_df: pd.DataFrame) -> dict:
    """Sum the retrosplenial volumes in a brainreg volumes table.

    Args:
        volumes_df: DataFrame from :func:`load_brainreg_volumes`.

    Returns:
        Dict with keys ``rsp_total_mm3``, ``rsp_left_mm3``, ``rsp_right_mm3``,
        ``rsp_regions`` (list of matching region names).
    """
    rsp_mask = volumes_df["structure_name"].str.contains("Retrosplenial|RSP", case=False, na=False)
    rsp_df = volumes_df[rsp_mask]

    return {
        "rsp_total_mm3": float(rsp_df["total_volume_mm3"].sum()),
        "rsp_left_mm3": float(rsp_df["left_volume_mm3"].sum()),
        "rsp_right_mm3": float(rsp_df["right_volume_mm3"].sum()),
        "rsp_regions": list(rsp_df["structure_name"]),
    }


def update_animals_csv(
    animals_csv_path: Path,
    brainreg_base_dir: Path,
) -> pd.DataFrame:
    """Write injection coordinates from brainreg into ``animals.csv``.

    For each animal with a segmented brain, sets ``inj_ap``, ``inj_ml`` and
    ``inj_dv`` (see :func:`get_injection_coords_for_animal`). The ``hemisphere``
    column is not changed: it is the experimenter's record, and
    :func:`build_site_table` compares it with the registered side. The CSV is
    saved in place.

    Args:
        animals_csv_path: Path to ``animals.csv``.
        brainreg_base_dir: Folder that holds one brainreg output folder per brain.

    Returns:
        The updated DataFrame.

    Raises:
        FileNotFoundError: If *animals_csv_path* does not exist.
    """
    if not animals_csv_path.exists():
        raise FileNotFoundError(f"animals.csv not found at {animals_csv_path}")

    df = pd.read_csv(animals_csv_path)

    for col in ("inj_ap", "inj_ml", "inj_dv"):
        if col not in df.columns:
            df[col] = np.nan

    updated = 0
    for animal_id in df["animal_id"].unique():
        coords = get_injection_coords_for_animal(brainreg_base_dir, str(animal_id))
        if coords is None:
            continue

        mask = df["animal_id"] == animal_id
        df.loc[mask, "inj_ap"] = coords["inj_ap"]
        df.loc[mask, "inj_ml"] = coords["inj_ml"]
        df.loc[mask, "inj_dv"] = coords["inj_dv"]
        updated += 1

        logger.info(
            "updated_injection_coords",
            animal_id=str(animal_id),
            inj_ap=coords["inj_ap"],
            inj_ml=coords["inj_ml"],
            inj_dv=coords["inj_dv"],
        )

    df.to_csv(animals_csv_path, index=False)
    logger.info(
        "animals_csv_saved",
        path=str(animals_csv_path),
        animals_updated=updated,
    )
    return df
