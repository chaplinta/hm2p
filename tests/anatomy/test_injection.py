"""Tests for hm2p.anatomy.injection on small synthetic tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from hm2p.anatomy import injection as inj

RSPD23 = "Retrosplenial area, dorsal part, layer 2/3"
RSPD1 = "Retrosplenial area, dorsal part, layer 1"
RSPV5 = "Retrosplenial area, ventral part, layer 5"
VISAM6 = "Anteromedial visual area, layer 6a"


def write_brain(
    base: Path,
    name: str,
    ml_um: float = 5000.0,
    regions: int = 1,
    composition: dict[str, float] | None = None,
) -> Path:
    """Write the CSV files that brainglobe-segmentation leaves for one brain."""
    seg = base / name / "segmentation" / "atlas_space" / "regions"
    seg.mkdir(parents=True)
    rows = [
        {
            "region": f"region_{i}",
            "volume_mm3": 0.1,
            "axis_0_min_um": 7500.0,
            "axis_1_min_um": 200.0,
            "axis_2_min_um": ml_um - 100,
            "axis_0_max_um": 8000.0,
            "axis_1_max_um": 500.0,
            "axis_2_max_um": ml_um + 100,
            "axis_0_center_um": 7750.0 + i,
            "axis_1_center_um": 350.0,
            "axis_2_center_um": ml_um,
        }
        for i in range(regions)
    ]
    pd.DataFrame(rows).to_csv(seg / "summary.csv", index=False)
    if composition is not None:
        pd.DataFrame(
            {
                "structure_name": list(composition),
                "left_volume_mm3": 0.0,
                "left_percentage_of_total": 0.0,
                "right_volume_mm3": list(composition.values()),
                "right_percentage_of_total": 0.0,
                "total_volume_mm3": list(composition.values()),
                "percentage_of_total": 0.0,
            }
        ).to_csv(seg / "region_0.csv", index=False)
    return base / name


# -- names and sides ----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("ds_TC_1114353_211119_151721_25_25_ch03_chan_3_green", "1114353"),
        ("ds_TC_CX_1116663_220705_114634_25_25_ch03_chan_3_green", "1116663"),
        ("ds_sample_11180207f06_221121_124126_25_25_ch03_chan_3_green", "1118020"),
        ("ds_TC_1115816-8f_220331_113215_25_25_ch03_chan_3_green", "1115816"),
        ("ds_TC_9999999_x", None),
    ],
)
def test_animal_id_from_name(name: str, expected: str | None) -> None:
    ids = [1114353, 1116663, 1118020, 1118023, "1115816"]
    assert inj.animal_id_from_name(name, ids) == expected


def test_animal_id_from_name_ambiguous() -> None:
    with pytest.raises(ValueError, match="More than one"):
        inj.animal_id_from_name("1114353_1114356", [1114353, 1114356])


def test_midline_is_between_the_central_voxels() -> None:
    assert inj.MIDLINE_ML_MM == 5.6875


def test_hemisphere_from_ml() -> None:
    assert inj.hemisphere_from_ml(5.08) == "R"
    assert inj.hemisphere_from_ml(6.17) == "L"


@given(ml=st.floats(0.0, 11.375), ap=st.floats(0, 13), dv=st.floats(0, 8))
def test_mirror_keeps_distance_and_ends_on_the_right(ml: float, ap: float, dv: float) -> None:
    out_ap, out_dv, out_ml = inj.mirror_to_right_hemisphere(ap, dv, ml)
    assert (out_ap, out_dv) == (ap, dv)
    assert out_ml <= inj.MIDLINE_ML_MM
    assert abs(out_ml - inj.MIDLINE_ML_MM) == pytest.approx(abs(ml - inj.MIDLINE_ML_MM))


def test_mirror_maps_voxel_to_its_mirror_voxel() -> None:
    # voxel 246 of 456 mirrors to voxel 209
    assert inj.mirror_to_right_hemisphere(0, 0, 246 * 0.025)[2] == pytest.approx(209 * 0.025)


# -- sizes --------------------------------------------------------------------


@given(radius=st.floats(1e-3, 10.0))
def test_radius_from_volume_inverts_sphere_volume(radius: float) -> None:
    assert inj._radius_from_volume(4 / 3 * np.pi * radius**3) == pytest.approx(radius)


def test_radius_from_volume_rejects_negative() -> None:
    with pytest.raises(ValueError, match="Volume"):
        inj._radius_from_volume(-1.0)


# -- segmentation tables ------------------------------------------------------


def test_extract_injection_sites_keeps_side(tmp_path: Path) -> None:
    site = inj.extract_injection_sites(write_brain(tmp_path, "b", ml_um=6170.0))[0]
    assert site["center_ml_mm"] == pytest.approx(6.17)
    assert site["hemisphere"] == "L"
    assert site["ml_from_midline_mm"] == pytest.approx(0.4825)
    assert (site["extent_ap_um"], site["extent_dv_um"], site["extent_ml_um"]) == (500, 300, 200)


def test_extract_injection_sites_missing_or_empty(tmp_path: Path) -> None:
    assert inj.extract_injection_sites(tmp_path) == []
    seg = inj._regions_dir(tmp_path)
    seg.mkdir(parents=True)
    (seg / "summary.csv").write_text("region,volume_mm3\n")
    assert inj.extract_injection_sites(tmp_path) == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (RSPD23, ("Retrosplenial area, dorsal part", "2/3")),
        (VISAM6, ("Anteromedial visual area", "6a")),
        ("cingulum bundle", ("cingulum bundle", "")),
    ],
)
def test_split_structure_name(name: str, expected: tuple[str, str]) -> None:
    assert inj.split_structure_name(name) == expected


def test_composition_round_trip(tmp_path: Path) -> None:
    brain = write_brain(
        tmp_path, "b", composition={RSPD23: 0.04, RSPD1: 0.02, RSPV5: 0.01, VISAM6: 0.01}
    )
    out = inj.summarise_composition(inj.read_site_composition(brain), volume_mm3=0.1)
    assert out["frac_in_brain"] == pytest.approx(0.8)
    assert out["frac_rspd"] == pytest.approx(0.75)
    assert out["frac_rspv"] == pytest.approx(0.125)
    assert out["frac_rspagl"] == 0.0
    assert out["frac_other_area"] == pytest.approx(0.125)
    layers = [out[f"frac_layer{k}"] for k in ("1", "23", "5", "6")]
    assert layers == pytest.approx([0.25, 0.5, 0.125, 0.125])


def test_composition_missing_file_gives_nan(tmp_path: Path) -> None:
    table = inj.read_site_composition(tmp_path)
    assert table.empty
    assert all(np.isnan(v) for v in inj.summarise_composition(table, 0.1).values())


# -- per-animal lookup --------------------------------------------------------


def test_find_brainreg_dir(tmp_path: Path) -> None:
    (tmp_path / "ds_TC_1111111_a").mkdir()
    (tmp_path / "1111111.txt").write_text("a file, not a folder")
    assert inj.find_brainreg_dir(tmp_path, "1111111") == tmp_path / "ds_TC_1111111_a"
    assert inj.find_brainreg_dir(tmp_path, "2222222") is None
    (tmp_path / "ds_TC_1111111_b").mkdir()
    with pytest.raises(RuntimeError, match="Multiple"):
        inj.find_brainreg_dir(tmp_path, "1111111")


def test_build_site_table_compares_sheet_with_registration(tmp_path: Path) -> None:
    write_brain(tmp_path, "x_1", ml_um=5000.0, composition={RSPD23: 0.1})
    write_brain(tmp_path, "x_2", ml_um=5000.0)
    write_brain(tmp_path, "x_3", ml_um=6200.0)
    (tmp_path / "x_4").mkdir()
    animals = pd.DataFrame(
        {
            "animal_id": [1, 2, 3, 4, 5],
            "celltype": ["penk", "nonpenk", "penk", "penk", "penk"],
            "hemisphere": ["R", "L", "?", "R", "R"],
        }
    )
    out = inj.build_site_table(tmp_path, animals).set_index("animal_id")
    assert out.loc["1", "hemisphere_agrees"] is True
    assert out.loc["2", "hemisphere_agrees"] is False
    assert pd.isna(out.loc["3", "hemisphere_agrees"])
    assert out.loc["3", "hemisphere"] == "L"
    assert out.loc["4", "n_regions"] == 0 and out.loc["4", "brain_dir"] == "x_4"
    assert out.loc["5", "brain_dir"] == ""
    assert out.loc["1", "frac_rspd"] == pytest.approx(1.0)
    assert out.loc["1", "equiv_diameter_um"] == pytest.approx(2000 * out.loc["1", "radius_mm"])


def test_get_injection_coords_mirrors_and_reports_side(tmp_path: Path) -> None:
    write_brain(tmp_path, "x_7", ml_um=6170.0, regions=2)
    out = inj.get_injection_coords_for_animal(tmp_path, "7")
    assert out is not None
    assert out["hemisphere"] == "L"
    assert out["inj_ml"] == pytest.approx(5.205)
    assert (out["inj_ap"], out["inj_dv"]) == pytest.approx((7.75, 0.35))


def test_get_injection_coords_missing(tmp_path: Path) -> None:
    (tmp_path / "x_8").mkdir()
    assert inj.get_injection_coords_for_animal(tmp_path, "8") is None
    assert inj.get_injection_coords_for_animal(tmp_path, "9") is None


# -- brainreg volumes ---------------------------------------------------------


def test_volumes_and_rsp_sum(tmp_path: Path) -> None:
    pd.DataFrame(
        {
            "structure_name": [RSPD1, RSPV5, "Caudoputamen"],
            "left_volume_mm3": [1.0, 2.0, 9.0],
            "right_volume_mm3": [1.5, 2.5, 9.0],
            "total_volume_mm3": [2.5, 4.5, 18.0],
        }
    ).to_csv(tmp_path / "volumes.csv", index=False)
    df = inj.load_brainreg_volumes(tmp_path)
    assert df is not None
    out = inj.get_rsp_volume(df)
    assert (out["rsp_left_mm3"], out["rsp_right_mm3"], out["rsp_total_mm3"]) == (3.0, 4.0, 7.0)
    assert out["rsp_regions"] == [RSPD1, RSPV5]


def test_volumes_missing_or_empty(tmp_path: Path) -> None:
    assert inj.load_brainreg_volumes(tmp_path) is None
    (tmp_path / "volumes.csv").write_text("structure_name,total_volume_mm3\n")
    assert inj.load_brainreg_volumes(tmp_path) is None


# -- animal sheet -------------------------------------------------------------


def test_update_animals_csv(tmp_path: Path) -> None:
    base = tmp_path / "reg"
    write_brain(base, "x_1", ml_um=6170.0)
    sheet = tmp_path / "animals.csv"
    sheet.write_text("animal_id,hemisphere\n1,R\n2,R\n")
    out = inj.update_animals_csv(sheet, base)
    saved = pd.read_csv(sheet)
    pd.testing.assert_frame_equal(out, saved)
    assert saved.loc[0, "inj_ml"] == pytest.approx(5.205)
    assert np.isnan(saved.loc[1, "inj_ap"])
    assert list(saved["hemisphere"]) == ["R", "R"]


def test_update_animals_csv_missing_sheet(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        inj.update_animals_csv(tmp_path / "none.csv", tmp_path)
