"""Tests for scripts/anatomy/make_injection_report.py on a small synthetic atlas."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "anatomy"))

import make_injection_report as mir

from hm2p.anatomy import site_qc as sq

SHAPE = (60, 40, 80)
SITE = (30, 9, 30)  # AP, DV, ML: right hemisphere, in RSPd


@pytest.fixture(scope="module")
def atlas() -> sq.Atlas:
    """A box-shaped brain: cortex on top, RSPd at the midline, RSPagl beside it."""
    ann = np.zeros(SHAPE, np.int32)
    ann[5:55, 5:35, 5:75] = 997
    ann[5:55, 5:17, 5:75] = 315
    ann[5:55, 5:17, 14:66] = 894
    ann[5:55, 5:17, 22:58] = 879
    ann[5:55, 5:8, 22:58] = 442
    structures = pd.DataFrame(
        {
            "acronym": ["root", "Isocortex", "RSP", "RSPd", "RSPd1", "RSPagl", "RSPv"],
            "id": [997, 315, 254, 879, 442, 894, 886],
            "structure_id_path": [
                "/997/",
                "/997/315/",
                "/997/315/254/",
                "/997/315/254/879/",
                "/997/315/254/879/442/",
                "/997/315/254/894/",
                "/997/315/254/886/",
            ],
            "parent_structure_id": [np.nan, 997, 315, 254, 879, 254, 254],
        }
    )
    reference = np.where(ann > 0, 100 + (ann % 7) * 10, 0).astype(np.uint16)
    return sq.Atlas(reference, ann, structures)


def ball(centre: tuple[int, int, int], radius: float) -> np.ndarray:
    grid = np.ogrid[tuple(slice(0, s) for s in SHAPE)]
    return sum((g - c) ** 2 for g, c in zip(grid, centre, strict=True)) <= radius**2


@pytest.fixture(scope="module")
def volume(atlas: sq.Atlas) -> np.ndarray:
    vol = atlas.reference.astype(float).copy()
    vol[ball(SITE, 4)] = 2000
    return vol.astype(np.uint16)


def test_window_is_clipped() -> None:
    assert mir.window(10, 100, 60) == slice(6, 15)
    assert mir.window(1, 100, 60) == slice(0, 6)
    assert mir.window(58, 100, 60) == slice(54, 60)


def test_seed_from_image_respects_side(volume: np.ndarray, atlas: sq.Atlas) -> None:
    rsp = atlas.mask("RSP")
    seed = mir.seed_from_image(volume, rsp, "R")
    assert np.linalg.norm(np.subtract(seed, SITE)) <= 2
    assert mir.seed_from_image(volume, rsp, "L")[2] > (SHAPE[2] - 1) / 2


def test_measure_brain_on_aligned_sample(volume: np.ndarray, atlas: sq.Atlas) -> None:
    painted = ball(SITE, 2)
    values, site, other = mir.measure_brain(
        volume, painted, SITE, atlas, mir.Regions.from_atlas(atlas)
    )
    assert sq.dice(site, ball(SITE, 4)) > 0.85
    assert values["expr_center_ap_mm"] == pytest.approx(30 * 0.025, abs=0.01)
    assert values["expr_frac_rspd"] == pytest.approx(1.0)
    assert values["reg_dice"] > 0.95
    assert values["reg_similarity_other"] == pytest.approx(1.0)
    assert values["reg_midline_um"] == 0.0
    assert values["reg_surface_other_um"] == pytest.approx(0.0, abs=25.0)
    # RSPd is 36 voxels wide from ML 22, so its edge is 9 voxels from ML 30
    assert values["margin_rspd_um"] == pytest.approx(9 * 25.0)
    assert 0.0 < values["painted_overlap"] < 1.0
    assert values["painted_offset_um"] == pytest.approx(0.0, abs=10.0)
    assert values["expr_distinct"] and not values["other_distinct"] and not other.any()


def test_measure_brain_without_painted_site(volume: np.ndarray, atlas: sq.Atlas) -> None:
    values, _, _ = mir.measure_brain(volume, None, SITE, atlas, mir.Regions.from_atlas(atlas))
    assert np.isnan(values["painted_repeats"]) and np.isnan(values["painted_overlap"])


def test_measure_brain_finds_second_site(volume: np.ndarray, atlas: sq.Atlas) -> None:
    both = volume.copy()
    mirrored = (SITE[0] + 6, SITE[1], SHAPE[2] - 1 - SITE[2])
    both[ball(mirrored, 3)] = 1500
    values, _, other = mir.measure_brain(both, None, SITE, atlas, mir.Regions.from_atlas(atlas))
    assert values["other_distinct"] and other[mirrored]
    assert values["other_center_ap_mm"] == pytest.approx(mirrored[0] * 0.025, abs=0.02)
    assert values["other_center_ml_mm"] > values["expr_center_ml_mm"]


def test_spread_keeps_order_and_gap() -> None:
    out = mir._spread([1.0, 1.01, 1.02, 3.0], 0.2)
    assert all(b - a >= 0.2 - 1e-9 for a, b in zip(out, out[1:], strict=False))
    assert mir._spread([], 0.2) == []


def test_ordered() -> None:
    table = pd.DataFrame(
        {
            "animal_id": ["1", "2", "3", "4"],
            "celltype": ["nonpenk", "penk", "penk", "penk"],
            "expr_center_ap_mm": [1.0, 3.0, 2.0, 0.0],
        }
    )
    assert list(mir._ordered(table, {"1": {}, "2": {}, "3": {}})["animal_id"]) == ["3", "2", "1"]


def test_surface_labels(atlas: sq.Atlas) -> None:
    top = mir.surface_labels(atlas.annotation)
    assert top[30, 30] == 442
    assert top[30, 16] == 894
    assert top[0, 0] == 0


def test_area_section_merges_layers_only(atlas: sq.Atlas) -> None:
    section = np.array([[442, 879, 894, 997, 0]])
    assert mir.area_section(section, atlas.structures).tolist() == [[879, 879, 894, 997, 0]]


def test_borders() -> None:
    assert mir.borders(np.array([[1, 1, 2], [1, 1, 2]])).tolist() == [[False, True, False]] * 2
    assert not mir.borders(np.ones((3, 3))).any()


def test_right_half_puts_site_right_of_midline() -> None:
    plane = np.zeros((1, 10), bool)
    plane[0, 2] = True
    assert mir._right_half(plane, "R")[0, 7]
    assert mir._right_half(plane[:, ::-1], "L")[0, 7]


def test_group_comparison() -> None:
    table = pd.DataFrame(
        {"celltype": ["penk"] * 4 + ["nonpenk"] * 4, "x": [1, 2, 3, 4, 5, 6, 7, 8]}
    )
    out = mir.group_comparison(table, "x")
    assert (out["n_penk"], out["median_penk"], out["max_nonpenk"]) == (4, 2.5, 8)
    assert out["p_mannwhitney"] == pytest.approx(2 / 70)
    assert np.isnan(mir.group_comparison(table.head(5), "x")["p_mannwhitney"])


def test_run_writes_table_and_figures(tmp_path: Path, volume: np.ndarray, atlas: sq.Atlas) -> None:
    atlas_dir = tmp_path / "atlas"
    atlas_dir.mkdir()
    tifffile.imwrite(atlas_dir / "reference.tiff", atlas.reference)
    tifffile.imwrite(atlas_dir / "annotation.tiff", atlas.annotation)
    atlas.structures.to_csv(atlas_dir / "structures.csv", index=False)

    reg = tmp_path / "reg"
    for name in ("ds_TC_101_x", "ds_TC_102_x"):
        (reg / name).mkdir(parents=True)
        tifffile.imwrite(reg / name / "downsampled_standard.tiff", volume)
    seg = reg / "ds_TC_101_x" / "segmentation" / "atlas_space" / "regions"
    seg.mkdir(parents=True)
    tifffile.imwrite(seg / "region_0.tiff", ball(SITE, 2).astype(np.uint16))
    cols = {f"axis_{i}_{k}_um": [c * 25.0] for i, c in enumerate(SITE) for k in ("min", "max")}
    cols |= {f"axis_{i}_center_um": [c * 25.0] for i, c in enumerate(SITE)}
    pd.DataFrame({"region": ["region_0"], "volume_mm3": [0.001], **cols}).to_csv(
        seg / "summary.csv", index=False
    )
    sheet = tmp_path / "animals.csv"
    sheet.write_text("animal_id,celltype,hemisphere\n101,penk,R\n102,nonpenk,R\n103,penk,R\n")

    out = tmp_path / "out"
    mir.main(
        ["--brains-reg", str(reg), "--animals", str(sheet), "--atlas", str(atlas_dir)]
        + ["--out", str(out), "--jobs", "1"]
    )
    table = pd.read_csv(out / "injection_sites.csv").set_index("animal_id")
    assert table.loc[101, "seed"] == "painted"
    assert table.loc[102, "seed"] == "brightest RSP voxel"
    assert table.loc[102, "expr_center_ap_mm"] == pytest.approx(0.75, abs=0.01)
    assert np.isnan(table.loc[103, "expr_center_ap_mm"])
    for name in (
        "dorsal_map",
        "dorsal_views",
        "coronal_sites",
        "site_summary",
        "registration_101",
    ):
        assert (out / f"{name}.png").stat().st_size > 0
        assert (out / f"{name}.pdf").exists()
    assert set(mir.load_panels(out, ["101", "102", "103"])) == {"101", "102"}

    # the group figures can be redrawn without the volumes
    (out / "dorsal_map.png").unlink()
    mir.main(
        ["--brains-reg", "unused", "--atlas", str(atlas_dir), "--out", str(out)]
        + ["--figures-only"]
    )
    assert (out / "dorsal_map.png").stat().st_size > 0


def test_run_rejects_volume_outside_atlas_space(tmp_path: Path, atlas: sq.Atlas) -> None:
    atlas_dir = tmp_path / "atlas"
    atlas_dir.mkdir()
    tifffile.imwrite(atlas_dir / "reference.tiff", atlas.reference)
    tifffile.imwrite(atlas_dir / "annotation.tiff", atlas.annotation)
    atlas.structures.to_csv(atlas_dir / "structures.csv", index=False)
    (tmp_path / "reg" / "x_5").mkdir(parents=True)
    tifffile.imwrite(
        tmp_path / "reg" / "x_5" / "downsampled_standard.tiff", np.zeros((4, 5, 6), np.uint16)
    )
    sheet = tmp_path / "animals.csv"
    sheet.write_text("animal_id,celltype,hemisphere\n5,penk,R\n")
    with pytest.raises(ValueError, match="not in atlas space"):
        mir.run(tmp_path / "reg", sheet, atlas_dir, tmp_path / "out", only=["5"])


def _fake_process(row: dict, brains_reg: Path, atlas_dir: Path, out: Path) -> dict:
    """Stand-in for process_animal: animal 2 cannot be read."""
    if row["animal_id"] == "2":
        raise OSError(89, "Operation canceled")
    return {"animal_id": row["animal_id"], "a": np.float64(1.5), "b": np.bool_(True)}


def test_measure_animals_keeps_results_when_one_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mir, "process_animal", _fake_process)
    rows = [{"animal_id": i} for i in ("1", "2", "3")]
    measured, failed = mir.measure_animals(rows, tmp_path, tmp_path, tmp_path)
    assert [m["animal_id"] for m in measured] == ["1", "3"]
    assert list(failed) == ["2"] and "canceled" in failed["2"]
    assert not (tmp_path / "values" / "2.json").exists()


def test_measure_animals_resume_reads_saved_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mir, "process_animal", _fake_process)
    mir.measure_animals([{"animal_id": "1"}], tmp_path, tmp_path, tmp_path)
    called = []

    def record(row: dict, *args: Path) -> dict:
        called.append(row["animal_id"])
        return {"animal_id": row["animal_id"], "a": 0.0}

    monkeypatch.setattr(mir, "process_animal", record)
    rows = [{"animal_id": "1"}, {"animal_id": "3"}]
    measured, failed = mir.measure_animals(rows, tmp_path, tmp_path, tmp_path, resume=True)
    assert called == ["3"] and not failed
    assert measured[0] == {"animal_id": "1", "a": 1.5, "b": True}
    # without resume, everything is measured again
    mir.measure_animals(rows, tmp_path, tmp_path, tmp_path)
    assert called == ["3", "1", "3"]


def test_save_sites_writes_both_files_from_the_saved_table(tmp_path: Path) -> None:
    """Without reading any volume or drawing figures."""
    row = {"animal_id": "101", "hemisphere": "R", "volume_mm3": 0.1, "expr_distinct": False}
    row |= {f"center_{axis}_mm": 1.0 for axis in ("ap", "ml", "dv")}
    row |= {f"expr_center_{axis}_mm": 1.0 for axis in ("ap", "ml", "dv")}
    row |= {"expr_volume_mm3": 0.2, "expr_equiv_diameter_um": 300.0}
    pd.DataFrame([row]).to_csv(tmp_path / "injection_sites.csv", index=False)
    folder = tmp_path / "metadata"
    folder.mkdir()
    mir.main(["--out", str(tmp_path), "--save-sites", str(folder)])
    assert {p.name for p in folder.iterdir()} == {"injection_ap.csv", "injection_sites.csv"}
    assert not list(tmp_path.glob("*.png"))


def test_measuring_needs_the_input_folder(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit):
        mir.main(["--out", str(tmp_path)])
    assert "--brains-reg is required" in capsys.readouterr().err
