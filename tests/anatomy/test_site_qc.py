"""Tests for hm2p.anatomy.site_qc on small synthetic volumes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.anatomy import site_qc as sq

SHAPE = (24, 20, 40)


def ball(centre: tuple[float, float, float], radius: float, shape=SHAPE) -> np.ndarray:
    grid = np.ogrid[tuple(slice(0, s) for s in shape)]
    return sum((g - c) ** 2 for g, c in zip(grid, centre, strict=True)) <= radius**2


@pytest.fixture
def structures() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "acronym": ["root", "RSP", "RSPd", "RSPd1", "VISp"],
            "id": [997, 254, 879, 442, 385],
            "structure_id_path": [
                "/997/",
                "/997/254/",
                "/997/254/879/",
                "/997/254/879/442/",
                "/997/385/",
            ],
        }
    )


# -- atlas --------------------------------------------------------------------


def test_atlas_ids_and_mask_include_descendants(structures: pd.DataFrame) -> None:
    annotation = np.array([[[0, 997, 254, 879, 442, 385]]])
    atlas = sq.Atlas(annotation, annotation, structures)
    assert set(atlas.ids_under("RSPd")) == {879, 442}
    assert atlas.mask("RSP").tolist() == [[[False, False, True, True, True, False]]]


def test_atlas_unknown_acronym(structures: pd.DataFrame) -> None:
    atlas = sq.Atlas(np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), structures)
    with pytest.raises(KeyError, match="XYZ"):
        atlas.ids_under("XYZ")


def test_load_atlas(tmp_path: Path, structures: pd.DataFrame) -> None:
    vol = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    tifffile.imwrite(tmp_path / "reference.tiff", vol)
    tifffile.imwrite(tmp_path / "annotation.tiff", vol + 1)
    structures.to_csv(tmp_path / "structures.csv", index=False)
    atlas = sq.load_atlas(tmp_path)
    np.testing.assert_array_equal(atlas.reference, vol)
    np.testing.assert_array_equal(atlas.annotation, vol + 1)
    assert list(atlas.structures["acronym"]) == list(structures["acronym"])


# -- registration -------------------------------------------------------------


def test_tissue_mask_finds_brain_despite_bright_site() -> None:
    brain = ball((12, 10, 20), 8)
    vol = np.where(brain, 100.0, 5.0)
    vol[ball((12, 5, 16), 1.5)] = 5000.0
    assert sq.dice(sq.tissue_mask(vol), brain) > 0.9


def test_tissue_mask_constant_volume_is_empty() -> None:
    assert not sq.tissue_mask(np.full((5, 5, 5), 7.0)).any()


def test_dice() -> None:
    a = np.array([True, True, False, False])
    assert sq.dice(a, a) == 1.0
    assert sq.dice(a, ~a) == 0.0
    assert sq.dice(a, np.array([True, False, False, False])) == pytest.approx(2 / 3)
    assert np.isnan(sq.dice(np.zeros(3, bool), np.zeros(3, bool)))


def test_image_similarity_ignores_gain_and_offset() -> None:
    a = np.random.default_rng(0).random((4, 5, 6))
    mask = np.ones(a.shape, bool)
    assert sq.image_similarity(a, 3 * a + 2, mask) == pytest.approx(1.0)
    assert sq.image_similarity(a, -a, mask) == pytest.approx(-1.0)
    assert np.isnan(sq.image_similarity(a, np.ones_like(a), mask))
    assert np.isnan(sq.image_similarity(a, a, np.zeros(a.shape, bool)))


@pytest.mark.parametrize("shift", [-2, 0, 3])
def test_surface_offset_sign_and_size(shift: int) -> None:
    brain = np.zeros(SHAPE, bool)
    brain[:, 5:, :] = True
    tissue = np.zeros(SHAPE, bool)
    tissue[:, 5 + shift :, :] = True
    med, abs_med = sq.surface_offset_um(tissue, brain, slice(2, 10), slice(5, 15))
    assert med == shift * 25.0
    assert abs_med == abs(shift) * 25.0


def test_surface_offset_without_tissue_is_nan() -> None:
    empty = np.zeros(SHAPE, bool)
    med, abs_med = sq.surface_offset_um(empty, ~empty, slice(0, 5), slice(0, 5))
    assert np.isnan(med) and np.isnan(abs_med)


@pytest.mark.parametrize("offset", [-3, -1, 0, 2])
def test_midline_offset_recovers_shift(offset: int) -> None:
    ml = np.arange(SHAPE[2])
    centre = (SHAPE[2] - 1) / 2 + offset
    profile = 100 + 50 * np.exp(-((ml - centre) ** 2) / 20) + 20 * np.cos((ml - centre) / 3)
    vol = np.broadcast_to(profile, SHAPE).copy()
    assert sq.midline_offset_um(vol, slice(0, 24), slice(0, 20), 8) == offset * 25.0


def test_midline_offset_constant_block_is_nan() -> None:
    assert np.isnan(sq.midline_offset_um(np.ones(SHAPE), slice(0, 5), slice(0, 5), 3))


# -- expression ---------------------------------------------------------------


def test_measure_expression_recovers_region_on_seed_side() -> None:
    cortex = np.ones(SHAPE, bool)
    site = ball((12, 6, 10), 4)
    vol = np.full(SHAPE, 100.0)
    vol[site] = 1100.0
    out = sq.measure_expression(vol, cortex, (12, 6, 9), search_um=300, smooth_vox=0.5)
    assert out.background == pytest.approx(100.0)
    assert sq.dice(out.mask, site) > 0.9
    assert out.other_side_ratio == pytest.approx(0.0, abs=0.01)
    assert out.saturated_fraction > 0.9


def test_measure_expression_reports_bright_other_side() -> None:
    vol = np.full(SHAPE, 100.0)
    vol[ball((12, 6, 10), 3)] = 600.0
    vol[ball((12, 6, 29), 3)] = 1100.0  # mirror of ML 10 in 40 voxels
    out = sq.measure_expression(vol, np.ones(SHAPE, bool), (12, 6, 10), search_um=200)
    assert out.other_side_ratio == pytest.approx(2.0, abs=0.15)
    assert not out.mask[:, :, 20:].any()


def test_measure_expression_takes_component_nearest_the_seed() -> None:
    vol = np.full(SHAPE, 100.0)
    near, far = ball((6, 6, 10), 2.5), ball((18, 6, 10), 2.5)
    vol[near | far] = 1000.0
    out = sq.measure_expression(
        vol, np.ones(SHAPE, bool), (6, 6, 10), search_um=500, smooth_vox=0.3
    )
    assert out.mask[6, 6, 10]
    assert not (out.mask & far).any()


def test_measure_expression_without_signal_or_cortex() -> None:
    flat = np.full(SHAPE, 10.0)
    out = sq.measure_expression(flat, np.ones(SHAPE, bool), (12, 6, 10))
    assert not out.mask.any()
    assert np.isnan(out.other_side_ratio)
    with pytest.raises(ValueError, match="No cortex"):
        sq.measure_expression(flat, np.zeros(SHAPE, bool), (12, 6, 10))


def test_describe_region_matches_painted_convention() -> None:
    mask = np.zeros(SHAPE, bool)
    mask[4:8, 2:4, 10:13] = True
    out = sq.describe_region(mask)
    assert out["center_ap_mm"] == pytest.approx(5.5 * 0.025)
    assert out["center_ml_mm"] == pytest.approx(11 * 0.025)
    assert (out["extent_ap_um"], out["extent_dv_um"], out["extent_ml_um"]) == (100, 50, 75)
    assert out["volume_mm3"] == pytest.approx(24 * 0.025**3)


def test_describe_region_empty() -> None:
    out = sq.describe_region(np.zeros(SHAPE, bool))
    assert out["volume_mm3"] == 0.0
    assert np.isnan(out["center_ap_mm"]) and np.isnan(out["equiv_diameter_um"])


@settings(max_examples=25, deadline=None)
@given(radius=st.floats(2.0, 8.0))
def test_equiv_diameter_of_ball(radius: float) -> None:
    out = sq.describe_region(ball((12, 10, 20), radius))
    assert out["equiv_diameter_um"] == pytest.approx(2 * radius * 25.0, rel=0.25)


def test_repeated_section_fraction() -> None:
    disc = np.zeros(SHAPE, bool)
    disc[5:11] = ball((0, 8, 12), 4)[0]  # one disc on six sections
    assert sq.repeated_section_fraction(disc) == 1.0
    assert sq.repeated_section_fraction(ball((12, 9.3, 15.7), 5.5)) < 0.5
    assert np.isnan(sq.repeated_section_fraction(np.zeros(SHAPE, bool)))
    single = np.zeros(SHAPE, bool)
    single[3, 3, 3] = True
    assert np.isnan(sq.repeated_section_fraction(single))


def test_brightest_mean() -> None:
    assert sq.brightest_mean(np.array([5.0, 1.0, 9.0, 7.0]), 2) == 8.0
    assert sq.brightest_mean(np.array([1.0, 3.0]), 5) == 2.0


def test_measure_expression_small_spot_on_uneven_tissue() -> None:
    """A spot much smaller than the search volume still sets the peak."""
    shape = (60, 40, 80)
    ap, dv, ml = np.ogrid[: shape[0], : shape[1], : shape[2]]
    cortex = np.ones(shape, bool)
    volume = np.full(shape, 100.0) + 100.0 * ((dv > 14) & (ap > 5))  # brighter deep tissue
    spot = (ap - 30) ** 2 + (dv - 8) ** 2 + (ml - 20) ** 2 <= 3**2
    volume[spot] = 1500.0
    out = sq.measure_expression(volume.astype(np.uint16), cortex, (30.0, 8.0, 20.0))
    assert sq.dice(out.mask, spot) > 0.7


def test_is_distinct_spot() -> None:
    region = np.zeros(SHAPE, bool)
    region[:, :, :15] = True
    spot = ball((12, 8, 8), 3)
    assert sq.is_distinct_spot(spot, region)
    assert not sq.is_distinct_spot(spot, region, max_extent_um=100.0)
    assert not sq.is_distinct_spot(spot, ~region)
    assert not sq.is_distinct_spot(np.zeros(SHAPE, bool), region)


def test_dorsal_view_takes_the_wanted_depth() -> None:
    cortex = np.zeros((4, 20, 6), bool)
    cortex[:, 5:15, 1:5] = True
    volume = np.zeros(cortex.shape, np.uint16)
    volume[:, 5, :] = 900  # bright surface, left out
    volume[2, 9, 3] = 500  # 100 um below the surface
    volume[1, 14, 2] = 700  # 225 um below, too deep
    view = sq.dorsal_view(volume, cortex, depth_um=(50.0, 200.0), smooth_vox=0.0)
    assert view.shape == (4, 6)
    assert view[2, 3] == 500 and view[1, 2] == 0 and view[:, 0].max() == 0


# -- field of view ------------------------------------------------------------


def test_margin_inside_outside_and_absent() -> None:
    region = np.zeros(SHAPE, bool)
    region[4:15, :10, 10:21] = True  # 11 x 11 voxels in plane
    assert sq.margin_um(region, (9, 5, 15)) == 6 * 25.0
    assert sq.margin_um(region, (9, 5, 24)) == -4 * 25.0
    assert sq.margin_um(region, (9, 15, 15)) == float("-inf")


def test_fov_inside_fraction() -> None:
    region = np.zeros(SHAPE, bool)
    region[4:15, :, 10:21] = True
    centre = np.zeros(SHAPE, bool)
    centre[9, 5, 15] = True
    edge = np.zeros(SHAPE, bool)
    edge[4, 5, 15] = True
    assert sq.fov_inside_fraction(centre, region, 112) == 1.0
    assert sq.fov_inside_fraction(edge, region, 112) == 0.0
    assert sq.fov_inside_fraction(centre | edge, region, 112) == 0.5
    assert np.isnan(sq.fov_inside_fraction(np.zeros(SHAPE, bool), region, 112))
