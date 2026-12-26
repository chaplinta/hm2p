"""Image-based checks of brain registration and injection sites.

Works on volumes in atlas space (AP, DV, ML; 25 um voxels), that is
``downsampled_standard.tiff`` from brainreg and the painted region from
brainglobe-segmentation. See :mod:`hm2p.anatomy.injection` for the axes.

Two questions are addressed:

* Is the registration good near the site? Overlap of tissue and atlas brain,
  local image similarity, offset of the pial surface and of the midline.
* Where is the expression, independently of what was painted? The region
  brighter than 30 % of the peak above the background of the other hemisphere.

The green volume is both the image that was registered and the image that holds
the GCaMP signal. A bright site can therefore pull the registration locally, and
the checks below are not independent of it.

References
----------
Wang et al. 2020. "The Allen Mouse Brain Common Coordinate Framework: A 3D
Reference Atlas." Cell. doi:10.1016/j.cell.2020.04.007

Tyson et al. 2022. "Accurate determination of marker location within
whole-brain microscopy images." Scientific Reports.
doi:10.1038/s41598-021-04676-9
https://github.com/brainglobe/brainreg
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import ndimage

from hm2p.anatomy.injection import ATLAS_RESOLUTION_UM

BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Atlas:
    """The atlas volumes and structure table."""

    reference: NDArray
    annotation: NDArray
    structures: pd.DataFrame

    def ids_under(self, acronym: str) -> list[int]:
        """IDs of a structure and all structures below it.

        Args:
            acronym: Allen acronym, for example ``"RSPd"``.

        Returns:
            Structure IDs.

        Raises:
            KeyError: If the acronym is not in the structure table.
        """
        rows = self.structures[self.structures["acronym"] == acronym]
        if rows.empty:
            raise KeyError(f"No structure {acronym!r} in the atlas")
        root = int(rows["id"].iloc[0])
        below = self.structures["structure_id_path"].str.contains(f"/{root}/", regex=False)
        return [int(i) for i in self.structures.loc[below, "id"]]

    def mask(self, acronym: str) -> BoolArray:
        """Voxels that belong to a structure, on both sides."""
        return np.isin(self.annotation, self.ids_under(acronym))


def load_atlas(atlas_dir: Path) -> Atlas:
    """Load a BrainGlobe atlas from its local folder.

    Args:
        atlas_dir: For example ``~/.brainglobe/allen_mouse_25um_v1.2``.

    Returns:
        The atlas.
    """
    import tifffile

    return Atlas(
        reference=tifffile.imread(atlas_dir / "reference.tiff"),
        annotation=tifffile.imread(atlas_dir / "annotation.tiff"),
        structures=pd.read_csv(atlas_dir / "structures.csv"),
    )


# -- Registration -------------------------------------------------------------


def tissue_mask(volume: NDArray, smooth_vox: float = 1.0) -> BoolArray:
    """Separate tissue from the embedding medium.

    Otsu threshold on the smoothed volume, with intensities clipped at the 95th
    percentile so that bright expression does not set the threshold. The largest
    connected component is kept and its holes are filled.

    Args:
        volume: Image volume.
        smooth_vox: Standard deviation of the Gaussian filter, in voxels.

    Returns:
        Boolean mask. All ``False`` if the volume is constant.
    """
    from skimage.filters import threshold_otsu

    vol = volume.astype(np.float32)
    vol = np.minimum(vol, np.percentile(vol, 95))
    vol = ndimage.gaussian_filter(vol, smooth_vox)
    if float(vol.max()) <= float(vol.min()):
        return np.zeros(volume.shape, dtype=bool)
    labels, n = ndimage.label(vol > threshold_otsu(vol))
    if n == 0:
        return np.zeros(volume.shape, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return np.asarray(ndimage.binary_fill_holes(labels == int(sizes.argmax())), dtype=bool)


def dice(a: BoolArray, b: BoolArray) -> float:
    """Dice overlap of two masks: 1 is identical, 0 is disjoint.

    Returns NaN if both masks are empty.
    """
    total = int(a.sum()) + int(b.sum())
    if total == 0:
        return float("nan")
    return 2.0 * int(np.logical_and(a, b).sum()) / total


def image_similarity(a: NDArray, b: NDArray, mask: BoolArray) -> float:
    """Normalised cross-correlation of two images over the voxels of a mask.

    A descriptive measure of alignment, not a statistical test.

    Returns:
        Value between -1 and 1. NaN if the mask has fewer than two voxels or
        either image is constant in it.
    """
    x = a[mask].astype(np.float64)
    y = b[mask].astype(np.float64)
    if x.size < 2 or x.std() == 0.0 or y.std() == 0.0:
        return float("nan")
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (x.std() * y.std()))


def surface_offset_um(
    tissue: BoolArray,
    brain: BoolArray,
    ap: slice,
    ml: slice,
    voxel_um: float = ATLAS_RESOLUTION_UM,
) -> tuple[float, float]:
    """Dorsal surface of the tissue relative to that of the atlas.

    For each (AP, ML) column, the first tissue voxel from the top is compared
    with the first atlas-brain voxel.

    Args:
        tissue: Tissue mask in atlas space.
        brain: Atlas brain mask (annotation > 0).
        ap: Range of AP voxels.
        ml: Range of ML voxels.
        voxel_um: Voxel size.

    Returns:
        ``(median, median_absolute)`` offset in um over the columns that have
        both. A positive median means the tissue starts deeper than the atlas.
        NaN if there are no such columns.
    """
    t = tissue[ap, :, ml]
    b = brain[ap, :, ml]
    both = t.any(axis=1) & b.any(axis=1)
    if not both.any():
        return float("nan"), float("nan")
    diff = (t.argmax(axis=1) - b.argmax(axis=1))[both] * voxel_um
    return float(np.median(diff)), float(np.median(np.abs(diff)))


def midline_offset_um(
    volume: NDArray,
    ap: slice,
    dv: slice,
    max_shift_vox: int = 12,
    voxel_um: float = ATLAS_RESOLUTION_UM,
) -> float:
    """Distance of the sample's plane of symmetry from the atlas midline.

    The block is compared with its own mirror image at a range of shifts; the
    best shift is twice the offset of the plane of symmetry. Intensities are
    clipped at twice the median so that expression on one side has less weight.

    Args:
        volume: Sample volume in atlas space.
        ap: Range of AP voxels.
        dv: Range of DV voxels.
        max_shift_vox: Largest shift tested, in voxels.
        voxel_um: Voxel size.

    Returns:
        Offset in um; positive is towards the animal's left (larger ML index).
        NaN if the block is constant.
    """
    block = volume[ap, dv, :].astype(np.float64)
    positive = block[block > 0]
    if positive.size:
        block = np.minimum(block, 2.0 * float(np.median(positive)))
    mirror = block[:, :, ::-1]
    n = block.shape[2]
    best_shift, best = 0, -np.inf
    for shift in range(-max_shift_vox, max_shift_vox + 1):
        lo, hi = max(0, shift), min(n, n + shift)
        x = block[:, :, lo:hi]
        y = mirror[:, :, lo - shift : hi - shift]
        score = image_similarity(x, y, np.ones(x.shape, dtype=bool))
        if np.isfinite(score) and score > best:
            best_shift, best = shift, score
    if not np.isfinite(best):
        return float("nan")
    return best_shift / 2.0 * voxel_um


# -- Expression ---------------------------------------------------------------


#: Fraction of the peak above background at which a site is outlined. Compared with
#: 15 painted sites: at lower levels the outlines of the dim sites run into the
#: background, at 0.5 the outlines of uneven sites cover only their brightest part.
EXPRESSION_LEVEL = 0.3


@dataclass(frozen=True)
class Expression:
    """The expression around one injection site."""

    mask: BoolArray
    background: float
    peak: float
    threshold: float
    other_side_ratio: float
    saturated_fraction: float


def brightest_mean(values: NDArray, n: int) -> float:
    """Mean of the *n* largest values (of all values if there are fewer)."""
    flat = np.asarray(values).ravel()
    if flat.size <= n:
        return float(flat.mean())
    return float(np.partition(flat, flat.size - n)[-n:].mean())


def measure_expression(
    volume: NDArray,
    cortex: BoolArray,
    seed_vox: tuple[float, float, float],
    search_um: float = 1500.0,
    peak_radius_um: float = 500.0,
    peak_diameter_um: float = 100.0,
    smooth_vox: float = 1.0,
    level: float = EXPRESSION_LEVEL,
    voxel_um: float = ATLAS_RESOLUTION_UM,
) -> Expression:
    """Outline the expression around a site at a fraction of its peak.

    The background is the median of the cortex in the other hemisphere. The peak
    is the mean of the brightest voxels in the cortex within *peak_radius_um* of
    the seed, on the seed's side; the number of voxels is that of a sphere of
    *peak_diameter_um*, so that it does not depend on the size of the site or of
    the search volume. The region is the connected set
    of voxels above ``background + level * (peak - background)`` that is nearest
    to the seed; it may extend outside the cortex mask.

    Args:
        volume: Green volume in atlas space.
        cortex: Cortex mask in atlas space (both sides).
        seed_vox: Centre of the painted region, in voxels.
        search_um: Largest distance of the region from the seed.
        peak_radius_um: Radius around the seed in which the peak is taken.
        peak_diameter_um: Diameter of the sphere that sets the number of voxels
            averaged for the peak.
        smooth_vox: Standard deviation of the Gaussian filter, in voxels.
        level: Fraction of the peak above background.
        voxel_um: Voxel size.

    Returns:
        The region and the values it was derived from. ``other_side_ratio`` is
        the peak above background at the mirrored position divided by the peak at
        the site: near 0 for expression on one side, near or above 1 if the other
        side is as bright. ``saturated_fraction`` is the share of the region at
        the largest value in the volume.

    Raises:
        ValueError: If there is no cortex near the seed.
    """
    smooth = ndimage.gaussian_filter(volume.astype(np.float32), smooth_vox)
    n_ml = volume.shape[2]
    mid = (n_ml - 1) / 2.0
    ml_index = np.arange(n_ml)
    on_side = (ml_index > mid) if seed_vox[2] > mid else (ml_index < mid)

    grid = np.ogrid[tuple(slice(0, s) for s in volume.shape)]
    dist2 = sum((g - c) ** 2 for g, c in zip(grid, seed_vox, strict=True))
    near = (dist2 <= (search_um / voxel_um) ** 2) & on_side[None, None, :]
    close = near & (dist2 <= (peak_radius_um / voxel_um) ** 2)
    here = close & cortex
    if not here.any():
        raise ValueError(f"No cortex within {peak_radius_um} um of the seed {seed_vox}")
    there = close[:, :, ::-1] & cortex
    n_peak = max(1, round(np.pi / 6 * (peak_diameter_um / voxel_um) ** 3))
    other = cortex & ~on_side[None, None, :]

    background = float(np.median(smooth[other])) if other.any() else float(smooth.min())
    peak = brightest_mean(smooth[here], n_peak)
    threshold = background + level * (peak - background)

    empty = np.zeros(volume.shape, dtype=bool)
    if peak <= background:
        return Expression(empty, background, peak, threshold, float("nan"), float("nan"))

    labels, n = ndimage.label((smooth > threshold) & near)
    mask = empty
    if n:
        nearest = int(np.where(labels > 0, dist2, np.inf).argmin())
        mask = labels == labels.ravel()[nearest]

    peak_other = brightest_mean(smooth[there], n_peak) if there.any() else background
    return Expression(
        mask=mask,
        background=background,
        peak=peak,
        threshold=threshold,
        other_side_ratio=(peak_other - background) / (peak - background),
        saturated_fraction=float(np.mean(volume[mask] >= volume.max())) if mask.any() else 0.0,
    )


def describe_region(mask: BoolArray, voxel_um: float = ATLAS_RESOLUTION_UM) -> dict[str, float]:
    """Centre, extent and size of a region in atlas space.

    Args:
        mask: Region mask.
        voxel_um: Voxel size.

    Returns:
        Dict with ``center_ap_mm``, ``center_dv_mm``, ``center_ml_mm`` (index
        times voxel size, as in brainglobe-segmentation), ``extent_ap_um``,
        ``extent_dv_um``, ``extent_ml_um`` (bounding box), ``volume_mm3`` and
        ``equiv_diameter_um`` (diameter of the sphere of the same volume). The
        volume is 0 and the other values are NaN for an empty mask.
    """
    keys = [f"center_{a}_mm" for a in ("ap", "dv", "ml")] + [
        f"extent_{a}_um" for a in ("ap", "dv", "ml")
    ]
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return {
            **dict.fromkeys(keys, float("nan")),
            "volume_mm3": 0.0,
            "equiv_diameter_um": float("nan"),
        }
    centre = coords.mean(axis=0) * voxel_um / 1000.0
    extent = (coords.max(axis=0) - coords.min(axis=0) + 1) * voxel_um
    volume_mm3 = len(coords) * (voxel_um / 1000.0) ** 3
    return {
        **dict(zip(keys, [float(v) for v in (*centre, *extent)], strict=True)),
        "volume_mm3": volume_mm3,
        "equiv_diameter_um": 1000.0 * float((6.0 * volume_mm3 / np.pi) ** (1.0 / 3.0)),
    }


def repeated_section_fraction(mask: BoolArray) -> float:
    """How often a painted region has the same outline on neighbouring sections.

    A brush clicked at the same place on several sections leaves identical
    outlines. A region that follows expression changes from section to section.

    Args:
        mask: Painted region.

    Returns:
        Largest value over the three axes of the fraction of neighbouring section
        pairs, within the region, that are identical. NaN if the region spans
        fewer than two sections on every axis or is empty.
    """
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return float("nan")
    lo, hi = coords.min(axis=0), coords.max(axis=0) + 1
    box = mask[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))]
    fractions = []
    for axis in range(box.ndim):
        sections = np.moveaxis(box, axis, 0)
        if len(sections) > 1:
            same = (sections[1:] == sections[:-1]).reshape(len(sections) - 1, -1).all(axis=1)
            fractions.append(float(same.mean()))
    return max(fractions) if fractions else float("nan")


def is_distinct_spot(
    site: BoolArray,
    region: BoolArray,
    max_extent_um: float = 1000.0,
    min_fraction: float = 0.5,
    voxel_um: float = ATLAS_RESOLUTION_UM,
) -> bool:
    """Whether an expression outline is a closed spot in the target region.

    Where there is no distinct spot, the threshold is close to the
    background and the outline runs through large parts of the tissue.

    Args:
        site: Region from :func:`measure_expression`.
        region: Target region, for example RSP.
        max_extent_um: Largest extent along any axis.
        min_fraction: Smallest share of the outline inside *region*.
        voxel_um: Voxel size.

    Returns:
        ``False`` for an empty outline, or one that exceeds either limit.
    """
    coords = np.argwhere(site)
    if len(coords) == 0:
        return False
    extent = (np.ptp(coords, axis=0) + 1) * voxel_um
    inside = float((site & region).sum()) / len(coords)
    return bool(extent.max() <= max_extent_um and inside >= min_fraction)


def dorsal_view(
    volume: NDArray,
    cortex: BoolArray,
    depth_um: tuple[float, float] = (50.0, 1000.0),
    smooth_vox: float = 1.0,
    voxel_um: float = ATLAS_RESOLUTION_UM,
) -> NDArray[np.float32]:
    """Largest value of the smoothed image below each point of the cortical surface.

    Args:
        volume: Green volume in atlas space.
        cortex: Cortex mask.
        depth_um: Range of depth below the first cortex voxel. The start leaves
            out the surface, which is bright in some brains.
        smooth_vox: Standard deviation of the Gaussian filter, in voxels.
        voxel_um: Voxel size.

    Returns:
        ``(AP, ML)`` image; 0 where there is no cortex.
    """
    smooth = ndimage.gaussian_filter(volume.astype(np.float32), smooth_vox)
    top = cortex.argmax(axis=1)[:, None, :]
    depth = (np.arange(volume.shape[1])[None, :, None] - top) * voxel_um
    wanted = cortex & (depth >= depth_um[0]) & (depth < depth_um[1])
    return np.where(wanted, smooth, 0.0).max(axis=1).astype(np.float32)


# -- Imaging field against the target area ------------------------------------


def margin_um(
    region: BoolArray,
    point_vox: tuple[float, float, float],
    voxel_um: float = ATLAS_RESOLUTION_UM,
) -> float:
    """Horizontal distance from a point to the edge of a region.

    Measured in the horizontal plane (AP by ML) through the point, which is the
    orientation of the imaging plane.

    Args:
        region: Region mask, for example RSPd.
        point_vox: Point in voxels (AP, DV, ML).
        voxel_um: Voxel size.

    Returns:
        Distance in um to the nearest voxel outside the region; negative (the
        distance to the region) if the point is outside it. ``-inf`` if the plane
        does not cross the region.
    """
    ap, dv, ml = (int(round(p)) for p in point_vox)
    plane = region[:, dv, :]
    if not plane.any():
        return float("-inf")
    if plane[ap, ml]:
        return float(ndimage.distance_transform_edt(plane)[ap, ml]) * voxel_um
    return -float(ndimage.distance_transform_edt(~plane)[ap, ml]) * voxel_um


def fov_inside_fraction(
    site: BoolArray,
    region: BoolArray,
    fov_um: float,
    voxel_um: float = ATLAS_RESOLUTION_UM,
) -> float:
    """How much of a site a field of view can be placed in without leaving a region.

    The position of the imaging field within the site is not recorded. This
    gives the share of possible positions - voxels of the site, taken as the
    centre of a square horizontal field - at which the whole field is inside the
    region.

    Args:
        site: Injection site mask.
        region: Target region mask, for example RSPd.
        fov_um: Side of the field of view.
        voxel_um: Voxel size.

    Returns:
        Fraction between 0 and 1. NaN if the site is empty.
    """
    if not site.any():
        return float("nan")
    half = int(np.ceil((fov_um / voxel_um - 1.0) / 2.0))
    footprint = np.ones((2 * half + 1, 1, 2 * half + 1), dtype=bool)
    allowed = ndimage.binary_erosion(region, structure=footprint)
    return float(allowed[site].mean())
