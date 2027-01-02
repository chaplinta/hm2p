"""Tables and figures of the injection sites in Allen CCFv3 atlas space.

For every animal in ``metadata/imaging/animals.csv`` with a registered serial-2P volume,
the script reads the volume in atlas space (``downsampled_standard.tiff``) and the
painted injection site, and writes:

* ``injection_sites.csv`` - painted site, measured expression, registration checks
  and position of the imaging field, one row per animal;
* ``dorsal_map`` - outlines of the expression on the dorsal surface;
* ``dorsal_views`` - the green image of both hemispheres from above;
* ``coronal_sites`` - the green image at each site with atlas borders;
* ``site_summary`` - position and size by cell type;
* ``registration_<animal>`` - sections of the volume with atlas borders.

Figures are written as PNG and PDF. Input files are only read. The input folder is
in Dropbox, so files that are online-only are downloaded when read (about 150 MB
per volume, two volumes per animal).

Usage::

    PYTHONPATH=src python scripts/anatomy/make_injection_report.py \
        --brains-reg "<...>/hm2p/brains-reg" --out results/anatomy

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

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from scipy import ndimage, stats

from hm2p.anatomy import injection as inj
from hm2p.anatomy import site_qc as sq
from hm2p.anatomy.location import write_site_files
from hm2p.constants import CELLTYPE_HEX, CELLTYPE_LABEL

#: Side of the two-photon field, from ``x.fov`` and ``y.fov`` in the SciScan
#: ``.ini`` files (112 x 113 um).
FOV_UM = 112.0

DEFAULT_ATLAS = Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"
REPO = Path(__file__).resolve().parents[2]

VOX_MM = inj.ATLAS_RESOLUTION_UM / 1000.0
INK, MUTED, BORDER = "#1f1f1f", "#6b6b6b", "#b8b8b8"
TARGET_COLOUR, PAINTED_COLOUR, SITE_COLOUR = "#2a9d5c", "#f2c14e", "#ffffff"
RSP_PARTS = ("RSPd", "RSPagl", "RSPv")


@dataclass
class Regions:
    """Atlas masks used throughout."""

    brain: np.ndarray
    cortex: np.ndarray
    rsp: np.ndarray
    rspd: np.ndarray

    @classmethod
    def from_atlas(cls, atlas: sq.Atlas) -> Regions:
        """Build the masks once."""
        return cls(
            brain=atlas.annotation > 0,
            cortex=atlas.mask("Isocortex"),
            rsp=atlas.mask("RSP"),
            rspd=atlas.mask("RSPd"),
        )


def seed_from_image(volume: np.ndarray, rsp: np.ndarray, side: str) -> tuple[float, float, float]:
    """Brightest point of the smoothed image in RSP on one side.

    Used for a registered brain without a painted site.

    Args:
        volume: Green volume in atlas space.
        rsp: RSP mask.
        side: ``"L"`` or ``"R"``.

    Returns:
        Voxel position (AP, DV, ML).
    """
    mid = (volume.shape[2] - 1) / 2.0
    ml = np.arange(volume.shape[2])
    allowed = rsp & (ml > mid if side == "L" else ml < mid)[None, None, :]
    smooth = ndimage.gaussian_filter(volume.astype(np.float32), 2.0)
    ap, dv, ml_max = np.unravel_index(
        int(np.where(allowed, smooth, -np.inf).argmax()), volume.shape
    )
    return float(ap), float(dv), float(ml_max)


def window(centre: float, half_um: float, size: int) -> slice:
    """Voxel range of a window around a centre, clipped to the axis."""
    half = half_um / inj.ATLAS_RESOLUTION_UM
    return slice(max(0, int(round(centre - half))), min(size, int(round(centre + half)) + 1))


def measure_site(
    volume: np.ndarray, seed: tuple[float, float, float], regions: Regions
) -> tuple[dict, np.ndarray]:
    """Outline and describe the expression nearest to one position.

    Args:
        volume: Green volume in atlas space.
        seed: Voxel position at which to look for expression.
        regions: Masks from the atlas.

    Returns:
        ``(values, expression mask)``. ``distinct`` is ``False`` if the outline is
        not a closed spot in RSP; its position and size then have no meaning.
    """
    shape = volume.shape
    ap_win = window(seed[0], 2000.0, shape[0])
    crop = (ap_win, slice(0, shape[1]), slice(0, shape[2]))
    local_seed = (seed[0] - ap_win.start, seed[1], seed[2])
    expr = sq.measure_expression(volume[crop], regions.cortex[crop], local_seed)
    site = np.zeros(shape, dtype=bool)
    site[crop] = expr.mask

    out: dict = dict(sq.describe_region(site))
    labelled = site & regions.brain
    n_site = int(site.sum())
    n_lab = max(int(labelled.sum()), 1)
    out["distinct"] = sq.is_distinct_spot(site, regions.rsp)
    out["frac_in_brain"] = labelled.sum() / n_site if n_site else np.nan
    for name, mask in (("rspd", regions.rspd), ("rsp", regions.rsp)):
        out[f"frac_{name}"] = (site & mask).sum() / n_lab if n_site else np.nan
    out["other_side_ratio"] = expr.other_side_ratio
    out["saturated_fraction"] = expr.saturated_fraction
    out["peak_over_background"] = expr.peak / expr.background if expr.background else np.nan
    return out, site


def measure_brain(
    volume: np.ndarray,
    painted: np.ndarray | None,
    seed: tuple[float, float, float],
    atlas: sq.Atlas,
    regions: Regions,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Measure expression, registration quality and field margins for one brain.

    Args:
        volume: Green volume in atlas space.
        painted: Painted site mask, or ``None``.
        seed: Voxel position at which to look for expression.
        atlas: The atlas.
        regions: Masks from the atlas.

    Returns:
        ``(values, expression mask, expression mask of the other hemisphere)``.
        The last one is empty unless the other side has a distinct spot.
    """
    shape = volume.shape
    values, site = measure_site(volume, seed, regions)
    out: dict = {f"expr_{k}": v for k, v in values.items()}

    # a second injection, looked for at the brightest point of RSP on the other side
    other_side = "R" if seed[2] > (shape[2] - 1) / 2.0 else "L"
    other_seed = seed_from_image(volume, regions.rsp, other_side)
    other, other_site = measure_site(volume, other_seed, regions)
    keys = ["distinct", "center_ap_mm", "center_dv_mm", "center_ml_mm", "equiv_diameter_um"]
    out |= {f"other_{k}": other.get(k) for k in [*keys, "frac_rspd", "peak_over_background"]}
    if not other["distinct"]:
        other_site[:] = False

    # imaging field
    if site.any():
        centre = tuple(np.argwhere(site).mean(axis=0))
        out["margin_rspd_um"] = sq.margin_um(regions.rspd, centre)
        out["margin_rsp_um"] = sq.margin_um(regions.rsp, centre)
        out["fov_in_rspd"] = sq.fov_inside_fraction(site, regions.rspd, FOV_UM)
        out["fov_in_rsp"] = sq.fov_inside_fraction(site, regions.rsp, FOV_UM)

    # registration
    tissue = sq.tissue_mask(volume)
    ap_near = window(seed[0], 1000.0, shape[0])
    ml_near = window(seed[2], 750.0, shape[2])
    # keep each block on its own side, so that the other side does not include the site
    half = shape[2] // 2
    if seed[2] < half:
        ml_near = slice(ml_near.start, min(ml_near.stop, half))
    else:
        ml_near = slice(max(ml_near.start, shape[2] - half), ml_near.stop)
    ml_other = slice(shape[2] - ml_near.stop, shape[2] - ml_near.start)
    dv_near = slice(0, min(shape[1], int(2000.0 / inj.ATLAS_RESOLUTION_UM)))
    out["reg_dice"] = sq.dice(tissue, regions.brain)
    for name, ml in (("site", ml_near), ("other", ml_other)):
        block = (ap_near, dv_near, ml)
        out[f"reg_similarity_{name}"] = sq.image_similarity(
            volume[block], atlas.reference[block], regions.brain[block]
        )
        out[f"reg_surface_{name}_um"] = sq.surface_offset_um(tissue, regions.brain, ap_near, ml)[0]
    out["reg_midline_um"] = sq.midline_offset_um(
        volume, ap_near, slice(0, int(shape[1] * 0.75)), max_shift_vox=min(12, shape[2] // 4)
    )
    out["painted_repeats"] = (
        sq.repeated_section_fraction(painted) if painted is not None else np.nan
    )
    out["painted_offset_um"] = np.nan
    if painted is not None and values["distinct"]:
        apart = np.argwhere(painted).mean(axis=0) - np.argwhere(site).mean(axis=0)
        out["painted_offset_um"] = float(np.linalg.norm(apart) * inj.ATLAS_RESOLUTION_UM)
    out["painted_overlap"] = sq.dice(painted, site) if painted is not None else np.nan
    return out, site, other_site


def surface_labels(annotation: np.ndarray) -> np.ndarray:
    """Atlas label at the dorsal surface of each (AP, ML) column; 0 outside."""
    labelled = annotation > 0
    top = np.expand_dims(labelled.argmax(axis=1), 1)
    return np.take_along_axis(annotation, top, axis=1)[:, 0, :]


def borders(section: np.ndarray) -> np.ndarray:
    """Voxels of a label section that differ from the next one down or right."""
    edge = np.zeros(section.shape, dtype=bool)
    edge[:-1] |= section[:-1] != section[1:]
    edge[:, :-1] |= section[:, :-1] != section[:, 1:]
    return edge


def area_section(section: np.ndarray, structures: pd.DataFrame) -> np.ndarray:
    """Merge cortical layers: replace each layer's label by that of its area.

    A structure is a layer if its acronym is its parent's acronym followed by a
    layer number.
    """
    by_id = structures.set_index("id")["acronym"].to_dict()
    out = section.copy()
    for label in np.unique(section):
        row = structures[structures["id"] == label]
        if row.empty or pd.isna(row["parent_structure_id"].iloc[0]):
            continue
        parent = int(row["parent_structure_id"].iloc[0])
        name, parent_name = str(by_id[label]), str(by_id.get(parent, ""))
        if parent_name and name.startswith(parent_name) and name[len(parent_name) :][:1].isdigit():
            out[section == label] = parent
    return out


def group_comparison(table: pd.DataFrame, column: str) -> dict:
    """Median and range by cell type with a two-sided Mann-Whitney U test."""
    values = {
        ct: table.loc[table["celltype"] == ct, column].astype(float).dropna()
        for ct in ("penk", "nonpenk")
    }
    out: dict = {"measure": column}
    for ct, v in values.items():
        out[f"n_{ct}"] = len(v)
        out[f"median_{ct}"] = v.median()
        out[f"min_{ct}"], out[f"max_{ct}"] = v.min(), v.max()
    enough = all(len(v) >= 2 for v in values.values())
    out["p_mannwhitney"] = (
        float(stats.mannwhitneyu(values["penk"], values["nonpenk"]).pvalue) if enough else np.nan
    )
    return out


# -- figures ------------------------------------------------------------------


def _clean(ax: Axes) -> None:
    """Recessive axes."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def save(fig: Figure, out: Path, name: str) -> None:
    """Write a figure as PNG and PDF."""
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _right_half(plane: np.ndarray, side: str) -> np.ndarray:
    """Plane with the ML axis last, turned so that the site is on the right half."""
    return plane[..., ::-1] if side == "R" else plane


def _spread(values: list[float], gap: float) -> list[float]:
    """Move sorted label positions apart until neighbours are at least *gap* apart."""
    out: list[float] = []
    for v in values:
        out.append(max(v, out[-1] + gap) if out else v)
    shift = (sum(out) - sum(values)) / len(values) if values else 0.0
    return [v - shift for v in out]


def _draw_rsp(ax: Axes, top: np.ndarray, atlas: sq.Atlas, x: np.ndarray, y: np.ndarray) -> None:
    """Fill and outline the RSP areas on the dorsal surface, with their names."""
    for part in RSP_PARTS:
        area = np.isin(top, atlas.ids_under(part))
        if not area.any():
            continue
        fill = 0.22 if part == "RSPd" else 0.07
        ax.contourf(x, y, area, levels=[0.5, 1.5], colors=[TARGET_COLOUR], alpha=fill)
        ax.contour(x, y, area, levels=[0.5], colors=[TARGET_COLOUR], linewidths=0.8)
        rows, cols = np.nonzero(area & (x > 0)[None, :])
        if len(rows):
            i = int(np.argmin(np.abs(rows - np.percentile(rows, 88))))
            at = x[int(np.median(cols[rows == rows[i]]))]
            ax.text(at, y[rows[i]], part, color=MUTED, fontsize=7, ha="center", va="center")


def plot_dorsal_map(table: pd.DataFrame, panels: dict[str, dict], atlas: sq.Atlas) -> Figure:
    """Outline of each site on the dorsal surface, one panel per cell type.

    A site without a distinct spot is shown by the painted centre only (open
    marker). The second site of an animal injected on both sides is dashed.
    """
    top = surface_labels(atlas.annotation)
    n_ap, n_ml = top.shape
    x = (np.arange(n_ml) - (n_ml - 1) / 2.0) * VOX_MM  # mm from the midline
    y = np.arange(n_ap) * VOX_MM
    fig, axes = plt.subplots(1, 2, figsize=(9, 7), sharex=True, sharey=True, layout="constrained")
    for ax, ct in zip(axes, ("penk", "nonpenk"), strict=True):
        _draw_rsp(ax, top, atlas, x, y)
        colour = CELLTYPE_HEX[ct]
        members = table[(table["celltype"] == ct) & table["animal_id"].isin(panels)]
        points: list[tuple[float, float, str]] = []
        for _, row in members.iterrows():
            name, side = row["animal_id"], row["side"]
            sites = [("shadow", side, "expr", "solid", bool(row["expr_distinct"]))]
            other = "L" if side == "R" else "R"
            sites.append(("other_shadow", other, "other", "dashed", bool(row["other_distinct"])))
            for key, on, prefix, style, distinct in sites:
                if distinct:
                    shadow = ndimage.binary_fill_holes(_right_half(panels[name][key], on))
                    smooth = ndimage.gaussian_filter(shadow.astype(float), 0.7)
                    ax.contour(
                        x,
                        y,
                        smooth,
                        levels=[0.5],
                        colors=[colour],
                        linewidths=1.3,
                        linestyles=style,
                    )
                    ap, ml = row[f"{prefix}_center_ap_mm"], row[f"{prefix}_center_ml_mm"]
                elif prefix == "expr" and np.isfinite(row["center_ap_mm"]):
                    ap, ml = row["center_ap_mm"], row["center_ml_mm"]
                else:
                    continue
                cx = abs(ml - inj.MIDLINE_ML_MM)
                face = colour if distinct else "white"
                ax.plot(cx, ap, "o", mfc=face, mec="white" if distinct else colour, ms=6, mew=1.2)
                points.append((ap, cx, f"{name} {on}" if row["other_distinct"] else name))
        points.sort()
        for (ap, cx, name), at in zip(points, _spread([p[0] for p in points], 0.13), strict=True):
            ax.plot([cx, 1.5, 1.58], [ap, at, at], color=MUTED, lw=0.5, zorder=1.5)
            ax.text(1.61, at, name, fontsize=7, color=INK, va="center")
        ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (6, 4)))
        ax.add_patch(Rectangle((1.6, 6.15), FOV_UM / 1000, FOV_UM / 1000, fc=INK, ec="none"))
        ax.text(1.77, 6.15 + FOV_UM / 2000, "2P field", fontsize=7, va="center", color=INK)
        shown = len({name.split()[0] for _, _, name in points})
        ax.set_title(f"{CELLTYPE_LABEL[ct]}  ({shown} animals)", fontsize=10, color=INK)
        ax.set_xlabel("Distance from midline (mm)")
        ax.set_aspect("equal")
        _clean(ax)
    axes[0].set_xlim(-0.3, 2.3)
    axes[0].set_ylim(9.6, 6.0)  # anterior at the top
    axes[0].set_ylabel("Atlas AP position (mm; anterior at top)")
    fig.suptitle(
        "Expression outlines on the dorsal surface, all sites drawn on one side\n"
        "dashed: second site of an animal injected on both sides; open marker: painted "
        "centre, no distinct expression\n",
        fontsize=9,
        color=INK,
    )
    return fig


def _ordered(table: pd.DataFrame, panels: dict[str, dict]) -> pd.DataFrame:
    """Animals that have a panel, by cell type and then from anterior to posterior."""
    return table[table["animal_id"].isin(panels)].sort_values(
        ["celltype", "expr_center_ap_mm"], ascending=[False, True]
    )


def plot_dorsal_views(
    table: pd.DataFrame, panels: dict[str, dict], atlas: sq.Atlas, ncols: int = 4
) -> Figure:
    """The green image seen from above, both hemispheres, one panel per animal."""
    order = _ordered(table, panels)
    top = surface_labels(atlas.annotation)
    rspd = np.isin(top, atlas.ids_under("RSPd")).astype(float)
    n_ap, n_ml = top.shape
    x, y = (np.arange(n_ml) - (n_ml - 1) / 2.0) * VOX_MM, np.arange(n_ap) * VOX_MM
    nrows = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(2.6 * ncols, 2.95 * nrows), squeeze=False, layout="constrained"
    )
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, row) in zip(axes.ravel(), order.iterrows(), strict=False):
        p = panels[row["animal_id"]]
        image = p["dorsal"]
        shown = image[np.ix_((y > 6.0) & (y < 9.6), np.abs(x) < 1.7)]
        shown = shown[shown > 0]
        lo, hi = np.percentile(shown, [5, 99.8]) if shown.size else (0.0, 1.0)
        extent = (x[0], x[-1], y[-1], y[0])
        ax.imshow(image, cmap="gray", vmin=lo, vmax=hi, extent=extent, interpolation="nearest")
        ax.contour(x, y, rspd, levels=[0.5], colors=[TARGET_COLOUR], linewidths=0.8)
        for key, distinct in (("shadow", "expr_distinct"), ("other_shadow", "other_distinct")):
            if bool(row[distinct]) and p[key].any():
                ax.contour(
                    x, y, p[key].astype(float), levels=[0.5], colors=[SITE_COLOUR], linewidths=1
                )
        if np.isfinite(row["center_ap_mm"]):
            at = row["center_ml_mm"] - inj.MIDLINE_ML_MM
            ax.plot(at, row["center_ap_mm"], "+", color=PAINTED_COLOUR, ms=7, mew=1.4)
        ax.add_patch(Rectangle((-1.6, 9.35), FOV_UM / 1000, FOV_UM / 1000, fc="white", ec="none"))
        ax.set_xlim(-1.7, 1.7)
        ax.set_ylim(9.6, 6.0)
        label = CELLTYPE_LABEL.get(row["celltype"], "")
        sheet = row["hemisphere_sheet"]
        ax.set_title(f"{row['animal_id']}  {label}\nsheet: {sheet}", fontsize=8, color=INK)
    fig.suptitle(
        "Green image from above, 50 to 1000 µm below the surface (animal's right is on the left)\n"
        "green: RSPd; white outline: expression above 30 % of its peak; yellow cross: centre "
        "of the painted site; white square: size of the 2P field (112 µm)",
        fontsize=9,
        color=INK,
    )
    return fig


def _contour(ax: Axes, mask: np.ndarray, extent: tuple, colour: str, **kw: object) -> None:
    """Outline of a mask, if it has one."""
    if mask.any() and not mask.all():
        ax.contour(
            mask.astype(float), levels=[0.5], colors=[colour], extent=extent, origin="upper", **kw
        )


def plot_coronal_sites(
    table: pd.DataFrame,
    sections: dict[str, dict],
    ncols: int = 4,
) -> Figure:
    """The green image at the centre of each site, with atlas and site outlines."""
    order = _ordered(table, sections)
    nrows = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.1 * ncols, 2.2 * nrows), squeeze=False, layout="constrained"
    )
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, row) in zip(axes.ravel(), order.iterrows(), strict=False):
        s = sections[row["animal_id"]]
        ext = s["extent"]
        ax.imshow(
            s["image"],
            cmap="gray",
            vmin=s["vmin"],
            vmax=s["vmax"],
            extent=ext,
            origin="upper",
            interpolation="nearest",
        )
        ax.imshow(
            np.ma.masked_equal(s["borders"], 0),
            cmap="gray",
            vmin=0,
            vmax=1.6,
            alpha=0.45,
            extent=ext,
            origin="upper",
            interpolation="nearest",
        )
        _contour(ax, s["rspd"], ext, TARGET_COLOUR, linewidths=1.3)
        _contour(ax, s["painted"], ext, PAINTED_COLOUR, linewidths=1.2, linestyles="dashed")
        if bool(row["expr_distinct"]):
            _contour(ax, s["site"], ext, SITE_COLOUR, linewidths=1.3)
        ax.add_patch(
            Rectangle(
                (ext[0] + 0.08, ext[2] - 0.08 - FOV_UM / 1000),
                FOV_UM / 1000,
                FOV_UM / 1000,
                fc="white",
                ec="none",
            )
        )
        ax.set_title(
            f"{row['animal_id']}  {CELLTYPE_LABEL.get(row['celltype'], '')}\n"
            + (
                f"AP {row['expr_center_ap_mm']:.2f} mm, {row['side']}"
                if bool(row["expr_distinct"])
                else (
                    f"AP {row['center_ap_mm']:.2f} mm, {row['side']}, no distinct spot"
                    if np.isfinite(row["center_ap_mm"])
                    else "not painted, no distinct spot"
                )
            ),
            fontsize=8,
            color=INK,
        )
    fig.suptitle(
        "Coronal sections at the injection sites (animal's right is on the left)\n"
        "green: RSPd; white: expression above 30 % of its peak; yellow dashed: painted site; "
        "white square: size of the 2P field (112 µm)",
        fontsize=9,
        color=INK,
    )
    return fig


def coronal_section(
    volume: np.ndarray,
    site: np.ndarray,
    painted: np.ndarray | None,
    atlas: sq.Atlas,
    regions: Regions,
    seed: tuple[float, float, float],
    distinct: bool = True,
) -> dict:
    """Data of the coronal panel through the centre of one site.

    The section is at the centre of the expression, or at the seed if the
    expression is not *distinct*.
    """
    centre = np.argwhere(site).mean(axis=0) if distinct else np.asarray(seed)
    ap = int(round(centre[0]))
    half_ml = int(1500 / inj.ATLAS_RESOLUTION_UM)
    mid = volume.shape[2] / 2.0
    ml = slice(max(0, int(mid - half_ml)), min(volume.shape[2], int(mid + half_ml)))
    dv = slice(0, min(volume.shape[1], int(1700 / inj.ATLAS_RESOLUTION_UM)))
    image = volume[ap, dv, ml].astype(float)
    tissue = image[regions.brain[ap, dv, ml]]
    return {
        "image": image,
        "vmin": float(np.percentile(tissue, 1)) if tissue.size else float(image.min()),
        "vmax": float(np.percentile(tissue, 99.7)) if tissue.size else float(image.max()),
        "borders": borders(area_section(atlas.annotation[ap, dv, ml], atlas.structures)),
        "rspd": regions.rspd[ap, dv, ml],
        "site": site[ap, dv, ml],
        "painted": (
            painted[ap, dv, ml] if painted is not None else np.zeros_like(site[ap, dv, ml])
        ),
        "extent": ((ml.start - mid) * VOX_MM, (ml.stop - mid) * VOX_MM, dv.stop * VOX_MM, 0.0),
    }


def plot_registration(
    animal_id: str,
    volume: np.ndarray,
    atlas: sq.Atlas,
    centre: tuple[float, float, float],
    values: dict,
) -> Figure:
    """Coronal, horizontal and sagittal sections of the sample and the atlas."""
    ap, dv, ml = (int(round(c)) for c in centre)
    views = [
        ("Coronal", (ap, slice(None), slice(None)), False),
        ("Horizontal", (slice(None), dv, slice(None)), False),
        ("Sagittal", (slice(None), slice(None), ml), True),
    ]
    ratios = [volume.shape[2] / volume.shape[1], volume.shape[2] / volume.shape[0]]
    ratios.append(volume.shape[0] / volume.shape[1])
    fig, axes = plt.subplots(
        2, 3, figsize=(13, 7.6), layout="constrained", gridspec_kw={"width_ratios": ratios}
    )
    top = np.percentile(volume[atlas.annotation > 0], 98)
    ref_top = np.percentile(atlas.reference[atlas.annotation > 0], 99.5)
    for col, (name, index, turn) in enumerate(views):
        edge = borders(area_section(atlas.annotation[index], atlas.structures))
        for r, (img, vmax) in enumerate(((volume[index], top), (atlas.reference[index], ref_top))):
            shown, lines = (img.T, edge.T) if turn else (img, edge)
            ax = axes[r, col]
            ax.imshow(shown, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            ax.imshow(
                np.ma.masked_equal(lines, 0), cmap="autumn", alpha=0.55, interpolation="nearest"
            )
            ax.set_title(f"{name}, {'sample' if r == 0 else 'atlas'}", fontsize=9, color=INK)
            ax.axis("off")
    fig.suptitle(
        f"{animal_id}: registered volume with atlas borders, at the injection site\n"
        f"brain overlap (Dice) {values['reg_dice']:.3f}; surface offset "
        f"{values['reg_surface_other_um']:.0f} µm; midline offset {values['reg_midline_um']:.0f} "
        f"µm; similarity {values['reg_similarity_other']:.2f} (side without the site)",
        fontsize=10,
        color=INK,
    )
    return fig


def plot_summary(table: pd.DataFrame) -> Figure:
    """Position and size of the expression by cell type."""
    panels = [
        ("expr_center_ap_mm", "Atlas AP position (mm)"),
        ("expr_ml_from_midline_mm", "Distance from midline (mm)"),
        ("expr_equiv_diameter_um", "Equivalent diameter (µm)"),
        ("expr_extent_dv_um", "Extent in depth (µm)"),
        ("margin_rspd_um", "Centre to edge of RSPd (µm)"),
    ]
    fig, axes = plt.subplots(
        1, len(panels), figsize=(2.6 * len(panels), 3.4), layout="constrained"
    )
    rng = np.random.default_rng(0)  # horizontal jitter of the markers only
    for ax, (column, label) in zip(axes, panels, strict=True):
        for i, ct in enumerate(("penk", "nonpenk")):
            v = table.loc[table["celltype"] == ct, column].astype(float)
            v = v[np.isfinite(v)].to_numpy()
            ax.plot(
                i + rng.uniform(-0.12, 0.12, len(v)),
                v,
                "o",
                color=CELLTYPE_HEX[ct],
                ms=6,
                mec="white",
                mew=1,
            )
            if len(v):
                ax.hlines(np.median(v), i - 0.25, i + 0.25, color=INK, lw=2)
        p = group_comparison(table, column)["p_mannwhitney"]
        ax.set_title(f"p = {p:.2f}" if np.isfinite(p) else "", fontsize=8, color=MUTED)
        if column == "margin_rspd_um":
            ax.axhline(FOV_UM / 2, color=MUTED, lw=1.5, ls=(0, (6, 4)))
            ax.text(
                -0.45,
                FOV_UM / 2,
                f"half of the 2P field, {FOV_UM / 2:.0f} µm",
                fontsize=6.5,
                color=MUTED,
                ha="left",
                va="bottom",
            )
        ax.set_xticks([0, 1], [CELLTYPE_LABEL["penk"], CELLTYPE_LABEL["nonpenk"]])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel(label)
        _clean(ax)
    fig.suptitle(
        "Injection sites by cell type (one marker per animal; line: median; "
        "Mann-Whitney U, not corrected)",
        fontsize=9,
        color=INK,
    )
    return fig


# -- run ----------------------------------------------------------------------


def process_animal(row: dict, brains_reg: Path, atlas_dir: Path, out: Path) -> dict:
    """Measure one brain, write its registration figure and cache its panels.

    Args:
        row: The animal's row of :func:`hm2p.anatomy.injection.build_site_table`.
        brains_reg: Folder that holds one brainreg output folder per brain.
        atlas_dir: Folder of the BrainGlobe atlas.
        out: Output folder.

    Returns:
        The measured values, with ``animal_id``, ``seed`` and ``side``.
    """
    animal_id = row["animal_id"]
    atlas = sq.load_atlas(atlas_dir)
    regions = Regions.from_atlas(atlas)
    brain_dir = brains_reg / row["brain_dir"]
    volume = tifffile.imread(brain_dir / "downsampled_standard.tiff")
    if volume.shape != atlas.annotation.shape:
        raise ValueError(f"{animal_id}: volume {volume.shape} is not in atlas space")
    painted = None
    if row["n_regions"]:
        painted = tifffile.imread(inj._regions_dir(brain_dir) / f"{row['region']}.tiff") > 0
        seed = tuple(np.argwhere(painted).mean(axis=0))
    else:
        side = row["hemisphere_sheet"] if row["hemisphere_sheet"] in ("L", "R") else "R"
        seed = seed_from_image(volume, regions.rsp, side)

    values, site, other_site = measure_brain(volume, painted, seed, atlas, regions)
    values["animal_id"] = animal_id
    values["seed"] = "painted" if painted is not None else "brightest RSP voxel"
    values["side"] = inj.hemisphere_from_ml(seed[2] * VOX_MM)
    panel = coronal_section(
        volume, site, painted, atlas, regions, seed, bool(values["expr_distinct"])
    )
    (out / "panels").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "panels" / f"{animal_id}.npz",
        shadow=site.any(axis=1),
        other_shadow=other_site.any(axis=1),
        dorsal=sq.dorsal_view(volume, regions.cortex),
        **panel,
    )
    save(
        plot_registration(animal_id, volume, atlas, seed, values), out, f"registration_{animal_id}"
    )
    return values


def measure_animals(
    rows: list[dict],
    brains_reg: Path,
    atlas_dir: Path,
    out: Path,
    jobs: int = 1,
    resume: bool = False,
) -> tuple[list[dict], dict[str, str]]:
    """Run :func:`process_animal` on every row and save each result as it finishes.

    A volume that cannot be read (for example a cloud file whose download was
    cancelled) is reported and does not stop the others.

    Args:
        rows: Rows of the site table, one per brain.
        brains_reg: Folder that holds one brainreg output folder per brain.
        atlas_dir: Folder of the BrainGlobe atlas.
        out: Output folder; results are saved in ``values/<animal>.json``.
        jobs: Number of brains processed at once.
        resume: Use the saved result of an animal instead of measuring it again.

    Returns:
        The measured values, and the error message of each animal that failed.
    """
    (out / "values").mkdir(parents=True, exist_ok=True)
    measured, failed, todo = [], {}, []
    for row in rows:
        saved = out / "values" / f"{row['animal_id']}.json"
        if resume and saved.exists():
            measured.append(json.loads(saved.read_text()))
        else:
            todo.append(row)

    def finish(animal_id: str, get: Callable[[], dict]) -> None:
        try:
            values = {k: getattr(v, "item", lambda v=v: v)() for k, v in get().items()}
        except OSError as error:
            failed[animal_id] = str(error)
            print(f"{animal_id}: not read ({error})", flush=True)
            return
        (out / "values" / f"{animal_id}.json").write_text(json.dumps(values))
        measured.append(values)
        print(f"{animal_id}: done", flush=True)

    if jobs > 1 and len(todo) > 1:
        with ProcessPoolExecutor(jobs) as pool:
            futures = {
                pool.submit(process_animal, r, brains_reg, atlas_dir, out): r["animal_id"]
                for r in todo
            }
            for future in as_completed(futures):
                finish(futures[future], future.result)
    else:
        for row in todo:
            finish(row["animal_id"], partial(process_animal, row, brains_reg, atlas_dir, out))
    return measured, failed


def load_panels(out: Path, animal_ids: list[str]) -> dict[str, dict]:
    """Read the cached panels written by :func:`process_animal`."""
    panels = {}
    for animal_id in animal_ids:
        path = out / "panels" / f"{animal_id}.npz"
        if path.exists():
            with np.load(path) as data:
                panels[animal_id] = {k: data[k] for k in data.files}
    return panels


def write_figures(table: pd.DataFrame, out: Path, atlas: sq.Atlas) -> None:
    """Write the group figures and comparison from the table and cached panels."""
    panels = load_panels(out, list(table["animal_id"]))
    if not panels:
        return
    columns = ["expr_center_ap_mm", "expr_ml_from_midline_mm", "expr_equiv_diameter_um"]
    columns += ["expr_extent_dv_um", "margin_rspd_um", "fov_in_rspd"]
    # an outline that is not a distinct spot has no position or size to compare
    distinct = table[table["expr_distinct"].eq(True)]
    pd.DataFrame([group_comparison(distinct, c) for c in columns]).to_csv(
        out / "group_comparison.csv", index=False
    )
    save(plot_dorsal_map(table, panels, atlas), out, "dorsal_map")
    save(plot_dorsal_views(table, panels, atlas), out, "dorsal_views")
    save(plot_coronal_sites(table, panels), out, "coronal_sites")
    save(plot_summary(distinct), out, "site_summary")


def run(
    brains_reg: Path,
    animals_csv: Path,
    atlas_dir: Path,
    out: Path,
    only: list[str] | None = None,
    jobs: int = 1,
    resume: bool = False,
) -> pd.DataFrame:
    """Measure every animal and write the table and figures.

    Args:
        brains_reg: Folder that holds one brainreg output folder per brain.
        animals_csv: The animal sheet.
        atlas_dir: Folder of the BrainGlobe atlas.
        out: Output folder; created if needed.
        only: Animal IDs to include; all if ``None``.
        jobs: Number of brains processed at once (about 4 GB of memory each).
        resume: Use the results already saved in ``out``.

    Returns:
        The table that is written to ``injection_sites.csv``.
    """
    out.mkdir(parents=True, exist_ok=True)
    animals = pd.read_csv(animals_csv)
    if only:
        animals = animals[animals["animal_id"].astype(str).isin(only)]
    table = inj.build_site_table(brains_reg, animals)
    todo = [row.to_dict() for _, row in table.iterrows() if row["brain_dir"]]
    measured, failed = measure_animals(todo, brains_reg, atlas_dir, out, jobs, resume)
    if measured:
        table = table.merge(pd.DataFrame(measured), on="animal_id", how="left")
        table["expr_ml_from_midline_mm"] = (table["expr_center_ml_mm"] - inj.MIDLINE_ML_MM).abs()
    table.to_csv(out / "injection_sites.csv", index=False)
    write_figures(table, out, sq.load_atlas(atlas_dir))
    if failed:
        print(f"Not measured: {', '.join(sorted(failed))}. Run again with --resume.")
    return table


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--brains-reg", type=Path, help="not needed with the two options below")
    parser.add_argument("--animals", type=Path, default=REPO / "metadata" / "imaging" / "animals.csv")
    parser.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "anatomy")
    parser.add_argument("--only", nargs="*", help="animal IDs")
    parser.add_argument("--jobs", type=int, default=3, help="brains processed at once")
    parser.add_argument(
        "--resume", action="store_true", help="keep results already saved in --out"
    )
    parser.add_argument(
        "--figures-only", action="store_true", help="redraw the group figures from --out"
    )
    parser.add_argument(
        "--save-sites",
        type=Path,
        metavar="FOLDER",
        help="write injection_ap.csv and injection_sites.csv to FOLDER from the table in --out",
    )
    args = parser.parse_args(argv)
    if args.figures_only or args.save_sites:
        table = pd.read_csv(args.out / "injection_sites.csv", dtype={"animal_id": str})
        if args.figures_only:
            write_figures(table, args.out, sq.load_atlas(args.atlas))
        if args.save_sites:
            write_site_files(table, args.save_sites)
        return
    if args.brains_reg is None:
        parser.error("--brains-reg is required")
    run(args.brains_reg, args.animals, args.atlas, args.out, args.only, args.jobs, args.resume)


if __name__ == "__main__":
    main()
