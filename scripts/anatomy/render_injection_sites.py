"""Three-dimensional figures of the injection sites inside the Allen CCFv3 brain.

Draws every site at its atlas position, on the side it was painted on, coloured by
cell type, with the dorsal part of the retrosplenial cortex (RSPd) highlighted. Two
shapes of each site can be drawn:

* ``expression`` - the measured outline of the expression around the painted site
  (see ``docs/injection-sites.md``). Its size can be compared between animals. An
  animal whose expression is not a closed spot is left out;
* ``painted`` - the region painted by hand. It marks the position; how much of the
  site was painted differs between animals, so its size is not a measure of the
  injection.

For each shape the script writes ``sites_3d_brain`` (whole brain), ``sites_3d_type``
(close view by cell type) and ``sites_3d_each`` (one panel per animal) as PNG and PDF.

Needs brainrender, which is not a dependency of the pipeline::

    PYTHONPATH=src python scripts/anatomy/render_injection_sites.py \
        --brains-reg "<...>/hm2p/brains-reg" --out results/anatomy/3d

References
----------
Claudi et al. 2021. "Visualizing anatomically registered data with brainrender."
eLife. doi:10.7554/eLife.65751
https://github.com/brainglobe/brainrender

Wang et al. 2020. "The Allen Mouse Brain Common Coordinate Framework: A 3D
Reference Atlas." Cell. doi:10.1016/j.cell.2020.04.007
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from make_injection_report import DEFAULT_ATLAS, INK, MUTED, REPO, Regions, measure_site, save
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from hm2p.anatomy import injection as inj
from hm2p.anatomy import site_qc as sq
from hm2p.anatomy.surfaces import Shot, SiteShape, painted_surface, render_site_shapes
from hm2p.constants import CELLTYPE_HEX, CELLTYPE_LABEL

SHAPES = ("expression", "painted")
SHAPE_LABEL = {
    "expression": "measured expression (outline at 30 % of peak)",
    "painted": "painted region",
}
RSPD_COLOUR = "#2a9d5c"
MIDLINE_UM = inj.MIDLINE_ML_MM * 1000.0
ABOVE, BEHIND, FROM_RIGHT = (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)
FRONT_UP, TOP_UP = (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)
#: Centre (AP, DV, ML) and height of the close views, in micrometres.
CLOSE_CENTRE, CLOSE_UM = (7700.0, 900.0, MIDLINE_UM), 3000.0

#: Remarks printed under the panel of one animal.
REMARKS = {"1118317": "side not settled"}


def animal_shapes(row: dict, brains_reg: Path, atlas_dir: Path) -> dict[str, SiteShape]:
    """Surfaces of one painted site and of the expression around it.

    Args:
        row: The animal's row of :func:`hm2p.anatomy.injection.build_site_table`.
        brains_reg: Folder that holds one brainreg output folder per brain.
        atlas_dir: Folder of the BrainGlobe atlas.

    Returns:
        ``"painted"`` and, if the expression is a closed spot, ``"expression"``.
        Empty if no site was painted.
    """
    if not row["n_regions"]:
        return {}
    brain_dir = brains_reg / row["brain_dir"]
    painted = tifffile.imread(inj._regions_dir(brain_dir) / f"{row['region']}.tiff") > 0
    masks = {"painted": painted}
    volume = tifffile.imread(brain_dir / "downsampled_standard.tiff")
    seed = tuple(np.argwhere(painted).mean(axis=0))
    values, site = measure_site(volume, seed, Regions.from_atlas(sq.load_atlas(atlas_dir)))
    if values["distinct"]:
        masks["expression"] = site
    return {
        kind: SiteShape(row["animal_id"], row["celltype"], *painted_surface(mask))
        for kind, mask in masks.items()
    }


def build_shots(sites: list[SiteShape]) -> list[Shot]:
    """The views needed for the three figures.

    Args:
        sites: Sites that will be drawn.

    Returns:
        Whole-brain views, close views by cell type and one close view per animal.
    """
    middle = (6600.0, 3850.0, MIDLINE_UM)
    shots = [
        Shot("brain_oblique", (0.62, -0.62, -0.62), TOP_UP, (6900.0, 4500.0, MIDLINE_UM), 12000.0),
        Shot("brain_above", ABOVE, FRONT_UP, middle, 13800.0),
        Shot("brain_side", FROM_RIGHT, TOP_UP, middle, 10350.0),
        Shot("brain_behind", BEHIND, TOP_UP, middle, 8200.0),
    ]
    for celltype in CELLTYPE_HEX:
        animals = tuple(s.animal_id for s in sites if s.celltype == celltype)
        shots.append(Shot(f"above_{celltype}", ABOVE, FRONT_UP, CLOSE_CENTRE, CLOSE_UM, animals))
        shots.append(Shot(f"behind_{celltype}", BEHIND, TOP_UP, CLOSE_CENTRE, CLOSE_UM, animals))
    shots += [
        Shot(f"each_{s.animal_id}", ABOVE, FRONT_UP, CLOSE_CENTRE, CLOSE_UM, (s.animal_id,))
        for s in sites
    ]
    return shots


def crop_to(image: np.ndarray, width: float, height: float = 1.0) -> np.ndarray:
    """Cut the centre of an image to a width and height, as fractions of its height."""
    rows, cols = image.shape[:2]
    h, w = int(round(rows * height)), min(cols, int(round(rows * width)))
    top, left = (rows - h) // 2, (cols - w) // 2
    return image[top : top + h, left : left + w]


def show(
    ax: Axes,
    path: Path,
    height_um: float,
    *,
    width: float = 1.0,
    height: float = 1.0,
    bar_um: float | None = None,
) -> None:
    """Draw one render, cropped, with a scale bar at the lower left.

    Args:
        ax: Axes.
        path: PNG of the render.
        height_um: Height of the uncropped render, in micrometres.
        width: Width to keep, as a fraction of the height of the render.
        height: Height to keep, as a fraction of the height of the render.
        bar_um: Length of the scale bar; no bar if ``None``.
    """
    image = plt.imread(path)
    um_per_pixel = height_um / image.shape[0]
    image = crop_to(image, width, height)
    ax.imshow(image)
    ax.set_axis_off()
    if bar_um is not None:
        rows, cols = image.shape[:2]
        x, y, length = 0.05 * cols, 0.95 * rows, bar_um / um_per_pixel
        ax.plot([x, x + length], [y, y], color=INK, lw=2, solid_capstyle="butt")
        text = f"{bar_um / 1000:g} mm" if bar_um >= 1000 else f"{bar_um:g} µm"
        ax.text(x + length / 2, y - 0.015 * rows, text, ha="center", va="bottom", fontsize=7)


def _legend(fig: Figure, sites: list[SiteShape], missing: Sequence[str]) -> None:
    """Colour key with the number of animals, and the animals that are not drawn."""
    handles = []
    for celltype, colour in CELLTYPE_HEX.items():
        n = sum(s.celltype == celltype for s in sites)
        if n:
            handles.append(Patch(color=colour, label=f"{CELLTYPE_LABEL[celltype]} (n = {n})"))
    handles.append(Patch(color=RSPD_COLOUR, alpha=0.4, label="RSPd"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    if missing:
        text = "Not drawn: " + ", ".join(missing)
        fig.text(0.99, 0.012, text, ha="right", va="bottom", fontsize=6.5, color=MUTED)


def plot_brain(
    images: dict[str, Path],
    shots: dict[str, Shot],
    sites: list[SiteShape],
    kind: str,
    missing: Sequence[str] = (),
) -> Figure:
    """Whole brain: one oblique view and views from above, the side and behind."""
    fig = plt.figure(figsize=(9.2, 6.6))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.35, 1), hspace=0.08, wspace=0.04)
    ax = fig.add_subplot(grid[0, :])
    show(ax, images["brain_oblique"], shots["brain_oblique"].height_um, width=1.1)
    ax.set_title("From behind, above and to the right", fontsize=9, color=MUTED)
    panels = (
        ("brain_above", "From above, front at the top", 0.8, 1.0),
        ("brain_side", "From the right, front to the right", 1.33, 0.8),
        ("brain_behind", "From behind, left on the left", 1.32, 1.0),
    )
    for i, (name, title, width, height) in enumerate(panels):
        ax = fig.add_subplot(grid[1, i])
        show(ax, images[name], shots[name].height_um, width=width, height=height, bar_um=2000)
        ax.set_title(title, fontsize=8, color=MUTED)
    fig.suptitle(f"Injection sites in the Allen CCFv3 atlas: {SHAPE_LABEL[kind]}", fontsize=10)
    _legend(fig, sites, missing)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.07)
    return fig


def plot_by_type(images: dict[str, Path], sites: list, kind: str) -> Figure:
    """Close views of RSPd from above and behind, one column per cell type."""
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9), height_ratios=(1, 0.6))
    for col, celltype in enumerate(CELLTYPE_HEX):
        n = sum(s.celltype == celltype for s in sites)
        show(axes[0, col], images[f"above_{celltype}"], CLOSE_UM, width=1.2, bar_um=500)
        show(axes[1, col], images[f"behind_{celltype}"], CLOSE_UM, width=1.2, height=0.6)
        axes[0, col].set_title(f"{CELLTYPE_LABEL[celltype]} (n = {n})", fontsize=10)
    for ax, label in zip(axes[:, 0], ("From above, front at the top", "From behind"), strict=True):
        ax.text(
            -0.02, 0.5, label, rotation=90, transform=ax.transAxes, ha="right", va="center",
            fontsize=8, color=MUTED,
        )  # fmt: skip
    fig.suptitle(f"Injection sites in RSPd: {SHAPE_LABEL[kind]}", fontsize=10)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.89, bottom=0.01, hspace=0.03, wspace=0.03)
    return fig


def plot_each(
    images: dict[str, Path], sites: list[SiteShape], kind: str, missing: Sequence[str] = ()
) -> Figure:
    """One close view from above per animal, ordered by cell type and AP position."""
    order = {celltype: i for i, celltype in enumerate(CELLTYPE_HEX)}
    ranked = sorted(sites, key=lambda s: (order[s.celltype], s.vertices[:, 0].mean()))
    rows = int(np.ceil(len(ranked) / 5))
    fig, axes = plt.subplots(rows, 5, figsize=(10, 2.25 * rows + 0.6), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for i, (ax, site) in enumerate(zip(axes.flat, ranked, strict=False)):
        show(ax, images[f"each_{site.animal_id}"], CLOSE_UM, bar_um=500 if i == 0 else None)
        title = site.animal_id
        if site.animal_id in REMARKS:
            title += f" ({REMARKS[site.animal_id]})"
        ax.set_title(title, fontsize=7.5, color=CELLTYPE_HEX[site.celltype])
    fig.suptitle(
        f"Each injection site from above, front at the top: {SHAPE_LABEL[kind]}", fontsize=10
    )
    _legend(fig, sites, missing)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.06, hspace=0.14, wspace=0.03)
    return fig


def draw(kind: str, sites: list[SiteShape], out: Path, missing: Sequence[str] = ()) -> bool:
    """Render one kind of shape and write its three figures.

    Args:
        kind: ``"expression"`` or ``"painted"``.
        sites: Surfaces of that kind.
        out: Output folder.
        missing: Animals without such a surface, named on the figures.

    Returns:
        ``False`` if brainrender is not installed.
    """
    shots = build_shots(sites)
    images = render_site_shapes(
        sites, shots, out / "renders" / kind, regions={"RSPd": (RSPD_COLOUR, 0.25)}
    )
    if images is None:
        return False
    by_name = {shot.name: shot for shot in shots}
    save(plot_brain(images, by_name, sites, kind, missing), out, f"sites_3d_brain_{kind}")
    save(plot_by_type(images, sites, kind), out, f"sites_3d_type_{kind}")
    save(plot_each(images, sites, kind, missing), out, f"sites_3d_each_{kind}")
    return True


def run(
    brains_reg: Path,
    animals_csv: Path,
    atlas_dir: Path,
    out: Path,
    kinds: tuple[str, ...] = SHAPES,
    jobs: int = 4,
) -> bool:
    """Read the sites of all animals and write the figures.

    Returns:
        ``False`` if brainrender is not installed.
    """
    table = inj.build_site_table(brains_reg, pd.read_csv(animals_csv, dtype={"animal_id": str}))
    rows = table[table["n_regions"].fillna(0) > 0].to_dict("records")
    work = partial(animal_shapes, brains_reg=brains_reg, atlas_dir=atlas_dir)
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            shapes = list(pool.map(work, rows))
    else:
        shapes = [work(row) for row in rows]
    out.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        sites = [s[kind] for s in shapes if kind in s]
        missing = sorted(set(table["animal_id"]) - {s.animal_id for s in sites})
        print(f"{kind}: {len(sites)} sites; not drawn: {', '.join(missing) or 'none'}")
        if not draw(kind, sites, out, missing):
            return False
    return True


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--brains-reg", type=Path, required=True)
    parser.add_argument("--animals", type=Path, default=REPO / "metadata" / "imaging" / "animals.csv")
    parser.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "anatomy" / "3d")
    parser.add_argument("--shape", choices=SHAPES, nargs="+", default=list(SHAPES))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    if not run(args.brains_reg, args.animals, args.atlas, args.out, tuple(args.shape), args.jobs):
        raise SystemExit("brainrender is not installed")


if __name__ == "__main__":
    main()
