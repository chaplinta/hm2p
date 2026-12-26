"""Injection sites drawn as surfaces inside the atlas brain, with brainrender.

brainrender draws the atlas with the right-to-left axis negated, so a point at
atlas position ``(ap, dv, ml)`` is drawn at ``(ap, dv, -ml)``. Seen from above
with the front of the brain at the top, the animal's left is on the left.

brainrender is not a dependency of the pipeline; see ``docs/injection-sites.md``.

References
----------
Claudi et al. 2021. "Visualizing anatomically registered data with
brainrender." eLife. doi:10.7554/eLife.65751
https://github.com/brainglobe/brainrender

Lorensen & Cline 1987. "Marching cubes: A high resolution 3D surface
construction algorithm." SIGGRAPH Computer Graphics. doi:10.1145/37402.37422
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from hm2p.constants import CELLTYPE_HEX

log = logging.getLogger(__name__)


def _ensure_offscreen() -> None:
    """Configure environment for headless (offscreen) rendering.

    Must be called **before** importing brainrender or vedo so that VTK
    initialises without a display.
    """
    os.environ.setdefault("DISPLAY", "")
    # vedo offscreen flag (respected before vedo import)
    os.environ.setdefault("VEDO_OFFSCREEN", "1")


@dataclass(frozen=True)
class SiteShape:
    """Surface of one painted injection site in atlas space.

    Attributes:
        animal_id: Animal identifier.
        celltype: ``"penk"`` or ``"nonpenk"``.
        vertices: ``(n, 3)`` positions along AP, DV and ML, in micrometres.
        faces: ``(m, 3)`` vertex indices of the triangles.
    """

    animal_id: str
    celltype: str
    vertices: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class Shot:
    """One image of the scene, in parallel projection.

    Attributes:
        name: File name without extension.
        direction: Direction from the centre of view towards the camera, along
            atlas AP, DV and ML. ``(0, -1, 0)`` is from above.
        up: Atlas direction that points up in the image.
        centre_um: Atlas position at the centre of the image (AP, DV, ML).
        height_um: Height of the image, in micrometres.
        animals: Animals to draw; all of them if ``None``.
    """

    name: str
    direction: tuple[float, float, float]
    up: tuple[float, float, float]
    centre_um: tuple[float, float, float]
    height_um: float
    animals: tuple[str, ...] | None = None


def _enclosed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Volume inside a closed triangle surface, in cubed units of the vertices."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def painted_surface(
    mask: np.ndarray, voxel_um: float = 25.0, smooth_voxels: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Surface of a painted region.

    The mask is smoothed to remove the steps between voxels. The surface is drawn
    at the level at which it encloses the painted volume, so smoothing does not
    change the size of a small region.

    Args:
        mask: Boolean volume (AP, DV, ML).
        voxel_um: Voxel size, in micrometres.
        smooth_voxels: Standard deviation of the smoothing, in voxels.

    Returns:
        ``(vertices, faces)``. Vertices are voxel indices times the voxel size, as
        in ``summary.csv`` of brainglobe-segmentation.

    Raises:
        ValueError: If the mask is empty.
    """
    voxels = np.argwhere(mask)
    if voxels.size == 0:
        raise ValueError("The painted region is empty")
    pad = int(np.ceil(4 * smooth_voxels)) + 1
    low, high = voxels.min(axis=0), voxels.max(axis=0) + 1
    block = mask[tuple(slice(a, b) for a, b in zip(low, high, strict=True))]
    smooth = gaussian_filter(np.pad(block, pad).astype(float), smooth_voxels)
    # A higher level encloses less, so the level is found by bisection.
    low_level, high_level = 0.0, float(smooth.max())
    for _ in range(20):
        level = (low_level + high_level) / 2.0
        vertices, faces, _, _ = marching_cubes(smooth, level=level)
        if _enclosed_volume(vertices, faces) > len(voxels):
            low_level = level
        else:
            high_level = level
    return (vertices + low - pad) * voxel_um, faces


def _to_scene(position: Sequence[float]) -> tuple[float, float, float]:
    """Convert an atlas position or direction (AP, DV, ML) to scene coordinates."""
    ap, dv, ml = (float(v) for v in position)
    return ap, dv, -ml


def _aim(plotter: object, shot: Shot, distance_um: float = 60000.0) -> None:
    """Point the camera of a vedo plotter at one shot.

    Args:
        plotter: The plotter of a rendered brainrender scene.
        shot: The shot.
        distance_um: Distance of the camera. It has no effect on the size of
            objects in parallel projection; it has to be outside the brain.
    """
    centre = np.array(_to_scene(shot.centre_um))
    direction = np.array(_to_scene(shot.direction))
    camera = plotter.camera  # type: ignore[attr-defined]
    camera.SetFocalPoint(*centre)
    camera.SetPosition(*(centre + direction / np.linalg.norm(direction) * distance_um))
    camera.SetViewUp(*_to_scene(shot.up))
    camera.ParallelProjectionOn()
    camera.SetParallelScale(shot.height_um / 2.0)
    plotter.renderer.ResetCameraClippingRange()  # type: ignore[attr-defined]


def _check_position(site: SiteShape, bounds: Sequence[float], tolerance_um: float = 1.0) -> None:
    """Check that a site was drawn where it is in the atlas.

    brainrender reorders the axes of some kinds of object when it renders them.

    Args:
        site: The site.
        bounds: Bounds of the drawn mesh: x, y and z minimum and maximum.
        tolerance_um: Largest accepted difference, in micrometres.

    Raises:
        RuntimeError: If the drawn bounds differ from those of the site.
    """
    low, high = site.vertices.min(axis=0), site.vertices.max(axis=0)
    expected = [low[0], high[0], low[1], high[1], -high[2], -low[2]]
    if not np.allclose(bounds, expected, atol=tolerance_um, rtol=0):
        raise RuntimeError(f"Site of {site.animal_id} drawn at {bounds}, expected {expected}")


def render_site_shapes(
    sites: Sequence[SiteShape],
    shots: Sequence[Shot],
    output_path: str | Path,
    *,
    regions: dict[str, tuple[str, float]] | None = None,
    root_alpha: float = 0.12,
    site_alpha: float = 0.55,
    screenshot_scale: int = 2,
) -> dict[str, Path] | None:
    """Render painted injection sites as surfaces inside the atlas brain.

    Args:
        sites: Surfaces to draw, on the side of the brain they were painted on.
        shots: Images to make. All use the same scene.
        output_path: Folder for the PNG files.
        regions: Atlas region acronym -> (colour, opacity). Default: RSPd.
        root_alpha: Opacity of the whole-brain surface.
        site_alpha: Opacity of the sites.
        screenshot_scale: Resolution multiplier; 1 gives 1600 x 1200 pixels.

    Returns:
        Shot name -> PNG path, or ``None`` if brainrender is not installed.

    Raises:
        RuntimeError: If a site is not drawn at its atlas position.

    References:
        Claudi et al. 2021. "Visualizing anatomically registered data with
        brainrender." eLife. doi:10.7554/eLife.65751
        https://github.com/brainglobe/brainrender
    """
    _ensure_offscreen()
    try:
        from brainrender import Scene, settings
        from brainrender.actor import Actor
        from vedo import Mesh
    except ImportError:
        log.warning("brainrender is not installed. Install with: pip install brainrender")
        return None

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    settings.OFFSCREEN = True
    settings.INTERACTIVE = False
    settings.SHOW_AXES = False

    scene = Scene(
        atlas_name="allen_mouse_25um",
        check_latest=False,
        inset=False,
        screenshots_folder=str(output_path),
    )
    images: dict[str, Path] = {}
    try:
        scene.root.alpha(root_alpha)
        for name, (colour, alpha) in (regions or {"RSPd": ("#2a9d5c", 0.25)}).items():
            scene.add_brain_region(name, color=colour, alpha=alpha)

        actors = {}
        for site in sites:
            # The class name matters: brainrender swaps the AP and ML axes of
            # objects without one.
            actor = Actor(
                Mesh([site.vertices, site.faces]),
                name=site.animal_id,
                br_class="injection site",
                color=CELLTYPE_HEX.get(site.celltype, "#808080"),
                alpha=site_alpha,
            )
            scene.add(actor)
            actors[site.animal_id] = actor

        scene.render(interactive=False)
        # Shade the surfaces; brainrender draws them flat with an outline.
        for actor in scene.clean_actors:
            if actor.br_class != "silhouette":
                actor._mesh.compute_normals().phong().lighting("plastic")

        # ``_mesh`` is the copy that is drawn, with the ML axis negated; ``mesh``
        # keeps the original coordinates.
        drawn = {animal_id: actor._mesh for animal_id, actor in actors.items()}
        for site in sites:
            _check_position(site, drawn[site.animal_id].bounds())

        for shot in shots:
            for animal_id, mesh in drawn.items():
                shown = shot.animals is None or animal_id in shot.animals
                mesh.on() if shown else mesh.off()
            _aim(scene.plotter, shot)
            scene.plotter.render()
            images[shot.name] = Path(scene.screenshot(name=shot.name, scale=screenshot_scale))
    finally:
        with contextlib.suppress(Exception):
            scene.close()
    return images
