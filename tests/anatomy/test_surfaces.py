"""Tests for hm2p.anatomy.surfaces. brainrender is replaced by a stand-in."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from hm2p.anatomy.surfaces import (
    Shot,
    SiteShape,
    _aim,
    _check_position,
    _enclosed_volume,
    _ensure_offscreen,
    _to_scene,
    painted_surface,
    render_site_shapes,
)
from hm2p.constants import CELLTYPE_HEX


@pytest.fixture
def no_brainrender(monkeypatch: pytest.MonkeyPatch):
    """Force ``import brainrender`` to raise ImportError deterministically.

    Setting the sys.modules entries to None makes the import statement
    raise, so the ImportError branch is exercised in every environment
    (whether or not brainrender is actually installed) — no skips.
    """
    monkeypatch.setitem(sys.modules, "brainrender", None)
    monkeypatch.setitem(sys.modules, "brainrender.actors", None)
    yield


def test_ensure_offscreen_sets_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """_ensure_offscreen sets headless VTK env vars without overwriting."""
    monkeypatch.delenv("VEDO_OFFSCREEN", raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)
    _ensure_offscreen()
    assert "VEDO_OFFSCREEN" in __import__("os").environ
    assert __import__("os").environ["VEDO_OFFSCREEN"] == "1"


def test_to_scene_negates_the_ml_axis() -> None:
    assert _to_scene((1, 2, 3)) == (1.0, 2.0, -3.0)


class _FakeSettings:
    OFFSCREEN = False
    INTERACTIVE = True
    SHOW_AXES = True


class _FakeScene:
    """Minimal stand-in for brainrender.Scene."""

    def __init__(self, *args, **kwargs) -> None:
        self.screenshots_folder = kwargs.get("screenshots_folder", ".")
        self.root = types.SimpleNamespace(alpha=lambda a: None)
        self.added = []

    def add_brain_region(self, *regions, **kwargs):
        return None

    def add(self, obj) -> None:
        self.added.append(obj)

    def render(self, **kwargs) -> None:
        return None

    def screenshot(self, name: str, scale: int = 1) -> str:
        path = Path(self.screenshots_folder) / f"{name}.png"
        path.write_bytes(b"\x89PNG\r\n")  # tiny placeholder
        return str(path)

    def close(self) -> None:
        return None


def test_painted_surface_keeps_position_and_volume() -> None:
    """The surface encloses the painted volume, at voxel index x voxel size."""
    mask = np.zeros((40, 40, 40), bool)
    mask[10:20, 12:20, 5:15] = True
    vertices, faces = painted_surface(mask, voxel_um=25.0)
    np.testing.assert_allclose(vertices.mean(axis=0), [362.5, 387.5, 237.5], atol=5)
    assert _enclosed_volume(vertices, faces) == pytest.approx(10 * 8 * 10 * 25.0**3, rel=1e-3)


@pytest.mark.parametrize("size", [1, 2, 6])
def test_painted_surface_keeps_the_volume_of_small_regions(size: int) -> None:
    mask = np.zeros((20, 20, 20), bool)
    mask[5 : 5 + size, 6 : 6 + size, 7 : 7 + size] = True
    surface = painted_surface(mask, voxel_um=1.0)
    assert _enclosed_volume(*surface) == pytest.approx(size**3, rel=0.01)


def test_enclosed_volume_of_a_tetrahedron() -> None:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    assert _enclosed_volume(vertices, faces) == pytest.approx(1 / 6)


def test_painted_surface_at_the_edge_of_the_volume() -> None:
    """A region that touches the border still gives a closed surface."""
    mask = np.zeros((10, 10, 10), bool)
    mask[:4, :4, :4] = True
    vertices, _ = painted_surface(mask, voxel_um=1.0)
    np.testing.assert_allclose(vertices.mean(axis=0), 1.5, atol=0.3)


def test_painted_surface_rejects_empty_mask() -> None:
    with pytest.raises(ValueError, match="empty"):
        painted_surface(np.zeros((5, 5, 5), bool))


def _site(animal_id: str = "m1", celltype: str = "penk") -> SiteShape:
    vertices = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [1.0, 5.0, 3.0]]) * 1000
    return SiteShape(animal_id, celltype, vertices, np.array([[0, 1, 2]]))


def test_check_position() -> None:
    """The drawn bounds have the ML axis negated; anything else is an error."""
    _check_position(_site(), [1000, 4000, 2000, 5000, -6000, -3000])
    for wrong in ([1000, 4000, 2000, 5000, 3000, 6000], [3000, 6000, 2000, 5000, -4000, -1000]):
        with pytest.raises(RuntimeError, match="m1"):
            _check_position(_site(), wrong)


class _FakeCamera:
    def __init__(self) -> None:
        self.calls: dict[str, tuple] = {}

    def __getattr__(self, name: str):
        return lambda *args: self.calls.__setitem__(name, args)


def _fake_plotter() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        camera=_FakeCamera(),
        renderer=types.SimpleNamespace(ResetCameraClippingRange=lambda: None),
        render=lambda: None,
    )


def test_aim_from_the_right() -> None:
    """The camera is on the right (small ML), at the centre of view, in parallel projection."""
    plotter = _fake_plotter()
    _aim(plotter, Shot("s", (0, 0, -2), (0, -1, 0), (10.0, 20.0, 30.0), 500.0), 1000.0)
    calls = plotter.camera.calls
    assert calls["SetFocalPoint"] == (10.0, 20.0, -30.0)
    assert calls["SetPosition"] == pytest.approx((10.0, 20.0, 970.0))
    assert calls["SetViewUp"] == (0.0, -1.0, 0.0)
    assert calls["SetParallelScale"] == (250.0,)
    assert "ParallelProjectionOn" in calls


def test_render_site_shapes_no_brainrender(no_brainrender, tmp_path: Path) -> None:
    assert render_site_shapes([_site()], [], tmp_path) is None


class _FakeMesh:
    def __init__(self, data) -> None:
        self.vertices, self.visible = np.asarray(data[0], float), True

    def bounds(self) -> list[float]:
        v = self.vertices
        return [f(v[:, i]) for i in range(3) for f in (np.min, np.max)]

    def on(self) -> None:
        self.visible = True

    def off(self) -> None:
        self.visible = False

    def compute_normals(self):
        return self

    phong = compute_normals

    def lighting(self, style: str):
        return self


class _FakeActor:
    def __init__(self, mesh, name, br_class, color=None, alpha=None) -> None:
        self.mesh, self.name, self.br_class, self.color = mesh, name, br_class, color
        self._mesh = mesh


@pytest.fixture
def surface_scene(monkeypatch: pytest.MonkeyPatch):
    """A stand-in for brainrender that negates the ML axis when it renders."""
    scenes = []

    class Scene(_FakeScene):
        flip = True

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.regions, self.seen, self.closed = [], {}, False
            self.plotter = _fake_plotter()
            scenes.append(self)

        @property
        def clean_actors(self) -> list:
            return [*self.added, _FakeActor(None, "outline", "silhouette")]

        def add_brain_region(self, *names, **kwargs) -> None:
            self.regions.append((names, kwargs))

        def render(self, **kwargs) -> None:
            for actor in self.added:
                sign = [1, 1, -1] if self.flip else [1, 1, 1]
                actor._mesh = _FakeMesh([actor.mesh.vertices * sign])

        def screenshot(self, name: str, scale: int = 1) -> str:
            self.seen[name] = [a.name for a in self.added if a._mesh.visible]
            return super().screenshot(name, scale)

        def close(self) -> None:
            self.closed = True

    brainrender = types.SimpleNamespace(Scene=Scene, settings=_FakeSettings())
    monkeypatch.setitem(sys.modules, "brainrender", brainrender)
    monkeypatch.setitem(sys.modules, "brainrender.actor", types.SimpleNamespace(Actor=_FakeActor))
    monkeypatch.setitem(sys.modules, "vedo", types.SimpleNamespace(Mesh=_FakeMesh))
    return Scene, scenes


def test_render_site_shapes_draws_the_requested_animals(surface_scene, tmp_path: Path) -> None:
    _, scenes = surface_scene
    view = ((0, -1, 0), (-1, 0, 0), (0.0, 0.0, 0.0), 100.0)
    shots = [Shot("all", *view), Shot("one", *view, ("m2",))]
    images = render_site_shapes([_site(), _site("m2", "nonpenk")], shots, tmp_path / "out")
    assert images is not None
    assert {k: v.exists() for k, v in images.items()} == {"all": True, "one": True}
    scene = scenes[0]
    assert scene.seen == {"all": ["m1", "m2"], "one": ["m2"]}
    assert [a.color for a in scene.added] == [CELLTYPE_HEX["penk"], CELLTYPE_HEX["nonpenk"]]
    assert all(a.br_class not in (None, "None") for a in scene.added)
    assert scene.regions[0][0] == ("RSPd",)
    assert scene.closed


def test_render_site_shapes_stops_if_a_site_is_misplaced(surface_scene, tmp_path: Path) -> None:
    scene_class, scenes = surface_scene
    scene_class.flip = False
    with pytest.raises(RuntimeError, match="expected"):
        render_site_shapes([_site()], [], tmp_path)
    assert scenes[0].closed
