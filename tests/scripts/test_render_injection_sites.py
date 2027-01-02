"""Tests for scripts/anatomy/render_injection_sites.py. brainrender itself is replaced."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "anatomy"))

import render_injection_sites as ris

from hm2p.anatomy.surfaces import SiteShape


def _site(animal_id: str, celltype: str = "penk", ap: float = 7000.0) -> SiteShape:
    vertices = np.array([[ap, 300.0, 5000.0], [ap, 400.0, 5100.0], [ap + 90, 300.0, 5100.0]])
    return SiteShape(animal_id, celltype, vertices, np.array([[0, 1, 2]]))


SITES = [_site("2", ap=7500.0), _site("1"), _site("3", "nonpenk")]


@pytest.fixture
def fake_render(monkeypatch: pytest.MonkeyPatch) -> list:
    """Write a small blank PNG for every shot instead of rendering it."""
    calls = []

    def render(sites, shots, out, **kwargs):
        calls.append([s.animal_id for s in sites])
        Path(out).mkdir(parents=True, exist_ok=True)
        images = {}
        for shot in shots:
            images[shot.name] = Path(out) / f"{shot.name}.png"
            plt.imsave(images[shot.name], np.ones((30, 40, 3)))
        return images

    monkeypatch.setattr(ris, "render_site_shapes", render)
    return calls


def _texts(fig: plt.Figure) -> str:
    axes_text = [t for ax in fig.axes for t in (ax.get_title(), *(x.get_text() for x in ax.texts))]
    return " | ".join([*axes_text, *(t.get_text() for t in fig.texts)])


def test_build_shots_selects_animals() -> None:
    shots = {s.name: s for s in ris.build_shots(SITES)}
    assert shots["brain_above"].animals is None
    assert shots["above_penk"].animals == ("2", "1")
    assert shots["behind_nonpenk"].animals == ("3",)
    assert {n for n in shots if n.startswith("each_")} == {"each_1", "each_2", "each_3"}


def test_crop_to_keeps_the_centre() -> None:
    image = np.zeros((10, 20))
    image[5, 10] = 1
    cropped = ris.crop_to(image, width=0.6, height=0.4)
    assert cropped.shape == (4, 6)
    assert cropped[2, 3] == 1
    assert ris.crop_to(image, width=5.0).shape == (10, 20)


def test_show_scale_bar_length(tmp_path: Path) -> None:
    """A 500 um bar covers a quarter of an image that is 2000 um high."""
    path = tmp_path / "a.png"
    plt.imsave(path, np.ones((40, 60, 3)))
    fig, ax = plt.subplots()
    ris.show(ax, path, 2000.0, bar_um=500)
    x = ax.lines[0].get_xdata()
    assert x[1] - x[0] == pytest.approx(10.0)
    assert ax.texts[0].get_text() == "500 µm"
    plt.close(fig)


def test_draw_writes_figures(fake_render: list, tmp_path: Path) -> None:
    assert ris.draw("painted", SITES, tmp_path, ["9"])
    names = {p.name for p in tmp_path.glob("sites_3d_*")}
    stems = [f"sites_3d_{figure}_painted" for figure in ("brain", "type", "each")]
    assert names == {f"{stem}.{ext}" for stem in stems for ext in ("png", "pdf")}


def test_figures_name_groups_and_missing_animals(fake_render: list, tmp_path: Path) -> None:
    sites = [*SITES, _site("1118317", ap=7100.0)]
    shots = ris.build_shots(sites)
    images = ris.render_site_shapes(sites, shots, tmp_path)
    each = ris.plot_each(images, sites, "expression", ["8", "9"])
    assert [ax.get_title() for ax in each.axes][:4] == [
        "1",
        "1118317 (side not settled)",
        "2",
        "3",
    ]
    assert "Not drawn: 8, 9" in _texts(each)
    brain = ris.plot_brain(images, {s.name: s for s in shots}, sites, "expression")
    assert "Not drawn" not in _texts(brain)
    by_type = ris.plot_by_type(images, sites, "expression")
    assert "Penk+ (n = 3)" in _texts(by_type)
    plt.close("all")


def test_draw_without_brainrender(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(ris, "render_site_shapes", lambda *a, **k: None)
    assert not ris.draw("painted", SITES, tmp_path)


@pytest.mark.parametrize("distinct", [True, False])
def test_animal_shapes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, distinct: bool) -> None:
    """Expression is measured at the painted site, and left out if it is not a closed spot."""
    painted = np.zeros((20, 20, 20), np.int16)
    painted[8:12, 8:12, 4:8] = 1
    regions = tmp_path / "brain" / "segmentation" / "atlas_space" / "regions"
    regions.mkdir(parents=True)
    tifffile.imwrite(regions / "region_0.tiff", painted)
    tifffile.imwrite(tmp_path / "brain" / "downsampled_standard.tiff", painted)
    seeds = []

    def measure(volume, seed, regions):
        seeds.append(seed)
        return {"distinct": distinct}, volume > 0

    monkeypatch.setattr(ris, "measure_site", measure)
    monkeypatch.setattr(ris.sq, "load_atlas", lambda path: None)
    monkeypatch.setattr(ris.Regions, "from_atlas", classmethod(lambda cls, atlas: None))
    row = {"animal_id": "1", "celltype": "penk", "hemisphere_sheet": "L", "n_regions": 1,
           "region": "region_0", "brain_dir": "brain"}  # fmt: skip
    shapes = ris.animal_shapes(row, tmp_path, tmp_path)
    assert set(shapes) == ({"painted", "expression"} if distinct else {"painted"})
    assert seeds == [(9.5, 9.5, 5.5)]
    assert ris.animal_shapes({**row, "n_regions": 0}, tmp_path, tmp_path) == {}


@pytest.fixture
def two_animals(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """An animal sheet with one painted animal and one without a site."""
    table = pd.DataFrame({"animal_id": ["1", "2"], "n_regions": [1, 0]})
    monkeypatch.setattr(ris.inj, "build_site_table", lambda base, animals: table)
    monkeypatch.setattr(
        ris, "animal_shapes", lambda row, **k: {"painted": _site(row["animal_id"])}
    )
    sheet = tmp_path / "animals.csv"
    sheet.write_text("animal_id\n1\n2\n")
    return sheet


def test_main(two_animals: Path, fake_render: list, tmp_path: Path, capsys) -> None:
    argv = ["--brains-reg", str(tmp_path), "--animals", str(two_animals), "--jobs", "1"]
    ris.main([*argv, "--out", str(tmp_path / "out"), "--shape", "painted"])
    assert fake_render == [["1"]]
    assert "painted: 1 sites; not drawn: 2" in capsys.readouterr().out


def test_main_without_brainrender(two_animals: Path, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(ris, "render_site_shapes", lambda *a, **k: None)
    argv = ["--brains-reg", str(tmp_path), "--animals", str(two_animals), "--jobs", "1"]
    with pytest.raises(SystemExit, match="not installed"):
        ris.main([*argv, "--out", str(tmp_path / "out"), "--shape", "painted"])
