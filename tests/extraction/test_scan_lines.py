"""Tests for hm2p.extraction.scan_lines (synthetic movies only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.extraction import scan_lines as sl

LY, LX = 64, 96


def _movie(off_even: float, off_odd: float, n: int = 24, seed: int = 0) -> np.ndarray:
    """Round cells; odd rows displaced by the offset of the frame's parity."""
    rng = np.random.default_rng(seed)
    cells = [
        (rng.uniform(8, LY - 8), rng.uniform(16, LX - 16), rng.uniform(3, 6)) for _ in range(9)
    ]
    yy, xx = np.mgrid[0:LY, 0:LX].astype(float)
    out = np.zeros((n, LY, LX))
    for t in range(n):
        shift = np.where(yy % 2 == 1, off_even if t % 2 == 0 else off_odd, 0.0)
        for cy, cx, r in cells:
            out[t] += 800 * np.exp(-((yy - cy) ** 2 + (xx - shift - cx) ** 2) / (2 * r**2))
    return np.clip(out + 200 + rng.normal(0, 8, out.shape), 0, 65535).astype(np.uint16)


@pytest.mark.parametrize(("even", "odd"), [(1.4, 1.4), (-1.3, 1.3), (0.0, 0.0)])
def test_offsets_are_measured_per_frame_parity(even, odd):
    movie = _movie(even, odd)
    assert sl.measure_offsets(movie, window=24) == pytest.approx((even, odd), abs=0.1)
    # rows scanned in the same direction have no offset
    assert sl.line_offset(movie[::2], row_step=2) == pytest.approx(0, abs=0.1)


def test_windows_that_start_on_an_odd_frame_keep_the_parity():
    movie = _movie(-1.2, 1.2, n=51)
    assert sl.measure_offsets(movie, n_windows=5, window=10) == pytest.approx((-1.2, 1.2), abs=0.1)


def test_realign_restores_the_undisplaced_movie():
    clean, bent = _movie(0, 0).astype(float), _movie(1.4, -1.4)
    fixed = sl.realign(bent, (1.4, -1.4))
    assert fixed.dtype == bent.dtype and fixed.shape == bent.shape
    assert np.abs(sl.measure_offsets(fixed, window=24)).max() < 0.1
    inner = (slice(None), slice(None), slice(10, -10))

    def comb(m):  # how much rows differ from their neighbours, time average
        a = m.astype(float).mean(axis=0)[:, 10:-10]
        return np.abs(a[1:-1] - (a[:-2] + a[2:]) / 2).mean()

    assert comb(fixed) < 1.1 * comb(clean) < comb(bent[::2])
    assert fixed[inner].mean() == pytest.approx(bent[inner].mean(), rel=0.01)


def test_first_frame_sets_the_parity():
    movie = _movie(1.2, -1.2)
    whole = sl.realign(movie, (1.2, -1.2))
    parts = [sl.realign(movie[a : a + 7], (1.2, -1.2), first_frame=a) for a in range(0, 24, 7)]
    np.testing.assert_array_equal(whole, np.concatenate(parts))


@given(st.floats(-3, 3), st.sampled_from([np.uint16, np.int16, np.float32]))
@settings(max_examples=20, deadline=None)
def test_realign_keeps_type_and_a_flat_image(offset, dtype):
    flat = np.full((2, 12, 30), 500, dtype=dtype)
    out = sl.realign(flat, (offset, -offset))
    assert out.dtype == dtype
    np.testing.assert_allclose(out, 500, atol=1e-2)


def test_zero_offset_changes_nothing_and_bad_shapes_raise():
    movie = _movie(0, 0, n=3)
    np.testing.assert_array_equal(sl.realign(movie, (0.0, 0.0)), movie)
    assert sl.line_offset(np.zeros((2, 10, 20))) == 0.0
    with pytest.raises(ValueError, match="enough rows"):
        sl.line_offset(np.zeros((2, 3, 20)))


def test_realign_tiff(tmp_path: Path):
    tifffile = pytest.importorskip("tifffile")
    src, dst = tmp_path / "raw.tif", tmp_path / "out" / "fixed.tif"
    movie = _movie(-1.3, 1.3)
    tifffile.imwrite(src, movie.astype(">u2"), byteorder=">")
    before = src.read_bytes()
    info = sl.realign_tiff(src, dst, chunk=7)
    assert src.read_bytes() == before
    assert info["offset_even_frames"] == pytest.approx(-1.3, abs=0.1)
    assert abs(info["left_even_frames"]) < 0.1 and abs(info["left_odd_frames"]) < 0.1
    assert tifffile.imread(dst).shape == movie.shape
    with pytest.raises(ValueError, match="must not replace"):
        sl.realign_tiff(src, src)
    tifffile.imwrite(tmp_path / "one.tif", movie[0])
    with pytest.raises(ValueError, match="expected a movie"):
        sl.realign_tiff(tmp_path / "one.tif", dst)


def test_every_page_of_a_file_without_a_series_is_read(tmp_path: Path):
    """Pages written one by one, as by the microscope: imread gives the first only."""
    tifffile = pytest.importorskip("tifffile")
    movie = _movie(1.0, 1.0, n=6)
    path = tmp_path / "pages.tif"
    with tifffile.TiffWriter(path, byteorder=">") as tif:
        for i, frame in enumerate(movie):
            tif.write(frame, contiguous=False, metadata=None, software=f"frame {i}")
    got = sl.read_tiff_pages(path)
    np.testing.assert_array_equal(got, movie)
    sl.realign_tiff(path, tmp_path / "fixed.tif")
    assert len(tifffile.TiffFile(tmp_path / "fixed.tif").pages) == len(movie)
