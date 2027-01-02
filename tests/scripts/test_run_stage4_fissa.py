"""Tests for ``scripts/pipeline/run_stage4_fissa.py`` (synthetic movies only).

Stage 4 makes the registered movie again. The checks here decide whether it is
the movie the ROIs were found on: they must accept an identical one and reject
one that is moved by a pixel, also if only in one corner.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "pipeline"))

import run_stage4_fissa as rsf  # noqa: E402

LY, LX, N_FRAMES = 24, 30, 120


def _roi(cy: int, cx: int, rng: np.random.Generator, shared: int = 0) -> dict:
    yy, xx = np.mgrid[cy - 2 : cy + 3, cx - 2 : cx + 3]
    overlap = np.zeros(yy.size, dtype=bool)
    overlap[:shared] = True
    return {
        "ypix": yy.ravel(),
        "xpix": xx.ravel(),
        "lam": rng.uniform(0.2, 1.0, yy.size).astype(np.float32),
        "overlap": overlap,
    }


def _data(seed: int = 0) -> tuple[np.ndarray, list[dict], np.ndarray]:
    """Movie, ROIs and the traces Suite2p would store for them."""
    rng = np.random.default_rng(seed)
    movie = rng.integers(50, 150, size=(N_FRAMES, LY, LX)).astype(np.int16)
    stat = [_roi(5, 5, rng), _roi(5, 22, rng, shared=6), _roi(17, 5, rng), _roi(17, 22, rng)]
    f = np.zeros((len(stat), N_FRAMES), dtype=np.float32)
    for i, s in enumerate(stat):
        own = ~s["overlap"]
        lam = s["lam"][own] / s["lam"][own].sum()
        f[i] = movie[:, s["ypix"][own], s["xpix"][own]] @ lam
    return movie, stat, f


def _ops(movie: np.ndarray) -> dict:
    rng = np.random.default_rng(1)
    return {
        "yoff": rng.integers(-5, 5, N_FRAMES),
        "xoff": rng.integers(-5, 5, N_FRAMES),
        "yoff1": rng.normal(size=(N_FRAMES, 6)).astype(np.float32),
        "xoff1": rng.normal(size=(N_FRAMES, 6)).astype(np.float32),
        "meanImg": movie.mean(axis=0).astype(np.float32),
        "yrange": [1, LY - 1],
        "xrange": [2, LX - 2],
    }


def test_identical_movie_is_accepted():
    movie, stat, f = _data()
    report = rsf.alignment_report(movie, stat, f, _ops(movie), _ops(movie))
    assert report["ok"] and report["reasons"] == []
    assert report["n_evaluated"] == report["n_rois"] == 4
    assert report["max_shift_diff_px"] == 0 and report["max_trace_error_sd"] < 1e-5


def test_movie_moved_in_one_corner_is_rejected():
    movie, stat, f = _data()
    moved = movie.copy()
    moved[:, :12, :12] = np.roll(movie, 1, axis=2)[:, :12, :12]
    err = rsf.trace_error(moved, stat, f)
    assert err[0] > rsf.MAX_TRACE_ERROR_SD and (err[1:] < 1e-5).all()
    # the registration records can agree while the pixels do not
    report = rsf.alignment_report(moved, stat, f, _ops(movie), _ops(movie))
    assert not report["ok"] and "1 ROI(s)" in report["reasons"][0]


def test_differences_in_the_registration_are_reported():
    movie, stat, f = _data()
    old, new = _ops(movie), _ops(movie)
    new["yoff1"] = new["yoff1"] + 0.5
    new["yrange"] = [2, LY - 1]
    new["meanImg"] = new["meanImg"] * 1.01
    del new["xoff"]
    report = rsf.alignment_report(movie, stat, f, old, new)
    text = " | ".join(report["reasons"])
    assert not report["ok"] and report["missing"] == ["xoff"]
    for part in (
        "not comparable: xoff",
        "valid region",
        "shifts differ by up to 0.5",
        "mean image",
    ):
        assert part in text
    new["meanImg"] = new["meanImg"][:-1]
    assert "meanImg" in rsf.compare_registration(old, new)["missing"]


def test_rois_that_cannot_be_compared_are_left_out():
    movie, stat, f = _data()
    stat[1]["overlap"][:] = True  # no pixel of its own
    f[2] = 7.0  # constant stored trace
    err = rsf.trace_error(movie, stat, f)
    assert np.isnan(err[1]) and np.isnan(err[2]) and np.isfinite(err[[0, 3]]).all()
    f[:] = 7.0
    report = rsf.alignment_report(movie, stat, f, _ops(movie), _ops(movie))
    assert not report["ok"] and "no ROI could be compared" in report["reasons"]
    assert rsf.extract_like_suite2p(movie, []).shape == (0, N_FRAMES)


def test_counts_must_match():
    movie, stat, f = _data()
    with pytest.raises(ValueError, match="ROIs"):
        rsf.trace_error(movie, stat[:-1], f)
    with pytest.raises(ValueError, match="frames"):
        rsf.trace_error(movie[:-1], stat, f)


@given(st.integers(1, 200))
@settings(max_examples=15, deadline=None)
def test_chunk_size_does_not_matter(chunk):
    movie, stat, _ = _data(3)
    np.testing.assert_allclose(
        rsf.extract_like_suite2p(movie, stat, chunk=chunk), rsf.extract_like_suite2p(movie, stat)
    )
