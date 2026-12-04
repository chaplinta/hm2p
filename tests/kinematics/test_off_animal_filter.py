"""Tests for reject_off_animal_keypoints in kinematics/compute.py (synthetic arrays only)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.kinematics.compute import (
    _MIN_KEYPOINTS_FOR_CENTRE,
    _PIPELINE_KEYPOINTS,
    DEFAULT_MAX_DIST_FROM_CENTRE_MM,
    reject_off_animal_keypoints,
)

# Offsets (px) of the eight pipeline keypoints from the animal's position: a
# 70 px long animal along x, ears 8 px to either side.
OFFSETS: dict[str, tuple[float, float]] = {
    "nose_tip": (35.0, 0.0),
    "left_ear": (22.0, -8.0),
    "right_ear": (22.0, 8.0),
    "head_midpoint": (20.0, 0.0),
    "neck": (10.0, 0.0),
    "mid_back": (-5.0, 0.0),
    "mouse_center": (-15.0, 0.0),
    "tail_base": (-35.0, 0.0),
}
MAX_PX = 120.0


def _make_ds(
    n_frames: int = 20,
    keypoints: tuple[str, ...] = tuple(OFFSETS),
    origin: tuple[float, float] = (400.0, 300.0),
    extra: dict[str, tuple[float, float]] | None = None,
) -> xr.Dataset:
    """Animal standing still at *origin*; *extra* adds keypoints at fixed offsets."""
    offsets = {k: OFFSETS[k] for k in keypoints}
    offsets.update(extra or {})
    names = list(offsets)
    pos = np.zeros((n_frames, 2, len(names), 1), dtype=np.float64)
    for i, name in enumerate(names):
        pos[:, 0, i, 0] = origin[0] + offsets[name][0]
        pos[:, 1, i, 0] = origin[1] + offsets[name][1]
    coords = {"time": np.arange(n_frames, dtype=float), "individuals": ["mouse"]}
    position = xr.DataArray(
        pos,
        dims=["time", "space", "keypoints", "individuals"],
        coords={**coords, "space": ["x", "y"], "keypoints": names},
    )
    confidence = xr.DataArray(
        np.ones((n_frames, len(names), 1)),
        dims=["time", "keypoints", "individuals"],
        coords={**coords, "keypoints": names},
    )
    return xr.Dataset({"position": position, "confidence": confidence})


def _set(ds: xr.Dataset, name: str, frames: slice, xy: tuple[float, float]) -> None:
    ds.position.loc[{"keypoints": name, "space": "x", "time": frames}] = xy[0]
    ds.position.loc[{"keypoints": name, "space": "y", "time": frames}] = xy[1]


def _finite(ds: xr.Dataset, name: str) -> np.ndarray:
    return np.isfinite(ds.position.sel(keypoints=name).values).all(axis=1).ravel()


def test_constants():
    assert DEFAULT_MAX_DIST_FROM_CENTRE_MM == 100.0
    assert len(_PIPELINE_KEYPOINTS) == 8 and set(_PIPELINE_KEYPOINTS) == set(OFFSETS)
    assert _MIN_KEYPOINTS_FOR_CENTRE == 3


def test_compact_animal_is_left_unchanged():
    ds = _make_ds()
    out, rejected = reject_off_animal_keypoints(ds, MAX_PX)
    xr.testing.assert_identical(out.position, ds.position)
    assert rejected == dict.fromkeys(OFFSETS, 0.0)


def test_far_keypoint_is_rejected_and_the_others_kept():
    ds = _make_ds(n_frames=20)
    _set(ds, "nose_tip", slice(5, 9), (60.0, 140.0))  # the arena edge, frames 5..9
    before = ds.position.copy(deep=True)
    out, rejected = reject_off_animal_keypoints(ds, MAX_PX)
    assert _finite(out, "nose_tip").tolist() == [True] * 5 + [False] * 5 + [True] * 10
    assert rejected["nose_tip"] == pytest.approx(5 / 20)
    for name in OFFSETS:
        if name != "nose_tip":
            assert _finite(out, name).all() and rejected[name] == 0.0
    # the input is not modified, the confidence is passed through, dims keep their order
    xr.testing.assert_identical(ds.position, before)
    xr.testing.assert_identical(out.confidence, ds.confidence)
    assert out.position.dims == ds.position.dims


def test_misplaced_body_centre_does_not_take_the_other_keypoints_with_it():
    ds = _make_ds()
    _set(ds, "mouse_center", slice(None), (90.0, 600.0))
    out, rejected = reject_off_animal_keypoints(ds, MAX_PX)
    assert not _finite(out, "mouse_center").any() and rejected["mouse_center"] == 1.0
    for name in OFFSETS:
        if name != "mouse_center":
            assert _finite(out, name).all()


def test_two_misplaced_keypoints_on_the_same_spot_are_both_rejected():
    ds = _make_ds()
    _set(ds, "nose_tip", slice(None), (60.0, 140.0))
    _set(ds, "tail_base", slice(None), (60.0, 140.0))
    out, _ = reject_off_animal_keypoints(ds, MAX_PX)
    assert not _finite(out, "nose_tip").any() and not _finite(out, "tail_base").any()
    assert _finite(out, "neck").all() and _finite(out, "mouse_center").all()


def test_keypoint_at_exactly_the_limit_is_kept():
    # three keypoints on a line: the centre is the middle one
    ds = _make_ds(keypoints=("neck", "mid_back", "mouse_center"))
    centre_x = float(ds.position.sel(keypoints="mid_back", space="x").values[0, 0])
    _set(ds, "neck", slice(None), (centre_x + MAX_PX, 300.0))
    out, _ = reject_off_animal_keypoints(ds, MAX_PX)
    assert _finite(out, "neck").all()
    _set(ds, "neck", slice(None), (centre_x + MAX_PX + 0.5, 300.0))
    out, _ = reject_off_animal_keypoints(ds, MAX_PX)
    assert not _finite(out, "neck").any()


def test_frames_with_fewer_than_three_finite_keypoints_are_not_filtered():
    ds = _make_ds(n_frames=10)
    _set(ds, "nose_tip", slice(None), (60.0, 140.0))
    # frames 0..4: only nose and neck are finite, so the misplaced nose cannot be told apart
    for name in OFFSETS:
        if name not in ("nose_tip", "neck"):
            _set(ds, name, slice(0, 4), (np.nan, np.nan))
    out, rejected = reject_off_animal_keypoints(ds, MAX_PX)
    assert _finite(out, "nose_tip").tolist() == [True] * 5 + [False] * 5
    assert rejected["nose_tip"] == pytest.approx(0.5)
    assert _finite(out, "neck").all()


def test_nan_positions_stay_nan_and_are_not_counted():
    ds = _make_ds(n_frames=10)
    _set(ds, "left_ear", slice(0, 2), (np.nan, np.nan))
    ds.position.loc[{"keypoints": "right_ear", "space": "y", "time": slice(0, 2)}] = np.nan
    out, rejected = reject_off_animal_keypoints(ds, MAX_PX)
    assert _finite(out, "left_ear").tolist() == [False] * 3 + [True] * 7
    assert rejected["left_ear"] == 0.0 and rejected["right_ear"] == 0.0
    # a keypoint with one NaN coordinate takes no part in the centre: nothing else changes
    assert _finite(out, "nose_tip").all()
    # a frame without any finite keypoint
    all_nan = _make_ds(n_frames=3)
    all_nan.position[:] = np.nan
    out, rejected = reject_off_animal_keypoints(all_nan, MAX_PX)
    assert np.isnan(out.position.values).all() and set(rejected.values()) == {0.0}


def test_other_keypoints_are_filtered_but_do_not_move_the_centre():
    # nine extra keypoints on a far spot outnumber the eight pipeline keypoints
    extra = {f"extra_{i}": (-340.0, -160.0) for i in range(9)}
    extra["near"] = (0.0, 20.0)
    ds = _make_ds(extra=extra)
    out, rejected = reject_off_animal_keypoints(ds, MAX_PX)
    for name in OFFSETS:
        assert _finite(out, name).all()
    assert _finite(out, "near").all() and rejected["near"] == 0.0
    assert not _finite(out, "extra_0").any() and rejected["extra_0"] == 1.0
    # the centre keypoints can be chosen
    out, _ = reject_off_animal_keypoints(ds, MAX_PX, centre_keypoints=tuple(extra)[:9])
    assert not _finite(out, "nose_tip").any() and _finite(out, "extra_0").all()


def test_too_few_centre_keypoints_or_no_frames_returns_the_input():
    ds = _make_ds(keypoints=("left_ear", "right_ear"))
    _set(ds, "left_ear", slice(None), (0.0, 0.0))
    out, rejected = reject_off_animal_keypoints(ds, MAX_PX)
    assert out is ds and rejected == {"left_ear": 0.0, "right_ear": 0.0}
    empty = _make_ds(n_frames=0)
    out, rejected = reject_off_animal_keypoints(empty, MAX_PX)
    assert out is empty and set(rejected.values()) == {0.0}
    out, _ = reject_off_animal_keypoints(_make_ds(), MAX_PX, min_keypoints=9)
    assert _finite(out, "nose_tip").all()


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan")])
def test_non_positive_distance_raises(bad):
    with pytest.raises(ValueError, match="max_dist_px must be positive"):
        reject_off_animal_keypoints(_make_ds(), bad)


@given(
    seed=st.integers(0, 10_000),
    n_frames=st.integers(1, 40),
    shift=st.tuples(st.floats(-2000, 2000), st.floats(-2000, 2000)),
    max_px=st.integers(5, 500),
)
@settings(max_examples=60, deadline=None)
def test_filter_properties(seed, n_frames, shift, max_px):
    rng = np.random.default_rng(seed)
    ds = _make_ds(n_frames=n_frames)
    pos = ds.position.values.copy()
    pos += rng.normal(0, 150, pos.shape)  # scatter, so that some keypoints are far
    pos[rng.random(pos.shape) < 0.1] = np.nan
    ds = ds.assign(position=ds.position.copy(data=pos))
    out, rejected = reject_off_animal_keypoints(ds, max_px)
    new = out.position.values

    # the filter only removes: every value left is unchanged
    kept = np.isfinite(new)
    assert (new[kept] == pos[kept]).all() and not (kept & ~np.isfinite(pos)).any()
    # fractions are of all frames
    assert all(0.0 <= v <= 1.0 for v in rejected.values())
    # every keypoint left in a filtered frame is within the limit of that frame's centre
    both = np.isfinite(pos).all(axis=1)  # (time, keypoints, individuals)
    masked = np.where(both[:, None], pos, np.nan)
    n_ok = both.sum(axis=1)[:, 0]
    for t in np.flatnonzero(n_ok >= 3):
        centre = np.nanmedian(masked[t, :, :, 0], axis=1)
        d = np.hypot(new[t, 0, :, 0] - centre[0], new[t, 1, :, 0] - centre[1])
        assert (d[np.isfinite(d)] <= max_px + 1e-9).all()
    # frames that are not filtered are returned as they were
    for t in np.flatnonzero(n_ok < 3):
        assert np.array_equal(new[t], pos[t], equal_nan=True)

    # moving the whole frame does not change which keypoints are removed
    moved = pos.copy()
    moved[:, 0] += shift[0]
    moved[:, 1] += shift[1]
    out2, _ = reject_off_animal_keypoints(ds.assign(position=ds.position.copy(data=moved)), max_px)
    assert (np.isfinite(out2.position.values) == np.isfinite(new)).all()


def test_short_excursion_is_filled_and_long_one_stays_missing():
    """With the installed movement: likelihood filter, this filter, then gap fill."""
    pytest.importorskip("movement")
    from hm2p.kinematics.compute import filter_low_confidence, interpolate_gaps

    ds = _make_ds(n_frames=60)
    _set(ds, "nose_tip", slice(10, 12), (60.0, 140.0))  # 3 frames
    _set(ds, "nose_tip", slice(30, 44), (60.0, 140.0))  # 15 frames
    ds = filter_low_confidence(ds, threshold=0.5)
    ds, rejected = reject_off_animal_keypoints(ds, MAX_PX)
    assert rejected["nose_tip"] == pytest.approx(18 / 60)
    ds = interpolate_gaps(ds, max_gap_frames=5)
    ok = _finite(ds, "nose_tip")
    assert ok[:30].all() and not ok[30:45].any() and ok[45:].all()
    # the filled frames are back on the animal
    x = ds.position.sel(keypoints="nose_tip", space="x").values.ravel()
    assert np.allclose(x[10:13], 435.0)
