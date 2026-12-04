"""Tests for hm2p.qc.tracking_video (synthetic arrays only)."""

from __future__ import annotations

import numpy as np
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.qc.tracking_video import (
    BAD_BEHAV_BGR,
    KEYPOINT_BGR,
    NOT_REPORTED_BGR,
    OFF_BGR,
    REASON_TEXT,
    REMOVED_BGR,
    SHORT_NAME,
    SKELETON,
    STATE_DROPPED,
    STATE_KEPT,
    STATE_MISSING,
    STATE_OFF,
    STATE_REMOVED,
    frame_column,
    hud_text,
    keypoint_states,
    not_reported_banner,
    off_banner,
    removed_banner,
    stage3_removed_masks,
    timeline_strip,
)


def test_tables_cover_the_same_keypoints():
    assert set(KEYPOINT_BGR) == set(SHORT_NAME)
    assert {b for pair in SKELETON for b in pair} <= set(KEYPOINT_BGR)


def test_keypoint_states_kept_dropped_off_missing():
    n = 6
    kp = {
        "nose_tip": {
            "x": np.array([1.0, 1.0, 1.0, np.nan, 1.0, 1.0]),
            "y": np.ones(n),
            "likelihood": np.array([0.9, 0.2, 0.9, 0.9, np.nan, 0.5]),
        },
        "mouse_center": {"x": np.ones(n), "y": np.ones(n), "likelihood": np.full(n, 0.9)},
    }
    off = {"nose_tip": np.array([False, False, True, True, False, False])}
    s = keypoint_states(kp, ["nose_tip", "mouse_center"], off, cutoff=0.5)
    # kept, dropped, off, missing (a NaN coordinate wins), dropped (NaN likelihood),
    # kept at exactly the cut-off
    assert s["nose_tip"].tolist() == [
        STATE_KEPT,
        STATE_DROPPED,
        STATE_OFF,
        STATE_MISSING,
        STATE_DROPPED,
        STATE_KEPT,
    ]
    assert s["nose_tip"].dtype == np.int8
    # the reference keypoint has no mask and is never "off"
    assert (s["mouse_center"] == STATE_KEPT).all()


def test_frame_column_spreads_frames_evenly():
    cols = frame_column(1000, 10)
    assert cols[0] == 0 and cols[-1] == 9 and np.bincount(cols).tolist() == [100] * 10
    # fewer frames than columns: each frame gets its own column, none out of range
    few = frame_column(3, 10)
    assert few.tolist() == [0, 3, 6]
    assert frame_column(0, 10).size == 0 and frame_column(5, 0).size == 0


def test_timeline_strip_marks_off_dark_and_bad_behav():
    n, width = 1000, 10
    off = np.zeros(n, bool)
    off[200:230] = True  # 30 % of column 2: full height
    off[500:503] = True  # 3 % of column 5: a short bar
    light = np.ones(n, bool)
    light[700:800] = False  # column 7 dark
    bad = np.zeros(n, bool)
    bad[900:] = True  # column 9 bad_behav
    strip = timeline_strip(off, light, bad, width)
    assert strip.shape == (22, width, 3) and strip.dtype == np.uint8
    red = (strip == OFF_BGR).all(axis=2).sum(axis=0)
    assert red[2] == 16 and 0 < red[5] < red[2] and red[0] == 0
    assert tuple(strip[0, 7]) == (28, 28, 28) and tuple(strip[0, 0]) == (46, 46, 46)
    assert tuple(strip[-1, 9]) == BAD_BEHAV_BGR and tuple(strip[-1, 0]) == (46, 46, 46)
    # light and bad_behav arrays shorter than the session are padded as "off" / "not bad"
    short = timeline_strip(off, light[:500], bad[:500], width)
    assert tuple(short[-1, 9]) != BAD_BEHAV_BGR
    assert timeline_strip([], [], [], width).shape == (22, width, 3)


def test_hud_text_and_banner():
    assert hud_text("s1", 0, 30.0, True, False) == "s1   00:00.0   frame 0   lights ON "
    t = hud_text("s1", 19614, 30.0, False, True)
    assert "10:53.8" in t and "frame 19,614" in t and "lights OFF" in t and t.endswith("bad_behav")
    assert hud_text("s1", 10, 0.0, True, False).startswith("s1   00:00.0")
    assert off_banner({"nose_tip": STATE_KEPT, "tail_base": STATE_DROPPED}) is None
    banner = off_banner({"nose_tip": STATE_OFF, "tail_base": STATE_OFF, "neck": STATE_KEPT})
    assert banner == "KEPT BY STAGE 3 BUT OFF THE MOUSE: nose, tail base"
    assert off_banner({"other": STATE_OFF}).endswith("other")


@given(n=st.integers(1, 5000), width=st.integers(1, 400), seed=st.integers(0, 20))
@settings(max_examples=50, deadline=None)
def test_timeline_strip_properties(n, width, seed):
    rng = np.random.default_rng(seed)
    off = rng.random(n) < 0.1
    cols = frame_column(n, width)
    assert cols.min() >= 0 and cols.max() <= width - 1 and (np.diff(cols) >= 0).all()
    strip = timeline_strip(off, rng.random(n) < 0.5, rng.random(n) < 0.1, width)
    red_cols = (strip == OFF_BGR).all(axis=2).any(axis=0)
    # a column is marked exactly when it holds an off-mouse frame
    expect = np.zeros(width, bool)
    expect[cols[off]] = True
    assert (red_cols == expect).all()


def test_keypoint_states_removed_takes_precedence_over_off():
    n = 5
    kp = {
        "nose_tip": {
            "x": np.array([1.0, 1.0, 1.0, np.nan, 1.0]),
            "y": np.ones(n),
            "likelihood": np.full(n, 0.9),
        }
    }
    off = {"nose_tip": np.array([False, True, True, True, False])}
    removed = {"nose_tip": np.array([False, False, True, True, False])}
    s = keypoint_states(kp, ["nose_tip"], off, 0.5, removed)
    assert s["nose_tip"].tolist() == [
        STATE_KEPT,
        STATE_OFF,
        STATE_REMOVED,
        STATE_MISSING,
        STATE_KEPT,
    ]
    # without the masks, or for a keypoint without a mask, nothing is "removed"
    assert STATE_REMOVED not in keypoint_states(kp, ["nose_tip"], off, 0.5)["nose_tip"]
    assert STATE_REMOVED not in keypoint_states(kp, ["nose_tip"], off, 0.5, {})["nose_tip"]


def _pose_ds(n: int = 10) -> xr.Dataset:
    names = ["nose_tip", "neck", "mid_back", "mouse_center", "tail_base", "extra"]
    x0 = {"nose_tip": 140.0, "neck": 120.0, "mid_back": 105.0, "mouse_center": 95.0,
          "tail_base": 75.0, "extra": 100.0}  # fmt: skip
    pos = np.zeros((n, 2, len(names), 1))
    for i, b in enumerate(names):
        pos[:, 0, i, 0] = x0[b]
        pos[:, 1, i, 0] = 200.0
    coords = {"time": np.arange(n, dtype=float), "individuals": ["mouse"], "keypoints": names}
    return xr.Dataset(
        {
            "position": xr.DataArray(
                pos,
                dims=["time", "space", "keypoints", "individuals"],
                coords={**coords, "space": ["x", "y"]},
            ),
            "confidence": xr.DataArray(
                np.ones((n, len(names), 1)),
                dims=["time", "keypoints", "individuals"],
                coords=coords,
            ),
        }
    )


def test_stage3_removed_masks_marks_only_what_the_distance_filter_removes():
    ds = _pose_ds(10)
    # frames 2..4: nose far away, confident; frames 6..7: nose far away, low likelihood
    ds.position.loc[{"keypoints": "nose_tip", "space": "x", "time": slice(2, 4)}] = 900.0
    ds.position.loc[{"keypoints": "nose_tip", "space": "x", "time": slice(6, 7)}] = 900.0
    ds.confidence.loc[{"keypoints": "nose_tip", "time": slice(6, 7)}] = 0.1
    masks = stage3_removed_masks(ds, ["nose_tip", "neck", "left_ear"], cutoff=0.5, max_dist_px=120)
    assert set(masks) == {"nose_tip", "neck"}  # left_ear is not in the pose file
    assert masks["nose_tip"].tolist() == [False, False, True, True, True] + [False] * 5
    assert masks["nose_tip"].dtype == bool and not masks["neck"].any()
    # a wide limit removes nothing
    wide = stage3_removed_masks(ds, ["nose_tip"], cutoff=0.5, max_dist_px=5000)
    assert not wide["nose_tip"].any()


def test_timeline_strip_removed_bars_lie_under_the_off_bars():
    n, width = 1000, 10
    off = np.zeros(n, bool)
    off[200:203] = True  # column 2: short red bar
    removed = np.zeros(n, bool)
    removed[200:230] = True  # column 2: full-height bar underneath
    removed[500:530] = True  # column 5: only removed
    strip = timeline_strip(off, np.ones(n, bool), np.zeros(n, bool), width, removed=removed)
    red = (strip == OFF_BGR).all(axis=2).sum(axis=0)
    amber = (strip == REMOVED_BGR).all(axis=2).sum(axis=0)
    assert amber[5] == 16 and red[5] == 0
    assert 0 < red[2] < 16 and red[2] + amber[2] == 16
    assert amber[0] == 0
    # without the argument the strip is as before
    plain = timeline_strip(off, np.ones(n, bool), np.zeros(n, bool), width)
    assert not (plain == REMOVED_BGR).all(axis=2).any()


def test_removed_banner():
    assert removed_banner({"nose_tip": STATE_KEPT, "neck": STATE_OFF}) is None
    banner = removed_banner({"nose_tip": STATE_REMOVED, "tail_base": STATE_REMOVED})
    assert banner == "REMOVED BY STAGE 3, OFF THE MOUSE: nose, tail base"


def test_not_reported_banner_and_reason_text_match_the_stage3_codes():
    from hm2p.kinematics import plausibility as pl

    assert set(REASON_TEXT) == set(pl.REASON_NAMES) - {pl.REASON_OK}
    assert not_reported_banner(0, 0, 0) is None
    assert (
        not_reported_banner(pl.REASON_EXCURSION, 0, pl.REASON_SPEED)
        == "NOT REPORTED BY STAGE 3: head direction (jump and back), body position (too fast)"
    )
    assert not_reported_banner(0, pl.REASON_TOO_FEW, 0).endswith(
        "head position (too few keypoints)"
    )
    assert not_reported_banner(9, 0, 0).endswith("head direction (9)")


def test_timeline_strip_marks_columns_where_head_direction_is_not_reported():
    n, width = 1000, 10
    nr = np.zeros(n, bool)
    nr[100:150] = True  # half of column 1
    nr[300:310] = True  # a tenth of column 3: below the share
    strip = timeline_strip(
        np.zeros(n, bool), np.ones(n, bool), np.zeros(n, bool), width, not_reported=nr
    )
    top = (strip[:4] == NOT_REPORTED_BGR).all(axis=2).all(axis=0)
    assert top.tolist() == [False, True] + [False] * 8
    assert tuple(strip[5, 1]) == (46, 46, 46)  # only the top four rows
