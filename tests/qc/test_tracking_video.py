"""Tests for hm2p.qc.tracking_video (synthetic arrays only)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.qc.tracking_video import (
    BAD_BEHAV_BGR,
    KEYPOINT_BGR,
    OFF_BGR,
    SHORT_NAME,
    SKELETON,
    STATE_DROPPED,
    STATE_KEPT,
    STATE_MISSING,
    STATE_OFF,
    frame_column,
    hud_text,
    keypoint_states,
    off_banner,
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
