"""Tests for hm2p.pose.video_frames."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.pose.video_frames import pose_frame_times, source_frames


def camera(n: int, fps: float = 100.0, start: float = 2.5) -> np.ndarray:
    return start + np.arange(n) / fps


def test_first_frames_as_measured_with_ffmpeg() -> None:
    # frame checksums of `ffmpeg -r 30` on two 100 fps videos, 2026-12-25
    assert source_frames(12, 100, 30).tolist() == [0, 1, 2, 6, 9, 12, 16, 19, 22, 26, 29, 32]


def test_same_rate_keeps_every_frame() -> None:
    assert source_frames(5, 30, 30).tolist() == [0, 1, 2, 3, 4]
    assert source_frames(0, 100, 30).tolist() == []


@pytest.mark.parametrize("args", [(-1, 100, 30), (5, 30, 100), (5, 100, 0)])
def test_impossible_rates_raise(args: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        source_frames(*args)


@given(n=st.integers(2, 3000), src=st.integers(20, 200), out=st.integers(5, 60))
@settings(max_examples=60, deadline=None)
def test_kept_frames_increase_at_the_ratio_of_the_rates(n: int, src: int, out: int) -> None:
    if out > src:
        return
    k = source_frames(n, src, out)
    assert np.all(np.diff(k) >= 1)
    # the output runs ahead of the input by at most 1.1 output frames plus one input frame
    lag = np.arange(n) - k * out / src
    assert np.all(lag[2:] > -1e-9) and np.all(lag <= 1.1 + out / src + 1e-9)


def test_pose_on_every_camera_frame() -> None:
    t, source = pose_frame_times(camera(50), 50)
    assert source == "camera"
    np.testing.assert_array_equal(t, camera(50))


def test_times_of_the_30_fps_copy() -> None:
    t, source = pose_frame_times(camera(187131), 56141)  # lengths of one recording
    assert source == "ffmpeg"
    np.testing.assert_allclose(t[:5], 2.5 + np.array([0, 1, 2, 6, 9]) / 100)
    # 40 ms earlier than an even spread at the start of the recording
    even = camera(187131)[np.round(np.linspace(0, 187130, 56141)).astype(int)]
    assert np.median(even[10:1000] - t[10:1000]) == pytest.approx(0.04, abs=0.006)
    assert np.all(np.diff(t) > 0)


@pytest.mark.parametrize("extra", [-1, 0, 1])
def test_one_frame_more_or_less_is_allowed(extra: int) -> None:
    n = int(np.count_nonzero(source_frames(200, 100, 30) < 500))
    t, source = pose_frame_times(camera(500), n + extra)
    assert source == "ffmpeg" and len(t) == n + extra
    assert np.all(np.diff(t) > 0)


def test_other_lengths_are_spread_evenly_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        t, source = pose_frame_times(camera(1000), 100)
    assert source == "even" and "spread evenly" in caplog.text
    assert t[0] == camera(1000)[0] and t[-1] == camera(1000)[-1]


def test_more_pose_than_camera_frames_raises() -> None:
    with pytest.raises(ValueError, match="only 10 camera frames"):
        pose_frame_times(camera(10), 11)
