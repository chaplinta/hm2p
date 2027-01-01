"""Tests of scripts/main_findings/sampling_stats.py on small synthetic arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import sampling_stats as ss  # noqa: E402

from hm2p.analysis.behaviour_mi import plugin_mi  # noqa: E402


def test_conditional_entropy_and_ratio_of_a_known_joint_distribution():
    # rows: place; columns: heading. In place 0 the heading is one of two with equal
    # probability (1 bit), in place 1 it is fixed (0 bits); the places are equally frequent.
    joint = np.array([[2.0, 2.0, 0.0], [0.0, 0.0, 4.0]])
    assert np.isclose(ss.conditional_entropy(joint), 0.5)
    assert np.isclose(ss.entropy(joint.sum(axis=0)), 1.5)  # p = 1/4, 1/4, 1/2
    assert np.isclose(ss.entropy_ratio(joint), 0.5 / 1.5)
    assert np.isclose(ss.mutual_information(joint), 1.0)


def test_entropy_ratio_at_its_two_ends():
    independent = np.outer([1.0, 3.0], [2.0, 2.0, 4.0])
    assert np.isclose(ss.entropy_ratio(independent), 1.0)
    assert np.isclose(ss.mutual_information(independent), 0.0)
    assert np.isclose(ss.entropy_ratio(np.diag([5.0, 1.0, 2.0])), 0.0)
    assert np.isnan(ss.entropy_ratio(np.array([[3.0, 0.0], [2.0, 0.0]])))


def test_joint_counts_and_mutual_information_agree_with_plugin_mi():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 500)
    b = (a + rng.integers(0, 2, 500)) % 5
    a[:10] = -1  # frames without a label are left out
    joint = ss.joint_counts(a, b, 4, 5)
    assert joint.sum() == 490 and joint.shape == (4, 5)
    assert np.isclose(ss.mutual_information(joint), plugin_mi(a, b))


def test_null_values_pair_each_frame_with_the_shifted_one():
    rng = np.random.default_rng(1)
    b = rng.integers(0, 6, 400)
    a = np.roll(b, -7)  # a leads b by 7 frames
    null = ss.null_values(a, b, 6, 6, [7, 150], ss.mutual_information)
    assert np.isclose(null[0], ss.entropy(np.bincount(b)))  # shift 7 lines them up again
    assert null[1] < 0.2


def test_shift_offsets_leave_out_short_shifts_and_multiples_of_the_light_period():
    t = np.arange(9600) / 10.0  # 16 min (8 light periods) at 10 Hz, no frame left out
    k = ss.shift_offsets(t, 10.0, 20000, np.random.default_rng(2))
    assert np.unique(k).size == k.size
    assert k.min() >= 600 and k.max() <= 9000  # 60 s or more either way
    # without the 10 s either side of 120, 240, ... s, and every other shift is there
    every = np.arange(600, 9001)
    from_multiple = np.abs((every / 10.0 + 60.0) % 120.0 - 60.0)
    assert not np.isin(every[from_multiple < 9.9], k).any()
    assert np.isin(every[from_multiple > 10.1], k).all()
    assert ss.shift_offsets(t, 10.0, 50, np.random.default_rng(2)).size == 50


def test_shift_offsets_judge_a_shift_by_the_pairs_it_makes():
    # 15 min: a shift by 780 s wraps most frames round the end, where they meet frames 120 s
    # away, so it keeps the phase of the lights and is left out; a shift by 840 s pairs most
    # frames with one 60 s away and is kept
    t = np.arange(9000) / 10.0
    k = ss.shift_offsets(t, 10.0, 20000, np.random.default_rng(4))
    assert 7800 not in k and 8400 in k


def test_shift_offsets_use_the_time_between_paired_frames_of_one_light_condition():
    # frames of the lit minutes only, joined end to end: 600 frames per stretch of light
    t_all = np.arange(12000) / 10.0
    t = t_all[(t_all % 120.0) < 60.0]
    k = ss.shift_offsets(t, 10.0, 10000, np.random.default_rng(3))
    # a shift by one, two, ... stretches of light is a shift by a multiple of 120 s
    assert not np.isin([600, 1200, 1800, 5400], k).any()
    assert np.isin([900, 1500], k).all()  # half a stretch more: the frames are 30 s apart in phase


def test_passes_on_a_short_sequence():
    #                 0  1  2  3  4  5  6   7   8  9 10 11 12
    square = np.array([3, 3, 5, 3, 3, 7, 7, -1, -1, 7, 3, 3, 3])
    t = np.arange(13) * 0.4
    start, stop, sq = ss.passes(square, t, join_s=1.0)
    # square 3: back after one frame elsewhere (0.8 s), one pass; back again after 2.4 s, a second
    # square 7: two frames without position (1.2 s) make two passes
    assert list(zip(start, stop, sq, strict=True)) == [
        (0, 5, 3),
        (2, 3, 5),
        (5, 7, 7),
        (9, 10, 7),
        (10, 13, 3),
    ]
    start, stop, sq = ss.passes(square, t, join_s=0.0)  # plain runs
    assert list(sq) == [3, 5, 3, 7, 7, 3]
    assert ss.passes(np.array([], dtype=int), np.array([]))[0].size == 0
    assert ss.passes(np.array([-1, -1]), np.array([0.0, 0.1]))[0].size == 0


def test_pass_quadrants_mean_heading_across_the_wrap_and_frames_in_use():
    square = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0])
    heading = np.array([350.0, 10.0, 20.0, 80.0, 100.0, 190.0, 170.0, 265.0, np.nan, 275.0])
    t = np.arange(10) * 2.0  # 2 s per frame: nothing is joined
    start, stop, sq = ss.passes(square, t)
    use = np.ones(10, dtype=bool)
    by_mean, by_frames = ss.pass_quadrants(start, stop, sq, square, heading, use, 2)
    # square 0: a pass with mean heading near 7 deg (quadrant 0) and one near 270 (quadrant 3)
    # square 1: headings 80, 100, 190, 170: the mean is 135 deg, the boundary of quadrants 1, 2
    assert by_mean[0].tolist() == [1, 0, 0, 1]
    assert by_mean[1].sum() == 1
    assert by_frames.tolist() == [[1, 0, 0, 1], [0, 1, 1, 0]]
    use[[0, 1, 2]] = False  # the first pass has no frame in use and is not counted
    by_mean, by_frames = ss.pass_quadrants(start, stop, sq, square, heading, use, 2)
    assert by_mean[0].tolist() == [0, 0, 0, 1] and by_frames[0].tolist() == [0, 0, 0, 1]


def test_pass_quadrants_of_a_joined_pass_use_its_own_square_only():
    square = np.array([2, 2, 4, 2, 2])
    heading = np.array([0.0, 0.0, 180.0, 0.0, 0.0])
    start, stop, sq = ss.passes(square, np.arange(5) * 0.1)
    by_mean, _ = ss.pass_quadrants(start, stop, sq, square, heading, np.ones(5, bool), 5)
    assert by_mean[2].tolist() == [1, 0, 0, 0] and by_mean[4].tolist() == [0, 0, 1, 0]


def test_quadrant_boundaries():
    assert ss.quadrant([0.0, 44.9, 45.0, 135.0, 225.0, 314.9, 315.0, -10.0, np.nan]).tolist() == [
        0,
        0,
        1,
        2,
        3,
        3,
        0,
        0,
        -1,
    ]
