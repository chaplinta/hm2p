"""Tests for hm2p.extraction.roi_flags (synthetic ROIs and traces only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.extraction import roi_flags as rf

FPS = 10.0
SHAPE = (60, 80)


def _disk(cy: int, cx: int, r: float, r_in: float = -1.0, skew: float = 5.0) -> dict:
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    d = np.hypot(yy - cy, xx - cx)
    m = (d <= r) & (d > r_in)
    return {"ypix": yy[m], "xpix": xx[m], "skew": skew}


def _trace(rng, starts, n: int = 3000, amp: float = 5.0) -> np.ndarray:
    x = rng.normal(0, 0.2, n)
    for s in starts:
        x[s : s + 40] += amp * np.exp(-np.arange(40) / 12.0)
    return x


def _probs(labels) -> np.ndarray:
    p = np.full((len(labels), 3), 0.05)
    p[np.arange(len(labels)), labels] = 0.9
    return p


def test_one_second_means_and_correlation():
    x = np.arange(25, dtype=float)[None, :]
    np.testing.assert_allclose(rf.one_second_means(x, 10.0), [[4.5, 14.5]])
    assert rf.one_second_means(x, 100.0).shape == (1, 0)
    rng = np.random.default_rng(0)
    a = _trace(rng, [200, 900, 1700])
    corr = rf.trace_correlation(
        np.stack([a, a + rng.normal(0, 0.05, a.size), np.ones(a.size)]), FPS
    )
    assert corr[0, 1] > 0.95 and np.isnan(corr[0, 2]) and np.isnan(corr[2, 2])
    assert np.isnan(rf.trace_correlation(np.zeros((2, 15)), FPS)).all()


def test_soma_flags_only_mark_soma():
    labels = np.array([1, 1, 1, 2, 0])
    probs = np.array(
        [[0.1, 0.9, 0], [0.3, 0.6, 0.1], [0.05, 0.95, 0], [0.1, 0.3, 0.6], [0.9, 0.1, 0]]
    )
    low_p, low_s = rf.soma_flags(labels, probs, skew=[4.0, 4.0, 0.2, 0.1, 0.1])
    np.testing.assert_array_equal(low_p, [False, True, False, False, False])
    np.testing.assert_array_equal(low_s, [False, False, True, False, False])
    # a missing skew does not flag
    assert not rf.soma_flags([1], [[0, 1, 0]], [np.nan])[1][0]


def test_pieces_of_soma_ring_crescent_duplicate_and_bystanders():
    rng = np.random.default_rng(1)
    cell = _trace(rng, [300, 1200, 2100])
    other = _trace(rng, [700, 1600, 2500])
    noise = lambda: rng.normal(0, 0.05, cell.size)  # noqa: E731
    stat = [
        _disk(20, 20, 6),  # 0 soma
        _disk(20, 20, 9, r_in=6),  # 1 dendrite: ring round soma 0, same trace
        _disk(20, 30, 4),  # 2 dendrite: beside soma 0 but another trace
        _disk(45, 60, 6),  # 3 soma, far away, same trace as soma 0
        _disk(20, 21, 4),  # 4 soma: smaller, inside soma 0, another trace (shared pixels)
        _disk(45, 20, 5),  # 5 artefact on nothing
    ]
    labels = np.array([1, 2, 2, 1, 1, 0])
    traces = np.stack(
        [cell + noise(), cell + noise(), other, cell + noise(), other + noise(), noise()]
    )
    corr = rf.trace_correlation(traces, FPS)
    probs = _probs(labels)
    probs[0, 1] = 0.95
    part = rf.pieces_of_soma(stat, labels, probs, corr, SHAPE)
    # ring follows the soma; the small soma shares its pixels with soma 0
    np.testing.assert_array_equal(part, [-1, 0, -1, -1, 0, -1])
    # no soma, no pieces
    assert (rf.pieces_of_soma(stat, np.array([2, 2, 2, 2, 2, 0]), probs, corr, SHAPE) == -1).all()
    # a missing correlation is no agreement: only the shared pixels count
    nan = np.full_like(corr, np.nan)
    np.testing.assert_array_equal(
        rf.pieces_of_soma(stat, labels, probs, nan, SHAPE), [-1, -1, -1, -1, 0, -1]
    )


def test_of_two_somas_the_more_probable_one_is_kept():
    stat = [_disk(30, 30, 12), _disk(30, 30, 6), _disk(30, 30, 6)]
    corr = np.ones((3, 3))
    labels = np.array([1, 1, 0])
    probs = _probs(labels)
    probs[0, 1], probs[1, 1] = 0.55, 0.96  # the halo is larger but the less likely soma
    np.testing.assert_array_equal(rf.pieces_of_soma(stat, labels, probs, corr, SHAPE), [1, -1, -1])
    probs[1, 1] = 0.55  # equal: the lower index is kept
    np.testing.assert_array_equal(rf.pieces_of_soma(stat, labels, probs, corr, SHAPE), [-1, 0, -1])
    # a chain ends at the most probable soma
    labels[2] = 1
    probs[:, 1] = [0.5, 0.7, 0.9]
    np.testing.assert_array_equal(rf.pieces_of_soma(stat, labels, probs, corr, SHAPE), [2, 2, -1])


def test_processes_and_edges_of_a_soma():
    def line(y0: int, y1: int, x0: int, x1: int) -> dict:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        return {"ypix": yy.ravel(), "xpix": xx.ravel(), "skew": 5.0}

    soma = _disk(30, 30, 8)
    crossing = line(29, 32, 20, 41)  # thin, mostly on the soma
    leaving = line(29, 32, 34, 75)  # starts on the soma and runs away from it
    edge = line(24, 37, 36, 40)  # a band along the edge, half on the soma
    neighbour = _disk(30, 43, 6)  # another cell, touching

    def part(roi: dict, p_dend: float, r: float = 0.8, label: int = 2) -> int:
        lab = np.array([1, label])
        probs = np.array([[0.05, 0.95, 0.0], [1 - p_dend, 0.0, p_dend]])
        if label == 1:
            probs[1] = [0.2, 0.8, 0.0]
        c = np.array([[1.0, r], [r, 1.0]])
        return int(rf.pieces_of_soma([soma, roi], lab, probs, c, SHAPE)[1])

    assert part(crossing, 0.96) == -1  # a likely dendrite that crosses the soma
    assert part(crossing, 0.50) == 0  # the same mask, not clearly a dendrite
    assert part(leaving, 0.50) == -1
    assert part(edge, 0.50) == 0
    assert part(edge, 0.50, r=0.1) == -1
    assert part(neighbour, 0.0, label=1) == -1
    assert part({"ypix": np.array([], int), "xpix": np.array([], int)}, 0.5) == -1


def test_units_join_correlated_rois_and_pieces():
    rng = np.random.default_rng(2)
    a, b = _trace(rng, [300, 1200, 2100]), _trace(rng, [700, 1600, 2500])
    traces = np.stack([a, a + rng.normal(0, 0.05, a.size), b, b * 0 + rng.normal(0, 1, a.size), a])
    labels = np.array([1, 2, 1, 2, 0])  # ROI 4 has soma 0's trace but is an artefact
    probs = _probs(labels)
    corr = rf.trace_correlation(traces, FPS)
    part = np.array([-1, -1, -1, 2, -1])  # ROI 3 is a piece of soma 2 although its trace differs
    unit, primary = rf.units(labels, corr, part, probs)
    np.testing.assert_array_equal(unit, [0, 0, 1, 1, -1])
    np.testing.assert_array_equal(primary, [True, False, True, False, False])
    # a unit without a soma: the dendrite with the highest dendrite probability
    lab2 = np.array([2, 2, 0, 0, 0])
    p2 = _probs(lab2)
    p2[1, 2] = 0.99
    u2, pr2 = rf.units(lab2, corr, np.full(5, -1), p2)
    np.testing.assert_array_equal(u2, [0, 0, -1, -1, -1])
    np.testing.assert_array_equal(pr2, [False, True, False, False, False])


def test_frame_mask_marks_listed_and_lost_frames():
    n = 2000
    bad = np.zeros(n, bool)
    bad[100:120] = True
    corr = np.full(n, 0.04)
    corr[500] = 0.001  # one frame of fast movement: not masked
    corr[1500:] = 0.008  # image lost
    m = rf.frame_mask(bad, corr, n, FPS)
    assert m.dtype == np.uint8 and m.shape == (n,)
    assert (m[100:120] & rf.FRAME_BAD_SUITE2P).all() and m[:100].sum() == 0
    assert m[500] == 0
    assert (m[1510:] & rf.FRAME_LOW_CORR).all() and (m[1400:1490] == 0).all()
    # nothing given: nothing masked; shorter inputs are padded with "keep"
    assert rf.frame_mask(None, None, 10, FPS).sum() == 0
    assert rf.frame_mask(np.ones(4, bool), None, 10, FPS).tolist() == [
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
    ]


@given(st.integers(0, 2**32 - 1), st.integers(5, 400))
@settings(max_examples=30, deadline=None)
def test_frame_mask_properties(seed, n):
    rng = np.random.default_rng(seed)
    bad = rng.random(n) < 0.1
    m = rf.frame_mask(bad, rng.uniform(0.001, 0.05, n), n, FPS)
    assert m.shape == (n,) and set(np.unique(m)) <= {0, 1, 2, 3}
    np.testing.assert_array_equal((m & rf.FRAME_BAD_SUITE2P) > 0, bad)


def test_compute_roi_flags_and_keep():
    rng = np.random.default_rng(3)
    cell = _trace(rng, [300, 1200, 2100])
    stat = [
        _disk(20, 20, 6),  # soma, fine
        _disk(20, 20, 9, r_in=6),  # dendrite ring on it
        _disk(45, 60, 6, skew=0.2),  # soma without transients
        _disk(45, 20, 6),  # soma with a low probability
        _disk(10, 60, 3),  # dendrite, fine
        _disk(50, 40, 4),  # artefact
    ]
    labels = np.array([1, 2, 1, 1, 2, 0])
    probs = _probs(labels)
    probs[3] = [0.3, 0.6, 0.1]
    traces = np.stack(
        [cell, cell + rng.normal(0, 0.05, cell.size)]
        + [_trace(rng, rng.integers(0, 2900, 3)) for _ in range(4)]
    )
    f = rf.compute_roi_flags(stat, labels, probs, traces, FPS, SHAPE)
    assert set(f) == {"low_prob", "low_skew", "part_of", "unit", "unit_primary", "keep"}
    # the soma without transients (2) is a cell; the ring (1) and the doubtful soma (3) are not
    assert f["low_skew"][2]
    np.testing.assert_array_equal(f["keep"], [True, False, True, False, True, False])
    assert f["part_of"][1] == 0 and f["unit"][0] == f["unit"][1] and f["unit"][5] == -1
    empty = rf.compute_roi_flags([], [], np.zeros((0, 3)), np.zeros((0, 100)), FPS, SHAPE)
    assert all(len(v) == 0 for v in empty.values())


def test_flag_session_writes_files(tmp_path: Path):
    rng = np.random.default_rng(4)
    n_frames = 1500
    stat = np.array([_disk(20, 20, 6), _disk(20, 20, 9, r_in=6), _disk(45, 60, 5)], dtype=object)
    event = np.zeros(n_frames)
    for s in (200, 700, 1200):
        event[s : s + 60] += 80 * np.exp(-np.arange(60) / 15.0)
    fneu = 50 + rng.normal(0, 1, (3, n_frames))
    cell = 100 + rng.normal(0, 1, (3, n_frames))
    cell[:2] += event
    labels = np.array([1, 2, 0], dtype=np.int8)
    corr_xy = np.full(n_frames, 0.04)
    corr_xy[1200:] = 0.005
    np.save(tmp_path / "stat.npy", stat, allow_pickle=True)
    np.save(tmp_path / "roi_class.npy", labels)
    np.save(tmp_path / "roi_class_prob.npy", _probs(labels).astype(np.float32))
    np.save(tmp_path / "F.npy", (cell + 0.7 * fneu).astype(np.float32))
    np.save(tmp_path / "Fneu.npy", fneu.astype(np.float32))
    bad = np.zeros(n_frames, bool)
    bad[:10] = True
    ops = {"Ly": SHAPE[0], "Lx": SHAPE[1], "badframes": bad, "corrXY": corr_xy}
    np.save(tmp_path / "ops.npy", np.array(ops, dtype=object), allow_pickle=True)
    assert rf.read_frame_mask(tmp_path) is None
    counts = rf.flag_session(tmp_path, FPS)
    assert counts["n_keep_soma"] == 1 and counts["n_keep_dend"] == 0 and counts["n_pieces"] == 1
    assert counts["n_units"] == 1 and counts["masked_frac"] == pytest.approx(0.2, abs=0.02)
    flags = np.load(tmp_path / rf.FLAGS_FILE)
    np.testing.assert_array_equal(flags["part_of"], [-1, 0, -1])
    mask = rf.read_frame_mask(tmp_path)
    assert mask is not None and mask[:10].tolist() == [1] * 10 and mask[1300] == rf.FRAME_LOW_CORR


def test_frames_to_use_leaves_out_masked_frames():
    bad = np.zeros(1000, bool)
    bad[900:] = True
    good = rf.frames_to_use({"badframes": bad}, 1000, FPS)
    np.testing.assert_array_equal(good, ~bad)
    assert rf.frames_to_use(None, 50, FPS).all()
    # too little left: use everything
    assert rf.frames_to_use({"badframes": np.ones(1000, bool)}, 1000, FPS).all()


def test_masked_jump_does_not_hide_a_trace_without_transients(tmp_path: Path):
    rng = np.random.default_rng(5)
    n = 1500
    f = 100 + rng.normal(0, 1, (2, n))
    f[:, -5:] += 5000  # a jump in frames marked bad
    labels = np.array([1, 1], dtype=np.int8)
    bad = np.zeros(n, bool)
    bad[-10:] = True
    stat = np.array([_disk(20, 20, 6), _disk(45, 60, 5)], dtype=object)
    for s in stat:
        s["skew"] = 30.0  # what Suite2p stores with the jump included
    np.save(tmp_path / "stat.npy", stat, allow_pickle=True)
    np.save(tmp_path / "roi_class.npy", labels)
    np.save(tmp_path / "roi_class_prob.npy", _probs(labels).astype(np.float32))
    np.save(tmp_path / "F.npy", f.astype(np.float32))
    np.save(tmp_path / "Fneu.npy", np.full((2, n), 10, np.float32))
    ops = {"Ly": SHAPE[0], "Lx": SHAPE[1], "badframes": bad, "corrXY": np.full(n, 0.04)}
    np.save(tmp_path / "ops.npy", np.array(ops, dtype=object), allow_pickle=True)
    assert rf.flag_session(tmp_path, FPS)["n_low_skew"] == 2


def test_keep_rois_and_read_keep(tmp_path: Path):
    labels = np.array([1, 1, 1, 2, 2, 0])
    low = np.array([False, True, False, False, False, False])
    part = np.array([-1, -1, 0, -1, 0, -1])
    want = [True, False, False, True, False, False]
    np.testing.assert_array_equal(rf.keep_rois(labels, low, part), want)
    with pytest.raises(ValueError, match="lengths differ"):
        rf.keep_rois(labels, low[:-1], part)
    assert rf.read_keep(tmp_path) is None
    np.save(tmp_path / "roi_class.npy", labels)
    # a file written under the earlier rule: its own "keep" is not used
    np.savez(tmp_path / rf.FLAGS_FILE, low_prob=low, part_of=part, keep=np.zeros(6, bool))
    np.testing.assert_array_equal(rf.read_keep(tmp_path), want)
