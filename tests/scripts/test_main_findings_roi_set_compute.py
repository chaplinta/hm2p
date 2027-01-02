"""Tests of scripts/main_findings/roi_set/compute.py on a small simulated recording."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

FOLDER = Path(__file__).resolve().parents[2] / "scripts" / "main_findings"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"roi_set_{name}", FOLDER / f"roi_set/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rc, sp = _load("compute"), _load("soma_pairs")

REC = dict(
    exp_id="20220101_10_00_00_1", animal="1", celltype="penk", exclude="0", rel="sub-1/ses-2"
)
FPS, N_FRAMES = 10.0, 12000
LIKE = "rejected_cell_like"


@pytest.fixture
def recording(tmp_path: Path, monkeypatch) -> dict:
    """Seven ROIs of 20 minutes. 0: soma; 1: dendrite of it, with two thirds of its transients;
    2: soma over a third of soma 0, same transients; 3: another soma, active on its own;
    4: rejected ROI with the transients of dendrite 1; 5: dendrite of no soma in the image;
    6: piece of soma 0 that stage 1 left out."""
    rng = np.random.default_rng(3)
    own = [
        np.sort(rng.choice(np.arange(20, N_FRAMES - 60, 40), 60, replace=False)) for _ in range(3)
    ]
    frames = [own[0], own[0][::3], own[0], own[1], own[0][::3], own[2], own[0]]
    kernel = np.exp(-np.arange(30) / 5.0)
    dff = rng.normal(0, 0.05, (7, N_FRAMES))
    for r, f in enumerate(frames):
        dff[r] += np.convolve(np.bincount(f, minlength=N_FRAMES), kernel)[:N_FRAMES]
    sync = tmp_path / "sync" / REC["rel"] / "sync.h5"
    sync.parent.mkdir(parents=True)
    raw = rng.normal(100, 1, (7, N_FRAMES))
    with h5py.File(sync, "w") as h:
        h.attrs["fps_imaging"] = FPS
        h["roi_types"] = np.array([0, 1, 0, 0, 2, 1, 0], dtype=np.uint8)
        h["roi_keep"] = np.array([1, 1, 1, 1, 0, 1, 0], dtype=bool)
        h["roi_qc/snr_event"] = np.full(7, 9.0)
        h["roi_qc/decay_tau_s"] = np.full(7, 0.5)
        h["roi_qc/p_soma"] = np.array([0.9, 0.1, 0.99, 0.95, 0.1, 0.1, 0.8])
        h["transients_roi/count"] = np.array([f.size for f in frames])
        h["bad_frames"] = np.zeros(N_FRAMES, dtype=bool)
        h["frame_times"] = np.arange(N_FRAMES) / FPS
        h["transients_roi/noise_sd"] = np.full(7, 0.05)
        h["dff"], h["F_raw"] = dff, raw
        at = np.concatenate(frames).astype(float)
        h["transients/roi"] = np.repeat(np.arange(7), [f.size for f in frames])
        h["transients/onset_frame"], h["transients/onset_time"] = at, at / FPS
        h["transients/amplitude"] = np.ones(at.size)
    plane = tmp_path / "s2p" / REC["rel"] / "suite2p" / "plane0"
    plane.mkdir(parents=True)
    np.save(plane / "F.npy", raw)
    np.savez(plane / "hm2p_roi_flags.npz", part_of=np.array([-1, -1, -1, -1, -1, -1, 0]))
    stat = []
    for y, x in (
        (100, 100),
        (100, 130),
        (106, 100),
        (300, 300),
        (100, 140),
        (400, 100),
        (98, 100),
    ):
        yy, xx = np.mgrid[y - 4 : y + 5, x - 4 : x + 5]
        stat.append({"ypix": yy.ravel(), "xpix": xx.ravel(), "med": (y, x)})
    np.save(plane / "stat.npy", np.array(stat, dtype=object))
    image = rng.random((512, 512))
    ops = {"Ly": 512, "Lx": 512, "meanImgE": image, "max_proj": image}
    np.save(plane / "ops.npy", np.array(ops, dtype=object))
    monkeypatch.setattr(rc, "F", tmp_path)
    monkeypatch.setattr(sp, "F", tmp_path)
    monkeypatch.setattr(sys.modules["pairs"], "S2P", tmp_path / "s2p")
    rois, pairs, pieces = rc.one((0, REC, (0.707, 0.5)))
    pairs["alike"], pairs["link"], rois["stays_roi"] = rc.select(rois, pairs)
    rois["stays"] = rois.stays_roi == rois.roi
    return {"rois": rois, "pairs": pairs, "pieces": pieces, "sync": sync}


def test_one_roi_stays_per_cell(recording) -> None:
    # of somata 0 and 2 the more probable one stays, and takes the dendrite and its process along
    assert recording["rois"].stays_roi.tolist() == [2, 2, 2, 3, 2, 5]


def test_pairs_hold_every_pair_of_somata_and_the_measures(recording) -> None:
    p = recording["pairs"].set_index(["roi_a", "roi_b"])
    assert {(0, 2), (0, 3), (2, 3)} <= set(p.index)
    twice, apart, dend = p.loc[(0, 2)], p.loc[(0, 3)], p.loc[(0, 1)]
    assert twice.link and twice.dist_um == pytest.approx(4.242) and twice.share == 1
    assert twice["corr"] > 0.9 and twice.overlap == pytest.approx(1 / 3)
    assert not apart.alike and apart.dist_um > rc.rs.FAR_UM
    # the share is that of the ROI with fewer transients, whichever comes first
    assert dend.share == 1 and dend.n_joint == 20 and dend.p <= rc.rs.ALPHA
    assert dend.expected < 10


def test_the_analysis_reads_the_set(recording) -> None:
    sync = recording["sync"]
    path = sync.parents[3] / "roi-set" / "rois.csv"
    path.parent.mkdir()
    recording["rois"].to_csv(path, index=False)
    with h5py.File(sync) as h:
        got = rc.read_groups(h)
    assert got.tolist() == ["same_cell", "same_cell", "soma", "soma", "same_cell", "dendrite", ""]


def test_report_counts(recording) -> None:
    out = rc.report(recording["rois"], recording["pairs"])
    assert out["before"] == {"soma": 3, "dendrite": 2, LIKE: 1}
    assert out["stays"] == {"soma": 2, "dendrite": 1, LIKE: 0}
    assert out["goes_into"]["dendrite"] == {"soma": 1, "dendrite": 0, LIKE: 0}
    assert out["soma_pairs"] == {
        "all": 3,
        "near": 1,
        "linked": 1,
        "alike_not_linked": 0,
    }


def test_sweep_is_the_selection_at_every_share(recording) -> None:
    t = rc.sweep(recording["rois"], recording["pairs"], recording["pieces"])
    assert list(zip(t.min_share, t.min_corr, strict=True)) == list(rc.SWEEP)
    assert (t.known_pieces_found == 1).all()
    assert (t.total == 3).all() and (t.soma == 2).all()
    assert (t.somata_alike_with_a_far_soma == 0).all()


def test_excluded_recordings_get_a_set_but_are_not_reported(recording) -> None:
    rois = pd.concat([recording["rois"], recording["rois"].assign(exp_id="x", exclude=1)])
    pairs = pd.concat([recording["pairs"], recording["pairs"].assign(exp_id="x", exclude=1)])
    out = rc.report(rois.reset_index(drop=True), pairs.reset_index(drop=True))
    assert out["recordings"] == 1 and out["before"]["soma"] == 3


def test_pixel_size_has_every_recording_once() -> None:
    um = rc.pixel_size()
    assert len(um) == 26 and all(y > 0 and x > 0 for y, x in um.values())


def test_picture_of_a_pair_of_somata(recording) -> None:
    p = recording["pairs"].set_index(["roi_a", "roi_b"], drop=False)
    assert sp.group_of(p.loc[(0, 2)]) == "linked"
    assert sp.group_of(p.loc[(0, 3)]) == "close, not alike"
    fig, axes = sp.plt.subplots(1, 3)
    sp.draw(axes, p.loc[(0, 2)], REC)
    assert [len(a.lines) for a in axes] == [2, 2, 2]  # an outline or a trace per ROI
    assert "4.2 µm apart" in axes[2].get_title()
    assert len(axes[2].lines[0].get_xdata()) == pytest.approx(sp.SHOW_S * FPS, abs=1)
    sp.plt.close(fig)


def test_pieces_of_stage_1_are_measured_but_are_not_in_the_set(recording) -> None:
    got = recording["pieces"]
    assert got[["roi_a", "roi_b"]].to_numpy().tolist() == [[6, 0]]
    assert got.share.iloc[0] == 1 and got.overlap.iloc[0] == pytest.approx(7 / 9)
    assert 6 not in set(recording["rois"].roi) | set(recording["pairs"].roi_b)
