"""Tests for scripts/reports/render_tracking_qc_videos.py (synthetic images only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "reports"))

import render_tracking_qc_videos as rtv  # noqa: E402

from hm2p.qc import tracking_video as tv  # noqa: E402


def test_session_dirs_and_video_path():
    assert rtv.session_dirs("20220804_11_21_59_1117646") == ("sub-1117646", "ses-20220804T112159")
    p = rtv.video_path(Path("/x"), "20220804_11_21_59_1117646")
    assert p == Path("/x/tracking-20220804_11_21_59_1117646.mp4")


def test_provenance_path_is_beside_the_video():
    assert rtv.provenance_path(Path("/x/tracking-e.mp4")) == Path("/x/tracking-e.provenance.json")


def test_background_video_is_the_cropped_overhead_video(tmp_path):
    exp_id = "20220804_11_21_59_1117646"
    behav = tmp_path / "rawdata" / "sub-1117646" / "ses-20220804T112159" / "behav"
    behav.mkdir(parents=True)
    (behav / "x_side_left.camera.mp4").touch()
    with pytest.raises(FileNotFoundError):
        rtv.background_video(tmp_path, exp_id)
    (behav / "x_overhead.camera-cropped.mp4").touch()
    assert rtv.background_video(tmp_path, exp_id).name == "x_overhead.camera-cropped.mp4"


def test_champion_pose_file_is_that_of_the_current_model(tmp_path):
    exp_id = "20220804_11_21_59_1117646"
    pose = tmp_path / "pose" / "sub-1117646" / "ses-20220804T112159"
    pose.mkdir(parents=True)
    for snap in (100, 180):
        (pose / f"v_snapshot_best-{snap}.h5").touch()
    manifest = tmp_path / "dlc-champion.json"
    manifest.write_text(json.dumps({"champion_id": "dlc-20990101-net-snap100"}))
    path, champion = rtv.champion_pose_file(tmp_path, exp_id)
    assert path.name == "v_snapshot_best-100.h5" and champion == "dlc-20990101-net-snap100"


def test_load_session_refuses_kinematics_of_another_model(tmp_path, monkeypatch):
    import h5py

    from tests.qc.test_frames import _mouse

    exp_id = "20220804_11_21_59_1117646"
    n = 40
    kin = tmp_path / "kinematics.h5"
    with h5py.File(kin, "w") as f:
        for name in ("x_head_mm", "y_head_mm", "hd_deg"):
            f[name] = np.zeros(n)
        for name in ("light_on", "bad_behav"):
            f[name] = np.zeros(n, bool)
        f.attrs.update(scale_mm_per_px=0.8, dlc_champion_id="dlc-old-snap1")
    monkeypatch.setattr(
        rtv, "champion_pose_file", lambda m, e: (Path("v_snapshot_best-2.h5"), "dlc-new-snap2")
    )
    kp = _mouse(n=n)
    ds = _dataset(kp)
    monkeypatch.setattr("hm2p.kinematics.compute.load_pose_dataset", lambda p, t: ds)
    with pytest.raises(ValueError, match="dlc-old-snap1"):
        rtv.load_session(tmp_path, exp_id, kin)
    with h5py.File(kin, "a") as f:
        f.attrs["dlc_champion_id"] = "dlc-new-snap2"
    s = rtv.load_session(tmp_path, exp_id, kin)
    assert s["champion_id"] == "dlc-new-snap2" and s["pose_file"] == "v_snapshot_best-2.h5"
    assert set(s["states"]) == set(s["parts"]) and s["scale"] == 0.8
    assert (s["reasons"]["hd_reason"] == 0).all()  # absent in the file


def _dataset(kp):
    """Keypoint dict as a movement-style dataset with one individual."""
    import xarray as xr

    names = list(kp)
    pos = np.stack([np.stack([kp[b]["x"], kp[b]["y"]]) for b in names], axis=-1)
    conf = np.stack([kp[b]["likelihood"] for b in names], axis=-1)
    dims = ("time", "space", "keypoints", "individuals")
    return xr.Dataset(
        {
            "position": (dims, pos.transpose(1, 0, 2)[..., None]),
            "confidence": (("time", "keypoints", "individuals"), conf[..., None]),
        },
        coords={
            "time": np.arange(pos.shape[1]) / 30,
            "space": ["x", "y"],
            "keypoints": names,
            "individuals": ["mouse"],
        },
    )


def test_all_sessions_lists_every_row_of_the_sheet():
    ids = rtv.all_sessions()
    assert len(ids) == len(set(ids)) >= 26
    assert all(len(i.split("_")) == 5 for i in ids)


def test_draw_overlay_marks_kept_dropped_and_off_keypoints():
    pytest.importorskip("cv2")
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    pts = {
        "mouse_center": (150, 100),
        "nose_tip": (170, 100),
        "tail_base": (20, 20),
        "neck": (160, 120),
    }
    states = {
        "mouse_center": tv.STATE_KEPT,
        "nose_tip": tv.STATE_KEPT,
        "tail_base": tv.STATE_OFF,
        "neck": tv.STATE_DROPPED,
    }
    rtv.draw_overlay(img, pts, states, head=(165, 100), hd_vec=(1.0, 0.0))
    # kept keypoint: filled with its colour; dropped: a ring, centre left black
    assert tuple(img[100, 150]) == tv.KEYPOINT_BGR["mouse_center"]
    assert tuple(img[120, 160]) == (0, 0, 0)
    assert img[115:126, 155:166].any()  # the ring (anti-aliased, so not the exact colour)
    # off the mouse: red disc, a red line from the body centre, and a red frame
    assert tuple(img[20, 20]) == tv.OFF_BGR
    assert tuple(img[60, 85]) == tv.OFF_BGR  # midpoint of the line
    assert tuple(img[1, 150]) == tv.OFF_BGR and tuple(img[198, 150]) == tv.OFF_BGR
    # head direction arrow reaches to the right of the head ring
    assert img[100, 190:200].any()


def test_draw_overlay_without_errors_has_no_frame():
    pytest.importorskip("cv2")
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    rtv.draw_overlay(img, {"mouse_center": (50, 50)}, {"mouse_center": tv.STATE_KEPT})
    assert not (img[1] == tv.OFF_BGR).all(axis=1).any()
    # a keypoint named in states but without a position is not drawn
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    rtv.draw_overlay(blank, {}, {"nose_tip": tv.STATE_MISSING})
    assert not blank.any()


def test_draw_hud_places_strip_cursor_and_text():
    pytest.importorskip("cv2")
    h0 = 50
    img = np.zeros((h0 + rtv.HUD_H, rtv.OUT_W, 3), dtype=np.uint8)
    strip = tv.timeline_strip(
        np.zeros(100, bool), np.ones(100, bool), np.zeros(100, bool), rtv.OUT_W
    )
    rtv.draw_hud(img, h0, strip, 400, "status", "BANNER", ["nose_tip", "tail_base"])
    assert tuple(img[h0 + 5, 10]) == (46, 46, 46)  # the strip
    assert tuple(img[h0 + 5, 400]) == (255, 255, 255)  # the cursor
    assert img[h0 + 36 : h0 + 50].any() and img[h0 + 56 : h0 + 70].any()  # status and banner
    assert not img[:h0].any()
    quiet = np.zeros_like(img)
    rtv.draw_hud(quiet, h0, strip, 0, "status", None, [])
    assert not (quiet[h0 + 56 : h0 + 70] == tv.OFF_BGR).all(axis=2).any()


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), ("none", None), (b"none", None), (100.0, 100.0), ("80", 80.0),
     (np.float64(120.5), 120.5), (0.0, None), (float("nan"), None), ("abc", None)],
)  # fmt: skip
def test_filter_limit_mm(value, expected):
    assert rtv.filter_limit_mm(value) == expected


def test_draw_overlay_marks_removed_keypoints_with_a_cross_and_no_frame():
    pytest.importorskip("cv2")
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    pts = {"mouse_center": (150, 100), "tail_base": (40, 40)}
    states = {"mouse_center": tv.STATE_KEPT, "tail_base": tv.STATE_REMOVED}
    rtv.draw_overlay(img, pts, states)
    assert tuple(img[40, 40]) == tv.REMOVED_BGR  # centre of the cross
    assert tuple(img[36, 36]) == tv.REMOVED_BGR and tuple(img[44, 36]) == tv.REMOVED_BGR
    assert not img[40, 48:60].any()  # no disc and no label
    assert not (img == tv.OFF_BGR).all(axis=2).any()  # no red line, disc or frame


def test_draw_hud_banner_colour():
    pytest.importorskip("cv2")
    h0 = 10
    img = np.zeros((h0 + rtv.HUD_H, rtv.OUT_W, 3), dtype=np.uint8)
    strip = tv.timeline_strip(np.zeros(10, bool), np.ones(10, bool), np.zeros(10, bool), rtv.OUT_W)
    rtv.draw_hud(img, h0, strip, 0, "status", "BANNER", [], tv.REMOVED_BGR)
    band = img[h0 + 52 : h0 + 70]
    assert (band == tv.REMOVED_BGR).all(axis=2).any()
    assert not (band == tv.OFF_BGR).all(axis=2).any()
