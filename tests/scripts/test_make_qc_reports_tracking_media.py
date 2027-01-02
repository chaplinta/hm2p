"""Tests for the tracking / movement media helpers in scripts/reports/make_qc_reports.py.

S3 is replaced by in-memory synthetic files; videos are small synthetic mp4s.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "reports"))

import make_qc_reports as mqr  # noqa: E402

from tests.qc.test_movement import _kin  # noqa: E402
from tests.qc.test_tracking import _mouse  # noqa: E402


def _video(path: Path, n: int, fps: float, size=(64, 48)) -> None:
    """Synthetic grey video: frame i has mean brightness 2 * i (mod 256)."""
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), (2 * i) % 256, np.uint8))
    w.release()


def _h5_bytes(datasets: dict, attrs: dict) -> bytes:
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        for k, v in datasets.items():
            f.create_dataset(k, data=v)
        for k, v in attrs.items():
            f.attrs[k] = v
    return buf.getvalue()


def test_read_frames_subsampled_counts_and_selects(tmp_path):
    vid = tmp_path / "v.mp4"
    _video(vid, n=50, fps=100.0)  # 0.5 s at 100 fps -> 15 frames at 30 fps
    got, n = mqr.read_frames_subsampled(vid, {0, 5}, fps=30)
    assert 15 <= n <= 17 and set(got) == {0, 5}  # ffmpeg may pad the last frame's duration
    assert got[0].shape == (48, 64) and got[0].dtype == np.uint8
    # later output frames come from later input frames (brightness rises 2 per input frame)
    assert float(got[5].mean()) > float(got[0].mean()) + 10


def test_write_asset_and_model_info(monkeypatch, tmp_path):
    monkeypatch.setattr(mqr, "OUT_DIR", tmp_path)
    size = mqr._write_asset("tracking", "k", {"a": np.float32(1.0), "b": float("nan")})
    assert size > 0
    assert json.loads((tmp_path / "assets/tracking/k.json").read_text()) == {"a": 1.0, "b": None}
    store = {
        "dlc-champion-history/promotions.log": b"2026-01-01T00:00:00Z\tdlc-a\ti-1\tabc\nbad\n",
        "dlc-retrain/runs/r1/models/_per_bodypart_eval.json": json.dumps(
            {"per_frame": [{"session": "s", "split": "test", "errors": {"nose_tip": 3.0}}]}
        ).encode(),
    }
    monkeypatch.setattr(mqr, "get_bytes", lambda k, retries=4: store.get(k))
    info = mqr.tracking_model_info()
    assert info["history"] == [
        {"promoted_at": "2026-01-01T00:00:00Z", "champion_id": "dlc-a", "instance": "i-1",
         "git_sha": "abc"}
    ]  # fmt: skip
    assert info["heldout"] is None  # the training run is not known
    info = mqr.tracking_model_info({"training_s3_prefix": "dlc-retrain/runs/r1/models/"})
    assert info["heldout"]["n_frames"] == 1 and info["heldout"]["rows"][0]["median"] == 3.0


def test_maze_cells_and_illumination(monkeypatch):
    cells = mqr.maze_cells()
    assert len(cells) == 23 and [0, 0] in cells
    t = np.arange(0.0, 200.0)
    d = {"frame_times": t, "intensities": np.ones(t.size), "light_on_times": np.array([60.0])}
    store = {"analysis/s/t/illumination.h5": _h5_bytes(d, {"decay_pct": 1.0})}
    monkeypatch.setattr(mqr, "get_bytes", lambda k, retries=4: store.get(k))
    assert mqr.illumination_summary(mqr.Ctx("s", "t", None))["on_step_median"] == 0.0
    assert mqr.illumination_summary(mqr.Ctx("x", "y", None)) is None


def test_collect_movement_writes_trajectory_asset(monkeypatch, tmp_path):
    monkeypatch.setattr(mqr, "OUT_DIR", tmp_path)
    store = {"kinematics/s/t/kinematics.h5": _h5_bytes(_kin(n=300), {"dlc_champion_id": "c"})}
    monkeypatch.setattr(mqr, "get_bytes", lambda k, retries=4: store.get(k))
    s = mqr.collect_movement(mqr.Ctx("s", "t", {"champion_id": "c"}))
    a = json.loads((tmp_path / "assets/movement/traj-s_t.json").read_text())
    assert s["traj_asset"]["key"] == "traj-s_t" and a["t_s"]["n"] == 100
    assert "bouts" in s


class _FakeS3:
    def __init__(self, files: dict[tuple[str, str], Path]):
        self.files = files

    def list_objects_v2(self, Bucket, Prefix):  # noqa: N803 - boto3 signature
        return {
            "Contents": [{"Key": k} for b, k in self.files if b == Bucket and k.startswith(Prefix)]
        }

    def download_file(self, bucket, key, dest):
        if (bucket, key) not in self.files:
            raise FileNotFoundError(key)
        shutil.copy(self.files[(bucket, key)], dest)


def test_tracking_frames_asset_uses_the_local_video(monkeypatch, tmp_path):
    from hm2p.qc.tracking import summarise_tracking

    monkeypatch.setattr(mqr, "OUT_DIR", tmp_path / "out")
    monkeypatch.setitem(mqr.TRACKING_MEDIA, "tmp_dir", str(tmp_path))
    monkeypatch.setitem(mqr.RAW, "root", str(tmp_path / "raw"))
    monkeypatch.setitem(mqr.LOCAL, "offline", True)
    monkeypatch.setattr(mqr, "s3", lambda: pytest.fail("S3 must not be used"))
    sub, ses = "sub-1", "ses-2"
    behav = tmp_path / "raw" / "rawdata" / sub / ses / "behav"
    behav.mkdir(parents=True)
    video = behav / "x_overhead.camera-cropped.mp4"
    _video(video, n=50, fps=100.0)
    n = mqr.read_frames_subsampled(video, set())[1]
    kp = _mouse(n=n)
    s = summarise_tracking(kp, fps=30.0, mm_per_px=0.5)
    s["worst_bins"] = [{"t_min": 0.0, "rank": 0.1}]
    kin = _kin(n=n)
    kin.update(x_head_mm=np.full(n, 10.0), y_head_mm=np.full(n, 5.0))
    attrs = {"scale_mm_per_px": 0.5, "orientation_deg": 0.0, "confidence_threshold": "0.5"}
    ctx = mqr.Ctx(sub, ses, None)
    out = mqr.tracking_frames_asset(ctx, kp, s, (kin, attrs), (32.0, 24.0))
    assert out is not None and out["key"] == "frames-sub-1_ses-2"
    a = json.loads((tmp_path / "out/assets/tracking/frames-sub-1_ses-2.json").read_text())
    assert a["source"] == "raw" and "Unannotated frames of x_overhead" in a["note"]
    assert (a["width"], a["height"]) == (64.0, 48.0) and a["cutoff"] == 0.5
    f0 = a["frames"][0]
    assert f0["jpeg"] and set(f0["kp"]) >= {"nose_tip", "tail_base"}
    assert f0["head"] == [20.0, 10.0]  # 10 mm / 0.5 mm per px, no rotation
    assert len(f0["hd"]) == 2 and "light" in f0
    assert out["frames"][0]["frame"] == f0["frame"]
    # a video of another length is not the one the pose file was made from: no frames
    assert mqr._review_video_frames(ctx, {0}, n + 3)[1] is None


def test_overhead_video_local_download_and_absent(monkeypatch, tmp_path):
    sub, ses = "sub-1", "ses-2"
    src = tmp_path / "src.mp4"
    src.write_bytes(b"video")
    s3 = _FakeS3(
        {("hm2p-rawdata", f"rawdata/{sub}/{ses}/behav/x_overhead.camera-cropped.mp4"): src}
    )
    monkeypatch.setattr(mqr, "s3", lambda: s3)
    monkeypatch.setitem(mqr.LOCAL, "offline", False)
    monkeypatch.setitem(mqr.RAW, "root", None)
    assert mqr.local_overhead_video(sub, ses) is None
    with mqr.overhead_video(sub, ses, str(tmp_path)) as got:
        assert got is not None and got[1] == "x_overhead.camera-cropped.mp4"
        assert got[0].read_bytes() == b"video"
    assert not got[0].exists()  # the download is deleted
    monkeypatch.setitem(mqr.LOCAL, "offline", True)
    with mqr.overhead_video(sub, ses, None) as got:
        assert got is None
    behav = tmp_path / "raw" / "rawdata" / sub / ses / "behav"
    behav.mkdir(parents=True)
    (behav / "y_overhead.camera-cropped.mp4").write_bytes(b"local")
    monkeypatch.setitem(mqr.RAW, "root", str(tmp_path / "raw"))
    with mqr.overhead_video(sub, ses, None) as got:
        assert got is not None and got[0].read_bytes() == b"local"
