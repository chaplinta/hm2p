"""Tests for the trial-run options of ``run_stage6_analysis`` (fake S3, synthetic files)."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "pipeline"))

import run_stage6_analysis as rs6  # noqa: E402

EXP = "20220804_13_52_02_1117646"
SUB, SES = "sub-1117646", "ses-20220804T135202"


class _FakeS3:
    def __init__(self, has_sync: bool = True) -> None:
        self.has_sync = has_sync
        self.downloads: list[str] = []
        self.uploads: list[str] = []

    def download_file(self, bucket, key, dest):
        if not self.has_sync:
            raise RuntimeError("404")
        self.downloads.append(key)
        Path(dest).write_bytes(b"from s3")

    def upload_file(self, src, bucket, key):
        self.uploads.append(key)

    def head_object(self, Bucket, Key):  # noqa: N803
        return {}


def test_parse_session_id() -> None:
    assert rs6.parse_session_id(EXP) == (SUB, SES)


def test_check_trial_args() -> None:
    rs6.check_trial_args(None, None)
    rs6.check_trial_args(None, Path("out"))
    rs6.check_trial_args(Path("sync"), Path("out"))
    with pytest.raises(ValueError, match="--local-out"):
        rs6.check_trial_args(Path("sync"), None)


def test_locate_sync_downloads_from_s3(tmp_path: Path) -> None:
    s3 = _FakeS3()
    path = rs6.locate_sync(s3, SUB, SES, EXP, tmp_path)
    assert path == tmp_path / "sync.h5" and s3.downloads == [f"sync/{SUB}/{SES}/sync.h5"]
    assert rs6.locate_sync(_FakeS3(has_sync=False), SUB, SES, EXP, tmp_path) is None


def test_locate_sync_in_a_local_folder(tmp_path: Path) -> None:
    s3 = _FakeS3()
    sync_dir = tmp_path / "trial"
    sync_dir.mkdir()
    assert rs6.locate_sync(s3, SUB, SES, EXP, tmp_path, sync_dir) is None
    local = sync_dir / f"{EXP}.sync.h5"
    local.write_bytes(b"x")
    assert rs6.locate_sync(s3, SUB, SES, EXP, tmp_path, sync_dir) == local
    assert s3.downloads == []


def test_read_sync_provenance(tmp_path: Path) -> None:
    path = tmp_path / "sync.h5"
    with h5py.File(path, "w") as f:
        f.attrs["dlc_champion_id"] = "champ"
        f.attrs["dlc_snapshot"] = np.bytes_(b"100")
        f.attrs["plausibility"] = "on"
        f.attrs["max_dist_from_centre_mm"] = np.float64(100.0)
        f.attrs["remaining_turn_deg"] = 180.0
        f.attrs["session_id"] = "not copied"
    dlc, stage3 = rs6.read_sync_provenance(path)
    assert dlc == {"dlc_champion_id": "champ", "dlc_snapshot": "100"}
    assert stage3 == {
        "plausibility": "on",
        "max_dist_from_centre_mm": 100.0,
        "remaining_turn_deg": 180.0,
    }
    assert isinstance(stage3["max_dist_from_centre_mm"], float)
    # a sync.h5 made before the stage 3 changes carries none of the settings
    old = tmp_path / "old.h5"
    with h5py.File(old, "w") as f:
        f.attrs["dlc_champion_id"] = "champ"
    assert rs6.read_sync_provenance(old) == ({"dlc_champion_id": "champ"}, {})


def test_deliver_analysis(tmp_path: Path) -> None:
    out = tmp_path / "analysis.h5"
    out.write_bytes(b"analysis")
    s3 = _FakeS3()
    rs6.deliver_analysis(s3, out, f"analysis/{SUB}/{SES}/analysis.h5", EXP)
    assert s3.uploads == [f"analysis/{SUB}/{SES}/analysis.h5"]
    s3 = _FakeS3()
    local = tmp_path / "trial" / "analysis"
    rs6.deliver_analysis(s3, out, f"analysis/{SUB}/{SES}/analysis.h5", EXP, local)
    assert s3.uploads == [] and (local / f"{EXP}.analysis.h5").read_bytes() == b"analysis"


def test_frames_to_use_leaves_out_bad_behaviour_and_bad_imaging_frames() -> None:
    bad_behav = np.array([0, 1, 0, 0, 0], dtype=np.uint8)
    bad_frames = np.array([0, 1, 0, 1, 0], dtype=bool)  # bad_behav or bad imaging
    use = rs6.frames_to_use({"bad_behav": bad_behav, "bad_frames": bad_frames})
    np.testing.assert_array_equal(use, [True, False, True, False, True])
    # sync.h5 without bad_frames, or with another length: bad_behav alone
    np.testing.assert_array_equal(
        rs6.frames_to_use({"bad_behav": bad_behav}), ~bad_behav.astype(bool)
    )
    short = {"bad_behav": bad_behav, "bad_frames": bad_frames[:3]}
    np.testing.assert_array_equal(rs6.frames_to_use(short), ~bad_behav.astype(bool))


def test_transients_of_a_sync_file_reach_the_analysis(tmp_path: Path) -> None:
    """load_h5 reads the transients group as a nested dict; event_inputs has to find it."""
    import h5py

    from hm2p.analysis.run import event_inputs

    p = tmp_path / "sync.h5"
    tm = np.zeros((2, 50), dtype=bool)
    tm[1, 10:20] = True
    with h5py.File(p, "w") as f:
        f.create_dataset("dff", data=np.zeros((2, 50), dtype=np.float32))
        f.create_dataset("event_masks", data=np.ones((2, 50), dtype=np.float32))
        f.create_dataset("transient_masks", data=tm)
        f.create_dataset("transients/roi", data=np.array([1], dtype=np.int32))
        f.create_dataset("transients/onset_frame", data=np.array([10.3]))
    sync = rs6.load_h5(p)
    masks, onsets, source = event_inputs(sync, 2, 50)
    assert source == "transients"
    assert np.array_equal(masks, tm) and np.flatnonzero(onsets[1]).tolist() == [10]


def test_session_with_failed_sync_gets_the_reason_instead_of_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_dir, out = tmp_path / "sync", tmp_path / "out"
    sync_dir.mkdir()
    with h5py.File(sync_dir / f"{EXP}.sync.h5", "w") as f:
        f.attrs["sync_status"] = "FAILED_TEMPORAL_OVERLAP"
        f.attrs["sync_failures"] = "[]"
    monkeypatch.setattr(rs6.boto3, "client", lambda *a, **k: _FakeS3())
    argv = ["x", "--session", EXP, "--sync-dir", str(sync_dir), "--local-out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    rs6.main()
    with h5py.File(out / f"{EXP}.analysis.h5") as f:
        assert "FAILED_TEMPORAL_OVERLAP" in str(f.attrs["skipped_reason"])
        assert "dff" not in f
