"""Tests for the trial-run options of ``run_stage5_sync`` (fake S3, synthetic files)."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "pipeline"))

import run_stage5_sync as rs5  # noqa: E402

EXP = "20220804_13_52_02_1117646"


class _FakeS3:
    """Records calls; every key exists unless listed in *missing*."""

    def __init__(self, missing: tuple[str, ...] = ()) -> None:
        self.missing = missing
        self.downloads: list[str] = []
        self.uploads: list[str] = []

    def head_object(self, Bucket, Key):  # noqa: N803
        if Key in self.missing:
            raise RuntimeError("404")
        return {}

    def download_file(self, bucket, key, dest):
        self.downloads.append(key)
        Path(dest).write_bytes(b"from s3")

    def upload_file(self, src, bucket, key):
        self.uploads.append(key)


def _kin(path: Path, n: int = 10) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("frame_times", data=np.arange(n) / 30.0)


def test_check_trial_args() -> None:
    rs5.check_trial_args(None, None)
    rs5.check_trial_args(None, Path("out"))
    rs5.check_trial_args(Path("kin"), Path("out"))
    with pytest.raises(ValueError, match="--local-out"):
        rs5.check_trial_args(Path("kin"), None)


def test_local_kinematics_path() -> None:
    assert rs5.local_kinematics_path(Path("/k"), EXP) == Path(f"/k/{EXP}.kinematics.h5")


def test_fetch_kinematics_from_s3(tmp_path: Path) -> None:
    s3 = _FakeS3()
    dest = tmp_path / "kinematics.h5"
    rs5.fetch_kinematics(s3, "kinematics/sub/ses/kinematics.h5", dest, EXP)
    assert s3.downloads == ["kinematics/sub/ses/kinematics.h5"] and dest.read_bytes() == b"from s3"


def test_fetch_kinematics_from_a_local_folder_copies_the_file(tmp_path: Path) -> None:
    s3 = _FakeS3()
    kin_dir = tmp_path / "trial"
    kin_dir.mkdir()
    src = kin_dir / f"{EXP}.kinematics.h5"
    _kin(src)
    before = src.read_bytes()
    dest = tmp_path / "work" / "kinematics.h5"
    dest.parent.mkdir()
    rs5.fetch_kinematics(s3, "unused", dest, EXP, kin_dir)
    assert s3.downloads == [] and dest.read_bytes() == before
    # the copy is changed later (syllables); the trial file must stay as it is
    with h5py.File(dest, "a") as f:
        f.create_dataset("syllable_id", data=np.zeros(10, dtype=np.int16))
    assert src.read_bytes() == before


def test_deliver_sync_uploads_by_default(tmp_path: Path) -> None:
    s3 = _FakeS3()
    out = tmp_path / "sync.h5"
    out.write_bytes(b"sync")
    rs5.deliver_sync(s3, out, "sync/sub/ses/sync.h5", EXP)
    assert s3.uploads == ["sync/sub/ses/sync.h5"]


def test_deliver_sync_with_local_out_uploads_nothing(tmp_path: Path) -> None:
    s3 = _FakeS3()
    out = tmp_path / "sync.h5"
    out.write_bytes(b"sync")
    local = tmp_path / "trial" / "sync"
    rs5.deliver_sync(s3, out, "sync/sub/ses/sync.h5", EXP, local)
    assert s3.uploads == []
    assert (local / f"{EXP}.sync.h5").read_bytes() == b"sync"


def test_run_session_skips_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    sub, ses = "sub-1117646", "ses-20220804T135202"
    kin_dir = tmp_path / "trial"
    kin_dir.mkdir()
    local = tmp_path / "out"
    # the local kinematics file is absent: skipped without looking at S3 for it
    s3 = _FakeS3()
    status = rs5.run_session(
        s3, sub, ses, EXP, tmp_path / "w", kinematics_dir=kin_dir, local_out=local
    )
    assert status == "skip_no_kinematics"
    # present, dry run: an existing sync.h5 on S3 does not stop a trial run
    _kin(kin_dir / f"{EXP}.kinematics.h5")
    status = rs5.run_session(
        s3, sub, ses, EXP, tmp_path / "w", dry_run=True, kinematics_dir=kin_dir, local_out=local
    )
    assert status == "dry_run" and "save sync.h5 to" in capsys.readouterr().out
    assert s3.downloads == [] and s3.uploads == [] and not local.exists()
    # without the trial options an existing sync.h5 is skipped unless forced
    assert rs5.run_session(s3, sub, ses, EXP, tmp_path / "w") == "skip_exists"
    assert (
        rs5.run_session(s3, sub, ses, EXP, tmp_path / "w", force=True, dry_run=True) == "dry_run"
    )
    missing = _FakeS3(missing=(f"kinematics/{sub}/{ses}/kinematics.h5",))
    assert (
        rs5.run_session(missing, sub, ses, EXP, tmp_path / "w", force=True) == "skip_no_kinematics"
    )
