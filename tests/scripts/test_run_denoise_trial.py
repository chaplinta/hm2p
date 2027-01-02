"""Tests for the parts of ``run_denoise_trial`` that need no GPU, Suite2p or S3."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "pipeline"))

import run_denoise_trial as rd  # noqa: E402

EXP = "20211102_15_11_34_1115465"
TOOLS = [
    a
    for m in ("support", "srdtrans", "fast")
    for a in (f"--{m}-repo", "/r", f"--{m}-python", "py")
]


def _args(*extra: str):
    return rd.build_parser().parse_args(["--tag", "t1", "--work", "/w", *TOOLS, *extra])


def test_parse_session_id() -> None:
    assert rd.parse_session_id(EXP) == ("sub-1115465", "ses-20211102T151134")
    for bad in ("20211102_15_11_34", "a_b_c_d_e", ""):
        with pytest.raises(ValueError):
            rd.parse_session_id(bad)


class TestRunLogged:
    def test_output_and_status(self, tmp_path: Path) -> None:
        log = tmp_path / "logs" / "x.log"
        log.parent.mkdir()
        log.write_text("earlier\n")
        res = rd.run_logged(
            [sys.executable, "-c", "print('hello'); raise SystemExit(3)"], tmp_path, log
        )
        assert res["returncode"] == 3 and not res["timed_out"]
        assert "hello" in res["output"] and "earlier" not in res["output"]
        assert log.read_text().startswith("earlier\n") and "$ " in log.read_text()

    def test_time_limit(self, tmp_path: Path) -> None:
        res = rd.run_logged(
            [sys.executable, "-c", "import time; print('start', flush=True); time.sleep(60)"],
            tmp_path,
            tmp_path / "x.log",
            timeout_s=1.0,
        )
        assert res["timed_out"] and res["returncode"] is None and res["seconds"] < 30
        assert "start" in res["output"]

    def test_checks(self) -> None:
        ok = {"returncode": 0, "timed_out": False}
        stopped = {"returncode": None, "timed_out": True}
        failed = {"returncode": 2, "timed_out": False}
        rd.check_training(ok, "x")
        rd.check_training(stopped, "x")  # a training run may be stopped at its limit
        rd.check_finished(ok, "x")
        with pytest.raises(RuntimeError, match="status 2"):
            rd.check_training(failed, "x")
        with pytest.raises(RuntimeError, match="status 2"):
            rd.check_finished(failed, "x")
        with pytest.raises(RuntimeError, match="in time"):
            rd.check_finished(stopped, "x")


def test_newest_run_folder(tmp_path: Path) -> None:
    start = time.time()
    with pytest.raises(FileNotFoundError):
        rd.newest_run_folder(tmp_path, "trial_", start)
    old = tmp_path / "trial_202601010000"
    old.mkdir()
    os.utime(old, (start - 1000, start - 1000))
    (tmp_path / "trial_202612061200").mkdir()
    (tmp_path / "trial_202612061230").mkdir()
    (tmp_path / "other_202612061300").mkdir()
    (tmp_path / "trial_file").write_text("")
    assert rd.newest_run_folder(tmp_path, "trial_", start).name == "trial_202612061230"
    with pytest.raises(FileNotFoundError):
        rd.newest_run_folder(tmp_path, "trial_", start + 1000)


def test_dropped_frames() -> None:
    assert rd.dropped_frames("fast", 2000, 2000) == (0, 0)
    assert rd.dropped_frames("support", 2000, 2000) == (0, 0)
    assert rd.dropped_frames("support", 2000, 1940) == (30, 30)
    with pytest.raises(ValueError, match="srdtrans returned 1940"):
        rd.dropped_frames("srdtrans", 2000, 1940)
    with pytest.raises(ValueError):
        rd.dropped_frames("support", 2000, 1999)


def test_roi_counts(tmp_path: Path) -> None:
    assert rd.roi_counts(tmp_path) == {}
    np.save(tmp_path / "roi_class.npy", np.array([0, 0, 1, 2, 2, 2]))
    assert rd.roi_counts(tmp_path) == {"soma": 2, "dend": 1, "artefact": 3}


class _FakeS3:
    def __init__(self, keys: int = 0) -> None:
        self.keys = keys
        self.uploads: list[tuple[str, str]] = []

    def list_objects_v2(self, Bucket, Prefix, MaxKeys):  # noqa: N803
        return {"KeyCount": self.keys}

    def upload_file(self, src, bucket, key):
        self.uploads.append((Path(src).name, key))


def _finished_run(work: Path) -> None:
    (work / "manifest.json").write_text("{}")
    for rel in (
        "logs/support.log",
        "movies/control.tif",
        "models/fast/m_Epoch_5.pth",
        "suite2p/control/suite2p/plane0/stat.npy",
        "suite2p/control/suite2p/plane0/data.bin",
        "suite2p/registered/suite2p/plane0/ops.npy",
        "suite2p/registered/suite2p/db.npy",
        "raw/in.tif",
        "input/movie.tif",
        "fast/trial/movie.tif",
    ):
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text("x")


class TestUpload:
    def test_prefix_is_empty(self) -> None:
        assert rd.prefix_is_empty(_FakeS3(0), "b", "p/")
        assert not rd.prefix_is_empty(_FakeS3(1), "b", "p/")

    def test_files(self, tmp_path: Path) -> None:
        assert rd.upload_files(tmp_path) == []
        _finished_run(tmp_path)
        keys = sorted(k for _, k in rd.upload_files(tmp_path))
        assert keys == [
            "logs/support.log",
            "manifest.json",
            "models/fast/m_Epoch_5.pth",
            "movies/control.tif",
            "suite2p/control/plane0/stat.npy",
            "suite2p/registered/plane0/ops.npy",
        ]

    def test_upload_run(self, tmp_path: Path) -> None:
        _finished_run(tmp_path)
        s3 = _FakeS3()
        assert rd.upload_run(s3, "bucket", "denoise-trial/t1/x/", tmp_path) == 6
        assert ("manifest.json", "denoise-trial/t1/x/manifest.json") in s3.uploads
        assert all(k.startswith("denoise-trial/t1/x/") for _, k in s3.uploads)
        assert not any(name == "data.bin" for name, _ in s3.uploads)


class TestArgs:
    def test_defaults(self) -> None:
        args = _args()
        assert args.session == rd.DEFAULT_SESSION and args.methods == [
            "support",
            "srdtrans",
            "fast",
        ]
        assert args.profile == "legacy" and args.frames == 0 and not args.local_out
        assert args.bad_2p_frames == "" and not args.no_stored_arm
        assert args.srdtrans_train_patches == 6000
        assert _args("--srdtrans-train-patches", "300").srdtrans_train_patches == 300
        rd.check_args(args)

    def test_refusals(self) -> None:
        with pytest.raises(SystemExit, match="go together"):
            rd.check_args(_args("--raw-dir", "/x"))
        with pytest.raises(SystemExit, match="at least"):
            rd.check_args(_args("--frames", "100"))
        with pytest.raises(ValueError):
            rd.check_args(_args("--session", "nope"))
        no_tool = rd.build_parser().parse_args(["--tag", "t", "--work", "/w", "--methods", "fast"])
        with pytest.raises(SystemExit, match="--fast-repo"):
            rd.check_args(no_tool)
        with pytest.raises(ValueError):
            rd.check_args(rd.build_parser().parse_args(["--tag", "a/b", "--work", "/w", *TOOLS]))

    def test_runners_cover_every_method(self) -> None:
        assert set(rd.RUNNERS) == {"support", "srdtrans", "fast"}
