"""Tests for ``scripts/run_stage0_daq.py`` (S3 is a stand-in; no TDMS file is read)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import run_stage0_daq as s0  # noqa: E402

SESSIONS = [
    {"exp_id": "20990101_10_00_00_0000001", "sub": "sub-0000001", "ses": "ses-20990101T100000"},
    {"exp_id": "20990102_10_00_00_0000002", "sub": "sub-0000002", "ses": "ses-20990102T100000"},
]


class _FakeS3:
    """Lists the stored keys; any download or upload fails the test."""

    def __init__(self, keys: list[str]) -> None:
        self.keys = keys
        self.prefixes: list[str] = []

    def list_objects_v2(self, Bucket: str, Prefix: str):
        self.prefixes.append(Prefix)
        return {"Contents": [{"Key": k} for k in self.keys if k.startswith(Prefix)]}

    def download_file(self, *args):
        pytest.fail("a file was downloaded")

    def upload_file(self, *args):
        pytest.fail("a file was uploaded")


def _keys(sub: str, ses: str, names: list[str]) -> list[str]:
    return [f"rawdata/{sub}/{ses}/funcimg/{name}" for name in names]


def _patch_main(monkeypatch, tmp_path, statuses: list[str]) -> list[str]:
    """Replace the registry, S3 and the per-session run; returns the ids that were run."""
    ran: list[str] = []
    answers = iter(statuses)

    def run_session(s3, sub, ses, exp_id, work_dir, dry_run=False):
        ran.append(exp_id)
        return next(answers)

    monkeypatch.setattr(s0, "get_sessions", lambda: list(SESSIONS))
    monkeypatch.setattr(s0, "run_session", run_session)
    monkeypatch.setattr(s0.boto3, "client", lambda *args, **kwargs: object())
    monkeypatch.setattr(s0.tempfile, "mkdtemp", lambda prefix="": str(tmp_path / "work"))
    return ran


def test_get_sessions_reads_registry() -> None:
    sessions = s0.get_sessions()
    assert len(sessions) >= 1
    assert sessions[0]["sub"].startswith("sub-") and sessions[0]["ses"].startswith("ses-")


def test_find_tdms_files() -> None:
    sub, ses = "sub-0000001", "ses-20990101T100000"
    names = ["a-di.tdms", "a-di.tdms_index", "a_maze.meta.txt", "a_XYT.ini", "a_XYT.tif"]
    s3 = _FakeS3(_keys(sub, ses, names))
    found = s0.find_tdms_files(s3, sub, ses)
    assert s3.prefixes == [f"rawdata/{sub}/{ses}/"]
    assert found["tdms"].endswith("/a-di.tdms")
    assert found["meta"].endswith("/a_maze.meta.txt")
    assert found["ini"].endswith("/a_XYT.ini")
    assert s0.find_tdms_files(_FakeS3([]), sub, ses) == {"tdms": None, "meta": None, "ini": None}


@pytest.mark.parametrize(
    ("names", "status"),
    [
        (["a_maze.meta.txt", "a_XYT.ini"], "skip_no_tdms"),
        (["a-di.tdms", "a_XYT.ini"], "skip_no_meta"),
        (["a-di.tdms", "a_maze.meta.txt"], "skip_no_ini"),
        (["a-di.tdms", "a_maze.meta.txt", "a_XYT.ini"], "dry_run"),
    ],
)
def test_run_session_skips_and_dry_run(tmp_path, names, status) -> None:
    sub, ses = "sub-0000001", "ses-20990101T100000"
    s3 = _FakeS3(_keys(sub, ses, names))
    assert s0.run_session(s3, sub, ses, "exp", tmp_path, dry_run=True) == status
    assert list(tmp_path.iterdir()) == []


def test_exit_code_is_1_when_a_session_ends_in_an_error(monkeypatch, tmp_path, capsys) -> None:
    ran = _patch_main(monkeypatch, tmp_path, ["error: no pulses", "ok"])
    with pytest.raises(SystemExit) as stop:
        s0.main([])
    assert stop.value.code == 1
    assert ran == [s["exp_id"] for s in SESSIONS]  # the error does not stop the other session
    out = capsys.readouterr().out
    assert "OK: 1, Skipped: 0, Errors: 1" in out
    assert "20990101_10_00_00_0000001: error: no pulses" in out


@pytest.mark.parametrize(
    "statuses", [["ok", "ok"], ["ok", "skip_no_tdms"], ["dry_run", "dry_run"]]
)
def test_exit_code_is_0_without_an_error(monkeypatch, tmp_path, capsys, statuses) -> None:
    _patch_main(monkeypatch, tmp_path, statuses)
    assert s0.main([]) is None
    assert "Errors: 0" in capsys.readouterr().out


def test_session_option_runs_one_row(monkeypatch, tmp_path) -> None:
    ran = _patch_main(monkeypatch, tmp_path, ["ok"])
    s0.main(["--session", "1"])
    assert ran == ["20990102_10_00_00_0000002"]
