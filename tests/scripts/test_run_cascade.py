"""Tests for the pure helpers of ``scripts/run_cascade.py`` (no S3, no TensorFlow)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import run_cascade as rc  # noqa: E402


class _FakeCascade:
    """Stands in for cascade2p.cascade: returns the block scaled by 2."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def predict(self, model_name, traces, model_folder=None, padding=0, verbosity=1):
        self.calls.append(traces.shape)
        assert padding == 0 and verbosity == 0
        return traces * 2.0


def test_predict_in_chunks_concatenates_and_chunks() -> None:
    rng = np.random.default_rng(0)
    dff = rng.random((10, 50)).astype(np.float32)
    fake = _FakeCascade()
    out = rc.predict_in_chunks(fake, "m", dff, "folder", chunk=4)
    assert out.shape == dff.shape and out.dtype == np.float32
    np.testing.assert_allclose(out, dff * 2.0, rtol=1e-6)
    assert fake.calls == [(4, 50), (4, 50), (2, 50)]


def test_predict_in_chunks_single_chunk() -> None:
    dff = np.ones((3, 20), dtype=np.float32)
    fake = _FakeCascade()
    out = rc.predict_in_chunks(fake, "m", dff, "folder", chunk=100)
    assert fake.calls == [(3, 20)] and float(out.sum()) == 120.0


def test_get_sessions_reads_registry() -> None:
    sessions = rc.get_sessions()
    assert len(sessions) >= 1
    assert sessions[0]["sub"].startswith("sub-") and sessions[0]["ses"].startswith("ses-")


SESSIONS = [
    {"exp_id": "20990101_10_00_00_0000001", "sub": "sub-0000001", "ses": "ses-20990101T100000"},
    {"exp_id": "20990102_10_00_00_0000002", "sub": "sub-0000002", "ses": "ses-20990102T100000"},
]


def _run_main(
    monkeypatch, tmp_path, argv: list[str], statuses: list[str] | None = None
) -> list[dict]:
    """Run ``main`` with stand-ins for the registry, S3 and the per-session run.

    *statuses* are the results the sessions return, in order ("dry_run" if not
    given). Returns one dict per session that was run: its id and the keyword
    arguments.
    """
    calls: list[dict] = []
    answers = iter(statuses or [])

    def run_session(s3, sub, ses, exp_id, model_name, work_dir, **kwargs):
        calls.append({"exp_id": exp_id, **kwargs})
        return next(answers, "dry_run")

    class _Session:
        def __init__(self, profile_name=None) -> None:
            self.profile_name = profile_name

        def client(self, name, **kwargs):
            return object()

    monkeypatch.setattr(rc, "get_sessions", lambda: list(SESSIONS))
    monkeypatch.setattr(rc, "run_session", run_session)
    monkeypatch.setattr(rc.boto3, "Session", _Session)
    monkeypatch.setattr(rc.tempfile, "mkdtemp", lambda prefix="": str(tmp_path / "work"))
    rc.main(argv)
    return calls


def test_main_passes_chunk_to_every_session(monkeypatch, tmp_path) -> None:
    calls = _run_main(monkeypatch, tmp_path, ["--dry-run", "--chunk", "7"])
    assert [c["chunk"] for c in calls] == [7, 7]


def test_main_default_chunk_is_that_of_run_session(monkeypatch, tmp_path) -> None:
    import inspect

    # read before run_session is replaced by the stand-in
    default = inspect.signature(rc.run_session).parameters["chunk"].default
    calls = _run_main(monkeypatch, tmp_path, ["--dry-run"])
    assert [c["chunk"] for c in calls] == [24, 24] and default == 24


def test_main_passes_the_other_options(monkeypatch, tmp_path) -> None:
    calls = _run_main(monkeypatch, tmp_path, ["--dry-run", "--overwrite"])
    assert all(c["overwrite"] and c["dry_run"] for c in calls)
    assert all(c["model_folder"] == "Pretrained_models" for c in calls)


def test_all_changes_nothing_and_session_selects_one_row(monkeypatch, tmp_path) -> None:
    ids = [s["exp_id"] for s in SESSIONS]
    assert [c["exp_id"] for c in _run_main(monkeypatch, tmp_path, ["--dry-run"])] == ids
    assert [c["exp_id"] for c in _run_main(monkeypatch, tmp_path, ["--dry-run", "--all"])] == ids
    one = _run_main(monkeypatch, tmp_path, ["--dry-run", "--session", "1"])
    assert [c["exp_id"] for c in one] == ids[1:]


def test_exit_code_is_1_when_a_session_ends_in_an_error(monkeypatch, tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as stop:
        # --dry-run only keeps main() from looking for the model folder; the stand-in
        # for run_session returns the statuses whatever the options are
        _run_main(monkeypatch, tmp_path, ["--dry-run"], statuses=["error: no pulses", "ok"])
    assert stop.value.code == 1
    out = capsys.readouterr().out
    assert "OK: 1, Skipped: 0, Errors: 1" in out  # the error does not stop the other session
    assert "20990101_10_00_00_0000001: error: no pulses" in out


@pytest.mark.parametrize(
    "statuses",
    [["ok", "ok"], ["ok", "skip_no_ca"], ["skip_has_spikes", "skip_has_spikes"], None],
)
def test_exit_code_is_0_without_an_error(monkeypatch, tmp_path, capsys, statuses) -> None:
    calls = _run_main(monkeypatch, tmp_path, ["--dry-run"], statuses=statuses)
    assert len(calls) == 2
    assert "Errors: 0" in capsys.readouterr().out
