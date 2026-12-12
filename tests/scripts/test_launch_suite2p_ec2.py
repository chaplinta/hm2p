"""Tests for scripts/launch_suite2p_ec2.py (no AWS calls)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import launch_suite2p_ec2 as ls  # noqa: E402

SESSIONS = [
    {"exp_id": "20990101_10_00_00_0000001", "sub": "sub-0000001", "ses": "ses-20990101T100000"},
    {"exp_id": "20990102_10_00_00_0000002", "sub": "sub-0000002", "ses": "ses-20990102T100000"},
]


def test_select_sessions(monkeypatch):
    monkeypatch.setattr(ls, "get_sessions", lambda: SESSIONS)
    assert len(ls.select_sessions(None)) == 2
    assert [s["sub"] for s in ls.select_sessions(["20990102_10_00_00_0000002"])] == ["sub-0000002"]
    with pytest.raises(SystemExit):
        ls.select_sessions(["nope"])


def test_user_data_uses_movement_timestamps_and_pinned_suite2p(monkeypatch):
    monkeypatch.setattr(ls, "get_s3_credentials", lambda: ("k", "s", "r"), raising=False)
    ud = ls.build_user_data(SESSIONS, use_instance_profile=True, branch="feat/x", tag="t")
    # timestamps.h5 is written by Stage 0 under movement/; the old timestamps/ path never existed
    assert "/movement/{sub}/{ses_id}/timestamps.h5" in ud
    assert "/timestamps/{sub}/" not in ud
    assert "timestamps.h5 missing" in ud  # a missing file fails the session (no fps fallback)
    assert f"suite2p=={ls.SUITE2P_VERSION}" in ud
    assert "uv venv -q -p 3.12" in ud and "git clone -q --branch feat/x" in ud
    assert "git+https" not in ud  # git+ installs initialise submodules (broken gitlink in repo)
    assert "_progress_t.json" in ud and "_suite2p_t.log" in ud


def test_sessions_carry_the_bad_frame_column():
    sessions = {s["exp_id"]: s for s in ls.get_sessions()}
    assert len(sessions) == 26
    assert sessions["20210920_11_09_37_1114356"]["bad_2p_frames"] == "16840-18000"
    assert sessions["20211102_15_11_34_1115465"]["bad_2p_frames"] == ""


def test_user_data_uses_the_default_profile_bad_frames_and_deletes_nothing():
    sessions = [dict(SESSIONS[0], bad_2p_frames="5-9")]
    ud = ls.build_user_data(sessions, use_instance_profile=True)
    assert "parse_frame_ranges(ses.get('bad_2p_frames', ''))" in ud
    assert '"bad_2p_frames": "5-9"' in ud
    # the indicator is no longer fixed to GCaMP6s, and nothing is removed on S3
    assert "GCaMP6s" not in ud and "indicator" not in ud
    assert "'rm'" not in ud and "s3 rm" not in ud
