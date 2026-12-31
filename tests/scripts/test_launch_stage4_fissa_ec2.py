"""Tests for scripts/launch_stage4_fissa_ec2.py (no AWS calls)."""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import launch_stage4_fissa_ec2 as lf  # noqa: E402

SESSIONS = [
    {"exp_id": "20990101_10_00_00_0000001", "sub": "sub-0000001", "ses": "ses-20990101T100000"},
    {"exp_id": "20990102_10_00_00_0000002", "sub": "sub-0000002", "ses": "ses-20990102T100000"},
]


def _args(**kw) -> Namespace:
    base = {"all_fixed": False, "session": None, "sessions": None}
    base.update(kw)
    return Namespace(**base)


def test_resolve_sessions_list(monkeypatch):
    monkeypatch.setattr(lf, "get_sessions", lambda: SESSIONS)
    sel = lf.resolve_sessions(_args(sessions=["20990102_10_00_00_0000002"]))
    assert [s["sub"] for s in sel] == ["sub-0000002"]
    with pytest.raises(SystemExit):
        lf.resolve_sessions(_args(sessions=["nope"]))
    with pytest.raises(SystemExit):
        lf.resolve_sessions(_args())


def test_keys_per_tag_and_prefix():
    pk, lk, sf = lf._keys("a")
    assert pk == "calcium/_fissa_progress_a.json" and lk == "calcium/_fissa_a.log"
    assert sf.name == "instance_fissa_a.json" and sf.parent.name == "stage4"
    assert lf._keys("", "calcium_trial/x")[0] == "calcium_trial/x/_fissa_progress.json"


def test_user_data_branch_tag_and_envs():
    ud = lf.build_user_data(SESSIONS, branch="feat/x", tag="b")
    assert "git clone -q --branch feat/x" in ud
    assert "_fissa_progress_b.json" in ud and "_fissa_b.log" in ud
    assert "uv venv -q -p 3.12 /opt/hm2p" in ud
    assert "--ignore-requires-python" in ud  # FISSA env stays on Python 3.10
    assert "skip_existing = 0" in ud  # explicit session list is never skipped
    assert "skip_existing = 1" in lf.build_user_data(SESSIONS, all_fixed=True)


def test_user_data_repeats_stage1_and_cleans_up():
    import launch_suite2p_ec2 as stage1

    ud = lf.build_user_data(SESSIONS)
    assert f"suite2p=={stage1.SUITE2P_VERSION}" in ud
    assert (lf.INSTANCE_TYPE, lf.AMI_ID) == (stage1.INSTANCE_TYPE, stage1.AMI_ID)
    assert "shutil.rmtree(work / sub / ses" in ud


def test_user_data_holds_no_credentials_and_deletes_nothing():
    ud = lf.build_user_data(SESSIONS)
    for word in ("aws_access_key_id", "aws_secret_access_key", "credentials", "s3 rm", "--delete"):
        assert word not in ud
    assert not hasattr(lf, "get_s3_credentials")


def test_user_data_stops_by_itself():
    ud = lf.build_user_data(SESSIONS, max_hours=5)
    assert "sleep $((5 * 3600))" in ud and ud.count("shutdown -h now") == 2
    assert len(ud.encode()) < 16384  # EC2 limit


def test_user_data_out_prefix():
    ud = lf.build_user_data(SESSIONS, out_prefix="calcium_trial/t1")
    assert "out_prefix='calcium_trial/t1'" in ud
    assert f"s3://{lf.DERIVATIVES_BUCKET}/calcium_trial/t1/_fissa.log" in ud
    assert f"{lf.DERIVATIVES_BUCKET}/calcium/" not in ud
    with pytest.raises(SystemExit):
        lf.build_user_data(SESSIONS, out_prefix="../x")


def test_user_data_is_valid_bash_and_python(tmp_path):
    import ast
    import subprocess

    ud = lf.build_user_data(SESSIONS, all_fixed=True)
    script = tmp_path / "ud.sh"
    script.write_text(ud)
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0
    body = ud.split('/opt/hm2p/bin/python -c "\n', 1)[1].split('\n"\n', 1)[0]
    ast.parse(body)


def test_check_launch():
    lf.check_launch("calcium", None, True)
    lf.check_launch("calcium_trial/x", None, False)
    with pytest.raises(SystemExit, match="not empty"):
        lf.check_launch("calcium_trial/x", None, True)


def test_check_launch_says_whether_the_profile_is_missing_or_iam_was_not_asked():
    not_found = f"instance profile {lf.INSTANCE_PROFILE_NAME!r} not found"
    not_asked = (
        f"could not ask IAM whether instance profile {lf.INSTANCE_PROFILE_NAME!r} exists "
        "(AccessDenied: not authorized)"
    )
    for problem in (not_found, not_asked):
        with pytest.raises(SystemExit) as stop:
            lf.check_launch("calcium", problem, False)
        assert str(stop.value).startswith(f"{problem}: not launching")
    assert "not found" not in str(stop.value)  # the last one: IAM was not asked


def test_launch_asks_iam_and_stops_without_a_usable_profile(monkeypatch):
    asked = []

    def problem(name):
        asked.append(name)
        return "could not ask IAM whether instance profile 'p' exists (AccessDenied: no)"

    class _EC2:
        def run_instances(self, **kwargs):
            pytest.fail("a machine was started")

    monkeypatch.setattr(lf, "get_sessions", lambda: SESSIONS)
    monkeypatch.setattr(lf, "instance_profile_problem", problem)
    monkeypatch.setattr(lf.boto3, "client", lambda name, **kwargs: _EC2())
    args = _args(sessions=[SESSIONS[0]["exp_id"]], out_prefix="calcium", validate_only=False)
    with pytest.raises(SystemExit, match="could not ask IAM"):
        lf.launch(args)
    assert asked == [lf.INSTANCE_PROFILE_NAME]
