"""Tests for scripts/launch_suite2p_ec2.py (no AWS calls)."""

from __future__ import annotations

import argparse
import json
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


def test_user_data_uses_movement_timestamps_and_pinned_suite2p():
    ud = ls.build_user_data(SESSIONS, branch="feat/x", tag="t")
    # timestamps.h5 is written by Stage 0 under movement/; the old timestamps/ path never existed
    assert "/movement/{sub}/{ses_id}/timestamps.h5" in ud
    assert "/timestamps/{sub}/" not in ud
    assert "timestamps.h5 missing" in ud  # a missing file fails the session (no fps fallback)
    assert f"suite2p=={ls.SUITE2P_VERSION}" in ud
    assert "uv venv -q -p 3.12" in ud and "git clone -q --branch feat/x" in ud
    assert "git+https" not in ud  # git+ installs initialise submodules (broken gitlink in repo)
    assert "ca_extraction/_progress_t.json" in ud and "ca_extraction/_suite2p_t.log" in ud


def test_sessions_carry_the_bad_frame_column():
    sessions = {s["exp_id"]: s for s in ls.get_sessions()}
    assert len(sessions) == 26
    assert sessions["20210920_11_09_37_1114356"]["bad_2p_frames"] == "16840-18000"
    assert sessions["20211102_15_11_34_1115465"]["bad_2p_frames"] == ""


def test_user_data_uses_the_default_profile_bad_frames_and_deletes_nothing():
    sessions = [dict(SESSIONS[0], bad_2p_frames="5-9")]
    ud = ls.build_user_data(sessions)
    assert "parse_frame_ranges(ses.get('bad_2p_frames', ''))" in ud
    assert '"bad_2p_frames": "5-9"' in ud
    # the indicator is no longer fixed to GCaMP6s, and nothing is removed on S3
    assert "GCaMP6s" not in ud and "indicator" not in ud
    assert "'rm'" not in ud and "s3 rm" not in ud


def test_user_data_holds_no_credentials_and_the_module_cannot_read_them():
    ud = ls.build_user_data(SESSIONS)
    assert "aws_access_key_id" not in ud and "aws_secret_access_key" not in ud
    assert "/root/.aws/credentials" not in ud
    assert "Using IAM instance profile" in ud
    assert not hasattr(ls, "get_s3_credentials")


def test_user_data_stops_after_the_time_limit_and_reports_each_session():
    ud = ls.build_user_data(SESSIONS, max_hours=5)
    assert '(sleep $((5 * 3600)); echo "TIMEOUT after 5 h"; upload_log; shutdown -h now) &' in ud
    assert "Session took" in ud
    assert "hm2p commit:" in ud
    assert ud.rstrip().endswith("shutdown -h now")


def test_user_data_writes_under_the_output_prefix_without_movie_binaries():
    ud = ls.build_user_data(SESSIONS, tag="a", out_prefix="ca_extraction_trial/run-1")
    assert "s3://hm2p-derivatives/ca_extraction_trial/run-1/{sub}/{ses_id}/suite2p/" in ud
    assert "ca_extraction_trial/run-1/_progress_a.json" in ud
    assert "ca_extraction_trial/run-1/_suite2p_a.log" in ud
    assert "hm2p-derivatives/ca_extraction/" not in ud
    assert "'--exclude', '*.bin'," in ud


@pytest.mark.parametrize("prefix", ["ca_extraction", "ca_extraction_trial/run-1", "a.b/c_d"])
def test_check_out_prefix_accepts_plain_prefixes(prefix):
    assert ls.check_out_prefix(prefix) == prefix


@pytest.mark.parametrize("prefix", ["", "/abs", "trailing/", "a//b", "../up", "a b", "s3://x"])
def test_check_out_prefix_refuses_other_text(prefix):
    with pytest.raises(SystemExit):
        ls.check_out_prefix(prefix)
    with pytest.raises(SystemExit):
        ls.build_user_data(SESSIONS, out_prefix=prefix)


def test_keys_follow_tag_and_prefix():
    progress, log, state = ls._keys("", "ca_extraction")
    assert (progress, log) == ("ca_extraction/_progress.json", "ca_extraction/_suite2p.log")
    assert state == ls.STATE_DIR / "instance.json"
    progress, log, state = ls._keys("s1", "trial/x")
    assert (progress, log) == ("trial/x/_progress_s1.json", "trial/x/_suite2p_s1.log")
    assert state == ls.STATE_DIR / "instance_s1.json"
    # the state file is inside the repository, not in the home folder
    assert ls.REPO_ROOT in state.parents


class FakeS3:
    def __init__(self, count: int) -> None:
        self.count = count
        self.calls: list[dict] = []

    def list_objects_v2(self, **kwargs):
        self.calls.append(kwargs)
        return {"KeyCount": self.count}


def test_prefix_has_objects_lists_one_key_under_the_prefix():
    s3 = FakeS3(1)
    assert ls.prefix_has_objects(s3, "trial/x") is True
    assert s3.calls == [{"Bucket": ls.DERIVATIVES_BUCKET, "Prefix": "trial/x/", "MaxKeys": 1}]
    assert ls.prefix_has_objects(FakeS3(0), "trial/x") is False


NOT_FOUND = f"instance profile {ls.INSTANCE_PROFILE_NAME!r} not found"
NOT_ASKED = (
    f"could not ask IAM whether instance profile {ls.INSTANCE_PROFILE_NAME!r} exists "
    "(AccessDenied: not authorized)"
)


def test_check_launch():
    ls.check_launch("ca_extraction", profile_problem=None, prefix_in_use=True)
    ls.check_launch("trial/x", profile_problem=None, prefix_in_use=False)
    with pytest.raises(SystemExit, match="not empty"):
        ls.check_launch("trial/x", profile_problem=None, prefix_in_use=True)


def test_check_launch_says_whether_the_profile_is_missing_or_iam_was_not_asked():
    with pytest.raises(SystemExit) as stop:
        ls.check_launch("ca_extraction", profile_problem=NOT_FOUND, prefix_in_use=False)
    assert str(stop.value).startswith(f"{NOT_FOUND}: not launching")
    with pytest.raises(SystemExit) as stop:
        ls.check_launch("ca_extraction", profile_problem=NOT_ASKED, prefix_in_use=False)
    assert str(stop.value).startswith(f"{NOT_ASKED}: not launching")
    assert "not found" not in str(stop.value)


class FakeWaiter:
    def wait(self, **kwargs):
        return None


class FakeEC2:
    def __init__(self) -> None:
        self.run_kwargs: dict | None = None

    def run_instances(self, **kwargs):
        self.run_kwargs = kwargs
        return {"Instances": [{"InstanceId": "i-test"}]}

    def get_waiter(self, name):
        return FakeWaiter()

    def describe_instances(self, **kwargs):
        return {"Reservations": [{"Instances": [{"PublicIpAddress": "192.0.2.1"}]}]}


def _args(**over) -> argparse.Namespace:
    base = {
        "sessions": None,
        "branch": "main",
        "tag": "",
        "out_prefix": "ca_extraction",
        "instance_type": "c5.2xlarge",
        "max_hours": 12,
    }
    base.update(over)
    base.setdefault("align_scan_lines", False)
    return argparse.Namespace(**base)


def _patch_aws(monkeypatch, tmp_path, ec2, s3, profile_problem=None):
    monkeypatch.setattr(ls, "get_sessions", lambda: SESSIONS)
    monkeypatch.setattr(ls, "STATE_DIR", tmp_path)
    monkeypatch.setattr(ls, "instance_profile_problem", lambda name: profile_problem)
    monkeypatch.setattr(ls, "ensure_key_pair", lambda _ec2: "key")
    monkeypatch.setattr(ls, "ensure_security_group", lambda _ec2: "sg-test")
    monkeypatch.setattr(ls.boto3, "client", lambda name, **kw: ec2 if name == "ec2" else s3)


def test_launch_terminates_on_shutdown_and_uses_the_instance_profile(monkeypatch, tmp_path):
    ec2, s3 = FakeEC2(), FakeS3(0)
    _patch_aws(monkeypatch, tmp_path, ec2, s3)
    ls.launch(_args(tag="t", out_prefix="trial/x", max_hours=4, instance_type="c5.4xlarge"))
    kw = ec2.run_kwargs
    assert kw is not None
    assert kw["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert kw["IamInstanceProfile"] == {"Name": ls.INSTANCE_PROFILE_NAME}
    assert kw["InstanceType"] == "c5.4xlarge"
    assert "aws_secret_access_key" not in kw["UserData"]
    assert "trial/x/{sub}/{ses_id}/suite2p/" in kw["UserData"]
    assert "sleep $((4 * 3600))" in kw["UserData"]
    state = json.loads((tmp_path / "instance_t.json").read_text())
    assert state == {"instance_id": "i-test", "region": ls.REGION, "out_prefix": "trial/x"}


@pytest.mark.parametrize("problem", [NOT_FOUND, NOT_ASKED])
def test_launch_stops_without_a_usable_instance_profile(monkeypatch, tmp_path, problem):
    ec2 = FakeEC2()
    _patch_aws(monkeypatch, tmp_path, ec2, FakeS3(0), profile_problem=problem)
    with pytest.raises(SystemExit) as stop:
        ls.launch(_args())
    assert str(stop.value).startswith(f"{problem}: not launching")
    assert ec2.run_kwargs is None


def test_launch_asks_for_the_profile_of_this_launcher(monkeypatch, tmp_path):
    asked = []
    _patch_aws(monkeypatch, tmp_path, FakeEC2(), FakeS3(0))
    monkeypatch.setattr(ls, "instance_profile_problem", lambda name: asked.append(name))
    ls.launch(_args())
    assert asked == [ls.INSTANCE_PROFILE_NAME]


def test_launch_stops_when_a_trial_prefix_is_in_use(monkeypatch, tmp_path):
    ec2 = FakeEC2()
    _patch_aws(monkeypatch, tmp_path, ec2, FakeS3(3))
    with pytest.raises(SystemExit, match="not empty"):
        ls.launch(_args(out_prefix="trial/x"))
    assert ec2.run_kwargs is None
    # the default prefix holds the stored outputs and is written to in place
    ls.launch(_args())
    assert ec2.run_kwargs is not None


def test_align_scan_lines_is_off_unless_asked():
    sessions = [{"exp_id": "e", "sub": "sub-1", "ses": "ses-1", "bad_2p_frames": ""}]
    assert "align_scan_lines=False" in ls.build_user_data(sessions)
    assert "align_scan_lines=True" in ls.build_user_data(sessions, align_scan_lines=True)
