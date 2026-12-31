"""Tests for ``scripts/launch_cascade_ec2.py`` (no AWS calls)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import launch_cascade_ec2 as lce  # noqa: E402


def test_is_new_marker_ignores_previous_runs() -> None:
    launched = "2026-10-07T09:13:00Z"
    assert not lce.is_new_marker({"finished": "2026-09-25T04:15:51Z"}, launched)
    assert lce.is_new_marker({"finished": "2026-10-07T09:40:00Z"}, launched)
    assert not lce.is_new_marker({}, launched)


def test_user_data_contents() -> None:
    ud = lce.build_user_data(model="M", bucket="bkt", chunk=32, git_branch="dev")
    assert ud.startswith("#!/bin/bash")
    assert "s3://bkt/models/cascade/M.zip" in ud
    assert "--model M" in ud and "--chunk 32" in ud
    assert "--branch dev" in ud
    assert f"s3://bkt/{lce.DONE_KEY}" in ud
    assert "TF_USE_LEGACY_KERAS=1" in ud
    assert "shutdown -h now" in ud
    assert "--overwrite" not in ud
    assert "--overwrite" in lce.build_user_data(overwrite=True)


def test_user_data_holds_no_credentials_and_always_shuts_down() -> None:
    import inspect

    ud = lce.build_user_data()
    assert "aws_secret_access_key" not in ud and "credentials" not in ud
    assert "trap " in ud and "shutdown -h now' EXIT" in ud
    source = inspect.getsource(lce)
    assert (
        "get_s3_credentials" not in source
        and 'InstanceInitiatedShutdownBehavior="terminate"' in source
    )


def test_user_data_is_valid_bash(tmp_path: Path) -> None:
    if shutil.which("bash") is None:
        pytest.skip("bash not available")
    script = tmp_path / "ud.sh"
    script.write_text(lce.build_user_data())
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0


def test_parser_defaults() -> None:
    args = lce._build_arg_parser().parse_args([])
    assert args.model == lce.DEFAULT_MODEL and args.chunk == lce.DEFAULT_CHUNK == 24
    assert args.instance_type == lce.INSTANCE_TYPE and not args.wait
    args = lce._build_arg_parser().parse_args(["--wait", "--chunk", "16", "--overwrite"])
    assert args.wait and args.chunk == 16 and args.overwrite


def test_default_chunk_is_that_of_the_runner() -> None:
    import inspect

    import run_cascade as rc

    runner_default = inspect.signature(rc.run_session).parameters["chunk"].default
    assert runner_default == lce.DEFAULT_CHUNK
    assert f"--chunk {lce.DEFAULT_CHUNK}" in lce.build_user_data()


def test_user_data_for_takes_every_option() -> None:
    args = lce._build_arg_parser().parse_args(
        ["--model", "M", "--chunk", "16", "--branch", "dev", "--overwrite"]
    )
    assert lce.user_data_for(args) == lce.build_user_data(
        model="M", chunk=16, git_branch="dev", overwrite=True
    )
    plain = lce._build_arg_parser().parse_args([])
    assert lce.user_data_for(plain) == lce.build_user_data()


def test_dry_run_prints_the_script_a_launch_sends(monkeypatch, tmp_path, capsys) -> None:
    import boto3

    argv = ["--model", "M", "--chunk", "16", "--branch", "dev", "--overwrite"]
    assert lce.main([*argv, "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "--chunk 16 --overwrite" in printed and "--branch dev" in printed

    sent: dict = {}

    class _FakeEC2:
        def run_instances(self, **kwargs):
            sent.update(kwargs)
            return {"Instances": [{"InstanceId": "i-test"}]}

    monkeypatch.setattr(boto3, "client", lambda name, **kwargs: _FakeEC2())
    monkeypatch.setattr(lce, "STATE_FILE", tmp_path / "stage4" / "instance_cascade.json")
    assert lce.main(argv) == 0
    assert printed == sent["UserData"] + "\n"
    assert sent["IamInstanceProfile"] == {"Name": lce.IAM_PROFILE}
    assert sent["InstanceInitiatedShutdownBehavior"] == "terminate"


def test_marker_says_failed_when_the_runner_exits_with_an_error() -> None:
    ud = lce.build_user_data()
    assert 'STATUS="ok"' in ud
    # run_cascade.py exits 1 when a session ended in an error
    assert '|| STATUS="failed"' in ud.split("scripts/run_cascade.py", 1)[1]
    assert '\\"status\\": \\"$STATUS\\"' in ud
