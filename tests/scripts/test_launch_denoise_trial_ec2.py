"""Tests for the denoiser trial launcher (no AWS calls; fake clients)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "aws"))

import launch_denoise_trial_ec2 as ld  # noqa: E402

from hm2p.extraction import denoise_trial as dt  # noqa: E402

EXP = "20211102_15_11_34_1115465"


class _Client:
    def __init__(self, profile: bool = True, running: list[str] | None = None, keys: int = 0):
        self.profile, self.running, self.keys = profile, running or [], keys
        self.launched: list[dict] = []
        self.terminated: list[str] = []

    # iam
    def get_instance_profile(self, InstanceProfileName):  # noqa: N803
        if not self.profile:
            raise RuntimeError("NoSuchEntity")
        return {"InstanceProfile": {"Roles": [{"RoleName": "r"}]}}

    # ec2
    def describe_instances(self, Filters=None, InstanceIds=None):  # noqa: N803
        ids = InstanceIds or self.running
        return {
            "Reservations": [
                {"Instances": [{"InstanceId": i, "State": {"Name": "running"}} for i in ids]}
            ]
        }

    def run_instances(self, **kwargs):
        self.launched.append(kwargs)
        return {"Instances": [{"InstanceId": "i-0abc"}]}

    def terminate_instances(self, InstanceIds):  # noqa: N803
        self.terminated += InstanceIds

    # s3
    def list_objects_v2(self, Bucket, Prefix, MaxKeys):  # noqa: N803
        return {"KeyCount": self.keys}


class _Session:
    def __init__(self, **kwargs):
        self.c = _Client(**kwargs)

    def client(self, name):
        return self.c


def _args(*extra: str):
    return ld.build_parser().parse_args(["--tag", "t1", *extra])


class TestUserData:
    def test_is_valid_bash_without_credentials(self, tmp_path: Path) -> None:
        text = ld.build_user_data(EXP, "t1", frames=2000, train_minutes=10, max_hours=3)
        script = tmp_path / "user-data.sh"
        script.write_text(text)
        assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0  # noqa: S603, S607
        assert text.startswith("#!/bin/bash\n")
        lowered = text.lower()
        for word in ("aws_access_key_id", "aws_secret_access_key", "akia", "credentials"):
            assert word not in lowered
        # no template field or indentation left over
        assert "{" not in text.replace("{ echo", "").replace("() {", "").replace(
            "upload_log() {", ""
        )
        assert not any(
            line.startswith("        ") and "--" not in line for line in text.splitlines()[:5]
        )

    def test_content(self) -> None:
        text = ld.build_user_data(
            EXP, "t1", branch="feat/x", frames=2000, train_minutes=10, max_hours=3
        )
        for m in dt.METHODS:
            url, commit = dt.REPOSITORIES[m]
            assert f"git clone -q {url}" in text and f"checkout -q {commit}" in text
            assert f"--{m}-repo {ld.REPO_DIRS[m]} --{m}-python /opt/venv-{m}/bin/python" in text
        assert f"--session {EXP} --tag t1 --work /opt/work" in text
        assert "--frames 2000 --train-minutes 10" in text
        assert "sleep $((3 * 3600))" in text and "trap finish EXIT" in text
        assert text.count("shutdown -h now") == 2
        assert "--branch feat/x" in text and "suite2p==1.1.0" in text
        assert f"denoise-trial/_instance-logs/t1-{EXP}.log" in text
        assert f"denoise-trial/t1/{EXP}/logs/gpu.csv" in text

    def test_refuses_a_bad_tag(self) -> None:
        with pytest.raises(ValueError):
            ld.build_user_data(EXP, "a/b")


class TestSettings:
    def test_defaults_smoke_and_overrides(self) -> None:
        assert ld.settings_from_args(_args()) == ld.FULL
        assert ld.FULL == {
            "frames": 0, "train_minutes": 180.0, "max_hours": 12, "srdtrans_train_patches": 6000,
        }  # fmt: skip
        assert ld.settings_from_args(_args("--smoke")) == ld.SMOKE
        got = ld.settings_from_args(_args("--smoke", "--frames", "3000", "--max-hours", "2"))
        assert got == {
            "frames": 3000, "train_minutes": 10.0, "max_hours": 2, "srdtrans_train_patches": 300,
        }  # fmt: skip
        assert (
            ld.settings_from_args(_args("--srdtrans-train-patches", "900"))[
                "srdtrans_train_patches"
            ]
            == 900
        )


class TestEnvironments:
    def test_packages_the_first_run_lacked(self) -> None:
        assert " six" in ld.TOOL_ENVS["support"][1]
        for name in ("matplotlib", "pyyaml", "torchvision==0.14.1+cu117"):
            assert name in ld.TOOL_ENVS["srdtrans"][1]

    def test_import_check_per_tool(self) -> None:
        assert set(ld.IMPORT_CHECKS) == set(dt.METHODS)
        text = ld.build_user_data(EXP, "t1", srdtrans_train_patches=300)
        for m in dt.METHODS:
            assert (
                f'(cd {ld.REPO_DIRS[m]} && /opt/venv-{m}/bin/python -c "{ld.IMPORT_CHECKS[m]}")'
                in text
            )
            assert f'echo "IMPORT CHECK FAILED: {m}"' in text
        assert "--srdtrans-train-patches 300 " in text
        assert "--srdtrans-train-patches 6000 " in ld.build_user_data(EXP, "t1")


class TestLaunch:
    @pytest.fixture(autouse=True)
    def _state(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ld, "STATE_FILE", tmp_path / "state" / "instance.json")

    def test_launches_with_the_instance_profile(self, capsys: pytest.CaptureFixture[str]) -> None:
        session = _Session()
        assert ld.launch(_args("--smoke"), session) == "i-0abc"
        (call,) = session.c.launched
        assert call["IamInstanceProfile"] == {"Name": ld.IAM_PROFILE}
        assert call["InstanceInitiatedShutdownBehavior"] == "terminate"
        assert call["InstanceType"] == "g5.xlarge" and call["MaxCount"] == 1
        assert "--frames 2000" in call["UserData"]
        state = json.loads(ld.STATE_FILE.read_text())
        assert (
            state["instance_id"] == "i-0abc" and state["tag"] == "t1" and state["frames"] == 2000
        )
        out = capsys.readouterr().out
        assert "launched i-0abc" in out and "hard stop after 3 h" in out

    def test_stops_without_the_instance_profile(self) -> None:
        session = _Session(profile=False)
        with pytest.raises(SystemExit, match="never put into"):
            ld.launch(_args(), session)
        assert session.c.launched == []

    def test_stops_if_an_instance_is_running(self) -> None:
        session = _Session(running=["i-1"])
        with pytest.raises(SystemExit, match="already running"):
            ld.launch(_args(), session)
        assert session.c.launched == []

    def test_stops_if_the_prefix_is_in_use(self) -> None:
        session = _Session(keys=1)
        with pytest.raises(SystemExit, match="not empty"):
            ld.launch(_args(), session)
        assert session.c.launched == []

    def test_status_and_terminate(self) -> None:
        assert ld.status(_Session()) == "no instance recorded"
        assert ld.terminate(_Session()) == "no instance recorded"
        session = _Session()
        ld.launch(_args(), session)
        assert ld.status(session) == "i-0abc (t1): running"
        assert ld.terminate(session) == "terminating i-0abc"
        assert session.c.terminated == ["i-0abc"]


class TestMain:
    def test_dry_run_prints_the_user_data(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert ld.main(["--tag", "t1", "--smoke", "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert out.startswith("#!/bin/bash") and "--frames 2000" in out

    def test_tag_is_required(self) -> None:
        with pytest.raises(SystemExit, match="--tag"):
            ld.main(["--dry-run"])

    def test_status_and_terminate_without_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(ld, "STATE_FILE", tmp_path / "none.json")
        assert ld.main(["--status"]) == 0 and ld.main(["--terminate"]) == 0
        assert capsys.readouterr().out.count("no instance recorded") == 2
