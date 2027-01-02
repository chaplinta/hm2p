"""Tests for ``scripts/aws/launch_downstream_cpu.py`` (no AWS calls)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "aws"))

import launch_downstream_cpu as ld  # noqa: E402


def script(**kw) -> str:
    args = {"tag": "t1", "stages": ["3", "5"], "exp_ids": ["A_1", "B_2"], "bucket": "bkt"}
    return ld.build_user_data(**(args | kw))


class TestBuildUserData:
    def test_contents(self):
        ud = script(parallel=3, branch="feat/x")
        assert ud.startswith("#!/bin/bash")
        assert "--branch feat/x" in ud and "xargs -P 3" in ud and "uv sync -q --frozen" in ud
        first = ud.index("run_stage 3 scripts/pipeline/run_stage3_kinematics.py")
        assert first < ud.index("run_stage 5 scripts/pipeline/run_stage5_sync.py")
        assert "s3://bkt/_downstream_logs/t1/_done.json" in ud
        assert "@" not in ud.replace('"$@"', "")

    def test_no_credentials(self):
        assert "AWS_ACCESS_KEY_ID" not in script() and "AWS_SECRET" not in script()

    def test_valid_bash(self):
        subprocess.run(["bash", "-n"], input=script(), text=True, check=True)

    @pytest.mark.parametrize(
        ("kw", "message"),
        [
            ({"stages": ["4"]}, "unknown stages"),
            ({"stages": []}, "at least one"),
            ({"exp_ids": []}, "at least one"),
            ({"tag": "a b"}, "tag"),
        ],
    )
    def test_bad_input(self, kw, message):
        with pytest.raises(ValueError, match=message):
            script(**kw)


class TestStageOrder:
    """Run the part of the script that calls the stages, with a stand-in for python."""

    def run(self, tmp_path: Path, fails: str) -> tuple[int, str]:
        python = tmp_path / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(f'#!/bin/bash\necho "$2 $4" >> calls.txt\n[[ "$*" != *"{fails}"* ]]\n')
        python.chmod(0o755)
        (tmp_path / "aws").write_text("#!/bin/bash\n")
        (tmp_path / "aws").chmod(0o755)
        ud = script(parallel=1).replace("/tmp/", f"{tmp_path}/")
        part = f'export PATH="{tmp_path}:$PATH"\n' + ud[ud.index("run_one() {") :]
        done = subprocess.run(
            ["bash", "-c", part], cwd=tmp_path, capture_output=True, text=True, check=False
        )
        return done.returncode, (tmp_path / "calls.txt").read_text()

    def test_all_work(self, tmp_path: Path):
        code, calls = self.run(tmp_path, "nothing fails")
        assert code == 0
        assert [c.split()[1] for c in calls.splitlines()] == ["A_1", "B_2", "A_1", "B_2"]

    def test_failure_stops_the_next_stage(self, tmp_path: Path):
        code, calls = self.run(tmp_path, "A_1")
        assert code == 1
        assert "stage5" not in calls and "B_2" in calls


class TestLaunch:
    def test_state_and_profile(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(ld, "STATE_DIR", tmp_path / "d")
        ec2 = MagicMock()
        ec2.run_instances.return_value = {"Instances": [{"InstanceId": "i-1"}]}
        assert ld.launch(ec2, "t1", "ud") == "i-1"
        kw = ec2.run_instances.call_args.kwargs
        assert kw["InstanceInitiatedShutdownBehavior"] == "terminate"
        assert kw["IamInstanceProfile"] == {"Name": ld.IAM_PROFILE}
        assert json.loads(ld.state_file("t1").read_text())["instance_id"] == "i-1"
        with pytest.raises(FileExistsError):
            ld.launch(ec2, "t1", "ud")


def test_dry_run_prints_script(capsys):
    ld.main(["--tag", "t1", "--stages", "3", "--sessions", "A_1", "--dry-run"])
    out = capsys.readouterr().out
    assert "run_stage 3" in out and "run_stage 5" not in out
