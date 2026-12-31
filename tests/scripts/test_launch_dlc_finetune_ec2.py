"""Tests for ``scripts/launch_dlc_finetune_ec2.py`` (AWS is a stand-in)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import launch_dlc_finetune_ec2 as ldf  # noqa: E402


def _args(*argv: str):
    args = ldf._build_arg_parser().parse_args(["--run-id", "r1", *argv])
    args.part = args.part or "train"
    return args


class TestNames:
    def test_run_prefix(self):
        assert ldf.run_prefix("20261226-a") == "dlc-retrain/runs/20261226-a"

    @pytest.mark.parametrize("name", ["", "a b", "a;rm", "$(x)", "/a", "a'"])
    def test_unsafe_names_stop(self, name):
        with pytest.raises(SystemExit):
            ldf.check_name(name)


class TestScriptArguments:
    def test_train_only(self):
        out = ldf.script_arguments(
            _args("--train-only", "--lr", "1e-5", "--epochs", "9", "--test-sessions", "s1", "s2")
        )
        joined = " ".join(out)
        assert "--sa-finetune --epochs 9 --lr 1e-05 --train-only" in joined
        assert joined.endswith("--test-sessions s1 s2")

    def test_infer_only_with_recordings(self):
        out = ldf.script_arguments(_args("--infer-only", "--part", "i1", "--sessions", "s1"))
        assert out == ["--run-id", "r1", "--part", "i1", "--infer-only", "--sessions", "s1"]

    def test_eval_only(self):
        assert ldf.script_arguments(_args("--eval-only"))[-1] == "--eval-only"

    def test_accepted_by_the_training_script(self):
        sys.modules.setdefault("deeplabcut", MagicMock())
        import run_dlc_retrain as rdr

        parser = rdr._build_arg_parser()
        for argv in (["--train-only", "--test-sessions", "s1"], ["--infer-only"], ["--eval-only"]):
            assert parser.parse_args(ldf.script_arguments(_args(*argv))).run_id == "r1"


class TestUserData:
    def test_no_credentials(self):
        text = ldf.build_user_data(_args("--train-only"))
        for word in ("aws_access_key_id", "aws_secret_access_key", "AKIA", "WANDB_API_KEY"):
            assert word not in text
        assert not hasattr(ldf, "get_s3_credentials")

    def test_stops_by_itself(self):
        text = ldf.build_user_data(_args("--train-only", "--max-hours", "3"))
        assert "MAX_HOURS=3" in text
        assert "trap _hm2p_shutdown EXIT" in text
        assert "shutdown -h now" in text

    def test_branch_and_log_prefix(self):
        text = ldf.build_user_data(_args("--infer-only", "--branch", "feat/x", "--part", "i2"))
        assert "--branch feat/x" in text
        assert "dlc-retrain/runs/r1/logs/i2/_gpu_run_log.txt" in text

    def test_is_valid_bash(self):
        text = ldf.build_user_data(_args("--train-only"))
        subprocess.run(["bash", "-n"], input=text, text=True, check=True)

    def test_fits_the_limit_of_ec2(self):
        assert len(ldf.build_user_data(_args("--train-only")).encode()) < 16384


def _s3(models: bool) -> MagicMock:
    s3 = MagicMock()
    s3.list_objects_v2.return_value = {"Contents": [{"Key": "x"}]} if models else {}
    return s3


class TestCheckLaunch:
    def test_training_a_new_run(self):
        ldf.check_launch(_args("--train-only"), _s3(False), MagicMock())

    def test_running_a_trained_network(self):
        ldf.check_launch(_args("--infer-only"), _s3(True), MagicMock())

    def test_training_twice_is_refused(self):
        with pytest.raises(SystemExit, match="already trained"):
            ldf.check_launch(_args("--train-only"), _s3(True), MagicMock())

    @pytest.mark.parametrize("mode", ["--infer-only", "--eval-only"])
    def test_untrained_network_is_refused(self, mode):
        with pytest.raises(SystemExit, match="no trained network"):
            ldf.check_launch(_args(mode), _s3(False), MagicMock())

    def test_no_instance_profile(self):
        iam = MagicMock()
        iam.get_instance_profile.side_effect = ClientError(
            {"Error": {"Code": "NoSuchEntity", "Message": "cannot be found"}},
            "GetInstanceProfile",
        )
        with pytest.raises(SystemExit) as stop:
            ldf.check_launch(_args("--train-only"), _s3(False), iam)
        assert str(stop.value).startswith(
            f"instance profile {ldf.IAM_PROFILE!r} not found: not launching"
        )

    def test_iam_could_not_be_asked(self):
        iam = MagicMock()
        iam.get_instance_profile.side_effect = ClientError(
            {"Error": {"Code": "AccessDenied", "Message": "not authorized"}},
            "GetInstanceProfile",
        )
        with pytest.raises(SystemExit) as stop:
            ldf.check_launch(_args("--train-only"), _s3(False), iam)
        text = str(stop.value)
        assert text.startswith("could not ask IAM whether instance profile")
        assert "AccessDenied" in text and "not launching" in text
        assert "not found" not in text

    def test_instance_profile_without_a_role(self):
        iam = MagicMock()
        iam.get_instance_profile.return_value = {"InstanceProfile": {"Roles": []}}
        with pytest.raises(SystemExit, match="has no role: not launching"):
            ldf.check_launch(_args("--train-only"), _s3(False), iam)

    def test_no_labels(self):
        s3 = _s3(False)
        s3.head_object.side_effect = RuntimeError("404")
        with pytest.raises(SystemExit, match="no labels"):
            ldf.check_launch(_args("--train-only"), s3, MagicMock())


@pytest.fixture
def aws(monkeypatch, tmp_path):
    clients = {"s3": _s3(False), "iam": MagicMock(), "ec2": MagicMock()}
    clients["ec2"].run_instances.return_value = {"Instances": [{"InstanceId": "i-1"}]}
    monkeypatch.setattr(ldf.boto3, "client", lambda name, **kw: clients[name])
    monkeypatch.setattr(ldf, "STATE_DIR", tmp_path / "state")
    return clients


class TestLaunch:
    def test_dry_run_launches_nothing(self, aws, capsys):
        assert ldf.launch(_args("--train-only", "--dry-run")) is None
        aws["ec2"].run_instances.assert_not_called()
        assert "run_dlc_retrain.py" in capsys.readouterr().out

    def test_machine_terminates_and_uses_the_profile(self, aws, tmp_path):
        assert ldf.launch(_args("--train-only")) == "i-1"
        kwargs = aws["ec2"].run_instances.call_args.kwargs
        assert kwargs["InstanceInitiatedShutdownBehavior"] == "terminate"
        assert kwargs["IamInstanceProfile"] == {"Name": ldf.IAM_PROFILE}
        assert kwargs["InstanceType"] == ldf.INSTANCE_TYPE
        state = json.loads((tmp_path / "state" / "instance_r1_train.json").read_text())
        assert state["instance_id"] == "i-1"


def test_status(aws, capsys):
    aws["ec2"].describe_instances.return_value = {
        "Reservations": [
            {
                "Instances": [
                    {
                        "InstanceId": "i-1",
                        "State": {"Name": "running"},
                        "Tags": [{"Key": "Run", "Value": "r1/train"}],
                    }
                ]
            }
        ]
    }
    ldf.status()
    assert "i-1  running  r1/train" in capsys.readouterr().out
    aws["ec2"].describe_instances.return_value = {"Reservations": []}
    ldf.status()
    assert "No machine" in capsys.readouterr().out


def test_progress(aws, capsys):
    aws["s3"].get_object.return_value = {"Body": MagicMock(read=lambda: b'{"status": "training"}')}
    ldf.progress("r1", "train")
    assert "training" in capsys.readouterr().out
    assert aws["s3"].get_object.call_args.kwargs["Key"].startswith("dlc-retrain/runs/r1/logs/")
    aws["s3"].get_object.side_effect = KeyError("none")
    ldf.progress("r1", "train")
    assert "No progress file" in capsys.readouterr().out


def test_terminate_only_the_named_machine(aws):
    ldf.terminate("i-9")
    aws["ec2"].terminate_instances.assert_called_once_with(InstanceIds=["i-9"])


class TestMain:
    @pytest.mark.parametrize(
        ("argv", "called"),
        [
            (["--status"], "status"),
            (["--terminate", "i-9"], "terminate"),
            (["--progress", "--run-id", "r1"], "progress"),
            (["--infer-only", "--run-id", "r1"], "launch"),
        ],
    )
    def test_dispatch(self, monkeypatch, argv, called):
        calls = {n: MagicMock() for n in ("status", "terminate", "progress", "launch")}
        for name, mock in calls.items():
            monkeypatch.setattr(ldf, name, mock)
        monkeypatch.setattr(sys, "argv", ["launch", *argv])
        ldf.main()
        assert [n for n, m in calls.items() if m.called] == [called]

    def test_run_id_is_needed(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["launch", "--train-only"])
        with pytest.raises(SystemExit, match="run-id"):
            ldf.main()
