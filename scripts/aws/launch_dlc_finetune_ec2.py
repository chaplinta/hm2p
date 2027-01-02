#!/usr/bin/env python3
"""Launch EC2 machines that train DeepLabCut or run it on the videos.

Runs ``scripts/pipeline/run_dlc_retrain.py`` on a GPU machine. Everything goes to
``s3://hm2p-derivatives/dlc-retrain/runs/<run-id>/``: weights, scores and pose files,
with the logs of each machine under ``logs/<part>/``. Nothing on S3 is deleted and the
pose files in use are not touched (see ``scripts/pipeline/promote_finetuned_pose.py``).

- The machine reads and writes S3 through its instance profile; the user data hold no
  credentials.
- CUDA is checked before anything runs. A watchdog stops the machine when the GPU has
  been idle for 30 minutes during processing.
- The machine terminates when the script ends, and after ``--max-hours`` at the latest.

Usage::

    python scripts/aws/launch_dlc_finetune_ec2.py --train-only --run-id 20261226-a --dry-run
    python scripts/aws/launch_dlc_finetune_ec2.py --train-only --run-id 20261226-a --lr 5e-5
    python scripts/aws/launch_dlc_finetune_ec2.py --infer-only --run-id 20261226-a \\
        --part infer-1 --sessions 20210823_16_59_50_1114353 ...
    python scripts/aws/launch_dlc_finetune_ec2.py --progress --run-id 20261226-a --part train
    python scripts/aws/launch_dlc_finetune_ec2.py --status
    python scripts/aws/launch_dlc_finetune_ec2.py --terminate i-0123456789abcdef0
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

import boto3
from ec2_constants import (
    AMI_ID,
    DERIVATIVES_BUCKET,
    IAM_PROFILE,
    KEY_NAME,
    REGION,
    RETRAIN_PREFIX,
    SG_ID,
)
from ec2_utils import (
    APT_INSTALL_SNIPPET,
    DPKG_WAIT_SNIPPET,
    IMDS_HELPER_SNIPPET,
    PYTORCH_CUDA_INSTALL_SNIPPET,
    format_cost_record_launch,
    format_cost_record_shutdown,
    format_gpu_guard,
    format_hard_timeout,
    format_heartbeat,
)

INSTANCE_TYPE = "g5.2xlarge"  # A10G GPU, 8 CPUs for the training images, 32 GB memory
VOLUME_GB = 120
DEFAULT_MAX_HOURS = 12
GIT_REPO = "https://github.com/chaplinta/hm2p.git"
TAG_NAME = "hm2p-dlc-retrain"
STATE_DIR = Path(__file__).resolve().parents[2] / "results" / "dlc-retrain"  # gitignored


def run_prefix(run_id: str) -> str:
    """S3 prefix of a run, without a slash at the end."""
    return f"{RETRAIN_PREFIX}/runs/{check_name(run_id)}"


def check_name(name: str) -> str:
    """Return ``name`` if it is safe in an S3 key and in a shell command, else stop."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", name):
        raise SystemExit(f"not a valid name: {name!r}")
    return name


def script_arguments(args: argparse.Namespace) -> list[str]:
    """Arguments for ``run_dlc_retrain.py``."""
    out = ["--run-id", check_name(args.run_id), "--part", check_name(args.part)]
    if args.eval_only:
        return [*out, "--eval-only"]
    if args.infer_only:
        out.append("--infer-only")
    else:
        out += ["--sa-finetune", "--epochs", str(args.epochs), "--lr", repr(args.lr)]
        if args.train_only:
            out.append("--train-only")
        if args.test_sessions:
            out += ["--test-sessions", *(check_name(s) for s in args.test_sessions)]
    if args.sessions:
        out += ["--sessions", *(check_name(s) for s in args.sessions)]
    return out


def build_user_data(args: argparse.Namespace) -> str:
    """Build the start-up script of the machine. It holds no credentials."""
    log_prefix = f"{run_prefix(args.run_id)}/logs/{check_name(args.part)}"
    command = shlex.join(["python3", "scripts/pipeline/run_dlc_retrain.py", *script_arguments(args)])
    logs = f"s3://{DERIVATIVES_BUCKET}/{log_prefix}"
    return f"""#!/bin/bash
exec > >(tee /var/log/hm2p-dlc-retrain.log) 2>&1
echo "Started: $(date -u)"

mkdir -p /root/.aws
printf '[default]\\nregion = {REGION}\\noutput = json\\n' > /root/.aws/config
export HOME=/root WANDB_MODE=disabled
{IMDS_HELPER_SNIPPET}

_hm2p_shutdown() {{
    aws s3 cp /var/log/hm2p-dlc-retrain.log {logs}/_gpu_run_log.txt || true
    aws s3 cp /var/log/gpu_monitor.csv {logs}/_gpu_monitor.csv || true
    {format_cost_record_shutdown(DERIVATIVES_BUCKET, log_prefix)}
    shutdown -h now
}}
trap _hm2p_shutdown EXIT
{format_hard_timeout(args.max_hours)}
{format_heartbeat(DERIVATIVES_BUCKET, log_prefix, args.instance_type)}
{
        format_cost_record_launch(
            DERIVATIVES_BUCKET,
            log_prefix,
            instance_type=args.instance_type,
            pipeline_step="dlc-retrain-gpu",
            mode=args.part,
        )
    }
{DPKG_WAIT_SNIPPET}

set -ex
{APT_INSTALL_SNIPPET}
{PYTORCH_CUDA_INSTALL_SNIPPET}
{format_gpu_guard(DERIVATIVES_BUCKET, log_prefix)}
aws s3 cp /var/log/hm2p-dlc-retrain.log {logs}/_gpu_run_log.txt || true

git clone -q --branch {check_name(args.branch)} --depth 1 {GIT_REPO} /home/ubuntu/hm2p
cd /home/ubuntu/hm2p
git log --oneline -1 | cat

# No set -e from here: a Python error must still reach the upload of the log.
set +e
{command}
echo "Exit code: $?"
rm -f /tmp/gpu_processing_active
echo "Finished: $(date -u)"
"""


def check_launch(args: argparse.Namespace, s3, iam) -> None:
    """Stop a launch that could not work or would mix with an earlier run."""
    try:
        iam.get_instance_profile(InstanceProfileName=IAM_PROFILE)
    except Exception as exc:
        raise SystemExit(
            f"instance profile {IAM_PROFILE!r} not found: not launching (credentials are "
            f"never written into the user data): {exc}"
        ) from exc
    try:
        s3.head_object(Bucket=DERIVATIVES_BUCKET, Key=f"{RETRAIN_PREFIX}/config.yaml")
    except Exception as exc:
        raise SystemExit("no labels on S3: run scripts/labelling/upload_dlc_labels.py first") from exc
    found = s3.list_objects_v2(
        Bucket=DERIVATIVES_BUCKET, Prefix=f"{run_prefix(args.run_id)}/models/", MaxKeys=1
    ).get("Contents")
    if (args.infer_only or args.eval_only) and not found:
        raise SystemExit(f"run {args.run_id!r} has no trained network on S3")
    if not (args.infer_only or args.eval_only) and found:
        raise SystemExit(f"run {args.run_id!r} is already trained; use another --run-id")


def launch(args: argparse.Namespace) -> str | None:
    """Launch one machine and return its id (None for a dry run)."""
    user_data = build_user_data(args)
    if args.dry_run:
        print(user_data)
        return None
    check_launch(args, boto3.client("s3", region_name=REGION), boto3.client("iam"))
    resp = boto3.client("ec2", region_name=REGION).run_instances(
        ImageId=AMI_ID,
        InstanceType=args.instance_type,
        MinCount=1,
        MaxCount=1,
        KeyName=KEY_NAME,
        SecurityGroupIds=[SG_ID],
        IamInstanceProfile={"Name": IAM_PROFILE},
        UserData=user_data,
        BlockDeviceMappings=[
            {
                "DeviceName": "/dev/sda1",
                "Ebs": {
                    "VolumeSize": VOLUME_GB,
                    "VolumeType": "gp3",
                    "DeleteOnTermination": True,
                },
            }
        ],
        TagSpecifications=[
            {
                "ResourceType": "instance",
                "Tags": [
                    {"Key": "Name", "Value": TAG_NAME},
                    {"Key": "Project", "Value": "hm2p"},
                    {"Key": "Run", "Value": f"{args.run_id}/{args.part}"},
                ],
            }
        ],
        InstanceInitiatedShutdownBehavior="terminate",
    )
    instance_id = resp["Instances"][0]["InstanceId"]
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state = STATE_DIR / f"instance_{args.run_id}_{args.part.replace('/', '_')}.json"
    state.write_text(json.dumps({"instance_id": instance_id, "region": REGION}))
    print(f"Launched {instance_id} ({args.instance_type}, at most {args.max_hours} h)")
    print(f"Outputs: s3://{DERIVATIVES_BUCKET}/{run_prefix(args.run_id)}/")
    return instance_id


def status() -> None:
    """List the machines that are starting or running."""
    r = boto3.client("ec2", region_name=REGION).describe_instances(
        Filters=[
            {"Name": "tag:Name", "Values": [TAG_NAME]},
            {"Name": "instance-state-name", "Values": ["running", "pending"]},
        ]
    )
    found = [i for res in r["Reservations"] for i in res["Instances"]]
    for i in found:
        run = next((t["Value"] for t in i.get("Tags", []) if t["Key"] == "Run"), "")
        print(f"{i['InstanceId']}  {i['State']['Name']}  {run}")
    if not found:
        print("No machine running.")


def progress(run_id: str, part: str) -> None:
    """Print the progress file of one machine."""
    key = f"{run_prefix(run_id)}/logs/{check_name(part)}/_retrain_progress.json"
    try:
        obj = boto3.client("s3", region_name=REGION).get_object(Bucket=DERIVATIVES_BUCKET, Key=key)
        print(json.dumps(json.loads(obj["Body"].read()), indent=2))
    except Exception as exc:
        print(f"No progress file yet ({type(exc).__name__}): {key}")


def terminate(instance_id: str) -> None:
    """Terminate one machine, named by its id."""
    boto3.client("ec2", region_name=REGION).terminate_instances(InstanceIds=[instance_id])
    print(f"Terminated {instance_id}")


def _build_arg_parser() -> argparse.ArgumentParser:
    """Command line of the launcher."""
    parser = argparse.ArgumentParser(description="Train or run DeepLabCut on EC2")
    parser.add_argument("--status", action="store_true", help="list running machines")
    parser.add_argument("--progress", action="store_true", help="print the progress file")
    parser.add_argument("--terminate", metavar="INSTANCE_ID", help="terminate this machine")
    parser.add_argument("--dry-run", action="store_true", help="print the user data only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true", help="train, no videos")
    mode.add_argument("--infer-only", action="store_true", help="run a trained network on videos")
    mode.add_argument("--eval-only", action="store_true", help="score a trained network")
    parser.add_argument("--run-id", help="name of the run (needed except with --status)")
    parser.add_argument("--part", help="name of this machine's logs (default: train or infer)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=5e-5, help="learning rate before the drops")
    parser.add_argument(
        "--test-sessions", nargs="+", metavar="EXP_ID", help="recordings to hold out"
    )
    parser.add_argument(
        "--sessions", nargs="+", metavar="EXP_ID", help="recordings to run the network on"
    )
    parser.add_argument("--branch", default="main", help="git branch to run")
    parser.add_argument("--instance-type", default=INSTANCE_TYPE)
    parser.add_argument("--max-hours", type=int, default=DEFAULT_MAX_HOURS)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    if args.status:
        return status()
    if args.terminate:
        return terminate(args.terminate)
    if not args.run_id:
        sys.exit("--run-id is needed")
    args.part = args.part or (
        "infer" if args.infer_only else "eval" if args.eval_only else "train"
    )
    if args.progress:
        return progress(args.run_id, args.part)
    launch(args)
    return None


if __name__ == "__main__":
    main()
