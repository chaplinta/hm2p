#!/usr/bin/env python3
"""Launch one GPU instance for the denoiser trial (``scripts/pipeline/run_denoise_trial.py``).

The instance installs Suite2p and hm2p, clones SUPPORT, SRDTrans and FAST at
the commits fixed in ``hm2p.extraction.denoise_trial``, gives each its own
Python environment, runs the trial for one session and terminates itself.
Results go to ``s3://hm2p-derivatives/denoise-trial/<tag>/<exp_id>/``; the
launcher refuses a prefix that already holds an object.

S3 access is through the instance profile only. If the profile does not
exist the launcher stops: no credentials are ever written into the instance
user data.

Usage
-----
    python scripts/aws/launch_denoise_trial_ec2.py --tag smoke-1 --smoke --dry-run
    python scripts/aws/launch_denoise_trial_ec2.py --tag smoke-1 --smoke
    python scripts/aws/launch_denoise_trial_ec2.py --tag trial-1
    python scripts/aws/launch_denoise_trial_ec2.py --status | --terminate

``--smoke`` uses the first 2,000 frames and ten minutes of training per tool:
a check that the whole chain runs, and a measurement of speed and memory.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "src"))

from ec2_constants import (  # noqa: E402
    AMI_ID,
    DERIVATIVES_BUCKET,
    IAM_PROFILE,
    INSTANCE_PRICES,
    KEY_NAME,
    REGION,
    SG_ID,
)

from hm2p.extraction import denoise_trial as dt  # noqa: E402

INSTANCE_TYPE = "g5.xlarge"  # one A10G (24 GB), 4 vCPU, 16 GB
DEFAULT_SESSION = "20211102_15_11_34_1115465"
GIT_REPO = "https://github.com/chaplinta/hm2p.git"
SUITE2P_VERSION = "1.1.0"  # the version that produced the stored ROIs
STATE_FILE = REPO_ROOT / "results" / "denoise-trial" / "instance.json"
TAG = {"Key": "Project", "Value": "hm2p-denoise-trial"}
LOG_PREFIX = "denoise-trial/_instance-logs"
SMOKE = {"frames": 2000, "train_minutes": 10.0, "max_hours": 3, "srdtrans_train_patches": 300}
FULL = {"frames": 0, "train_minutes": 180.0, "max_hours": 12, "srdtrans_train_patches": 6000}

TORCH_CU117 = (
    "--extra-index-url https://download.pytorch.org/whl/cu117 --index-strategy unsafe-best-match"
)
TOOL_ENVS: dict[str, tuple[str, str]] = {
    # Python version and packages, following each repository's own instructions
    "support": (
        "3.9",
        f'{TORCH_CU117} "torch==1.13.1+cu117" "numpy==1.23.4" "scikit-image==0.19.2" '
        '"tqdm==4.64.1" "tensorboard==2.10.0" "zarr<3" tifffile six',
    ),
    "srdtrans": (
        "3.9",
        f'{TORCH_CU117} "torch==1.13.1+cu117" "torchvision==0.14.1+cu117" "numpy<2" tifffile '
        'einops "timm==0.6.13" tqdm scikit-image matplotlib pyyaml',
    ),
    "fast": (
        "3.9",
        '"numpy==1.24.1" "torch==2.5.1" "torchvision==0.20.1" "scikit-image==0.24.0" '
        '"tqdm==4.66.5" "csbdeep==0.8.1" tifffile',
    ),
}
REPO_DIRS = {"support": "/opt/SUPPORT", "srdtrans": "/opt/SRDTrans", "fast": "/opt/FAST"}
IMPORT_CHECKS: dict[str, str] = {
    # what each tool's training and denoising scripts import, tried once after the
    # environment is built so that a missing package shows in the first minutes
    "support": "import src.train, src.test",
    "srdtrans": "import utils, data_process, sampling; from SRDTrans import SRDTrans",
    "fast": "import torch, tifffile, skimage, tqdm",
}


def build_user_data(
    exp_id: str,
    tag: str,
    branch: str = "main",
    frames: int = 0,
    train_minutes: float = 180.0,
    max_hours: int = 12,
    srdtrans_train_patches: int = 6000,
) -> str:
    """Start-up script of the instance. Holds no credentials."""
    prefix = dt.trial_prefix(tag, exp_id)
    log_key = f"{LOG_PREFIX}/{tag}-{exp_id}.log"
    tools = []
    run_args = []
    for m in dt.METHODS:
        url, commit = dt.REPOSITORIES[m]
        version, packages = TOOL_ENVS[m]
        tools.append(
            f"git clone -q {url} {REPO_DIRS[m]} && git -C {REPO_DIRS[m]} checkout -q {commit}\n"
            f"uv venv -q -p {version} /opt/venv-{m}\n"
            f"uv pip install -q --python /opt/venv-{m}/bin/python {packages}\n"
            f"/opt/venv-{m}/bin/python -c \"import torch; print('{m}: torch', torch.__version__, "
            f"'cuda', torch.cuda.is_available())\"\n"
            f'(cd {REPO_DIRS[m]} && /opt/venv-{m}/bin/python -c "{IMPORT_CHECKS[m]}") '
            f'&& echo "{m}: imports ok" || echo "IMPORT CHECK FAILED: {m}"'
        )
        run_args.append(f"--{m}-repo {REPO_DIRS[m]} --{m}-python /opt/venv-{m}/bin/python")
    tools_block = "\n".join(tools)
    run_block = " \\\n    ".join(run_args)
    return textwrap.dedent("""\
        #!/bin/bash
        exec > >(tee /var/log/hm2p-denoise.log) 2>&1
        echo "=== hm2p denoiser trial: {exp_id}, tag {tag} ==="
        echo "Started: $(date -u)"

        # hard stop: the instance terminates on shutdown
        (sleep $(({max_hours} * 3600)); echo "TIMEOUT after {max_hours} h"; shutdown -h now) &

        upload_log() {{
            aws s3 cp /var/log/hm2p-denoise.log s3://{bucket}/{log_key} --region {region} >/dev/null 2>&1 || true
        }}
        finish() {{
            upload_log
            shutdown -h now
        }}
        trap finish EXIT
        (while true; do sleep 300; upload_log; done) &

        export DEBIAN_FRONTEND=noninteractive
        export AWS_DEFAULT_REGION={region}
        while fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; do sleep 10; done
        apt-get update -qq
        apt-get install -y -qq git libhdf5-dev pkg-config
        command -v aws >/dev/null || apt-get install -y -qq awscli

        nvidia-smi || {{ echo "FATAL: no GPU"; exit 1; }}
        nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 \\
            > /var/log/hm2p-gpu.csv 2>&1 &

        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="/root/.local/bin:$PATH"

        # Stage 1 environment, as in launch_suite2p_ec2.py
        uv venv -q -p 3.12 /opt/hm2p
        uv pip install -q --python /opt/hm2p/bin/python "suite2p=={suite2p}" xgboost scikit-image \\
            scikit-learn joblib numpy scipy pandas h5py tqdm structlog rich typer roiextractors \\
            pandera boto3 tifffile
        git clone -q --branch {branch} --depth 1 {git_repo} /opt/hm2p-repo
        uv pip install -q --python /opt/hm2p/bin/python --no-deps -e /opt/hm2p-repo
        git -C /opt/hm2p-repo log --oneline -1

        # the three denoisers, each at a fixed commit in its own environment
        set -e
        {tools_block}
        set +e

        cd /opt/hm2p-repo
        /opt/hm2p/bin/python scripts/pipeline/run_denoise_trial.py \\
            --session {exp_id} --tag {tag} --work /opt/work \\
            --frames {frames} --train-minutes {train_minutes} \\
            --srdtrans-train-patches {srdtrans_train_patches} \\
            {run_block}
        echo "run_denoise_trial exit status: $?"

        aws s3 cp /var/log/hm2p-gpu.csv s3://{bucket}/{prefix}logs/gpu.csv --region {region} || true
        echo "=== finished: $(date -u) ==="
        """).format(
        exp_id=exp_id,
        tag=tag,
        max_hours=int(max_hours),
        bucket=DERIVATIVES_BUCKET,
        log_key=log_key,
        region=REGION,
        suite2p=SUITE2P_VERSION,
        branch=branch,
        git_repo=GIT_REPO,
        tools_block=tools_block,
        frames=int(frames),
        train_minutes=train_minutes,
        srdtrans_train_patches=int(srdtrans_train_patches),
        run_block=run_block,
        prefix=prefix,
    )


def settings_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Frames, training time, hard stop and SRDTrans patches: the smoke values unless given."""
    base = SMOKE if args.smoke else FULL
    given = {
        "frames": args.frames,
        "train_minutes": args.train_minutes,
        "max_hours": args.max_hours,
        "srdtrans_train_patches": args.srdtrans_train_patches,
    }
    return {k: base[k] if v is None else v for k, v in given.items()}


def instance_profile_exists(iam: Any) -> bool:
    """True if the instance profile exists and has a role."""
    try:
        resp = iam.get_instance_profile(InstanceProfileName=IAM_PROFILE)
    except Exception:
        return False
    return len(resp["InstanceProfile"]["Roles"]) > 0


def running_trial_instances(ec2: Any) -> list[str]:
    """Ids of trial instances that are pending or running."""
    resp = ec2.describe_instances(
        Filters=[
            {"Name": f"tag:{TAG['Key']}", "Values": [TAG["Value"]]},
            {"Name": "instance-state-name", "Values": ["pending", "running"]},
        ]
    )
    return [i["InstanceId"] for r in resp["Reservations"] for i in r["Instances"]]


def launch(args: argparse.Namespace, session: Any = None) -> str:
    """Start the instance; returns its id.

    Stops before launching if the instance profile is missing, a trial
    instance is already running, or the S3 prefix is not empty.
    """
    if session is None:  # pragma: no cover
        import boto3

        session = boto3.session.Session(region_name=REGION)
    ec2, iam, s3 = session.client("ec2"), session.client("iam"), session.client("s3")
    cfg = settings_from_args(args)
    prefix = dt.trial_prefix(args.tag, args.session)
    if not instance_profile_exists(iam):
        raise SystemExit(
            f"instance profile {IAM_PROFILE} not found; not launching "
            "(credentials are never put into the instance user data)"
        )
    if running := running_trial_instances(ec2):
        raise SystemExit(f"a trial instance is already running: {running}")
    if s3.list_objects_v2(Bucket=DERIVATIVES_BUCKET, Prefix=prefix, MaxKeys=1).get("KeyCount", 0):
        raise SystemExit(f"s3://{DERIVATIVES_BUCKET}/{prefix} is not empty; choose another --tag")
    user_data = build_user_data(args.session, args.tag, branch=args.branch, **cfg)
    resp = ec2.run_instances(
        ImageId=AMI_ID,
        InstanceType=args.instance_type,
        KeyName=KEY_NAME,
        SecurityGroupIds=[SG_ID],
        IamInstanceProfile={"Name": IAM_PROFILE},
        MinCount=1,
        MaxCount=1,
        BlockDeviceMappings=[
            {
                "DeviceName": "/dev/sda1",
                "Ebs": {"VolumeSize": 150, "VolumeType": "gp3", "DeleteOnTermination": True},
            }
        ],
        UserData=user_data,
        InstanceInitiatedShutdownBehavior="terminate",
        TagSpecifications=[
            {
                "ResourceType": "instance",
                "Tags": [TAG, {"Key": "Name", "Value": f"hm2p-denoise-trial-{args.tag}"}],
            }
        ],
    )
    instance_id = str(resp["Instances"][0]["InstanceId"])
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps({"instance_id": instance_id, "tag": args.tag, "session": args.session, **cfg})
    )
    price = INSTANCE_PRICES.get(args.instance_type)
    print(f"launched {instance_id} ({args.instance_type})")
    if price is not None:
        print(
            f"hard stop after {cfg['max_hours']} h: at most about "
            f"US${price * cfg['max_hours']:.0f} at the listed US${price}/h"
        )
    print(f"results: s3://{DERIVATIVES_BUCKET}/{prefix}")
    print(f"log:     s3://{DERIVATIVES_BUCKET}/{LOG_PREFIX}/{args.tag}-{args.session}.log")
    return instance_id


def status(session: Any = None) -> str:
    """State of the instance in the state file."""
    if not STATE_FILE.exists():
        return "no instance recorded"
    state = json.loads(STATE_FILE.read_text())
    if session is None:  # pragma: no cover
        import boto3

        session = boto3.session.Session(region_name=REGION)
    desc = session.client("ec2").describe_instances(InstanceIds=[state["instance_id"]])
    inst = desc["Reservations"][0]["Instances"][0]
    return f"{state['instance_id']} ({state['tag']}): {inst['State']['Name']}"


def terminate(session: Any = None) -> str:
    """Terminate the instance in the state file."""
    if not STATE_FILE.exists():
        return "no instance recorded"
    state = json.loads(STATE_FILE.read_text())
    if session is None:  # pragma: no cover
        import boto3

        session = boto3.session.Session(region_name=REGION)
    session.client("ec2").terminate_instances(InstanceIds=[state["instance_id"]])
    return f"terminating {state['instance_id']}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tag", help="name of the run (part of the S3 prefix)")
    p.add_argument("--session", default=DEFAULT_SESSION)
    p.add_argument("--smoke", action="store_true", help="2,000 frames, 10 min training per tool")
    p.add_argument("--frames", type=int, help="first N frames only (0 = all)")
    p.add_argument("--train-minutes", type=float, help="training time limit per tool")
    p.add_argument("--max-hours", type=int, help="hard stop of the instance")
    p.add_argument(
        "--srdtrans-train-patches",
        type=int,
        help="SRDTrans patches per epoch (one save per epoch)",
    )
    p.add_argument("--instance-type", default=INSTANCE_TYPE)
    p.add_argument("--branch", default="main", help="hm2p branch to install")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run", action="store_true", help="print the user data, launch nothing"
    )
    group.add_argument("--status", action="store_true")
    group.add_argument("--terminate", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.status:
        print(status())
        return 0
    if args.terminate:
        print(terminate())
        return 0
    if not args.tag:
        raise SystemExit("--tag is required")
    if args.dry_run:
        print(
            build_user_data(args.session, args.tag, branch=args.branch, **settings_from_args(args))
        )
        return 0
    launch(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
