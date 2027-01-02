#!/usr/bin/env python3
"""Run stages 3, 5 and 6 for all recordings on a short-lived EC2 machine.

The machine clones this repository, installs the locked package versions of
``uv.lock``, runs the stages in the order given, several recordings at a time, and
terminates itself. A stage starts only if the one before it worked for every
recording. Logs and a completion marker go to ``_downstream_logs/<tag>/`` in the
derivatives bucket. Stage 5 needs the ``ca.h5`` files with spike rates and, if
syllables are wanted, the ``syllables.npz`` files.

Usage
-----
    python scripts/aws/launch_downstream_cpu.py --tag 20261227 --stages 3 --dry-run
    python scripts/aws/launch_downstream_cpu.py --tag 20261227 --stages 3
    python scripts/aws/launch_downstream_cpu.py --tag 20261227-b --stages 5 6
    python scripts/aws/launch_downstream_cpu.py --tag 20261227 --status
    python scripts/aws/launch_downstream_cpu.py --tag 20261227 --terminate
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ec2_constants import (  # noqa: E402
    DERIVATIVES_BUCKET,
    IAM_PROFILE,
    KEY_NAME,
    REGION,
    SG_ID,
)
from launch_stage6_ec2 import AMI_ID, GIT_REPO, session_ids  # noqa: E402

INSTANCE_TYPE = "c5.4xlarge"  # 16 vCPU, 32 GB
LOG_ROOT = "_downstream_logs"
STATE_DIR = Path(__file__).resolve().parents[2] / "results" / "downstream"
STAGES = {
    "3": "scripts/pipeline/run_stage3_kinematics.py",
    "5": "scripts/pipeline/run_stage5_sync.py",
    "6": "scripts/pipeline/run_stage6_analysis.py",
}
MAX_HOURS = 6


_USER_DATA = """\
#!/bin/bash
exec > >(tee /var/log/hm2p-downstream.log) 2>&1
set -u
export AWS_DEFAULT_REGION=@REGION@ HOME=/root PATH="/root/.local/bin:$PATH"
STATUS=failed
finish() {
    echo "{\\"status\\": \\"$STATUS\\", \\"finished\\": \\"$(date -u +%FT%TZ)\\"}" > /tmp/done.json
    aws s3 cp --recursive /tmp/logs "@LOGS@/" > /dev/null || true
    aws s3 cp /var/log/hm2p-downstream.log "@LOGS@/_instance.log" || true
    aws s3 cp /tmp/done.json "@LOGS@/_done.json" || true
    shutdown -h now
}
trap finish EXIT
( sleep @SECONDS@; echo "hard timeout"; shutdown -h now ) &

apt-get update -qq && apt-get install -y -qq git curl awscli > /dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone -q --depth 1 --branch @BRANCH@ @REPO@ /opt/hm2p || exit 1
cd /opt/hm2p
git log --oneline -1
uv sync -q --frozen --python 3.12 || exit 1
export PYTHONPATH=/opt/hm2p/src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

run_one() {
    mkdir -p "/tmp/logs/stage$1"
    .venv/bin/python -u "$2" --session "$3" --force > "/tmp/logs/stage$1/$3.log" 2>&1
    rc=$?
    aws s3 cp "/tmp/logs/stage$1/$3.log" "@LOGS@/stage$1/$3.log" > /dev/null 2>&1 || true
    echo "stage $1 $3 rc=$rc"
}
export -f run_one
run_stage() {
    echo "=== stage $1 $(date -u)"
    printf "%s\\n" @IDS@ | xargs -P @PARALLEL@ -I{} bash -c "run_one $1 $2 {}" \\
        | tee "/tmp/summary_$1.txt"
    [ "$(grep -c 'rc=0$' "/tmp/summary_$1.txt")" -eq @N@ ] || exit 1
}
@RUNS@
STATUS=ok
echo "=== done $(date -u)"
"""


def build_user_data(
    tag: str,
    stages: list[str],
    exp_ids: list[str],
    parallel: int = 8,
    branch: str = "main",
    bucket: str = DERIVATIVES_BUCKET,
) -> str:
    """Start-up script of the machine. It holds no credentials (instance profile).

    Raises:
        ValueError: If a stage is unknown, no stage or recording is given, or the tag
            has characters other than letters, digits, ``-`` and ``_``.
    """
    if not stages or not exp_ids:
        raise ValueError("give at least one stage and one recording")
    if unknown := [s for s in stages if s not in STAGES]:
        raise ValueError(f"unknown stages {unknown}; choose from {sorted(STAGES)}")
    if not re.fullmatch(r"[\w-]+", tag):
        raise ValueError(f"tag {tag!r}: only letters, digits, '-' and '_'")
    values = {
        "REGION": REGION,
        "LOGS": f"s3://{bucket}/{LOG_ROOT}/{tag}",
        "SECONDS": MAX_HOURS * 3600,
        "BRANCH": branch,
        "REPO": GIT_REPO,
        "IDS": " ".join(exp_ids),
        "N": len(exp_ids),
        "PARALLEL": parallel,
        "RUNS": "\n".join(f"run_stage {s} {STAGES[s]}" for s in stages),
    }
    return re.sub(r"@([A-Z]+)@", lambda m: str(values[m[1]]), _USER_DATA)


def state_file(tag: str) -> Path:
    """Where the id of the machine with this tag is kept."""
    return STATE_DIR / f"instance_{tag}.json"


def launch(ec2, tag: str, user_data: str, instance_type: str = INSTANCE_TYPE) -> str:  # noqa: ANN001
    """Start the machine and note its id. Without the instance profile the call fails.

    Raises:
        FileExistsError: If the tag has been used.
    """
    path = state_file(tag)
    if path.exists():
        raise FileExistsError(f"tag {tag!r} was used before ({path})")
    name = {"Key": "Name", "Value": f"hm2p-downstream-{tag}"}
    resp = ec2.run_instances(
        ImageId=AMI_ID,
        InstanceType=instance_type,
        KeyName=KEY_NAME,
        SecurityGroupIds=[SG_ID],
        MinCount=1,
        MaxCount=1,
        UserData=user_data,
        IamInstanceProfile={"Name": IAM_PROFILE},
        InstanceInitiatedShutdownBehavior="terminate",
        BlockDeviceMappings=[
            {"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 60, "VolumeType": "gp3"}}
        ],
        TagSpecifications=[
            {"ResourceType": "instance", "Tags": [{"Key": "Project", "Value": "hm2p"}, name]}
        ],
    )
    instance_id = resp["Instances"][0]["InstanceId"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"instance_id": instance_id, "region": REGION}))
    return instance_id


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True, help="name of this run; can be used once")
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--sessions", nargs="+", default=None, help="exp_ids (default: all)")
    ap.add_argument("--parallel", type=int, default=8, help="recordings at a time")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--instance-type", default=INSTANCE_TYPE)
    ap.add_argument("--dry-run", action="store_true", help="print the start-up script only")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--terminate", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    args = _build_arg_parser().parse_args(argv)
    if args.status or args.terminate:
        import boto3

        ec2 = boto3.client("ec2", region_name=REGION)
        ids = [json.loads(state_file(args.tag).read_text())["instance_id"]]
        if args.terminate:
            ec2.terminate_instances(InstanceIds=ids)
        found = ec2.describe_instances(InstanceIds=ids)["Reservations"]
        print(ids[0], found[0]["Instances"][0]["State"]["Name"] if found else "gone")
        return
    user_data = build_user_data(
        args.tag, args.stages, args.sessions or session_ids(), args.parallel, args.branch
    )
    if args.dry_run:
        print(user_data)
        return
    import boto3

    ec2 = boto3.client("ec2", region_name=REGION)
    print("launched", launch(ec2, args.tag, user_data, args.instance_type))


if __name__ == "__main__":
    main()
