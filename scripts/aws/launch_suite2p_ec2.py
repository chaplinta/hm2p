#!/usr/bin/env python3
"""Launch an EC2 instance that runs Stage 1 (Suite2p + ROI classification).

Usage (any machine with boto3 and AWS credentials):
    python scripts/aws/launch_suite2p_ec2.py
    python scripts/aws/launch_suite2p_ec2.py --dry-run    # print user-data without launching
    python scripts/aws/launch_suite2p_ec2.py --status      # instance state + SSH info
    python scripts/aws/launch_suite2p_ec2.py --progress    # S3 progress file
    python scripts/aws/launch_suite2p_ec2.py --terminate   # kill early if needed

The script:
1. Launches one on-demand CPU instance (c5.2xlarge by default) with the
   instance profile ``hm2p-ec2-role``. Credentials are never written into the
   instance user data: without the profile the launch stops.
2. Installs hm2p from a clone of the repository at ``--branch``.
3. For each session: downloads the TIFFs and ``timestamps.h5`` from S3, runs
   ``run_suite2p()`` (Suite2p with the default settings profile, then the ROI
   classifier) and uploads the outputs under ``--out-prefix``. Nothing is
   deleted on S3; binaries of the movie are not uploaded.
4. Terminates itself when done, and after ``--max-hours`` at the latest.

``--out-prefix`` other than ``ca_extraction`` is for trial runs; the launch
stops if such a prefix already holds objects.
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path

import boto3

REGION = "ap-southeast-2"
INSTANCE_TYPE = "c5.2xlarge"  # 8 vCPU, 16 GB RAM — CPU-only, no GPU needed
AMI_ID = "ami-0df4b2961410d4cff"  # Ubuntu 22.04 LTS amd64 (ap-southeast-2) — Python 3.10
KEY_NAME = "hm2p-suite2p"
SG_NAME = "hm2p-suite2p-sg"
RAWDATA_BUCKET = "hm2p-rawdata"
DERIVATIVES_BUCKET = "hm2p-derivatives"
INSTANCE_PROFILE_NAME = "hm2p-ec2-role"
CW_LOG_GROUP = "/hm2p/suite2p"
TAG = {"Key": "Project", "Value": "hm2p-suite2p"}
REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = REPO_ROOT / "results" / "stage1"  # gitignored
DEFAULT_OUT_PREFIX = "ca_extraction"
DEFAULT_MAX_HOURS = 12
GIT_REPO = "https://github.com/chaplinta/hm2p.git"
GIT_BRANCH = "main"  # override with --branch
SUITE2P_VERSION = "1.1.0"  # version that produced the stored ROIs; pinned so re-runs differ only in settings


def check_out_prefix(out_prefix: str) -> str:
    """The S3 prefix for the outputs, refused unless it is a plain relative prefix."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)*", out_prefix):
        raise SystemExit(f"not a usable S3 prefix: {out_prefix!r}")
    return out_prefix


def _keys(tag: str, out_prefix: str = DEFAULT_OUT_PREFIX) -> tuple[str, str, Path]:
    """Progress key, log key and local state file for a run tag (parallel runs)."""
    sfx = f"_{tag}" if tag else ""
    return (
        f"{out_prefix}/_progress{sfx}.json",
        f"{out_prefix}/_suite2p{sfx}.log",
        STATE_DIR / f"instance{sfx}.json",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def has_instance_profile() -> bool:
    """Check if the hm2p EC2 instance profile exists."""
    try:
        iam = boto3.client("iam")
        resp = iam.get_instance_profile(InstanceProfileName=INSTANCE_PROFILE_NAME)
        return len(resp["InstanceProfile"]["Roles"]) > 0
    except Exception:
        return False


def get_sessions() -> list[dict]:
    """Read session list from metadata/imaging/experiments.csv."""
    import csv

    csv_path = Path(__file__).resolve().parents[2] / "metadata" / "imaging" / "experiments.csv"
    sessions = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            exp_id = row["exp_id"]
            parts = exp_id.split("_")
            animal = parts[-1]
            sub = f"sub-{animal}"
            ses = f"ses-{parts[0]}T{parts[1]}{parts[2]}{parts[3]}"
            sessions.append(
                {
                    "exp_id": exp_id,
                    "sub": sub,
                    "ses": ses,
                    "bad_2p_frames": row.get("bad_2p_frames", "") or "",
                }
            )
    return sessions


def build_user_data(
    sessions: list[dict],
    branch: str = GIT_BRANCH,
    tag: str = "",
    out_prefix: str = DEFAULT_OUT_PREFIX,
    max_hours: int = DEFAULT_MAX_HOURS,
    align_scan_lines: bool = False,
) -> str:
    """Build the cloud-init user-data script.

    The instance reads S3 through its instance profile; the script holds no
    credentials.
    """
    out_prefix = check_out_prefix(out_prefix)
    session_json = json.dumps(sessions)
    progress_key, log_key, _state = _keys(tag, out_prefix)

    creds_block = textwrap.dedent(f"""\
        mkdir -p /root/.aws
        cat > /root/.aws/config << 'CONF'
        [default]
        region = {REGION}
        output = json
        CONF
        echo "Using IAM instance profile for AWS access"
    """)

    script = textwrap.dedent(f"""\
        #!/bin/bash
        exec > >(tee /var/log/hm2p-suite2p.log) 2>&1

        echo "=== hm2p Suite2p + ROI classification ==="
        echo "Started: $(date -u)"

        upload_log() {{
            aws s3 cp /var/log/hm2p-suite2p.log s3://{DERIVATIVES_BUCKET}/{log_key} 2>/dev/null || true
        }}
        trap upload_log EXIT

        # hard stop: the instance terminates on shutdown
        (sleep $(({max_hours} * 3600)); echo "TIMEOUT after {max_hours} h"; upload_log; shutdown -h now) &

{textwrap.indent(creds_block, "        ")}

        # --- System setup ---
        export DEBIAN_FRONTEND=noninteractive

        echo "Waiting for dpkg lock..."
        while fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; do
            sleep 10
        done

        apt-get update -qq
        apt-get install -y -qq python3-pip python3-venv awscli git libhdf5-dev pkg-config

        # Python 3.12 via uv (hm2p requires >= 3.12; Ubuntu 22.04 ships 3.10)
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="/root/.local/bin:$PATH"
        uv venv -q -p 3.12 /opt/hm2p

        echo "Installing Stage 1 dependencies..."
        uv pip install -q --python /opt/hm2p/bin/python \
            "suite2p=={SUITE2P_VERSION}" \
            xgboost \
            scikit-image \
            scikit-learn \
            joblib \
            numpy \
            scipy \
            pandas \
            h5py \
            tqdm \
            structlog \
            rich \
            typer \
            roiextractors \
            pandera \
            boto3

        echo "Installing hm2p (no-deps)..."
        # install from a plain clone: installing from git+ initialises submodules, which fails on
        # branches from before January 2027 (they hold a gitlink without a .gitmodules entry)
        git clone -q --branch {branch} --depth 1 {GIT_REPO} /opt/hm2p-repo
        # editable: roi_classify finds the model under <repo>/sourcedata/
        uv pip install -q --python /opt/hm2p/bin/python --no-deps -e /opt/hm2p-repo
        echo "hm2p commit: $(git -C /opt/hm2p-repo log -1 --format='%H %s')"
        echo "CPUs: $(nproc)"

        /opt/hm2p/bin/python -c "import importlib.metadata as m; print('suite2p', m.version('suite2p'))"
        /opt/hm2p/bin/python -c "import xgboost; print(f'xgboost {{xgboost.__version__}}')"
        /opt/hm2p/bin/python -c "from hm2p.extraction.roi_classify import classify_session; print('ROI classifier OK')"

        # --- Process sessions ---
        SESSIONS='{session_json}'
        WORK=/tmp/hm2p-work
        mkdir -p $WORK

        echo "$SESSIONS" | /opt/hm2p/bin/python -c "
        import json, sys, subprocess, shutil, datetime, gc, time
        from pathlib import Path

        sessions = json.load(sys.stdin)
        work = Path('/tmp/hm2p-work')
        total = len(sessions)
        completed = []
        failed = []
        skipped = []

        def update_progress(status_msg=''):
            progress = {{
                'total': total,
                'completed': len(completed),
                'failed': len(failed),
                'skipped': len(skipped),
                'completed_sessions': completed,
                'failed_sessions': failed,
                'status': status_msg,
                'updated': datetime.datetime.utcnow().isoformat() + 'Z',
            }}
            progress_file = work / 'progress.json'
            progress_file.write_text(json.dumps(progress, indent=2))
            subprocess.run([
                'aws', 's3', 'cp', str(progress_file),
                's3://{DERIVATIVES_BUCKET}/{progress_key}',
            ], capture_output=True)

        for i, ses in enumerate(sessions, 1):
            sub, ses_id = ses['sub'], ses['ses']
            exp_id = ses['exp_id']
            print(f'\\n=== [{{i}}/{{total}}] {{sub}}/{{ses_id}} ({{exp_id}}) ===', flush=True)
            update_progress(f'Processing {{i}}/{{total}}: {{sub}}/{{ses_id}}')
            t_session = time.time()

            tiff_dir = work / 'input' / sub / ses_id / 'funcimg'
            out_dir = work / 'output' / sub / ses_id
            ts_dir = work / 'timestamps' / sub / ses_id
            tiff_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            ts_dir.mkdir(parents=True, exist_ok=True)

            # Download TIFFs
            s3_prefix = f'rawdata/{{sub}}/{{ses_id}}/funcimg/'
            print(f'  Downloading TIFFs from s3://{RAWDATA_BUCKET}/{{s3_prefix}}...', flush=True)
            ret = subprocess.run([
                'aws', 's3', 'sync',
                f's3://{RAWDATA_BUCKET}/{{s3_prefix}}',
                str(tiff_dir),
                '--exclude', '*',
                '--include', '*.tif',
                '--include', '*.tiff',
            ], capture_output=True, text=True)
            if ret.returncode != 0:
                print(f'  ERROR downloading TIFFs: {{ret.stderr}}', flush=True)
                failed.append(exp_id)
                continue

            tifs = list(tiff_dir.glob('*.tif')) + list(tiff_dir.glob('*.tiff'))
            if not tifs:
                print(f'  SKIP: no TIFFs found', flush=True)
                skipped.append(exp_id)
                continue
            print(f'  Downloaded {{len(tifs)}} TIFF(s)', flush=True)

            # Download timestamps.h5
            ts_s3 = f's3://{DERIVATIVES_BUCKET}/movement/{{sub}}/{{ses_id}}/timestamps.h5'
            ts_local = ts_dir / 'timestamps.h5'
            ret = subprocess.run([
                'aws', 's3', 'cp', ts_s3, str(ts_local),
            ], capture_output=True, text=True)
            if ret.returncode != 0 or not ts_local.exists():
                print(f'  ERROR: timestamps.h5 missing at {{ts_s3}}', flush=True)
                failed.append(exp_id)
                continue

            # Run Suite2p + ROI classifier via run_suite2p()
            print(f'  Running Suite2p + ROI classifier...', flush=True)
            try:
                from hm2p.extraction.run_suite2p import parse_frame_ranges, run_suite2p

                # settings: the legacy ops file and overrides (the default profile);
                # bad frames from the bad_2p_frames column of experiments.csv
                suite2p_dir = run_suite2p(
                    tiff_dir=tiff_dir,
                    output_dir=out_dir,
                    timestamps_h5=ts_local,
                    bad_frames=parse_frame_ranges(ses.get('bad_2p_frames', '')),
                    align_scan_lines={align_scan_lines},
                )
                print(f'  Suite2p + classification DONE', flush=True)
            except Exception as e:
                print(f'  ERROR: {{e}}', flush=True)
                import traceback
                traceback.print_exc()
                failed.append(exp_id)
                continue

            # Upload results to S3
            s2p_out = out_dir / 'suite2p'
            if s2p_out.exists():
                s3_dest = f's3://{DERIVATIVES_BUCKET}/{out_prefix}/{{sub}}/{{ses_id}}/suite2p/'
                print(f'  Uploading to {{s3_dest}}...', flush=True)
                # nothing is deleted on S3: files of the same name get a new version.
                # Binaries of the movie (registered and raw) are not uploaded.
                ret = subprocess.run([
                    'aws', 's3', 'sync', str(s2p_out), s3_dest,
                    '--exclude', '*.bin',
                ], capture_output=True, text=True)
                if ret.returncode != 0:
                    print(f'  ERROR uploading: {{ret.stderr}}', flush=True)
                    failed.append(exp_id)
                else:
                    print(f'  Upload DONE', flush=True)
                    completed.append(exp_id)
                    print(f'  Session took {{(time.time() - t_session) / 60:.1f}} min', flush=True)
            else:
                print(f'  WARNING: suite2p output dir not found', flush=True)
                failed.append(exp_id)

            # Cleanup
            shutil.rmtree(work / 'input' / sub, ignore_errors=True)
            shutil.rmtree(out_dir, ignore_errors=True)
            gc.collect()

        print(f'\\n=== ALL SESSIONS COMPLETE ===', flush=True)
        print(f'Completed: {{len(completed)}}/{{total}}', flush=True)
        print(f'Skipped:   {{len(skipped)}}', flush=True)
        print(f'Failed:    {{len(failed)}}', flush=True)
        if failed:
            print(f'Failed sessions: {{failed}}', flush=True)
        update_progress('ALL DONE')
        "

        echo ""
        echo "=== Suite2p run complete: $(date -u) ==="
        upload_log
        echo "Shutting down in 60 seconds; the instance terminates on shutdown"
        sleep 60
        shutdown -h now
    """)
    return script


# ---------------------------------------------------------------------------
# EC2 operations
# ---------------------------------------------------------------------------


def ensure_key_pair(ec2) -> str:
    """Create key pair if it doesn't exist."""
    try:
        ec2.describe_key_pairs(KeyNames=[KEY_NAME])
        print(f"Key pair '{KEY_NAME}' already exists")
    except ec2.exceptions.ClientError:
        pem_path = Path.home() / ".ssh" / f"{KEY_NAME}.pem"
        pem_path.parent.mkdir(exist_ok=True)
        resp = ec2.create_key_pair(KeyName=KEY_NAME)
        pem_path.write_text(resp["KeyMaterial"])
        pem_path.chmod(0o600)
        print(f"Created key pair, saved to {pem_path}")
    return KEY_NAME


def ensure_security_group(ec2) -> str:
    """Create security group with SSH access if it doesn't exist."""
    try:
        resp = ec2.describe_security_groups(
            Filters=[{"Name": "group-name", "Values": [SG_NAME]}]
        )
        if resp["SecurityGroups"]:
            sg_id = resp["SecurityGroups"][0]["GroupId"]
            print(f"Security group '{SG_NAME}' already exists: {sg_id}")
            return sg_id
    except ec2.exceptions.ClientError:
        pass

    vpcs = ec2.describe_vpcs(Filters=[{"Name": "isDefault", "Values": ["true"]}])
    vpc_id = vpcs["Vpcs"][0]["VpcId"]

    resp = ec2.create_security_group(
        GroupName=SG_NAME,
        Description="hm2p Suite2p cloud run - SSH access",
        VpcId=vpc_id,
    )
    sg_id = resp["GroupId"]
    ec2.authorize_security_group_ingress(
        GroupId=sg_id,
        IpPermissions=[{
            "IpProtocol": "tcp",
            "FromPort": 22,
            "ToPort": 22,
            "IpRanges": [{"CidrIp": "0.0.0.0/0", "Description": "SSH from anywhere"}],
        }],
    )
    ec2.create_tags(Resources=[sg_id], Tags=[TAG])
    print(f"Created security group: {sg_id}")
    return sg_id


def select_sessions(wanted: list[str] | None) -> list[dict]:
    """All sessions, or only those whose exp_id is in *wanted*."""
    sessions = get_sessions()
    if not wanted:
        return sessions
    sel = [s for s in sessions if s["exp_id"] in set(wanted)]
    missing = set(wanted) - {s["exp_id"] for s in sel}
    if missing:
        raise SystemExit(f"unknown exp_id(s): {sorted(missing)}")
    return sel


def prefix_has_objects(s3, out_prefix: str) -> bool:
    """Whether anything is stored under ``out_prefix/`` in the derivatives bucket."""
    resp = s3.list_objects_v2(Bucket=DERIVATIVES_BUCKET, Prefix=f"{out_prefix}/", MaxKeys=1)
    return bool(resp.get("KeyCount", 0))


def check_launch(out_prefix: str, profile_present: bool, prefix_in_use: bool) -> None:
    """Stop a launch that would embed credentials or write into a used trial prefix."""
    if not profile_present:
        raise SystemExit(
            f"instance profile {INSTANCE_PROFILE_NAME!r} not found: not launching "
            "(credentials are never written into the instance user data)"
        )
    if out_prefix != DEFAULT_OUT_PREFIX and prefix_in_use:
        raise SystemExit(f"s3://{DERIVATIVES_BUCKET}/{out_prefix}/ is not empty: not launching")


def launch(args):
    """Launch the instance."""
    ec2 = boto3.client("ec2", region_name=REGION)

    sessions = select_sessions(args.sessions)
    print(f"Will process {len(sessions)} sessions")

    out_prefix = check_out_prefix(args.out_prefix)
    in_use = out_prefix != DEFAULT_OUT_PREFIX and prefix_has_objects(
        boto3.client("s3", region_name=REGION), out_prefix
    )
    check_launch(out_prefix, has_instance_profile(), in_use)
    print(f"Using IAM instance profile: {INSTANCE_PROFILE_NAME}")
    print(f"Outputs go to s3://{DERIVATIVES_BUCKET}/{out_prefix}/")

    key_name = ensure_key_pair(ec2)
    sg_id = ensure_security_group(ec2)

    user_data = build_user_data(
        sessions,
        branch=args.branch,
        tag=args.tag,
        out_prefix=out_prefix,
        max_hours=args.max_hours,
        align_scan_lines=args.align_scan_lines,
    )
    state_file = _keys(args.tag, out_prefix)[2]

    launch_kwargs = {
        "ImageId": AMI_ID,
        "InstanceType": args.instance_type,
        "KeyName": key_name,
        "SecurityGroupIds": [sg_id],
        "MinCount": 1,
        "MaxCount": 1,
        "BlockDeviceMappings": [{
            "DeviceName": "/dev/sda1",
            "Ebs": {
                "VolumeSize": 200,
                "VolumeType": "gp3",
                "DeleteOnTermination": True,
            },
        }],
        "UserData": user_data,
        # terminate on shutdown: a stopped instance would keep its disk and its cost
        "InstanceInitiatedShutdownBehavior": "terminate",
        "IamInstanceProfile": {"Name": INSTANCE_PROFILE_NAME},
        "TagSpecifications": [{
            "ResourceType": "instance",
            "Tags": [
                TAG,
                {"Key": "Name", "Value": "hm2p-suite2p-run" + (f"-{args.tag}" if args.tag else "")},
            ],
        }],
    }

    resp = ec2.run_instances(**launch_kwargs)

    instance_id = resp["Instances"][0]["InstanceId"]
    print(f"\nInstance launched: {instance_id}")
    print(f"Type: {args.instance_type}, on-demand; hard stop after {args.max_hours} h")

    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(
        json.dumps({"instance_id": instance_id, "region": REGION, "out_prefix": out_prefix})
    )

    print("Waiting for instance to start...", end="", flush=True)
    waiter = ec2.get_waiter("instance_running")
    waiter.wait(InstanceIds=[instance_id])
    print(" running!")

    desc = ec2.describe_instances(InstanceIds=[instance_id])
    inst = desc["Reservations"][0]["Instances"][0]
    public_ip = inst.get("PublicIpAddress", "no public IP")
    print(f"Public IP: {public_ip}")
    print(f"\nSSH:  ssh -i ~/.ssh/{KEY_NAME}.pem ubuntu@{public_ip}")
    print(f"Logs: ssh -i ~/.ssh/{KEY_NAME}.pem ubuntu@{public_ip} 'tail -f /var/log/hm2p-suite2p.log'")
    print("\nOr run: python scripts/aws/launch_suite2p_ec2.py --status")


def status(args):
    """Check instance status."""
    STATE_FILE = _keys(args.tag, args.out_prefix)[2]  # noqa: N806
    if not STATE_FILE.exists():
        print("No active instance. Run without --status to launch.")
        return

    state = json.loads(STATE_FILE.read_text())
    ec2 = boto3.client("ec2", region_name=state["region"])

    try:
        desc = ec2.describe_instances(InstanceIds=[state["instance_id"]])
        inst = desc["Reservations"][0]["Instances"][0]
        inst_state = inst["State"]["Name"]
        public_ip = inst.get("PublicIpAddress", "N/A")
        launch_time = inst.get("LaunchTime", "")
        print(f"Instance: {state['instance_id']}")
        print(f"State: {inst_state}")
        print(f"IP: {public_ip}")
        print(f"Launched: {launch_time}")
        if inst_state == "running":
            print(f"\nSSH: ssh -i ~/.ssh/{KEY_NAME}.pem ubuntu@{public_ip}")
    except Exception as e:
        print(f"Error checking status: {e}")


def progress(args):
    """Download and show the S3 progress file."""
    import tempfile
    s3 = boto3.client("s3", region_name=REGION)
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        try:
            s3.download_file(DERIVATIVES_BUCKET, _keys(args.tag, args.out_prefix)[0], f.name)
            data = json.loads(Path(f.name).read_text())
            print(json.dumps(data, indent=2))
        except Exception as e:
            print(f"No progress file found: {e}")


def terminate(args):
    """Terminate the instance."""
    STATE_FILE = _keys(args.tag, args.out_prefix)[2]  # noqa: N806
    if not STATE_FILE.exists():
        print("No active instance.")
        return

    state = json.loads(STATE_FILE.read_text())
    ec2 = boto3.client("ec2", region_name=state["region"])

    print(f"Terminating {state['instance_id']}...")
    ec2.terminate_instances(InstanceIds=[state["instance_id"]])
    print("Terminated.")
    STATE_FILE.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Launch Suite2p + ROI classifier on EC2")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--status", action="store_true", help="Check instance status")
    group.add_argument("--progress", action="store_true", help="Show S3 progress")
    group.add_argument("--terminate", action="store_true", help="Terminate instance")
    group.add_argument("--dry-run", action="store_true", help="Print user-data without launching")
    parser.add_argument("--sessions", nargs="+", metavar="EXP_ID", help="Only these sessions")
    parser.add_argument("--branch", default=GIT_BRANCH, help="git branch to install")
    parser.add_argument("--tag", default="", help="run tag for parallel runs (progress/log/state)")
    parser.add_argument(
        "--out-prefix",
        default=DEFAULT_OUT_PREFIX,
        help="S3 prefix for the outputs in the derivatives bucket; another prefix is a trial",
    )
    parser.add_argument("--instance-type", default=INSTANCE_TYPE)
    parser.add_argument(
        "--max-hours",
        type=int,
        default=DEFAULT_MAX_HOURS,
        help="the instance shuts down (and terminates) after this many hours at the latest",
    )
    parser.add_argument(
        "--align-scan-lines",
        action="store_true",
        help="bring alternate scan lines back into line before Suite2p (hm2p.extraction.scan_lines)",
    )
    args = parser.parse_args()

    if args.status:
        status(args)
    elif args.progress:
        progress(args)
    elif args.terminate:
        terminate(args)
    elif args.dry_run:
        print(
            build_user_data(
                select_sessions(args.sessions),
                branch=args.branch,
                tag=args.tag,
                out_prefix=args.out_prefix,
                max_hours=args.max_hours,
                align_scan_lines=args.align_scan_lines,
            )
        )
    else:
        launch(args)


if __name__ == "__main__":
    main()
