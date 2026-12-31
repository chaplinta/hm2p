#!/usr/bin/env python3
"""Launch an EC2 instance to reprocess Stage 4 ca.h5 with FISSA neuropil subtraction.

Writes one ca.h5 per session: FISSA neuropil subtraction (Keemink et al. 2018),
dF/F0, events and ROI measures. The registered movie is not kept by Stage 1, so
it is made again from the raw TIFFs and compared with the stored registration;
a session whose movie differs is rejected (``run_stage4_fissa.alignment_report``).

The instance reads and writes S3 through its instance profile; a launch without
the profile stops, and no credentials are put into the user data. It terminates
itself when done, and after ``--max-hours`` at the latest. Nothing is deleted on
S3. Suite2p has the version of Stage 1 and the instance the type of Stage 1,
because the registration has to repeat exactly.

FISSA pins ``scikit-learn < 1.2`` whereas the ROI classifier needs
``scikit-learn >= 1.4``; the two cannot coexist in one environment. The instance
therefore builds two virtual environments:

* ``/opt/hm2p``  — main pipeline: suite2p, xgboost, scikit-learn>=1.4, hm2p.
                   Re-registers the movie, builds masks, runs dF/F0 + ca.h5.
* ``/opt/fissa`` — isolated FISSA env: fissa (+ scikit-learn<1.2), hm2p --no-deps.
                   Runs only ``scripts/fissa_bridge.py`` to produce F_corr.npy.

The per-session orchestration lives in ``scripts/run_stage4_fissa.py``
(``run_session_fissa``); this launcher only provisions the instance and drives the
session loop.

Recommended workflow
--------------------
1. ``--sessions EXP_ID ... --validate-only``: makes the movie again and compares it
   with Stage 1; writes no ca.h5.
2. ``--sessions EXP_ID ... --out-prefix calcium_trial/NAME``: a trial beside the
   real outputs (the launch stops if the prefix is in use).
3. ``--all-fixed``: every session whose ca.h5 is missing or not made with FISSA.

Usage:
    python scripts/launch_stage4_fissa_ec2.py --session sub-XXXX ses-YYYY --validate-only
    python scripts/launch_stage4_fissa_ec2.py --session sub-XXXX ses-YYYY
    python scripts/launch_stage4_fissa_ec2.py --all-fixed
    python scripts/launch_stage4_fissa_ec2.py --dry-run --session sub-XXXX ses-YYYY
    python scripts/launch_stage4_fissa_ec2.py --status
    python scripts/launch_stage4_fissa_ec2.py --progress
    python scripts/launch_stage4_fissa_ec2.py --terminate
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ec2_utils import instance_profile_problem  # noqa: E402
from launch_suite2p_ec2 import (  # noqa: E402
    SUITE2P_VERSION,
    check_out_prefix,
    prefix_has_objects,
)

REGION = "ap-southeast-2"
INSTANCE_TYPE = "c5.2xlarge"  # 8 vCPU, 16 GB RAM — Suite2p re-registration + FISSA, CPU only
AMI_ID = "ami-0df4b2961410d4cff"  # Ubuntu 22.04 LTS amd64 (ap-southeast-2) — Python 3.10
KEY_NAME = "hm2p-suite2p"
SG_NAME = "hm2p-suite2p-sg"
RAWDATA_BUCKET = "hm2p-rawdata"
DERIVATIVES_BUCKET = "hm2p-derivatives"
INSTANCE_PROFILE_NAME = "hm2p-ec2-role"
TAG = {"Key": "Project", "Value": "hm2p-fissa"}
STATE_DIR = Path(__file__).resolve().parent.parent / "results" / "stage4"  # gitignored
DEFAULT_OUT_PREFIX = "calcium"
DEFAULT_MAX_HOURS = 12
GIT_REPO = "https://github.com/chaplinta/hm2p.git"
GIT_BRANCH = "main"  # override with --branch


def _keys(tag: str, out_prefix: str = DEFAULT_OUT_PREFIX) -> tuple[str, str, Path]:
    """Progress key, log key and local state file for a run tag (parallel runs)."""
    sfx = f"_{tag}" if tag else ""
    return (
        f"{out_prefix}/_fissa_progress{sfx}.json",
        f"{out_prefix}/_fissa{sfx}.log",
        STATE_DIR / f"instance_fissa{sfx}.json",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_sessions() -> list[dict]:
    """Read the full session list from metadata/experiments.csv."""
    import csv

    csv_path = Path(__file__).resolve().parent.parent / "metadata" / "experiments.csv"
    sessions = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            exp_id = row["exp_id"]
            parts = exp_id.split("_")
            animal = parts[-1]
            sub = f"sub-{animal}"
            ses = f"ses-{parts[0]}T{parts[1]}{parts[2]}{parts[3]}"
            sessions.append({"exp_id": exp_id, "sub": sub, "ses": ses})
    return sessions


def build_user_data(
    sessions: list[dict],
    *,
    validate_only: bool = False,
    all_fixed: bool = False,
    branch: str = GIT_BRANCH,
    tag: str = "",
    out_prefix: str = DEFAULT_OUT_PREFIX,
    max_hours: int = DEFAULT_MAX_HOURS,
) -> str:
    """Build the cloud-init user-data script; it holds no credentials.

    Parameters
    ----------
    sessions : list of dict
        Sessions to process (``sub``/``ses``/``exp_id``). For ``--all-fixed`` this
        is the full list; the on-instance loop skips any already on FISSA.
    validate_only : bool
        Pass ``--validate-only`` to the driver (alignment check, no ca.h5 write).
    all_fixed : bool
        If True, the loop reprocesses every session not already on FISSA. If
        False, it processes exactly the sessions passed.
    out_prefix : str
        Prefix in the derivatives bucket for ca.h5, the log and the progress file.
    max_hours : int
        The instance terminates after this time whatever it is doing.
    """
    out_prefix = check_out_prefix(out_prefix)
    progress_key, log_key, _state = _keys(tag, out_prefix)
    session_json = json.dumps(sessions)
    skip_existing = "1" if all_fixed else "0"

    script = textwrap.dedent(f"""\
        #!/bin/bash
        exec > >(tee /var/log/hm2p-fissa.log) 2>&1

        echo "=== hm2p Stage 4 FISSA reprocessing ==="
        echo "Started: $(date -u)"

        upload_log() {{
            aws s3 cp /var/log/hm2p-fissa.log s3://{DERIVATIVES_BUCKET}/{log_key} 2>/dev/null || true
        }}
        trap upload_log EXIT

        # hard stop: the instance terminates on shutdown
        (sleep $(({max_hours} * 3600)); echo "TIMEOUT after {max_hours} h"; upload_log; shutdown -h now) &

        export AWS_DEFAULT_REGION={REGION}

        export DEBIAN_FRONTEND=noninteractive
        echo "Waiting for dpkg lock..."
        while fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; do sleep 10; done
        apt-get update -qq
        apt-get install -y -qq python3-pip python3-venv awscli git libhdf5-dev pkg-config

        # --- Clone repo (need scripts/, not just the installed package) ---
        git clone -q --branch {branch} --depth 1 {GIT_REPO} /opt/hm2p-repo
        echo "hm2p commit: $(git -C /opt/hm2p-repo log -1 --format='%H %s')"

        # --- Main env: suite2p re-registration + ROI classifier + dF/F0 + ca.h5 ---
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="/root/.local/bin:$PATH"
        uv venv -q -p 3.12 /opt/hm2p
        uv pip install -q --python /opt/hm2p/bin/python \\
            "suite2p=={SUITE2P_VERSION}" xgboost scikit-image "scikit-learn>=1.4" joblib \\
            numpy scipy pandas h5py tqdm structlog rich typer \\
            roiextractors pandera boto3
        uv pip install -q --python /opt/hm2p/bin/python --no-deps -e /opt/hm2p-repo  # plain clone (no submodules); editable so sourcedata/ models resolve

        # --- Isolated FISSA env: scikit-learn<1.2 with an ABI-matched numpy.
        # Pin an explicit, mutually-compatible numpy/scipy/scikit-learn trio
        # (scikit-learn 1.1.x era) so the resolver cannot mix a sklearn binary
        # with an incompatible numpy ABI ('numpy.dtype size changed').
        python3 -m venv /opt/fissa
        /opt/fissa/bin/pip install --quiet \\
            "numpy==1.23.5" "scipy==1.9.3" "scikit-learn==1.1.3" fissa h5py tifffile
        /opt/fissa/bin/pip install --quiet --no-deps --ignore-requires-python /opt/hm2p-repo

        /opt/hm2p/bin/python -c "import suite2p, sklearn; print('main env OK; sklearn', sklearn.__version__)"
        /opt/fissa/bin/python -c "import fissa, sklearn; print('fissa env OK; sklearn', sklearn.__version__)" || echo "WARN: fissa env import failed (not needed for --validate-only)"

        # --- Process sessions ---
        SESSIONS='{session_json}'
        WORK=/tmp/hm2p-fissa
        mkdir -p $WORK

        echo "$SESSIONS" | /opt/hm2p/bin/python -c "
        import json, sys, shutil, subprocess, datetime, tempfile, time
        from pathlib import Path

        sessions = json.load(sys.stdin)
        work = Path('/tmp/hm2p-fissa')
        skip_existing = {skip_existing}
        total = len(sessions)
        done, rejected, skipped, failed = [], [], [], []

        def already_fissa(sub, ses):
            # Inspect the current ca.h5 neuropil_method attribute on S3.
            import h5py
            url = f's3://{DERIVATIVES_BUCKET}/{out_prefix}/{{sub}}/{{ses}}/ca.h5'
            with tempfile.TemporaryDirectory() as td:
                local = Path(td) / 'ca.h5'
                r = subprocess.run(['aws','s3','cp',url,str(local)], capture_output=True)
                if r.returncode != 0 or not local.exists():
                    return False
                try:
                    with h5py.File(local,'r') as h:
                        return str(h.attrs.get('neuropil_method','')) == 'fissa'
                except Exception:
                    return False

        def update_progress(msg=''):
            prog = {{
                'total': total, 'done': len(done), 'rejected': len(rejected),
                'skipped': len(skipped), 'failed': len(failed),
                'done_sessions': done, 'rejected_sessions': rejected,
                'failed_sessions': failed, 'status': msg,
                'updated': datetime.datetime.utcnow().isoformat() + 'Z',
            }}
            pf = work / 'progress.json'
            pf.write_text(json.dumps(prog, indent=2))
            subprocess.run(['aws','s3','cp',str(pf),
                            's3://{DERIVATIVES_BUCKET}/{progress_key}'], capture_output=True)

        sys.path.insert(0, '/opt/hm2p-repo/src')
        sys.path.insert(0, '/opt/hm2p-repo/scripts')
        from run_stage4_fissa import run_session_fissa

        for i, s in enumerate(sessions, 1):
            sub, ses, exp = s['sub'], s['ses'], s['exp_id']
            print(f'\\n=== [{{i}}/{{total}}] {{sub}}/{{ses}} ({{exp}}) ===', flush=True)
            update_progress(f'Processing {{i}}/{{total}}: {{sub}}/{{ses}}')
            if skip_existing and already_fissa(sub, ses):
                print('  SKIP: ca.h5 already on FISSA', flush=True)
                skipped.append(exp); continue
            t0 = time.time()
            try:
                res = run_session_fissa(
                    sub, ses, work_dir=work,
                    fissa_python='/opt/fissa/bin/python',
                    validate_only={'True' if validate_only else 'False'},
                    out_prefix='{out_prefix}',
                )
                st, al = res['status'], res['alignment']
                print(f'  status={{st}} alignment={{json.dumps(al)}}', flush=True)
                if res['status'] in ('done','validated'):
                    done.append(exp)
                elif res['status'] == 'rejected':
                    rejected.append(exp)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f'  ERROR: {{e}}', flush=True)
                failed.append(exp)
            print(f'  Session took {{(time.time() - t0) / 60:.1f}} min', flush=True)
            # movie copies of about 5 GB per session
            shutil.rmtree(work / sub / ses, ignore_errors=True)

        print(f'\\n=== COMPLETE: done={{len(done)}} rejected={{len(rejected)}} '
              f'skipped={{len(skipped)}} failed={{len(failed)}} ===', flush=True)
        update_progress('ALL DONE')
        "

        echo "=== FISSA reprocessing complete: $(date -u) ==="
        # Upload the log explicitly here (synchronously) — relying on the EXIT
        # trap alone races the shutdown and can leave a stale log on S3.
        upload_log
        echo "Shutting down in 60 seconds; the instance terminates on shutdown"
        sleep 60
        shutdown -h now
    """)
    return script


# ---------------------------------------------------------------------------
# EC2 operations (key pair + security group reused from the Suite2p launcher)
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
    """Reuse (or create) the hm2p SSH security group."""
    resp = ec2.describe_security_groups(
        Filters=[{"Name": "group-name", "Values": [SG_NAME]}]
    )
    if resp["SecurityGroups"]:
        sg_id = resp["SecurityGroups"][0]["GroupId"]
        print(f"Security group '{SG_NAME}' already exists: {sg_id}")
        return sg_id

    vpcs = ec2.describe_vpcs(Filters=[{"Name": "isDefault", "Values": ["true"]}])
    vpc_id = vpcs["Vpcs"][0]["VpcId"]
    resp = ec2.create_security_group(
        GroupName=SG_NAME, Description="hm2p cloud run - SSH access", VpcId=vpc_id
    )
    sg_id = resp["GroupId"]
    ec2.authorize_security_group_ingress(
        GroupId=sg_id,
        IpPermissions=[{
            "IpProtocol": "tcp", "FromPort": 22, "ToPort": 22,
            "IpRanges": [{"CidrIp": "0.0.0.0/0", "Description": "SSH"}],
        }],
    )
    ec2.create_tags(Resources=[sg_id], Tags=[TAG])
    print(f"Created security group: {sg_id}")
    return sg_id


def resolve_sessions(args) -> list[dict]:
    """Select the sessions to send to the instance from CLI args."""
    if args.all_fixed:
        return get_sessions()
    if getattr(args, "sessions", None):
        wanted = set(args.sessions)
        sel = [s for s in get_sessions() if s["exp_id"] in wanted]
        missing = wanted - {s["exp_id"] for s in sel}
        if missing:
            raise SystemExit(f"unknown exp_id(s): {sorted(missing)}")
        return sel
    if args.session:
        sub, ses = args.session
        exp = f"{sub}/{ses}"
        return [{"sub": sub, "ses": ses, "exp_id": exp}]
    raise SystemExit("Provide --session SUB SES, --sessions EXP_ID ... or --all-fixed")


def check_launch(out_prefix: str, profile_problem: str | None, prefix_in_use: bool) -> None:
    """Stop a launch without a usable instance profile or into a used trial prefix.

    *profile_problem* is the text of ``ec2_utils.instance_profile_problem`` (None if
    the profile can be used). It says whether the profile is missing or whether IAM
    could not be asked; the launch stops in both cases.
    """
    if profile_problem:
        raise SystemExit(
            f"{profile_problem}: not launching "
            "(credentials are never written into the instance user data)"
        )
    if out_prefix != DEFAULT_OUT_PREFIX and prefix_in_use:
        raise SystemExit(f"s3://{DERIVATIVES_BUCKET}/{out_prefix}/ is not empty: not launching")


def launch(args):
    """Launch the on-demand instance."""
    ec2 = boto3.client("ec2", region_name=REGION)
    sessions = resolve_sessions(args)
    print(f"Will process {len(sessions)} session(s)"
          + (" (validate-only)" if args.validate_only else ""))

    out_prefix = check_out_prefix(args.out_prefix)
    in_use = out_prefix != DEFAULT_OUT_PREFIX and prefix_has_objects(
        boto3.client("s3", region_name=REGION), out_prefix
    )
    check_launch(out_prefix, instance_profile_problem(INSTANCE_PROFILE_NAME), in_use)
    print(f"Outputs go to s3://{DERIVATIVES_BUCKET}/{out_prefix}/")

    key_name = ensure_key_pair(ec2)
    sg_id = ensure_security_group(ec2)

    user_data = build_user_data(
        sessions,
        validate_only=args.validate_only,
        all_fixed=args.all_fixed,
        branch=args.branch,
        tag=args.tag,
        out_prefix=out_prefix,
        max_hours=args.max_hours,
    )
    state_file = _keys(args.tag)[2]

    launch_kwargs = {
        "ImageId": AMI_ID,
        "InstanceType": INSTANCE_TYPE,
        "KeyName": key_name,
        "SecurityGroupIds": [sg_id],
        "MinCount": 1,
        "MaxCount": 1,
        "BlockDeviceMappings": [{
            "DeviceName": "/dev/sda1",
            "Ebs": {"VolumeSize": 200, "VolumeType": "gp3", "DeleteOnTermination": True},
        }],
        "UserData": user_data,
        "InstanceInitiatedShutdownBehavior": "terminate",
        "IamInstanceProfile": {"Name": INSTANCE_PROFILE_NAME},
        "TagSpecifications": [{
            "ResourceType": "instance",
            "Tags": [TAG, {"Key": "Name", "Value": f"hm2p-fissa-run{('-' + args.tag) if args.tag else ''}"}],
        }],
    }
    resp = ec2.run_instances(**launch_kwargs)
    instance_id = resp["Instances"][0]["InstanceId"]
    print(f"\nInstance launched: {instance_id}")
    print(f"Type: {INSTANCE_TYPE} (on-demand, self-terminating, at most {args.max_hours} h)")

    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps({"instance_id": instance_id, "region": REGION}))

    print("Waiting for instance to start...", end="", flush=True)
    ec2.get_waiter("instance_running").wait(InstanceIds=[instance_id])
    print(" running!")

    desc = ec2.describe_instances(InstanceIds=[instance_id])
    inst = desc["Reservations"][0]["Instances"][0]
    public_ip = inst.get("PublicIpAddress", "no public IP")
    print(f"Public IP: {public_ip}")
    print(f"\nSSH:  ssh -i ~/.ssh/{KEY_NAME}.pem ubuntu@{public_ip}")
    print(f"Logs: ssh -i ~/.ssh/{KEY_NAME}.pem ubuntu@{public_ip} 'tail -f /var/log/hm2p-fissa.log'")
    print("Or:   python scripts/launch_stage4_fissa_ec2.py --progress")


def status(args):
    STATE_FILE = _keys(args.tag)[2]  # noqa: N806
    """Check instance status."""
    if not STATE_FILE.exists():
        print("No active instance.")
        return
    state = json.loads(STATE_FILE.read_text())
    ec2 = boto3.client("ec2", region_name=state["region"])
    try:
        desc = ec2.describe_instances(InstanceIds=[state["instance_id"]])
        inst = desc["Reservations"][0]["Instances"][0]
        print(f"Instance: {state['instance_id']}")
        print(f"State: {inst['State']['Name']}")
        print(f"IP: {inst.get('PublicIpAddress', 'N/A')}")
        print(f"Launched: {inst.get('LaunchTime', '')}")
    except Exception as e:
        print(f"Error checking status: {e}")


def progress(args):
    """Download and show the S3 progress file."""
    import tempfile

    s3 = boto3.client("s3", region_name=REGION)
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        try:
            s3.download_file(DERIVATIVES_BUCKET, _keys(args.tag, args.out_prefix)[0], f.name)
            print(json.dumps(json.loads(Path(f.name).read_text()), indent=2))
        except Exception as e:
            print(f"No progress file found: {e}")


def terminate(args):
    STATE_FILE = _keys(args.tag)[2]  # noqa: N806
    """Terminate the instance."""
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
    parser = argparse.ArgumentParser(description="Launch Stage 4 FISSA reprocessing on EC2")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--status", action="store_true")
    group.add_argument("--progress", action="store_true")
    group.add_argument("--terminate", action="store_true")
    group.add_argument("--dry-run", action="store_true",
                       help="Print user-data without launching")
    parser.add_argument("--session", nargs=2, metavar=("SUB", "SES"),
                        help="Process one session: sub-XXXX ses-YYYYMMDDTHHMMSS")
    parser.add_argument("--all-fixed", action="store_true",
                        help="Process all sessions not already on FISSA")
    parser.add_argument("--sessions", nargs="+", metavar="EXP_ID",
                        help="Process these sessions (exp_id) regardless of current method")
    parser.add_argument("--branch", default=GIT_BRANCH, help="git branch to install on the instance")
    parser.add_argument("--tag", default="", help="run tag for parallel runs (progress/log/state)")
    parser.add_argument("--validate-only", action="store_true",
                        help="Alignment check only; write no ca.h5")
    parser.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX,
                        help="prefix in the derivatives bucket (a trial prefix must be empty)")
    parser.add_argument("--max-hours", type=int, default=DEFAULT_MAX_HOURS,
                        help="the instance terminates after this time at the latest")
    args = parser.parse_args()

    if args.status:
        status(args)
    elif args.progress:
        progress(args)
    elif args.terminate:
        terminate(args)
    elif args.dry_run:
        print(build_user_data(
            resolve_sessions(args),
            branch=args.branch,
            tag=args.tag,
            validate_only=args.validate_only,
            all_fixed=args.all_fixed,
            out_prefix=args.out_prefix,
            max_hours=args.max_hours,
        ))
    else:
        launch(args)


if __name__ == "__main__":
    main()
