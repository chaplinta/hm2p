#!/usr/bin/env python3
"""Make the pose files of one DeepLabCut run the ones in use.

Copies ``dlc-retrain/runs/<run-id>/pose/`` to ``pose/`` on S3 and declares the network
as the current model (``dlc-champion.json``). Nothing is deleted: the files of the
previous network stay beside the new ones, and stages 3 to 6 pick the file of the
declared model by its name. A file of the same name is replaced by a new version.

Stages 3, 3b, 5 and 6 have to be run again afterwards.

Usage::

    python scripts/pipeline/promote_finetuned_pose.py --run-id 20261226-a --dry-run
    python scripts/pipeline/promote_finetuned_pose.py --run-id 20261226-a
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aws"))
from declare_dlc_champion import declare_champion
from ec2_constants import DERIVATIVES_BUCKET, REGION, RETRAIN_PREFIX

from hm2p.pose.select import extract_architecture, extract_dlc_provenance

EXPERIMENTS = Path(__file__).resolve().parents[2] / "metadata" / "imaging" / "experiments.csv"


def recordings(csv_path: Path = EXPERIMENTS) -> set[str]:
    """``sub-<animal>/ses-<date>T<time>`` of every recording in the sheet."""
    with csv_path.open(newline="") as f:
        ids = [row["exp_id"] for row in csv.DictReader(f)]
    out = set()
    for exp_id in ids:
        day, h, m, s, animal = exp_id.split("_")
        out.add(f"sub-{animal}/ses-{day}T{h}{m}{s}")
    return out


def files_of_run(s3, run_id: str) -> dict[str, list[str]]:
    """S3 keys of the pose files of a run, by recording."""
    prefix = f"{RETRAIN_PREFIX}/runs/{run_id}/pose/"
    found: dict[str, list[str]] = {}
    for page in s3.get_paginator("list_objects_v2").paginate(
        Bucket=DERIVATIVES_BUCKET, Prefix=prefix
    ):
        for obj in page.get("Contents", []):
            parts = obj["Key"].removeprefix(prefix).split("/")
            if len(parts) == 3:
                found.setdefault(f"{parts[0]}/{parts[1]}", []).append(obj["Key"])
    return found


def network_of(files: dict[str, list[str]]) -> tuple[str, str, str]:
    """Model name, architecture and snapshot shared by the pose files of all recordings.

    Raises:
        ValueError: If a recording has no pose file or more than one, or if they were
            made with different networks.
    """
    networks = set()
    for recording, keys in files.items():
        names = [k.split("/")[-1] for k in keys if k.endswith(".h5")]
        if len(names) != 1:
            raise ValueError(f"{recording}: expected one .h5 file, found {names}")
        networks.add((*extract_dlc_provenance(names[0]), extract_architecture(names[0])))
    if len(networks) != 1:
        raise ValueError(f"the pose files were made with different networks: {sorted(networks)}")
    model, snapshot, architecture = networks.pop()
    if architecture is None or not snapshot.isdigit():
        raise ValueError(f"cannot read the network from the file names: {model}, {snapshot}")
    return model, architecture, snapshot


def promote(s3, run_id: str, expected: set[str], dry_run: bool = False) -> dict:
    """Copy the pose files of a run to ``pose/`` and declare its network.

    Returns:
        The new ``dlc-champion.json``.

    Raises:
        ValueError: If a recording in ``expected`` is missing from the run, or see
            :func:`network_of`. Nothing is written in that case.
    """
    files = files_of_run(s3, run_id)
    if missing := expected - set(files):
        raise ValueError(f"run {run_id!r} has no pose files for {sorted(missing)}")
    model, architecture, snapshot = network_of(files)
    print(f"{len(files)} recordings, {model}, {architecture}, snapshot {snapshot}")
    prefix = f"{RETRAIN_PREFIX}/runs/{run_id}/"
    for recording, keys in sorted(files.items()):
        print(f"  {recording}: {len(keys)} files")
        for key in keys:
            if not dry_run:
                s3.copy_object(
                    Bucket=DERIVATIVES_BUCKET,
                    CopySource={"Bucket": DERIVATIVES_BUCKET, "Key": key},
                    Key=key.removeprefix(prefix),
                )
    return declare_champion(
        model_name=model,
        architecture=architecture,
        snapshot=snapshot,
        training_run_id=run_id,
        training_s3_prefix=f"{prefix}models/",
        notes=f"Run {run_id}",
        s3_client=s3,
        dry_run=dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Use the pose files of a DeepLabCut run")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dry-run", action="store_true", help="write nothing")
    args = parser.parse_args()
    try:
        promote(boto3.client("s3", region_name=REGION), args.run_id, recordings(), args.dry_run)
    except ValueError as exc:
        sys.exit(f"Not promoted: {exc}")


if __name__ == "__main__":
    main()
