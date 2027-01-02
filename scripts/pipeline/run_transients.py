#!/usr/bin/env python3
"""Add the transient table of hm2p.calcium.transients to existing ca.h5 files.

Stage 4 writes the table when it runs. This script computes it from the dF/F
already stored in a ca.h5, so that neuropil correction and spike inference do
not have to be repeated. It works on local files laid out as
``<root>/sub-*/ses-*/ca.h5``; with ``--out-root`` each file is copied there
first and the copy is changed, otherwise ``--in-place`` is required.
``--upload`` then puts each changed file at ``calcium/<sub>/<ses>/ca.h5`` in
the derivatives bucket (a new version of the object; nothing is deleted).

Usage:
    python scripts/pipeline/run_transients.py --ca-root DIR --out-root DIR2
    python scripts/pipeline/run_transients.py --ca-root DIR --in-place --upload
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from hm2p.calcium.transients import METHOD, THRESHOLD_SD, detect_transients  # noqa: E402

REGION = "ap-southeast-2"
DERIVATIVES_BUCKET = "hm2p-derivatives"
GROUPS = ("transients", "transients_roi", "transient_masks")


def session_files(root: Path, sessions: list[str] | None = None) -> list[Path]:
    """ca.h5 files under ``root/sub-*/ses-*``; *sessions* keeps those whose
    ``sub-.../ses-...`` contains one of the given strings."""
    files = sorted(root.glob("sub-*/ses-*/ca.h5"))
    if sessions:
        files = [f for f in files if any(s in f"{f.parts[-3]}/{f.parts[-2]}" for s in sessions)]
    return files


def add_transients(path: Path, k: float = THRESHOLD_SD) -> dict[str, int]:
    """Compute the transients of one ca.h5 and write them into it.

    Existing transient datasets are replaced; every other dataset and
    attribute is left as it is. Returns the number of ROIs and transients.
    """
    with h5py.File(path, "r+") as f:
        dff = f["dff"][:]
        fps = float(f.attrs["fps_imaging"])
        frame_times = f["frame_times"][:]
        f_corr = f["F_corr"][:] if "F_corr" in f else None
        bad = f["bad_imaging_frames"][:].astype(bool) if "bad_imaging_frames" in f else None
        if bad is not None and bad.size != dff.shape[1]:
            raise ValueError(f"bad_imaging_frames has {bad.size} frames, dff {dff.shape[1]}")
        out = detect_transients(dff, fps, frame_times, f_corr=f_corr, bad_frames=bad, k=k)
        for name in GROUPS:
            if name in f:
                del f[name]
        for name, arr in out.items():
            f.create_dataset(name, data=arr, compression="gzip", compression_opts=4)
        f.attrs["transient_method"] = METHOD
        f.attrs["transient_threshold_sd"] = float(k)
    return {
        "n_rois": int(dff.shape[0]),
        "n_transients": int(np.asarray(out["transients/roi"]).size),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ca-root", type=Path, required=True, help="folder with sub-*/ses-*/ca.h5")
    ap.add_argument("--out-root", type=Path, help="copy each file here and change the copy")
    ap.add_argument("--in-place", action="store_true", help="change the files under --ca-root")
    ap.add_argument(
        "--sessions", nargs="+", help="only sessions whose sub/ses contains one of these"
    )
    ap.add_argument("--threshold-sd", type=float, default=THRESHOLD_SD)
    ap.add_argument("--upload", action="store_true", help="upload each changed file to S3")
    args = ap.parse_args(argv)
    if (args.out_root is None) == (not args.in_place):
        ap.error("give exactly one of --out-root and --in-place")
    files = session_files(args.ca_root, args.sessions)
    if not files:
        print(f"no ca.h5 under {args.ca_root}")
        return 1
    s3 = None
    if args.upload:  # pragma: no cover - needs AWS credentials
        import boto3

        s3 = boto3.client("s3", region_name=REGION)
    for src in files:
        sub, ses = src.parts[-3], src.parts[-2]
        dst = src
        if args.out_root is not None:
            dst = args.out_root / sub / ses / "ca.h5"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        n = add_transients(dst, args.threshold_sd)
        print(f"{sub}/{ses}: {n['n_rois']} ROIs, {n['n_transients']} transients -> {dst}")
        if s3 is not None:  # pragma: no cover - needs AWS credentials
            key = f"calcium/{sub}/{ses}/ca.h5"
            s3.upload_file(str(dst), DERIVATIVES_BUCKET, key)
            print(f"  uploaded s3://{DERIVATIVES_BUCKET}/{key}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
