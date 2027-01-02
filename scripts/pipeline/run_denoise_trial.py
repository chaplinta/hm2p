#!/usr/bin/env python3
"""Denoiser trial on one session: register, denoise with three tools, detect ROIs.

Runs on a machine with an NVIDIA GPU (see ``scripts/aws/launch_denoise_trial_ec2.py``).
Not a pipeline stage: it writes only below the key prefix
``denoise-trial/<tag>/<exp_id>/`` of the derivatives bucket, and refuses to
start if that prefix already holds an object.

Steps
-----
1. Raw TIFF and ``timestamps.h5`` are read from S3 (or from local paths).
2. Suite2p runs with the Stage 1 settings and keeps its registered binary.
   The registered movie is cropped to the region valid in every frame,
   multiplied by a whole-number factor and written as one uint16 TIFF.
3. SUPPORT, SRDTrans and FAST are each trained on that TIFF and applied to
   it. Each runs in its own Python environment from a clone of its
   repository; training stops at ``--train-minutes`` and the newest
   checkpoint is used.
4. The movie without denoising ("control") and each denoised movie are cut
   to the frames all of them hold, written as int16 TIFFs and passed through
   the same Suite2p detection and ROI classification.
   Registration and detection use the Stage 1 settings (the legacy ops file
   and overrides). One more Suite2p run on the raw frames ("stored") uses the
   settings of the runs of October 2026, to compare the ROIs of the two.
5. Movies, Suite2p outputs, logs and ``manifest.json`` are uploaded.

A tool that fails is recorded in the manifest and the others continue.

Usage
-----
    python scripts/pipeline/run_denoise_trial.py --session 20211102_15_11_34_1115465 \\
        --tag trial-1 --work /opt/work \\
        --support-repo /opt/SUPPORT --support-python /opt/venv-support/bin/python \\
        --srdtrans-repo /opt/SRDTrans --srdtrans-python /opt/venv-srdtrans/bin/python \\
        --fast-repo /opt/FAST --fast-python /opt/venv-fast/bin/python

    --frames 2000        use the first 2000 frames only (short check of the chain)
    --local-out          write nothing to S3; results stay in --work

References: see ``hm2p.extraction.denoise_trial``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aws"))

from ec2_constants import DERIVATIVES_BUCKET, RAWDATA_BUCKET, REGION  # noqa: E402

from hm2p.extraction import denoise_trial as dt  # noqa: E402

DEFAULT_SESSION = "20211102_15_11_34_1115465"
ROI_CLASSES = {0: "soma", 1: "dend", 2: "artefact"}
UPLOAD_SKIP = ("data.bin", "data_raw.bin")


def parse_session_id(exp_id: str) -> tuple[str, str]:
    """``YYYYMMDD_HH_MM_SS_<animal>`` -> ``(sub-<animal>, ses-<date>T<time>)``."""
    parts = exp_id.split("_")
    if len(parts) != 5 or not all(p.isdigit() for p in parts):
        raise ValueError(f"not a session id: {exp_id!r}")
    return f"sub-{parts[4]}", f"ses-{parts[0]}T{parts[1]}{parts[2]}{parts[3]}"


def run_logged(
    cmd: list[str], cwd: Path, log_path: Path, timeout_s: float | None = None
) -> dict[str, Any]:
    """Run a command with its output appended to a log file.

    If ``timeout_s`` passes, the process is asked to stop, then killed.

    Returns:
        ``returncode`` (None if it was stopped), ``timed_out``, ``seconds``
        and ``output`` (what this command wrote to the log).
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with open(log_path, "a") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        offset = log.tell()
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)  # noqa: S603
        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    with open(log_path) as log:
        log.seek(offset)
        output = log.read()
    return {
        "returncode": None if timed_out else proc.returncode,
        "timed_out": timed_out,
        "seconds": round(time.monotonic() - start, 1),
        "output": output,
    }


def check_training(result: dict[str, Any], what: str) -> None:
    """Raise unless a training run ended normally or was stopped at its time limit."""
    if not result["timed_out"] and result["returncode"] != 0:
        raise RuntimeError(f"{what} failed with status {result['returncode']}")


def check_finished(result: dict[str, Any], what: str) -> None:
    """Raise unless a command ended normally."""
    if result["timed_out"]:
        raise RuntimeError(f"{what} did not finish in time")
    if result["returncode"] != 0:
        raise RuntimeError(f"{what} failed with status {result['returncode']}")


def newest_run_folder(parent: Path, prefix: str, since: float) -> Path:
    """The folder under ``parent`` whose name starts with ``prefix``, made after ``since``.

    SRDTrans and FAST name their checkpoint folder after the data folder
    plus the time, so the name is not known in advance.

    Raises:
        FileNotFoundError: if there is none.
    """
    found = [
        p
        for p in sorted(parent.glob(f"{prefix}*"))
        if p.is_dir() and p.stat().st_mtime >= since - 1
    ]
    if not found:
        raise FileNotFoundError(f"no folder {prefix}* under {parent} from this run")
    return found[-1]


def dropped_frames(method: str, n_in: int, n_out: int) -> tuple[int, int]:
    """Frames a method's output lacks at the start and at the end.

    SUPPORT's test script drops half its window (30 frames) at each end;
    the other tools return every frame.

    Raises:
        ValueError: for any other frame count.
    """
    if n_out == n_in:
        return 0, 0
    half = (dt.SUPPORT_INPUT_FRAMES - 1) // 2
    if method == "support" and n_out == n_in - 2 * half:
        return half, half
    raise ValueError(f"{method} returned {n_out} frames for {n_in} input frames")


def roi_counts(plane0: Path) -> dict[str, int]:
    """Number of ROIs per class from ``roi_class.npy`` (empty if the file is absent)."""
    path = plane0 / "roi_class.npy"
    if not path.exists():
        return {}
    cls = np.load(path)
    return {name: int((cls == code).sum()) for code, name in ROI_CLASSES.items()}


def prefix_is_empty(s3: Any, bucket: str, prefix: str) -> bool:
    """True if no object in ``bucket`` has a key starting with ``prefix``."""
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1)
    return resp.get("KeyCount", 0) == 0


def upload_files(work: Path) -> list[tuple[Path, str]]:
    """Files of a finished run and the key (below the trial prefix) of each.

    Suite2p's binaries are left out; so are the raw input and the tools'
    working folders.
    """
    out: list[tuple[Path, str]] = []
    for name in ("manifest.json",):
        if (work / name).exists():
            out.append((work / name, name))
    for folder in ("logs", "movies", "models"):
        for p in sorted((work / folder).rglob("*")) if (work / folder).exists() else []:
            if p.is_file():
                out.append((p, f"{folder}/{p.relative_to(work / folder).as_posix()}"))
    for arm_dir in sorted((work / "suite2p").glob("*")) if (work / "suite2p").exists() else []:
        plane0 = arm_dir / "suite2p" / "plane0"
        for p in sorted(plane0.glob("*")) if plane0.exists() else []:
            if p.is_file() and p.name not in UPLOAD_SKIP:
                out.append((p, f"suite2p/{arm_dir.name}/plane0/{p.name}"))
    return out


def upload_run(s3: Any, bucket: str, prefix: str, work: Path) -> int:
    """Upload the files of :func:`upload_files`; returns the number uploaded."""
    files = upload_files(work)
    for path, key in files:
        s3.upload_file(str(path), bucket, prefix + key)
    return len(files)


# ---------------------------------------------------------------------------
# Steps that need Suite2p, a GPU or S3 (not exercised by the unit tests)
# ---------------------------------------------------------------------------


def fetch_inputs(s3: Any, exp_id: str, work: Path) -> tuple[Path, Path]:  # pragma: no cover
    """Download the session's raw TIFF(s) and ``timestamps.h5``."""
    sub, ses = parse_session_id(exp_id)
    raw_dir = work / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"rawdata/{sub}/{ses}/funcimg/"
    keys = [
        o["Key"]
        for o in s3.list_objects_v2(Bucket=RAWDATA_BUCKET, Prefix=prefix).get("Contents", [])
        if o["Key"].endswith((".tif", ".tiff"))
    ]
    if not keys:
        raise FileNotFoundError(f"no TIFF under s3://{RAWDATA_BUCKET}/{prefix}")
    for key in keys:
        s3.download_file(RAWDATA_BUCKET, key, str(raw_dir / Path(key).name))
    ts = work / "timestamps.h5"
    s3.download_file(DERIVATIVES_BUCKET, f"movement/{sub}/{ses}/timestamps.h5", str(ts))
    return raw_dir, ts


def first_frames(raw_dir: Path, out_dir: Path, n_frames: int) -> Path:  # pragma: no cover
    """Folder holding the first ``n_frames`` frames of the single raw TIFF."""
    import tifffile

    src = dt.single_tiff(raw_dir, "*.tif*")
    out_dir.mkdir(parents=True, exist_ok=True)
    dt.write_tiff(out_dir / src.name, tifffile.imread(src, key=range(n_frames)))
    return out_dir


def fps_of(ts: Path) -> float:  # pragma: no cover
    """Imaging frame rate from timestamps.h5."""
    from hm2p.extraction.run_suite2p import fps_from_timestamps

    return fps_from_timestamps(ts)


def register(  # pragma: no cover
    raw_dir: Path, ts: Path, work: Path, profile: str, bad_frames: list[tuple[int, int]]
) -> tuple[np.ndarray, dict[str, Any], float]:
    """Stage 1 Suite2p run that keeps the registered binary; returns the cropped movie."""
    from hm2p.extraction.run_suite2p import fps_from_timestamps, run_suite2p

    fps = fps_from_timestamps(ts)
    s2p = run_suite2p(
        raw_dir,
        work / "suite2p" / "registered",
        ops_overrides=dt.registration_overrides(),
        fps=fps,
        profile=profile,
        bad_frames=bad_frames,
    )
    plane0 = s2p / "plane0"
    ops = np.load(plane0 / "ops.npy", allow_pickle=True).item()
    bin_path = Path(str(ops.get("reg_file") or plane0 / "data.bin"))
    if not bin_path.exists():
        bin_path = plane0 / "data.bin"
    movie = dt.read_registered_binary(
        bin_path, int(ops["nframes"]), int(ops["Ly"]), int(ops["Lx"]), ops["yrange"], ops["xrange"]
    )
    info = {
        "n_frames": int(ops["nframes"]),
        "Ly": int(ops["Ly"]),
        "Lx": int(ops["Lx"]),
        "yrange": [int(v) for v in ops["yrange"]],
        "xrange": [int(v) for v in ops["xrange"]],
        "rois": roi_counts(plane0),
    }
    return movie, info, fps


def run_support(
    args: argparse.Namespace, data: Path, work: Path
) -> tuple[Path, dict[str, Any]]:  # pragma: no cover
    """Train SUPPORT and apply it; returns the denoised TIFF and what was run."""
    repo, py, log = Path(args.support_repo), args.support_python, work / "logs" / "support.log"
    results = work / "support" / "results"
    train = dt.support_train_command(
        py,
        data,
        "trial",
        results,
        args.support_epochs,
        patch_xy=args.support_patch,
        checkpoint_every_batches=args.support_checkpoint_batches,
    )
    res = run_logged(train, repo, log, args.train_minutes * 60)
    check_training(res, "SUPPORT training")
    models = results / "saved_models" / "trial"
    best = dt.newest_checkpoint("support", [p.name for p in models.glob("*.pth")])
    out = work / "support" / "denoised.tif"
    patched = dt.patch_support_test_source(
        (repo / "src" / "test.py").read_text(),
        data_file=data,
        model_file=models / best,
        output_file=out,
        patch_xy=args.support_patch,
    )
    (repo / "src" / "test_hm2p_trial.py").write_text(patched)
    test = run_logged([py, "-m", "src.test_hm2p_trial"], repo, log, args.apply_minutes * 60)
    check_finished(test, "SUPPORT denoising")
    return out, {
        "train_command": train,
        "train_seconds": res["seconds"],
        "train_stopped_at_limit": res["timed_out"],
        "checkpoint": best,
        "checkpoint_path": str(models / best),
        "apply_seconds": test["seconds"],
    }


def run_srdtrans(
    args: argparse.Namespace, data: Path, work: Path
) -> tuple[Path, dict[str, Any]]:  # pragma: no cover
    """Train SRDTrans and apply it; returns the denoised TIFF and what was run."""
    repo, py, log = Path(args.srdtrans_repo), args.srdtrans_python, work / "logs" / "srdtrans.log"
    root = work / "srdtrans" / "datasets"
    (root / "trial").mkdir(parents=True, exist_ok=True)
    shutil.copy2(data, root / "trial" / data.name)
    px, pt = args.srdtrans_patch_x, args.srdtrans_patch_t
    started = time.time()
    train = dt.srdtrans_train_command(
        py, root, "trial", args.srdtrans_epochs, px, pt, train_patches=args.srdtrans_train_patches
    )
    res = run_logged(train, repo, log, args.train_minutes * 60)
    check_training(res, "SRDTrans training")
    model_dir = newest_run_folder(repo / "pth", "trial_", started)
    best = dt.newest_checkpoint("srdtrans", [p.name for p in model_dir.glob("*.pth")])
    out_dir = work / "srdtrans" / "out"
    test_cmd = dt.srdtrans_test_command(py, root, "trial", model_dir.name, out_dir, px, pt)
    test = run_logged(test_cmd, repo, log, args.apply_minutes * 60)
    check_finished(test, "SRDTrans denoising")
    return dt.single_tiff(out_dir, "*_output.tif"), {
        "train_command": train,
        "train_seconds": res["seconds"],
        "train_stopped_at_limit": res["timed_out"],
        "checkpoint": best,
        "checkpoint_path": str(model_dir / best),
        "apply_seconds": test["seconds"],
    }


def run_fast(
    args: argparse.Namespace, data: Path, work: Path
) -> tuple[Path, dict[str, Any]]:  # pragma: no cover
    """Train FAST and apply it; returns the denoised TIFF and what was run."""
    repo, py, log = Path(args.fast_repo), args.fast_python, work / "logs" / "fast.log"
    folder = work / "fast" / "trial"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(data, folder / data.name)
    cfg = dt.fast_train_config(
        json.loads((repo / "params.json").read_text()),
        folder,
        epochs=args.fast_epochs,
        save_every=args.fast_save_every,
        window_frames=args.fast_window,
    )
    cfg_path = work / "fast" / "params.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    started = time.time()
    train = dt.fast_train_command(py, cfg_path)
    res = run_logged(train, repo, log, args.train_minutes * 60)
    check_training(res, "FAST training")
    if (err := dt.fast_reported_error(res["output"])) is not None:
        raise RuntimeError(f"FAST training reported: {err}")
    model_dir = newest_run_folder(repo / "checkpoint", "trial", started)
    best = dt.newest_checkpoint("fast", [p.name for p in model_dir.glob("*.pth")])
    saved_cfg = model_dir / "config.json"
    if not saved_cfg.exists():
        raise FileNotFoundError(f"FAST wrote no config.json in {model_dir}")
    test = run_logged(
        dt.fast_test_command(py, saved_cfg, folder), repo, log, args.apply_minutes * 60
    )
    check_finished(test, "FAST denoising")
    if (err := dt.fast_reported_error(test["output"])) is not None:
        raise RuntimeError(f"FAST denoising reported: {err}")
    return dt.single_tiff(repo / "result", f"*{data.name}"), {
        "train_command": train,
        "config": cfg,
        "train_seconds": res["seconds"],
        "train_stopped_at_limit": res["timed_out"],
        "checkpoint": best,
        "checkpoint_path": str(model_dir / best),
        "apply_seconds": test["seconds"],
    }


RUNNERS = {"support": run_support, "srdtrans": run_srdtrans, "fast": run_fast}


def detect_arm(  # pragma: no cover
    arm: str, movie: np.ndarray, work: Path, fps: float, profile: str, register_again: bool
) -> dict[str, Any]:
    """Write one arm as int16 TIFF and run Suite2p detection and classification on it."""
    from hm2p.extraction.run_suite2p import run_suite2p

    as_int16, limited = dt.to_suite2p_int16(movie)
    tif = work / "movies" / f"{arm}.tif"
    dt.write_tiff(tif, as_int16)
    arm_in = work / "arm_input" / arm
    arm_in.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tif, arm_in / tif.name)
    info: dict[str, Any] = {"values_limited": limited, "frames": int(as_int16.shape[0])}
    try:
        s2p = run_suite2p(
            arm_in,
            work / "suite2p" / arm,
            ops_overrides=dt.arm_overrides(register_again),
            fps=fps,
            profile=profile,
        )
        info["rois"] = roi_counts(s2p / "plane0")
        info["detection"] = "ok"
    except Exception as exc:  # the other arms still run
        info["detection"] = f"failed: {exc}"
    return info


def detect_stored(raw_dir: Path, work: Path, fps: float) -> dict[str, Any]:  # pragma: no cover
    """Suite2p on the raw frames with the settings of the runs of October 2026.

    Registration and detection as in the stored Stage 1 outputs, for a
    comparison of the ROIs with those of the control arm (legacy settings).
    Its ROIs are in full-frame coordinates and use every frame; no bad-frame
    list is given, as in those runs.
    """
    from hm2p.extraction.run_suite2p import run_suite2p

    try:
        s2p = run_suite2p(
            raw_dir, work / "suite2p" / dt.STORED_ARM, fps=fps, profile="2026-10", bad_frames=[]
        )
        return {"rois": roi_counts(s2p / "plane0"), "detection": "ok", "frame": "full"}
    except Exception as exc:  # the other arms still run
        return {"detection": f"failed: {exc}"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--session", default=DEFAULT_SESSION, help="exp_id of the session")
    p.add_argument("--tag", required=True, help="name of this run (part of the S3 prefix)")
    p.add_argument("--work", type=Path, required=True, help="working folder")
    p.add_argument("--frames", type=int, default=0, help="use only the first N frames (0 = all)")
    p.add_argument("--methods", nargs="+", default=list(dt.METHODS), choices=dt.METHODS)
    p.add_argument("--train-minutes", type=float, default=180.0, help="time limit per tool")
    p.add_argument("--apply-minutes", type=float, default=120.0, help="limit for denoising")
    p.add_argument(
        "--profile",
        default="legacy",
        choices=("legacy", "2026-10"),
        help="Stage 1 settings for registration and for detection on the arms",
    )
    p.add_argument("--bad-2p-frames", default="", help="bad_2p_frames cell of the session")
    p.add_argument(
        "--no-stored-arm",
        action="store_true",
        help="skip the Suite2p run with the settings of October 2026",
    )
    p.add_argument("--register-arms", action="store_true", help="register each arm again")
    p.add_argument("--local-out", action="store_true", help="write nothing to S3")
    p.add_argument("--raw-dir", type=Path, help="folder with the raw TIFF (no S3 read)")
    p.add_argument("--timestamps", type=Path, help="timestamps.h5 (no S3 read)")
    for m in dt.METHODS:
        p.add_argument(f"--{m}-repo", help=f"clone of the {m} repository")
        p.add_argument(f"--{m}-python", help=f"Python of the {m} environment")
    p.add_argument("--support-epochs", type=int, default=10)
    p.add_argument("--support-patch", type=int, default=64)
    p.add_argument("--support-checkpoint-batches", type=int, default=500)
    p.add_argument("--srdtrans-epochs", type=int, default=30)
    p.add_argument("--srdtrans-patch-x", type=int, default=96)
    p.add_argument("--srdtrans-patch-t", type=int, default=96)
    p.add_argument("--srdtrans-train-patches", type=int, default=6000)
    p.add_argument("--fast-epochs", type=int, default=100)
    p.add_argument("--fast-save-every", type=int, default=1)
    p.add_argument("--fast-window", type=int, default=4)
    return p


def check_args(args: argparse.Namespace) -> None:
    """Refuse argument combinations that cannot run."""
    parse_session_id(args.session)
    dt.trial_prefix(args.tag, args.session)
    for m in args.methods:
        if not getattr(args, f"{m}_repo") or not getattr(args, f"{m}_python"):
            raise SystemExit(f"--{m}-repo and --{m}-python are needed for {m}")
    if (args.raw_dir is None) != (args.timestamps is None):
        raise SystemExit("--raw-dir and --timestamps go together")
    if args.frames and args.frames < 4 * dt.SUPPORT_INPUT_FRAMES:
        raise SystemExit(f"--frames must be at least {4 * dt.SUPPORT_INPUT_FRAMES}")


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    args = build_parser().parse_args(argv)
    check_args(args)
    work: Path = args.work
    work.mkdir(parents=True, exist_ok=True)
    prefix = dt.trial_prefix(args.tag, args.session)
    s3 = None
    if not args.local_out or args.raw_dir is None:
        import boto3

        s3 = boto3.client("s3", region_name=REGION)
    if not args.local_out and not prefix_is_empty(s3, DERIVATIVES_BUCKET, prefix):
        raise SystemExit(f"s3://{DERIVATIVES_BUCKET}/{prefix} is not empty; choose another --tag")

    manifest: dict[str, Any] = {
        "exp_id": args.session,
        "tag": args.tag,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frames_requested": args.frames,
        "profile": args.profile,
        "repositories": {m: dt.REPOSITORIES[m] for m in args.methods},
        "methods": {},
        "arms": {},
    }

    def save() -> None:
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    raw_dir, ts = (
        (args.raw_dir, args.timestamps) if args.raw_dir else fetch_inputs(s3, args.session, work)
    )
    if args.frames:
        raw_dir = first_frames(raw_dir, work / "raw_first_frames", args.frames)

    from hm2p.extraction.run_suite2p import parse_frame_ranges

    bad = parse_frame_ranges(args.bad_2p_frames)
    if not args.no_stored_arm:
        # first, so that the bad-frame file of the main run is not yet in the data folder
        manifest["arms"][dt.STORED_ARM] = detect_stored(raw_dir, work, fps_of(ts))
        save()
    movie, reg_info, fps = register(raw_dir, ts, work, args.profile, bad)
    scale = dt.choose_scale(float(movie.max()))
    data = work / "input" / "movie.tif"
    dt.write_tiff(data, dt.to_denoiser_input(movie, scale))
    n_in = int(movie.shape[0])
    del movie
    manifest.update({"registration": reg_info, "fps": fps, "scale": scale, "input_frames": n_in})
    save()

    outputs: dict[str, Path] = {}
    dropped: dict[str, tuple[int, int]] = {dt.CONTROL_ARM: (0, 0)}
    for m in args.methods:
        try:
            out, info = RUNNERS[m](args, data, work)
            n_out = int(dt.read_tiff(out).shape[0])
            dropped[m] = dropped_frames(m, n_in, n_out)
            outputs[m] = out
            (work / "models" / m).mkdir(parents=True, exist_ok=True)
            shutil.copy2(info["checkpoint_path"], work / "models" / m / info["checkpoint"])
            manifest["methods"][m] = {"status": "ok", **info}
        except Exception as exc:  # the other tools still run
            manifest["methods"][m] = {"status": f"failed: {exc}"}
        save()

    common = dt.common_frame_range(n_in, dropped)
    manifest["common_frames"] = list(common)
    for arm, path in {dt.CONTROL_ARM: data, **outputs}.items():
        arm_movie = dt.trim_to_common(dt.read_tiff(path), dropped[arm], common)
        manifest["arms"][arm] = detect_arm(
            arm, arm_movie, work, fps, args.profile, args.register_arms
        )
        del arm_movie
        save()

    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    if not args.local_out:
        n = upload_run(s3, DERIVATIVES_BUCKET, prefix, work)
        print(f"uploaded {n} files to s3://{DERIVATIVES_BUCKET}/{prefix}")
    failed = [m for m, v in manifest["methods"].items() if v["status"] != "ok"]
    failed += [a for a, v in manifest["arms"].items() if v.get("detection") != "ok"]
    print("DONE" + (f" with failures: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
