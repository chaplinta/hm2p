#!/usr/bin/env python3
"""Run Stage 3 (kinematics) for all sessions.

Downloads DLC pose output, timestamps.h5, and meta.txt from S3,
runs the kinematics pipeline (HD, position, speed, AHV, movement state),
and uploads kinematics.h5 to S3 derivatives.

Usage:
    python scripts/pipeline/run_stage3_kinematics.py              # all sessions
    python scripts/pipeline/run_stage3_kinematics.py --session 0   # first session only
    python scripts/pipeline/run_stage3_kinematics.py --dry-run     # show what would be done
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
import tempfile
from pathlib import Path

import boto3
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from s3_utils import s3_upload_with_verify

REGION = "ap-southeast-2"
DERIVATIVES_BUCKET = "hm2p-derivatives"
RAWDATA_BUCKET = "hm2p-rawdata"


def get_sessions() -> list[dict]:
    """Read session list from metadata/imaging/experiments.csv.

    Returns list of dicts with keys: exp_id, sub, ses, orientation,
    bad_behav_times, tracker, lens.
    """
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

            orientation = float(row.get("orientation", 0) or 0)
            bad_behav_times = row.get("bad_behav_times", "")
            tracker = row.get("tracker", "dlc")

            sessions.append(
                {
                    "exp_id": exp_id,
                    "sub": sub,
                    "ses": ses,
                    "orientation": orientation,
                    "bad_behav_times": bad_behav_times,
                    "tracker": tracker,
                    "lens": (row.get("lens") or "").strip(),
                }
            )
    return sessions


def parse_bad_behav_times(raw: str) -> list[tuple[float, float]]:
    """Parse bad_behav_times string into list of (start_s, end_s) tuples.

    Format: semicolon-separated intervals like "11:10-11:30;13:20-21:00;27:00-end"
    - MM:SS-MM:SS pairs
    - "end" means end of session (mapped to 999999)
    - Empty string or "?" means no bad intervals
    """
    if not raw or raw.strip() in ("", "?"):
        return []

    intervals = []
    for segment in raw.split(";"):
        segment = segment.strip()
        if not segment:
            continue

        match = re.match(
            r"(\d+):(\d+)\s*-\s*(?:(\d+):(\d+)|(end))",
            segment,
        )
        if not match:
            print(f"  WARNING: could not parse bad_behav_times segment: '{segment}'")
            continue

        start_s = int(match.group(1)) * 60 + int(match.group(2))
        if match.group(5) == "end":
            end_s = 999999.0
        else:
            end_s = float(int(match.group(3)) * 60 + int(match.group(4)))

        intervals.append((float(start_s), end_s))

    return intervals


def parse_meta_txt(
    meta_path: Path, orientation: float = 0.0
) -> tuple[float, np.ndarray, tuple[float, float], float]:
    """Parse meta.txt for mm_per_pix, maze corners, camera centre, and maze rotation.

    The corners and the camera centre are in the frame of the tracked video
    (see hm2p.kinematics.maze_frame).

    Returns:
        (mm_per_pix, maze_corners_px, camera_center_px, maze_rotation_deg) where
        maze_corners_px is (4, 2), ordered [top-left, top-right, bottom-right,
        bottom-left], camera_center_px is (cx, cy), and maze_rotation_deg is
        the tilt of the maze against the image axes.
    """
    mm_per_pix, frame = parse_meta_frame(meta_path, orientation)
    return (
        mm_per_pix,
        frame["maze_corners_px"],
        frame["camera_center_px"],
        frame["maze_rotation_deg"],
    )


def parse_meta_frame(meta_path: Path, orientation: float = 0.0) -> tuple[float, dict]:
    """``(mm_per_pix, frame)`` with *frame* from hm2p.kinematics.maze_frame.maze_frame_from_meta.

    The scale is the one from the maze outline; the hand-measured scale of
    meta.txt is ``frame["scale_mm_per_px_meta"]``.

    *orientation* is the ``orientation`` value of experiments.csv. Raises
    KeyError when a required section or key is absent.
    """
    from hm2p.kinematics.maze_frame import maze_frame_from_meta, parse_behav_meta

    meta = parse_behav_meta(meta_path)
    frame = maze_frame_from_meta(meta, orientation)
    frame["scale_mm_per_px_meta"] = float(meta["scale_mm_per_px"])
    return frame["scale_mm_per_px"], frame


def find_champion_dlc_h5(
    s3: object,
    bucket: str,
    prefix: str,
    champion_id: str,
) -> str:
    """Find the champion DLC .h5 file under a given S3 prefix.

    Delegates to :func:`hm2p.pose.select.select_champion_h5_s3`, which
    matches files against the champion's snapshot. Raises
    :class:`~hm2p.pose.select.ChampionMismatchError` if no match is found.

    Parameters
    ----------
    s3:
        boto3 S3 client.
    bucket:
        S3 bucket name.
    prefix:
        S3 key prefix (e.g. ``"pose/sub-1114353/ses-20210823T165950/"``).
    champion_id:
        The current champion id string.

    Returns
    -------
    str
        S3 key of the champion's pose file.
    """
    from hm2p.pose.select import select_champion_h5_s3

    return select_champion_h5_s3(s3, bucket, prefix, champion_id)


def _extract_dlc_provenance(dlc_filename: str) -> tuple[str, str]:
    """Extract model name and snapshot number from a DLC output filename.

    Delegates to :func:`hm2p.pose.select.extract_dlc_provenance`.
    """
    from hm2p.pose.select import extract_dlc_provenance

    return extract_dlc_provenance(dlc_filename)


def config_kwargs(path: Path | None = None) -> dict:
    """Stage 3 settings of config/pipeline.yaml as arguments of ``compute.run``.

    The same settings as ``hm2p kinematics`` uses. Command-line options replace
    single entries.
    """
    from hm2p.config import load_config

    default = Path(__file__).resolve().parents[2] / "config" / "pipeline.yaml"
    cfg = load_config(path or default)
    return {
        "confidence_threshold": cfg.pose_confidence_threshold,
        "gap_fill_frames": cfg.pose_gap_fill_frames,
        "max_dist_from_centre_mm": cfg.pose_max_dist_from_centre_mm,
        "plausibility": cfg.plausibility_limits(),
        "movement_state_params": cfg.movement_state_params(),
        "speed_active_threshold": cfg.speed_active_threshold_cm_s,
    }


def max_dist_kwargs(value: str | None) -> dict[str, float | None]:
    """Keyword arguments for ``hm2p.kinematics.compute.run`` from ``--max-dist-mm``.

    ``None`` (option not given) leaves the default of ``run`` in place;
    ``"none"`` or ``"off"`` switches the off-animal keypoint filter off; any
    other value is the distance in mm.
    """
    if value is None:
        return {}
    if value.strip().lower() in ("none", "off"):
        return {"max_dist_from_centre_mm": None}
    dist = float(value)
    if not dist > 0:
        raise ValueError(f"--max-dist-mm must be positive, got {value}")
    return {"max_dist_from_centre_mm": dist}


def plausibility_kwargs(enabled: bool, overrides: list[str] | None) -> dict:
    """Keyword arguments for ``hm2p.kinematics.compute.run`` from the plausibility options.

    *enabled* False switches the rules off. *overrides* are ``name=value``
    strings for fields of ``hm2p.kinematics.plausibility.PlausibilityLimits``
    (for parameter comparisons); without them the default of ``run`` is used.
    """
    if not enabled:
        return {"plausibility": None}
    if not overrides:
        return {}
    from dataclasses import fields

    from hm2p.kinematics.plausibility import DEFAULT_LIMITS, limits_from_mapping

    kinds = {f.name: type(getattr(DEFAULT_LIMITS, f.name)) for f in fields(DEFAULT_LIMITS)}
    changes: dict[str, object] = {}
    for item in overrides:
        name, sep, value = item.partition("=")
        name = name.strip()
        if not sep or name not in kinds:
            raise ValueError(f"--limit expects name=value with a known name, got {item!r}")
        kind = kinds[name]
        if kind is bool:
            if value.strip().lower() not in ("true", "false"):
                raise ValueError(f"--limit {name} expects true or false, got {value!r}")
            changes[name] = value.strip().lower() == "true"
        else:
            changes[name] = float(value)
    return {"plausibility": limits_from_mapping(changes)}


def run_session(
    s3,
    sub: str,
    ses: str,
    exp_id: str,
    orientation: float,
    bad_behav_times: str,
    tracker: str,
    work_dir: Path,
    dry_run: bool = False,
    force: bool = False,
    champion_manifest: dict | None = None,
    confidence_threshold: float | str | None = None,
    local_out: Path | None = None,
    max_dist_mm: str | None = None,
    plausibility: bool = True,
    limit_overrides: list[str] | None = None,
    lens: str = "",
) -> str:
    """Run Stage 3 for a single session. Returns status string."""
    print(f"\n--- {sub}/{ses} ({exp_id}) ---")

    # Champion manifest is required — caller must load it at startup.
    if champion_manifest is None:
        print("  ERROR: no champion manifest — cannot select pose file")
        return "error: no champion manifest"

    champion_id = str(champion_manifest.get("champion_id", ""))
    if not champion_id:
        print("  ERROR: champion manifest has no champion_id")
        return "error: champion manifest missing champion_id"

    # Check if kinematics.h5 already exists on S3
    kin_key = f"kinematics/{sub}/{ses}/kinematics.h5"
    if not force:
        try:
            s3.head_object(Bucket=DERIVATIVES_BUCKET, Key=kin_key)
            print(f"  SKIP: kinematics.h5 already exists (use --force to re-run)")
            return "skip_exists"
        except s3.exceptions.ClientError:
            pass  # Does not exist, proceed

    # Select the champion's pose file — raises ChampionMismatchError if
    # no matching file exists. There is no fallback.
    from hm2p.pose.select import ChampionMismatchError

    pose_prefix = f"pose/{sub}/{ses}/"
    try:
        dlc_key = find_champion_dlc_h5(s3, DERIVATIVES_BUCKET, pose_prefix, champion_id)
    except ChampionMismatchError as e:
        print(f"  ERROR: {e}")
        return f"error: {e}"

    # Check for timestamps.h5
    ts_key = f"movement/{sub}/{ses}/timestamps.h5"
    try:
        s3.head_object(Bucket=DERIVATIVES_BUCKET, Key=ts_key)
    except s3.exceptions.ClientError:
        print(f"  SKIP: no timestamps.h5 at {ts_key}")
        return "skip_no_timestamps"

    # Check for meta.txt
    meta_key = f"rawdata/{sub}/{ses}/behav/meta.txt"
    try:
        s3.head_object(Bucket=RAWDATA_BUCKET, Key=meta_key)
    except s3.exceptions.ClientError:
        print(f"  SKIP: no meta.txt at {meta_key}")
        return "skip_no_meta"

    # Parse bad behaviour intervals
    bad_intervals = parse_bad_behav_times(bad_behav_times)
    from hm2p.session import bad_behav_annotation

    annotation = bad_behav_annotation(bad_behav_times)
    if bad_intervals:
        print(f"  Bad behaviour intervals: {bad_intervals}")
    elif annotation != "annotated":
        print(f"  WARNING: bad_behav_times is {annotation}: no frame is masked")

    settings = config_kwargs()
    if confidence_threshold is not None:
        settings["confidence_threshold"] = confidence_threshold
    settings.update(max_dist_kwargs(max_dist_mm))
    settings.update(plausibility_kwargs(plausibility, limit_overrides))

    # The selected file is guaranteed to match the champion — stamp its id.
    from hm2p.pose.select import extract_dlc_provenance

    dlc_filename = Path(dlc_key).name
    dlc_model_name, dlc_snapshot = extract_dlc_provenance(dlc_filename)
    dlc_champion_id = champion_id

    if dry_run:
        print(f"  DRY RUN: would process and upload kinematics.h5")
        print(f"    DLC file: {dlc_key}")
        print(f"    Orientation: {orientation} deg")
        print(f"    Tracker: {tracker}")
        print(f"    DLC model: {dlc_model_name}, snapshot: {dlc_snapshot}")
        return "dry_run"

    session_dir = work_dir / sub / ses
    session_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Download DLC .h5 file
        dlc_filename = Path(dlc_key).name
        dlc_local = session_dir / dlc_filename
        print(f"  Downloading DLC output: {dlc_filename}...")
        s3.download_file(DERIVATIVES_BUCKET, dlc_key, str(dlc_local))

        # Download timestamps.h5
        ts_local = session_dir / "timestamps.h5"
        print(f"  Downloading timestamps.h5...")
        s3.download_file(DERIVATIVES_BUCKET, ts_key, str(ts_local))

        # Download meta.txt
        meta_local = session_dir / "meta.txt"
        print(f"  Downloading meta.txt...")
        s3.download_file(RAWDATA_BUCKET, meta_key, str(meta_local))

        # Parse meta.txt
        mm_per_pix, frame = parse_meta_frame(meta_local, orientation)
        from hm2p.kinematics.perspective import camera_height_from_scale

        camera_height_mm = camera_height_from_scale(mm_per_pix, lens)
        print(f"  Lens {lens}: camera {camera_height_mm:.0f} mm above the floor")
        maze_corners_px = frame["maze_corners_px"]
        camera_center_px = frame["camera_center_px"]
        maze_rotation = frame["maze_rotation_deg"]
        print(
            f"  Scale: {mm_per_pix:.4f} mm/px from the maze outline "
            f"(meta.txt: {frame['scale_mm_per_px_meta']:.4f})"
        )
        print(f"  Maze corners (video px, maze order): {maze_corners_px.tolist()}")
        print(f"  Maze outline from: {frame['roi_source']}; video turned: {frame['video_turned']}")
        print(
            f"  Camera centre (video px): ({camera_center_px[0]:.1f}, {camera_center_px[1]:.1f})"
        )
        print(f"  Maze rotation from corners: {maze_rotation:.2f}°")

        # The rotation still to apply: the part of the sheet orientation that
        # the tracked video does not already have (180 degrees for the
        # sessions with orientation 180; nothing for orientation 90, where
        # the legacy crop turned the video), plus the small tilt of the maze.
        total_orientation = frame["rotation_deg"]
        print(
            f"  Sheet orientation {orientation}°: {frame['remaining_turn_deg']:.0f}° left to "
            f"apply; rotation applied {total_orientation:.2f}°"
        )

        # Run kinematics pipeline (with perspective correction)
        print(f"  Running kinematics pipeline...")
        from hm2p.kinematics.compute import run

        output_path = session_dir / "kinematics.h5"
        session_id = f"{sub}/{ses}"
        print(f"  DLC model: {dlc_model_name}, snapshot: {dlc_snapshot}")
        print(f"  DLC champion id: {dlc_champion_id}")
        run(
            pose_path=dlc_local,
            timestamps_h5=ts_local,
            session_id=session_id,
            tracker=tracker,
            orientation_deg=total_orientation,
            scale_mm_per_px=mm_per_pix,
            maze_corners_px=maze_corners_px,
            bad_behav_intervals=bad_intervals,
            output_path=output_path,
            camera_center_px=camera_center_px,
            camera_height_mm=camera_height_mm,
            dlc_model_name=dlc_model_name,
            dlc_snapshot=dlc_snapshot,
            dlc_champion_id=dlc_champion_id,
            **settings,
            extra_attrs={
                "sheet_orientation_deg": float(orientation),
                "maze_roi_source": frame["roi_source"],
                "video_turned": bool(frame["video_turned"]),
                "remaining_turn_deg": float(frame["remaining_turn_deg"]),
                "scale_mm_per_px_meta": frame["scale_mm_per_px_meta"],
                "bad_behav_annotation": annotation,
            },
        )

        # Report stats from kinematics.h5
        import h5py

        with h5py.File(output_path, "r") as f:
            n_frames = len(f["hd_deg"]) if "hd_deg" in f else "?"
            print(f"  Frames: {n_frames}")
            if "speed_cm_s" in f:
                speed = f["speed_cm_s"][:]
                print(
                    f"  Speed: mean={np.nanmean(speed):.2f} cm/s, max={np.nanmax(speed):.2f} cm/s"
                )
            if "active" in f:
                active = f["active"][:]
                pct_active = 100.0 * np.nansum(active) / len(active)
                print(f"  Active: {pct_active:.1f}%")
            if "bad_behav" in f:
                bad = f["bad_behav"][:]
                pct_bad = 100.0 * np.nansum(bad) / len(bad)
                print(f"  Bad behaviour: {pct_bad:.1f}%")

        if local_out is not None:
            # keep the file locally and do not touch S3 (parameter comparisons)
            dest = local_out / f"{exp_id}.kinematics.h5"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(output_path, dest)
            print(f"  Saved {dest} (not uploaded)")
            return "ok_local"

        # Upload to S3 with verify — raises RuntimeError on failure, ensuring non-zero exit
        print(f"  Uploading to s3://{DERIVATIVES_BUCKET}/{kin_key}")
        s3_upload_with_verify(s3, output_path, DERIVATIVES_BUCKET, kin_key)

        print(f"  DONE")

        return "ok"

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback

        traceback.print_exc()
        return f"error: {e}"

    finally:
        shutil.rmtree(session_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Run Stage 3 kinematics processing")
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="Process only this session (exp_id string or 0-based index)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without processing",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if kinematics.h5 already exists on S3",
    )
    parser.add_argument(
        "--confidence-threshold",
        default=None,
        help='Pose confidence cut-off: a likelihood in [0, 1] or "quantile:q" '
        "(default: config/pipeline.yaml)",
    )
    parser.add_argument(
        "--max-dist-mm",
        default=None,
        help="Discard keypoints further than this (mm) from the centre of the other "
        'keypoints in the frame; "none" switches the filter off '
        "(default: config/pipeline.yaml)",
    )
    parser.add_argument(
        "--no-plausibility",
        action="store_true",
        help="Switch off the stage 3 plausibility rules (hm2p.kinematics.plausibility)",
    )
    parser.add_argument(
        "--limit",
        action="append",
        default=None,
        metavar="NAME=VALUE",
        help="Override one limit of the plausibility rules, e.g. hd_allow_single=false "
        "(repeatable; for parameter comparisons with --local-out)",
    )
    parser.add_argument(
        "--local-out",
        type=Path,
        default=None,
        help="Save kinematics.h5 files here instead of uploading to S3",
    )
    args = parser.parse_args()
    thr = args.confidence_threshold
    if thr is not None and not str(thr).startswith("quantile:"):
        thr = float(thr)

    sessions = get_sessions()
    print(f"Found {len(sessions)} sessions")

    s3 = boto3.client("s3", region_name=REGION)
    work_dir = Path(tempfile.mkdtemp(prefix="hm2p-stage3-"))
    print(f"Work dir: {work_dir}")

    # Load champion manifest once — required for champion enforcement.
    # Raises ChampionMismatchError if the manifest is absent.
    from hm2p.pose.select import ChampionMismatchError, load_champion_manifest

    try:
        champion_manifest = load_champion_manifest(s3, DERIVATIVES_BUCKET)
    except ChampionMismatchError as e:
        print(f"ERROR: {e}")
        print("Declare a champion with scripts/pipeline/declare_dlc_champion.py first.")
        sys.exit(1)
    print(f"Champion: {champion_manifest.get('champion_id', '?')}")

    if args.session is not None:
        if args.session.isdigit():
            sessions = [sessions[int(args.session)]]
        else:
            sessions = [s for s in sessions if s["exp_id"] == args.session]
            if not sessions:
                print(f"Session {args.session} not found")
                sys.exit(1)

    results = {}
    try:
        for i, ses in enumerate(sessions):
            status = run_session(
                s3,
                ses["sub"],
                ses["ses"],
                ses["exp_id"],
                ses["orientation"],
                ses["bad_behav_times"],
                ses["tracker"],
                work_dir,
                dry_run=args.dry_run,
                force=args.force or args.local_out is not None,
                champion_manifest=champion_manifest,
                confidence_threshold=thr,
                local_out=args.local_out,
                max_dist_mm=args.max_dist_mm,
                plausibility=not args.no_plausibility,
                limit_overrides=args.limit,
                lens=ses["lens"],
            )
            results[ses["exp_id"]] = status
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    # Summary
    print(f"\n{'=' * 60}")
    print("Stage 3 Summary:")
    ok = sum(1 for v in results.values() if v == "ok")
    skip = sum(1 for v in results.values() if v.startswith("skip"))
    err = sum(1 for v in results.values() if v.startswith("error"))
    dry = sum(1 for v in results.values() if v == "dry_run")
    print(f"  OK: {ok}, Skipped: {skip}, Errors: {err}, Dry run: {dry}")

    if skip > 0:
        print("\nSkipped sessions:")
        for exp_id, status in results.items():
            if status.startswith("skip"):
                print(f"  {exp_id}: {status}")

    if err > 0:
        print("\nFailed sessions:")
        for exp_id, status in results.items():
            if status.startswith("error"):
                print(f"  {exp_id}: {status}")

    if err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
