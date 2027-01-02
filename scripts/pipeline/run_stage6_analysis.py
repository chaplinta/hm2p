#!/usr/bin/env python3
"""Stage 6 — Run analysis for all sessions and signal types, save results.

Downloads sync.h5 from S3, runs the analysis for each signal type of
hm2p.analysis.run.signals_to_analyse (dff, events, spikes) and uploads
analysis.h5 to S3. A session whose sync.h5 has a FAILED_ status gets a file with
the reason instead of results.

Usage:
    python scripts/pipeline/run_stage6_analysis.py [--session EXP_ID] [--n-shuffles 2000]

Trial runs (nothing is written to S3):
    ... --local-out <dir>   saves <dir>/<exp_id>.analysis.h5 instead of uploading
    ... --sync-dir <dir>    reads <dir>/<exp_id>.sync.h5 (as written by
                            run_stage5_sync.py --local-out) instead of the
                            file on S3; only allowed together with --local-out
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import boto3
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from s3_utils import s3_upload_with_verify

from hm2p.analysis.cells import counted_cells
from hm2p.analysis.run import (
    AnalysisParams,
    analyze_cell,
    check_sync_status,
    event_inputs,
    signals_to_analyse,
    write_skipped_analysis_h5,
)
from hm2p.analysis.save import STAGE3_SETTING_KEYS, save_analysis_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("stage6")

REGION = "ap-southeast-2"
DERIVATIVES_BUCKET = "hm2p-derivatives"
METADATA_DIR = Path(__file__).resolve().parents[2] / "metadata" / "imaging"


def parse_session_id(exp_id: str) -> tuple[str, str]:
    """Convert exp_id to (sub, ses) NeuroBlueprint names."""
    parts = exp_id.split("_")
    animal = parts[-1]
    sub = f"sub-{animal}"
    ses = f"ses-{parts[0]}T{parts[1]}{parts[2]}{parts[3]}"
    return sub, ses


def download_h5(s3, bucket: str, key: str, local_path: Path) -> bool:
    """Download an HDF5 file from S3. Returns True on success."""
    try:
        s3.download_file(bucket, key, str(local_path))
        return True
    except Exception as e:
        log.warning("Could not download s3://%s/%s: %s", bucket, key, e)
        return False


def load_h5(path: Path) -> dict:
    """Load all datasets and attrs from an HDF5 file.

    Datasets are read into arrays. Nested groups (e.g. the ``roi_qc`` group in
    sync.h5) are loaded recursively into nested dicts rather than slicing them
    directly, which would raise on an h5py.Group.
    """
    import h5py

    def _load_group(grp: h5py.Group) -> dict:
        out = {}
        for k in grp.keys():
            item = grp[k]
            out[k] = _load_group(item) if isinstance(item, h5py.Group) else item[:]
        for k, v in grp.attrs.items():
            out[k] = v
        return out

    with h5py.File(path, "r") as f:
        return _load_group(f)


def frames_to_use(sync: dict) -> np.ndarray:
    """Frames that enter the analysis: not ``bad_behav`` and not ``bad_frames``.

    ``bad_frames`` of sync.h5 is ``bad_behav`` or a bad imaging frame (marked by
    Suite2p, listed in ``bad_2p_frames``, or with a lost image; stage 1 frame
    mask). Earlier versions of this script used ``bad_behav`` alone, so bad
    imaging frames entered the tuning curves.
    """
    bad = np.asarray(sync["bad_behav"]).astype(bool)
    extra = sync.get("bad_frames")
    if extra is not None and len(extra) == len(bad):
        bad = bad | np.asarray(extra).astype(bool)
    return ~bad


def run_analysis_all_signals(
    sync: dict,
    params: AnalysisParams,
) -> tuple[dict, int, int, float, list[str]]:
    """Run analysis for all available signal types using sync.h5 data.

    Parameters
    ----------
    sync : dict
        Data loaded from sync.h5 (already aligned to imaging rate).
    params : AnalysisParams
        Analysis parameters.

    Returns:
        (results_by_signal, n_rois, n_frames, fps, signal_types_available)
    """
    dff = sync["dff"]
    n_rois, n_frames_ca = dff.shape
    fps = float(sync.get("fps_imaging", 9.8))
    deconv = sync.get("spks")
    if deconv is None:
        deconv = sync.get("deconv")
    # Ensure deconv matches dff shape (may differ if from different pipeline run)
    if deconv is not None and deconv.shape[0] != n_rois:
        log.warning("deconv shape %s != dff shape %s — skipping deconv", deconv.shape, dff.shape)
        deconv = None
    # Events: the transients of hm2p.calcium.transients where sync.h5 has them,
    # else the percentile-detector mask (cut to the common length below).
    event_masks, event_onsets, event_source = event_inputs(sync, n_rois, n_frames_ca)
    log.info("  events from: %s", event_source)

    # Collect all extra signal arrays (only if shape matches dff)
    extra_signals: dict[str, np.ndarray] = {}
    for key in ("deconv_norm", "spikes"):
        arr = sync.get(key)
        if arr is not None and arr.ndim >= 2 and arr.shape[0] == n_rois:
            extra_signals[key] = arr
        elif arr is not None:
            log.warning("%s shape %s != dff ROIs %d — skipping", key, arr.shape, n_rois)

    signal_types_available = signals_to_analyse(deconv, event_masks, extra_signals)

    # All kinematics are already resampled to imaging rate in sync.h5
    hd_deg = sync["hd_deg"]
    x_mm = sync["x_mm"]
    y_mm = sync["y_mm"]
    speed = sync["speed_cm_s"]
    light_on = sync["light_on"].astype(bool)
    active_mask = frames_to_use(sync)

    # Maze-registered coordinates for junction/corridor classification (H-N13).
    # sync.h5 is already at imaging rate, so no resampling is needed.
    x_maze = sync.get("x_maze")
    y_maze = sync.get("y_maze")

    x_cm = x_mm / 10.0
    y_cm = y_mm / 10.0

    # Truncate to common length
    n = min(n_frames_ca, len(hd_deg))
    dff = dff[:, :n]
    if deconv is not None:
        deconv = deconv[:, :n]
    if event_masks is not None:
        event_masks = event_masks[:, :n]
    if event_onsets is not None:
        event_onsets = event_onsets[:, :n]
    for key in list(extra_signals):
        extra_signals[key] = extra_signals[key][:, :n] if extra_signals[key].ndim == 2 else extra_signals[key][:n]
    hd_deg = hd_deg[:n]
    x_cm = x_cm[:n]
    y_cm = y_cm[:n]
    speed = speed[:n]
    light_on = light_on[:n]
    active_mask = active_mask[:n]

    # Build per-frame maze node-type masks for the junction analysis (H-N13).
    # From the maze-registered coordinates of sync.h5 (already at imaging rate).
    # Skipped when they are absent.
    location_masks = None
    if x_maze is not None and y_maze is not None:
        from hm2p.maze.discretize import discretize_position_fast
        from hm2p.maze.neural import classify_frames_by_node_type
        from hm2p.maze.topology import build_rose_maze

        maze = build_rose_maze()
        x_maze = np.asarray(x_maze)[:n]
        y_maze = np.asarray(y_maze)[:n]
        cell_indices = discretize_position_fast(x_maze, y_maze, maze)
        cell_indices[~active_mask] = -1
        location_masks = classify_frames_by_node_type(cell_indices, maze)
        log.info(
            "  junction analysis enabled: %d junction, %d corridor frames",
            int(np.asarray(location_masks.get("junction")).sum()),
            int(np.asarray(location_masks.get("corridor")).sum()),
        )
    else:
        log.info("  no x_maze/y_maze in sync.h5 — junction analysis skipped")

    results_by_signal: dict[str, list] = {}

    for signal_type in signal_types_available:
        log.info("  Running analysis with signal_type=%s", signal_type)
        p = AnalysisParams(
            signal_type=signal_type,
            speed_threshold=params.speed_threshold,
            hd_n_bins=params.hd_n_bins,
            hd_smoothing_sigma_deg=params.hd_smoothing_sigma_deg,
            place_bin_size=params.place_bin_size,
            place_smoothing_sigma=params.place_smoothing_sigma,
            place_min_occupancy_s=params.place_min_occupancy_s,
            n_shuffles=params.n_shuffles,
            alpha=params.alpha,
        )
        cell_results = []
        for i in range(n_rois):
            r = analyze_cell(
                roi_idx=i,
                dff=dff,
                deconv=deconv,
                event_masks=event_masks,
                hd_deg=hd_deg,
                x_cm=x_cm,
                y_cm=y_cm,
                speed=speed,
                light_on=light_on,
                active_mask=active_mask,
                fps=fps,
                params=p,
                seed=42,
                extra_signals=extra_signals,
                location_masks=location_masks,
                event_onsets=event_onsets,
            )
            cell_results.append(r)
        results_by_signal[signal_type] = cell_results
        counted = (
            counted_cells(sync["roi_types"], sync.get("roi_keep"))
            if "roi_types" in sync
            else np.ones(n_rois, dtype=bool)
        )
        n_sig = sum(
            1 for r, c in zip(cell_results, counted)
            if c and r.hd_all and r.hd_all.get("significant", False)
        )
        log.info(
            "  %s: %d/%d counted soma significantly HD-tuned",
            signal_type, n_sig, int(counted.sum()),
        )

    return results_by_signal, n_rois, n, fps, signal_types_available


def check_trial_args(sync_dir: Path | None, local_out: Path | None) -> None:
    """Refuse to upload an analysis.h5 made from a sync.h5 that is not the one on S3."""
    if sync_dir is not None and local_out is None:
        raise ValueError("--sync-dir needs --local-out: a trial analysis.h5 is never uploaded")


def locate_sync(
    s3, sub: str, ses: str, exp_id: str, tmp: Path, sync_dir: Path | None = None
) -> Path | None:
    """Path of the session's sync.h5, or None when there is none.

    Downloaded from S3 into *tmp* by default; with *sync_dir* the local trial
    file ``<sync_dir>/<exp_id>.sync.h5`` is used where it is (it is only read).
    """
    if sync_dir is not None:
        local = Path(sync_dir) / f"{exp_id}.sync.h5"
        return local if local.is_file() else None
    sync_path = tmp / "sync.h5"
    ok = download_h5(s3, DERIVATIVES_BUCKET, f"sync/{sub}/{ses}/sync.h5", sync_path)
    return sync_path if ok else None


def read_sync_provenance(sync_path: Path) -> tuple[dict[str, str], dict[str, str | float]]:
    """DLC provenance and stage 3 settings from the root attrs of a sync.h5.

    Returns:
        ``(dlc_provenance, stage3_settings)``: the first holds
        ``dlc_model_name``, ``dlc_snapshot`` and ``dlc_champion_id`` as text,
        the second the keys of ``STAGE3_SETTING_KEYS`` (text or number). Keys
        that the file does not have are left out.
    """
    import h5py

    def _text(v) -> str:
        return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)

    dlc: dict[str, str] = {}
    stage3: dict[str, str | float] = {}
    with h5py.File(sync_path, "r") as f:
        for k in ("dlc_model_name", "dlc_snapshot", "dlc_champion_id"):
            if k in f.attrs:
                dlc[k] = _text(f.attrs[k])
        for k in STAGE3_SETTING_KEYS:
            if k in f.attrs:
                v = f.attrs[k]
                stage3[k] = _text(v) if isinstance(v, bytes | str) else float(v)
    return dlc, stage3


def deliver_analysis(
    s3, out_path: Path, s3_key: str, exp_id: str, local_out: Path | None = None
) -> None:
    """Upload analysis.h5 to S3, or with *local_out* save it there and upload nothing."""
    if local_out is None:
        # raises RuntimeError on failure, so the session is counted as failed
        s3_upload_with_verify(s3, out_path, DERIVATIVES_BUCKET, s3_key)
        log.info("  Uploaded to s3://%s/%s", DERIVATIVES_BUCKET, s3_key)
        return
    local_out = Path(local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    dest = local_out / f"{exp_id}.analysis.h5"
    shutil.copyfile(out_path, dest)
    log.info("  Saved %s (not uploaded)", dest)


def main():
    parser = argparse.ArgumentParser(description="Stage 6: Analysis pipeline")
    parser.add_argument("--session", help="Single session exp_id to process")
    parser.add_argument("--n-shuffles", type=int, default=AnalysisParams.n_shuffles)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run even if analysis.h5 exists")
    parser.add_argument(
        "--include-failed-sync",
        action="store_true",
        help="Also analyse sessions whose sync.h5 has a FAILED_ status",
    )
    parser.add_argument(
        "--local-out",
        type=Path,
        default=None,
        help="Save <exp_id>.analysis.h5 files here instead of uploading to S3 (trial runs)",
    )
    parser.add_argument(
        "--sync-dir",
        type=Path,
        default=None,
        help="Read <exp_id>.sync.h5 from this folder instead of S3 (needs --local-out)",
    )
    args = parser.parse_args()
    try:
        check_trial_args(args.sync_dir, args.local_out)
    except ValueError as exc:
        parser.error(str(exc))

    s3 = boto3.client("s3", region_name=REGION)

    # Load experiment list
    import csv
    with open(METADATA_DIR / "experiments.csv") as f:
        experiments = list(csv.DictReader(f))

    if args.session:
        experiments = [e for e in experiments if e["exp_id"] == args.session]
        if not experiments:
            log.error("Session %s not found in experiments.csv", args.session)
            sys.exit(1)

    params = AnalysisParams(n_shuffles=args.n_shuffles)

    completed = []
    failed = []
    skipped = []

    for i, exp in enumerate(experiments, 1):
        exp_id = exp["exp_id"]
        sub, ses = parse_session_id(exp_id)
        log.info("=== [%d/%d] %s/%s (%s) ===", i, len(experiments), sub, ses, exp_id)

        # Check if already processed (not for trial runs, which do not write to S3)
        try:
            resp = (
                s3.list_objects_v2(
                    Bucket=DERIVATIVES_BUCKET,
                    Prefix=f"analysis/{sub}/{ses}/analysis.h5",
                    MaxKeys=1,
                )
                if args.local_out is None
                else {}
            )
            if resp.get("KeyCount", 0) > 0 and not args.session and not getattr(args, 'force', False):
                log.info("  SKIP: already processed")
                skipped.append(exp_id)
                continue
        except Exception:
            pass

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # sync.h5 (contains aligned neural + behavioural data)
            sync_path = locate_sync(s3, sub, ses, exp_id, tmp, args.sync_dir)
            if sync_path is None:
                log.warning("  SKIP: no sync.h5 (Stage 5 not done)")
                skipped.append(exp_id)
                continue

            try:
                s3_key = f"analysis/{sub}/{ses}/analysis.h5"
                proceed, status, reason = check_sync_status(
                    sync_path, include_failed_sync=args.include_failed_sync
                )
                if not proceed:
                    log.warning("  SKIP: %s", reason)
                    skipped.append(exp_id)
                    if not args.dry_run:
                        out_path = tmp / "analysis.h5"
                        write_skipped_analysis_h5(out_path, exp_id, reason, status)
                        deliver_analysis(s3, out_path, s3_key, exp_id, args.local_out)
                    continue

                sync = load_h5(sync_path)

                # Forward DLC provenance and the stage 3 settings from the
                # sync.h5 root attrs into analysis.h5, so that the champion
                # check covers analysis pages and the file shows which
                # kinematics it was made from.
                dlc_provenance, stage3_settings = read_sync_provenance(sync_path)

                results_by_signal, n_rois, n_frames, fps, avail = run_analysis_all_signals(
                    sync, params,
                )

                if args.dry_run:
                    log.info("  DRY RUN: would save analysis.h5")
                    completed.append(exp_id)
                    continue

                # Save locally
                out_path = tmp / "analysis.h5"
                save_analysis_results(
                    out_path,
                    results_by_signal,
                    params,
                    session_id=exp_id,
                    n_rois=n_rois,
                    n_frames=n_frames,
                    fps=fps,
                    signal_types_available=avail,
                    dlc_provenance=dlc_provenance,
                    stage3_settings=stage3_settings,
                    roi_info={k: sync[k] for k in ("roi_types", "roi_keep") if k in sync},
                    event_source=event_inputs(sync, n_rois, n_frames)[2],
                )

                # Upload to S3 with verify (or save locally for a trial run)
                deliver_analysis(s3, out_path, s3_key, exp_id, args.local_out)
                completed.append(exp_id)

            except Exception as e:
                log.exception("  ERROR: %s", e)
                failed.append(exp_id)

    # Update progress
    progress = {
        "total": len(experiments),
        "completed": len(completed),
        "failed": len(failed),
        "skipped": len(skipped),
        "completed_sessions": completed,
        "failed_sessions": failed,
        "status": "ALL DONE" if not failed else f"{len(completed)} done, {len(failed)} failed",
        "updated": datetime.now(UTC).isoformat(),
    }
    progress_json = json.dumps(progress, indent=2)
    # The progress file on S3 describes the files on S3: a dry run or a trial
    # run that saves locally does not change it.
    if not args.dry_run and args.local_out is None:
        s3.put_object(
            Bucket=DERIVATIVES_BUCKET,
            Key="analysis/_progress.json",
            Body=progress_json.encode(),
        )

    log.info("\n=== SUMMARY ===")
    log.info("Completed: %d/%d", len(completed), len(experiments))
    log.info("Failed: %d", len(failed))
    log.info("Skipped: %d", len(skipped))

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
