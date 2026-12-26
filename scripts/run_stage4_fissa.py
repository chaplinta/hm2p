#!/usr/bin/env python3
"""Stage 4 FISSA reprocessing — regenerate ca.h5 with true FISSA neuropil subtraction.

This is the EC2-side driver for reprocessing sessions whose ca.h5 currently uses
fixed-0.7 neuropil subtraction, replacing it with FISSA (Keemink et al. 2018).

Why a separate path is needed
-----------------------------
FISSA needs the motion-corrected (Suite2p-registered) movie plus the ROI masks.
Suite2p's registered binary (``data.bin``) is NOT kept on S3 — Stage 1 runs with
``delete_bin=True`` and only F/Fneu/stat/ops.npy are uploaded. The saved ops.npy
does not contain the full nonrigid block geometry, so the registered movie cannot
be reconstructed from the offsets alone. Therefore the registered movie is
regenerated on-instance (x86, where suite2p installs) by re-running Suite2p
**registration only** with the session's saved parameters, with ROI detection
turned off so the existing ``stat.npy`` ROIs are reused unchanged.

Per-session flow
----------------
1. Download the session's TIFFs (rawdata) and existing Suite2p output + timestamps.
2. Re-run Suite2p registration with ``roidetect=False``, ``delete_bin=False`` to
   regenerate ``data.bin`` at the cropped registration window (yrange × xrange).
3. Build ROI masks from the EXISTING ``stat.npy`` (no re-detection) and crop them
   to the registration window so they align with the registered movie pixels.
4. Load ``data.bin`` as a memmapped movie and run the Stage 4 pipeline with
   ``neuropil_method="fissa"`` and ``fissa_movie`` / ``fissa_roi_masks`` set.
5. Run the XGBoost ROI classifier inline if ``roi_class.npy`` is missing.
6. Upload the new ca.h5 (now with Fneu_raw, roi_qc, neuropil_method="fissa").

This script writes to S3 only when actually run on EC2. It does nothing on import.

Usage (on the EC2 instance):
    python run_stage4_fissa.py --session sub-XXXX ses-YYYYMMDDTHHMMSS
    python run_stage4_fissa.py --all-fixed     # all sessions currently on fixed-0.7

References
----------
Keemink SW, Lowe SC, Pakan JMP, Dylda E, van Rossum MCW, Rochefort NL. 2018.
"FISSA: A neuropil decontamination toolbox for calcium imaging signals."
Scientific Reports 8:3493. doi:10.1038/s41598-018-21640-2
https://github.com/rochefort-lab/fissa
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Add src to path when run as a standalone script on EC2.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

REGION = "ap-southeast-2"
RAWDATA_BUCKET = "hm2p-rawdata"
DERIVATIVES_BUCKET = "hm2p-derivatives"

# A regenerated movie is accepted only within these limits. Repeats of a
# registration were identical, so they allow for rounding and nothing else.
MAX_SHIFT_DIFF_PX = 0.1
MAX_MEAN_IMAGE_DIFF = 0.001
MAX_TRACE_ERROR_SD = 0.01

log = logging.getLogger("run_stage4_fissa")


def regenerate_registered_binary(
    tiff_dir: Path,
    out_dir: Path,
    fps: float,
    tau: float,
    stored_settings: dict | None = None,
    stored_db: dict | None = None,
    bad_frames: list[tuple[int, int]] | None = None,
) -> Path:
    """Re-run Suite2p registration only, keeping data.bin, reusing saved params.

    Runs Suite2p with ROI detection disabled and ``delete_bin=False`` so the
    motion-corrected movie (``data.bin``) is produced at the cropped registration
    window. Registration is repeatable given identical TIFFs, parameters, Suite2p
    version and machine type; :func:`alignment_report` checks that it was.

    Parameters
    ----------
    tiff_dir : Path
        Directory of the session's raw TIFF files (Stage 1 input).
    out_dir : Path
        Suite2p output directory (a ``suite2p/plane0`` tree is created under it).
    fps : float
        Imaging frame rate (Hz) — must match the original Stage 1 run.
    tau : float
        GCaMP decay constant (s) — must match the original Stage 1 run.
    stored_settings : dict, optional
        ``settings.npy`` of the Stage 1 run. When given, registration uses
        these settings, whatever profile the run had. Without it the settings
        of the runs of October 2026 are used (outputs older than
        ``settings.npy``).
    stored_db : dict, optional
        ``db.npy`` of the Stage 1 run; ``keep_movie_raw`` is taken from it
        (two-step registration needs it).
    bad_frames : list of (first, end), optional
        Bad-frame ranges of the Stage 1 run (``hm2p_stage1.json``); they
        change the second reference image of a two-step registration.

    Returns
    -------
    Path
        Path to the regenerated ``plane0`` directory (contains ``data.bin`` and
        ``ops.npy``).

    Raises
    ------
    RuntimeError
        If ``data.bin`` is not produced.
    """
    import suite2p

    import copy

    from hm2p.extraction.run_suite2p import default_settings, write_bad_frames

    if stored_settings is None:
        settings = default_settings(fps=fps, tau=tau, profile="2026-10")
    else:
        settings = copy.deepcopy(stored_settings)
        settings["fs"], settings["tau"] = fps, tau
    # Keep the registered binary, and skip ROI detection / extraction:
    # we reuse the existing stat.npy so ROIs stay identical.
    settings.setdefault("io", {})["delete_bin"] = False
    settings["run"] = settings.get("run", {})
    settings["run"]["do_detection"] = False  # Suite2p 1.x
    settings["run"]["roidetect"] = False  # name before 1.0; not read by 1.x
    settings["run"]["do_registration"] = True
    # no ROI is classified here: do not depend on a classifier file of the Stage 1 machine
    settings.setdefault("classification", {}).update(
        classifier_path=None, use_builtin_classifier=True
    )

    db = {
        "data_path": [str(tiff_dir)],
        "save_path0": str(out_dir),
        "nplanes": 1,
        "keep_movie_raw": bool((stored_db or {}).get("keep_movie_raw", False)),
    }
    if bad_frames:
        write_bad_frames(tiff_dir, bad_frames)
    log.info("Re-running Suite2p registration (roidetect=False, keep data.bin)...")
    suite2p.run_s2p(db=db, settings=settings)

    plane0 = out_dir / "suite2p" / "plane0"
    if not (plane0 / "data.bin").exists():
        raise RuntimeError(f"registration did not produce data.bin in {plane0}")
    return plane0


def load_registered_movie_for_session(reg_plane0: Path) -> np.ndarray:
    """Load the regenerated registered movie at full frame dimensions.

    Suite2p's ``data.bin`` stores the registered movie at the FULL frame size
    (``Ly`` x ``Lx``), not the cropped ``yrange``/``xrange`` window — that window
    only marks the region with valid pixels across all frames. The byte count of
    ``data.bin`` equals ``nframes * Ly * Lx * 2`` (int16). The stat-derived ROI
    masks are also in full-frame coordinates, so movie and masks share the
    full-frame grid directly with no cropping.

    Parameters
    ----------
    reg_plane0 : Path
        plane0 directory produced by :func:`regenerate_registered_binary`.

    Returns
    -------
    movie : np.ndarray
        ``(n_frames, Ly, Lx)`` int16 memmap of the registered movie.
    """
    from hm2p.calcium.neuropil import load_registered_movie

    ops = np.load(reg_plane0 / "ops.npy", allow_pickle=True).item()
    ly, lx = int(ops["Ly"]), int(ops["Lx"])
    n_frames = int(ops.get("nframes", 0)) or None
    return load_registered_movie(
        reg_plane0 / "data.bin", crop_ly=ly, crop_lx=lx, n_frames=n_frames
    )


def build_masks_for_session(existing_plane0: Path) -> list[np.ndarray]:
    """Build full-frame FISSA masks from the EXISTING stat.npy.

    ROI masks come from the existing Stage 1 ``stat.npy`` (ROIs unchanged) in
    full-frame (``Ly`` x ``Lx``) coordinates — the same grid as ``data.bin``
    (see :func:`load_registered_movie_for_session`), so no cropping is needed.

    Parameters
    ----------
    existing_plane0 : Path
        plane0 directory with the existing ``stat.npy``/``ops.npy`` from S3.

    Returns
    -------
    list of np.ndarray
        Per-ROI full-frame boolean masks aligned to the registered movie.
    """
    from hm2p.calcium.fissa_masks import build_roi_masks_from_plane

    full_masks, _ = build_roi_masks_from_plane(existing_plane0)
    return full_masks


def compare_registration(stored_ops: dict, new_ops: dict) -> dict:
    """Largest differences between two registrations of the same recording.

    Registration with the same movie, settings, Suite2p version and machine
    type is repeatable to the last digit (checked 2026-12-17 on two sessions
    registered twice on separate instances: shifts, mean image and traces are
    identical).

    Returns
    -------
    dict
        ``max_shift_diff_px`` (over the whole-frame and the block shifts of
        every frame), ``max_mean_image_diff`` (relative to the mean of the
        stored mean image), ``same_window`` (valid region equal) and
        ``missing`` (fields absent from either run or of another shape).
    """
    missing, shift = [], 0.0
    for key in ("yoff", "xoff", "yoff1", "xoff1"):
        old, new = stored_ops.get(key), new_ops.get(key)
        if old is None or new is None or np.shape(old) != np.shape(new):
            missing.append(key)
            continue
        diff = np.abs(np.asarray(old, dtype=np.float64) - np.asarray(new, dtype=np.float64))
        shift = max(shift, float(diff.max()) if diff.size else 0.0)
    old, new = stored_ops.get("meanImg"), new_ops.get("meanImg")
    image = float("nan")
    if old is None or new is None or np.shape(old) != np.shape(new):
        missing.append("meanImg")
    else:
        old = np.asarray(old, dtype=np.float64)
        scale = abs(float(old.mean())) or 1.0
        image = float(np.abs(old - np.asarray(new, dtype=np.float64)).max()) / scale
    same = all(
        stored_ops.get(k) is not None
        and new_ops.get(k) is not None
        and list(stored_ops[k]) == list(new_ops[k])
        for k in ("yrange", "xrange")
    )
    return {
        "max_shift_diff_px": shift,
        "max_mean_image_diff": image,
        "same_window": same,
        "missing": missing,
    }


def extract_like_suite2p(movie: np.ndarray, stat: list[dict], chunk: int = 500) -> np.ndarray:
    """Suite2p's ``F`` for these ROIs from a registered movie.

    The mean over the pixels an ROI does not share with another, weighted by
    ``lam`` (``suite2p/extraction`` of version 1.1). ROIs without such pixels
    give NaN.

    Parameters
    ----------
    movie : np.ndarray
        ``(n_frames, Ly, Lx)`` registered movie (a memmap is read in chunks).
    stat : list of dict
        Suite2p ``stat.npy`` entries with ``ypix``, ``xpix``, ``lam``, ``overlap``.
    """
    from scipy.sparse import csr_matrix

    n_frames, ly, lx = movie.shape
    rows, cols, weights = [], [], []
    empty = np.zeros(len(stat), dtype=bool)
    for i, s in enumerate(stat):
        own = ~np.asarray(s["overlap"], dtype=bool)
        lam = np.asarray(s["lam"], dtype=np.float64)[own]
        if lam.size == 0 or lam.sum() <= 0:
            empty[i] = True
            continue
        pixel = np.asarray(s["ypix"])[own].astype(np.int64) * lx + np.asarray(s["xpix"])[own]
        rows.append(np.full(lam.size, i))
        cols.append(pixel)
        weights.append(lam / lam.sum())
    out = np.full((len(stat), n_frames), np.nan)
    if not rows:
        return out
    w = csr_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(stat), ly * lx),
    )
    for start in range(0, n_frames, chunk):
        block = np.asarray(movie[start : start + chunk], dtype=np.float64)
        out[:, start : start + chunk] = w @ block.reshape(block.shape[0], -1).T
    out[empty] = np.nan
    return out


def trace_error(movie: np.ndarray, stat: list[dict], stored_F: np.ndarray) -> np.ndarray:
    """Largest deviation of every ROI's re-extracted trace from the stored one.

    In units of the stored trace's standard deviation; NaN for ROIs that cannot
    be compared (no pixel of their own, or a constant stored trace).

    Raises
    ------
    ValueError
        If the ROI or frame counts differ.
    """
    if stored_F.shape[0] != len(stat):
        raise ValueError(f"stored_F has {stored_F.shape[0]} ROIs but stat has {len(stat)}")
    if movie.shape[0] != stored_F.shape[1]:
        raise ValueError(f"movie has {movie.shape[0]} frames but stored_F has {stored_F.shape[1]}")
    stored = np.asarray(stored_F, dtype=np.float64)
    diff = np.abs(extract_like_suite2p(movie, stat) - stored).max(axis=1)
    sd = stored.std(axis=1)
    out = np.full(len(stat), np.nan)
    ok = sd > 0
    out[ok] = diff[ok] / sd[ok]
    return out


def alignment_report(
    movie: np.ndarray,
    stat: list[dict],
    stored_F: np.ndarray,
    stored_ops: dict,
    new_ops: dict,
) -> dict:
    """Whether the regenerated movie is the one the ROIs were found on.

    Every ROI has to reproduce its stored trace, not only the typical one: a
    movie that differs in one corner gives wrong traces for the ROIs there and
    a good median.

    Returns
    -------
    dict
        The entries of :func:`compare_registration`, ``max_trace_error_sd``,
        ``n_rois``, ``n_evaluated``, ``ok`` and ``reasons``.
    """
    out = compare_registration(stored_ops, new_ops)
    reasons = []
    if out["missing"]:
        reasons.append(f"not comparable: {', '.join(out['missing'])}")
    if not out["same_window"]:
        reasons.append("valid region (yrange, xrange) differs")
    if out["max_shift_diff_px"] > MAX_SHIFT_DIFF_PX:
        reasons.append(f"shifts differ by up to {out['max_shift_diff_px']:.3g} px")
    if out["max_mean_image_diff"] > MAX_MEAN_IMAGE_DIFF:
        reasons.append(f"mean image differs by up to {out['max_mean_image_diff']:.3g} of its mean")
    err = trace_error(movie, stat, stored_F)
    seen = np.isfinite(err)
    worst = float(err[seen].max()) if seen.any() else float("nan")
    if not seen.any():
        reasons.append("no ROI could be compared")
    elif worst > MAX_TRACE_ERROR_SD:
        n_bad = int((err[seen] > MAX_TRACE_ERROR_SD).sum())
        reasons.append(f"{n_bad} ROI(s) do not reproduce their trace (worst {worst:.3g} SD)")
    out.update(
        max_trace_error_sd=worst,
        n_rois=len(stat),
        n_evaluated=int(seen.sum()),
        ok=not reasons,
        reasons=reasons,
    )
    return out


def run_session_fissa(  # pragma: no cover - EC2 I/O + subprocess orchestration
    sub: str,
    ses: str,
    work_dir: Path,
    fissa_python: str,
    *,
    validate_only: bool = False,
    out_prefix: str = "calcium",
) -> dict:
    """Reprocess one session's ca.h5 with FISSA neuropil subtraction.

    Orchestrates the full per-session flow on an EC2 instance: download inputs,
    regenerate the registered movie, validate ROI/movie alignment, run FISSA in
    the isolated environment, and re-run the Stage 4 pipeline with the FISSA
    corrected traces handed back via ``precomputed_F_corr``.

    Parameters
    ----------
    sub : str
        Subject label, e.g. ``sub-1117646``.
    ses : str
        Session label, e.g. ``ses-20220804T135202``.
    work_dir : Path
        Scratch directory for downloads and intermediates.
    fissa_python : str
        Path to the isolated FISSA-environment Python interpreter (scikit-learn
        < 1.2) used to run :mod:`fissa_bridge`.
    validate_only : bool
        If True, stop after the alignment check and return the report without
        running FISSA, the pipeline, or any upload. Used for the single-session
        validation gate before the full batch.
    out_prefix : str
        Prefix in the derivatives bucket under which ca.h5 is written. Another
        value than ``calcium`` is for trial runs.

    Returns
    -------
    dict
        ``{"sub", "ses", "status", "alignment": <report>}`` where ``status`` is
        one of ``"validated"`` (validate_only), ``"done"``, or ``"rejected"`` (see
        :func:`alignment_report`; no ca.h5 is written).
    """
    import subprocess

    from hm2p.calcium.run import run

    sess_dir = work_dir / sub / ses
    tiff_dir = sess_dir / "funcimg"
    existing_plane0 = sess_dir / "existing" / "suite2p" / "plane0"
    reg_out = sess_dir / "reg"
    ts_path = sess_dir / "timestamps.h5"
    for d in (tiff_dir, existing_plane0.parent, reg_out):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Download inputs needed for re-registration and the alignment gate:
    # TIFFs and the existing Suite2p output. timestamps.h5 is only needed by
    # run() (step 9), so it is fetched later — a --validate-only run never needs
    # it and must not fail if it is absent.
    _s3_sync(
        f"s3://{RAWDATA_BUCKET}/rawdata/{sub}/{ses}/funcimg/",
        tiff_dir,
        include=("*.tif", "*.tiff"),
    )
    # Sync the S3 suite2p/ prefix (whose keys are plane0/...) into the local
    # suite2p/ dir so files land at existing/suite2p/plane0/, matching
    # existing_plane0 and run()'s suite2p_dir=existing_plane0.parent.
    _s3_sync(
        f"s3://{DERIVATIVES_BUCKET}/ca_extraction/{sub}/{ses}/suite2p/",
        existing_plane0.parent,
    )

    # 2. Regenerate the registered binary, matching the original fps/tau.
    existing_ops = np.load(existing_plane0 / "ops.npy", allow_pickle=True).item()
    fps = float(existing_ops.get("fs", 9.6))
    tau = float(existing_ops.get("tau", 1.0))
    from hm2p.extraction.run_suite2p import read_stage1_record

    def _stored(name: str) -> dict | None:
        path = existing_plane0 / name
        return np.load(path, allow_pickle=True).item() if path.exists() else None

    record = read_stage1_record(existing_plane0)
    if record.get("scan_line_offsets"):
        # Stage 1 realigned the scan lines before registration: do the same
        from hm2p.extraction.scan_lines import realign_tiff

        tiffs = sorted(tiff_dir.glob("*.tif")) + sorted(tiff_dir.glob("*.tiff"))
        aligned = sess_dir / "scan_lines"
        for path in tiffs:
            realign_tiff(path, aligned / path.name)
        tiff_dir = aligned
    reg_plane0 = regenerate_registered_binary(
        tiff_dir,
        reg_out,
        fps=fps,
        tau=tau,
        stored_settings=_stored("settings.npy"),
        stored_db=_stored("db.npy"),
        bad_frames=[(int(a), int(b)) for a, b in record["bad_frame_ranges"]],
    )

    # 3-5. Build full-frame masks and load the regenerated movie (full frame).
    masks = build_masks_for_session(existing_plane0)
    movie = load_registered_movie_for_session(reg_plane0)

    # 6. The movie must be the one the ROIs were found on, for every ROI.
    reg_ops = np.load(reg_plane0 / "ops.npy", allow_pickle=True).item()
    stat = list(np.load(existing_plane0 / "stat.npy", allow_pickle=True))
    stored_F = np.load(existing_plane0 / "F.npy")
    report = alignment_report(movie, stat, stored_F, existing_ops, reg_ops)
    log.info("alignment: %s", report)
    if not report["ok"]:
        return {"sub": sub, "ses": ses, "status": "rejected", "alignment": report}
    if validate_only:
        return {"sub": sub, "ses": ses, "status": "validated", "alignment": report}

    # 7. Hand the movie + masks to FISSA in the isolated environment.
    movie_npy = sess_dir / "movie.npy"
    masks_npz = sess_dir / "masks.npz"
    fcorr_npy = sess_dir / "F_corr.npy"
    np.save(movie_npy, np.asarray(movie))
    np.savez(masks_npz, *[m.astype(bool) for m in masks])
    bridge = Path(__file__).resolve().parent / "fissa_bridge.py"
    subprocess.run(
        [fissa_python, str(bridge), "--movie", str(movie_npy),
         "--masks", str(masks_npz), "--out", str(fcorr_npy)],
        check=True,
    )
    F_corr = np.load(fcorr_npy)

    # 8. Ensure roi_class.npy exists (run() requires it, no fallback). Existing
    # Stage 1 output normally carries it; classify inline if a session predates
    # the classifier, mirroring run_stage4_calcium.py.
    # timestamps.h5 lives under movement/ (Stage 0/3 output); it gives the
    # imaging rate for the classifier and is required by run().
    _s3_cp(
        f"s3://{DERIVATIVES_BUCKET}/movement/{sub}/{ses}/timestamps.h5", ts_path
    )
    if not (existing_plane0 / "roi_class.npy").exists():
        from hm2p.extraction.roi_classify import classify_session
        from hm2p.extraction.run_suite2p import fps_from_timestamps

        log.info("roi_class.npy missing — running ROI classifier inline")
        # imaging rate from timestamps.h5, not ops["fs"] (29.97 in the EC2 run)
        classify_session(existing_plane0, fps=fps_from_timestamps(ts_path))

    # 9. Re-run Stage 4 with the FISSA-corrected traces.
    ca_h5 = sess_dir / "ca.h5"
    run(
        suite2p_dir=existing_plane0.parent,
        timestamps_h5=ts_path,
        session_id=f"{sub}/{ses}",
        output_path=ca_h5,
        neuropil_method="fissa",
        precomputed_F_corr=F_corr,
    )

    # 10. Upload the regenerated ca.h5.
    _s3_cp(ca_h5, f"s3://{DERIVATIVES_BUCKET}/{out_prefix}/{sub}/{ses}/ca.h5")
    return {"sub": sub, "ses": ses, "status": "done", "alignment": report}


def _s3_sync(  # pragma: no cover - thin aws cli wrapper
    src: str, dst: Path, include: tuple[str, ...] = ()
) -> None:
    import subprocess

    cmd = ["aws", "s3", "sync", src, str(dst)]
    if include:
        cmd += ["--exclude", "*"]
        for pat in include:
            cmd += ["--include", pat]
    subprocess.run(cmd, check=True)


def _s3_cp(src, dst) -> None:  # pragma: no cover - thin aws cli wrapper
    import subprocess

    subprocess.run(["aws", "s3", "cp", str(src), str(dst)], check=True)


def main() -> None:  # pragma: no cover - thin CLI wrapper
    parser = argparse.ArgumentParser(description="Stage 4 FISSA reprocessing")
    parser.add_argument("--session", nargs=2, metavar=("SUB", "SES"),
                        help="Process a single session: sub-XXXX ses-YYYYMMDDTHHMMSS")
    parser.add_argument("--all-fixed", action="store_true",
                        help="Process all sessions currently on fixed-0.7")
    parser.add_argument("--fissa-python", default="/opt/fissa/bin/python",
                        help="Interpreter for the isolated FISSA env (sklearn<1.2)")
    parser.add_argument("--work-dir", default="/tmp/hm2p-fissa")
    parser.add_argument("--validate-only", action="store_true",
                        help="Stop after the alignment check; write no ca.h5")
    parser.add_argument("--out-prefix", default="calcium",
                        help="prefix in the derivatives bucket for ca.h5")
    args = parser.parse_args()

    if not args.session:
        raise SystemExit(
            "Provide --session SUB SES to process one session on the instance. "
            "--all-fixed batch iteration is driven by the launcher user-data."
        )

    sub, ses = args.session
    result = run_session_fissa(
        sub, ses,
        work_dir=Path(args.work_dir),
        fissa_python=args.fissa_python,
        validate_only=args.validate_only,
        out_prefix=args.out_prefix,
    )
    import json

    print(json.dumps(result, indent=2))


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    main()
