#!/usr/bin/env python3
"""Render annotated tracking videos for quality control (stage 2b).

One H.264 video per session, at the tracking frame rate, showing on every
frame the eight keypoints the pipeline uses (filled: kept by stage 3; ring:
below the likelihood cut-off), the keypoints stage 3 keeps although they are
off the mouse (red, with a line from the body centre), the keypoints stage 3
removes as off the animal (cross), the stage 3 head position and head
direction, and a strip with the whole session. See
``hm2p.qc.tracking_video`` and ``docs/qc-reports.md``.

All inputs are read from a local mirror of the derivatives bucket; nothing is
downloaded and nothing is uploaded:

    pose/<sub>/<ses>/*snapshot_best-*.h5        champion pose file
    pose/<sub>/<ses>/*_meta.pickle              size of the video DLC ran on
    kinematics/<sub>/<ses>/kinematics.h5        stage 3 outputs, light, bad_behav
    pose/<sub>/<ses>/labelled_pipeline_30fps.mp4   background video (default)

The default background is the 416 x 304 labelled video, upscaled. Pass
``--video`` with the video DLC ran on (one session) for a sharp background.

``--kinematics`` reads the stage 3 outputs of a single session from another
file, e.g. a trial run that has not been uploaded.

Usage:
    python scripts/render_tracking_qc_videos.py --session 20220804_11_21_59_1117646
    python scripts/render_tracking_qc_videos.py --all --skip-existing
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from hm2p.qc import tracking_video as tv  # noqa: E402

log = logging.getLogger(__name__)

OUT_W, OUT_H, HUD_H = 832, 608, 96
BACKGROUND = "labelled_pipeline_30fps.mp4"
DEFAULT_MIRROR = REPO / "data" / "s3" / "hm2p-derivatives"
DEFAULT_OUT = REPO / "results" / "qc" / "videos"


def session_dirs(exp_id: str) -> tuple[str, str]:
    """``("sub-<animal>", "ses-<date>T<time>")`` of an experiment id."""
    date, hh, mm, ss, animal = exp_id.split("_")
    return f"sub-{animal}", f"ses-{date}T{hh}{mm}{ss}"


def video_path(out_dir: Path, exp_id: str) -> Path:
    """Where the video of one session is written."""
    return out_dir / f"tracking-{exp_id}.mp4"


def load_session(mirror: Path, exp_id: str, kinematics: Path | None = None) -> dict[str, Any]:
    """Everything the renderer needs for one session, from the local mirror.

    *kinematics* replaces the ``kinematics.h5`` of the mirror. When the file
    records a limit of the stage 3 off-animal filter (attribute
    ``max_dist_from_centre_mm``), the keypoints that filter removes are marked
    ``STATE_REMOVED``.
    """
    import h5py

    import hm2p.qc.tracking as qtrk
    from hm2p.kinematics.compute import load_pose_dataset

    sub, ses = session_dirs(exp_id)
    pdir = mirror / "pose" / sub / ses
    h5 = sorted(pdir.glob("*snapshot_best-*.h5"))[-1]
    ds = load_pose_dataset(h5, "dlc")
    # stage 3 rotates about the mean of all keypoint positions
    centre_px = (
        float(np.nanmean(ds["position"].sel(space="x").values)),
        float(np.nanmean(ds["position"].sel(space="y").values)),
    )
    kp = qtrk.normalise_names(qtrk.keypoints_from_dataset(ds))
    parts = [b for b in qtrk.BODYPARTS if b in kp]
    with open(next(pdir.glob("*_meta.pickle")), "rb") as fh:
        src_w, src_h = pickle.load(fh)["data"]["frame_dimensions"]  # noqa: S301 - local DLC file
    kin_path = kinematics or mirror / "kinematics" / sub / ses / "kinematics.h5"
    with h5py.File(kin_path, "r") as k:
        scale = float(k.attrs["scale_mm_per_px"])
        orient = float(k.attrs.get("orientation_deg", 0.0) or 0.0)
        cutoff = float(k.attrs.get("confidence_threshold", qtrk.POSE_CUTOFF))
        max_dist_mm = filter_limit_mm(k.attrs.get("max_dist_from_centre_mm"))
        kin = {
            name: k[name][:]
            for name in ("light_on", "bad_behav", "x_head_mm", "y_head_mm", "hd_deg")
        }
        # reasons of the stage 3 plausibility rules (absent in older files)
        n_kin = kin["hd_deg"].shape[0]
        reasons = {
            name: k[name][:] if name in k else np.zeros(n_kin, dtype=np.uint8)
            for name in ("hd_reason", "head_reason", "body_reason")
        }
    masks, _ = qtrk.confident_off_animal(kp, parts, cutoff, qtrk.off_animal_threshold_px(scale))
    removed = (
        tv.stage3_removed_masks(ds, parts, cutoff, max_dist_mm / scale)
        if max_dist_mm is not None
        else None
    )
    del ds
    return {
        "exp_id": exp_id,
        "kp": kp,
        "parts": parts,
        "states": tv.keypoint_states(kp, parts, masks, cutoff, removed),
        "max_dist_mm": max_dist_mm,
        "src_size": (int(src_w), int(src_h)),
        "scale": scale,
        "orient": orient,
        "centre_px": centre_px,
        "light": kin["light_on"].astype(bool),
        "bad": kin["bad_behav"].astype(bool),
        "x_head_mm": kin["x_head_mm"],
        "y_head_mm": kin["y_head_mm"],
        "hd_deg": kin["hd_deg"],
        "reasons": reasons,
        "background": pdir / BACKGROUND,
    }


def filter_limit_mm(value: Any) -> float | None:
    """Limit of the stage 3 off-animal filter from the ``kinematics.h5`` attribute.

    None when the attribute is absent (file written before the filter
    existed) or ``"none"`` (filter switched off).
    """
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode()
    try:
        limit = float(value)
    except (TypeError, ValueError):
        return None
    return limit if np.isfinite(limit) and limit > 0 else None


def draw_overlay(
    img: np.ndarray,
    pts: dict[str, tuple[int, int]],
    states: dict[str, int],
    head: tuple[int, int] | None = None,
    hd_vec: tuple[float, float] | None = None,
) -> None:
    """Draw the keypoints of one frame, and the stage 3 head position and direction, on *img*.

    *pts* are output-pixel positions; *states* the ``STATE_*`` code of each keypoint.
    """
    import cv2

    h, w = img.shape[:2]
    for a, b in tv.SKELETON:
        if (
            states.get(a) == tv.STATE_KEPT
            and states.get(b) == tv.STATE_KEPT
            and a in pts
            and b in pts
        ):
            cv2.line(img, pts[a], pts[b], (255, 255, 255), 1, cv2.LINE_AA)
    off = [b for b in pts if states.get(b) == tv.STATE_OFF]
    # lines first, so that the discs stay visible on top of them
    if "mouse_center" in pts:
        for b in off:
            cv2.line(img, pts["mouse_center"], pts[b], tv.OFF_BGR, 2, cv2.LINE_AA)
    for b, (x, y) in pts.items():
        s = states.get(b, tv.STATE_MISSING)
        colour = tv.KEYPOINT_BGR.get(b, (255, 255, 255))
        if s == tv.STATE_OFF:
            cv2.circle(img, (x, y), 9, tv.OFF_BGR, -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 9, (255, 255, 255), 1, cv2.LINE_AA)
            label = tv.SHORT_NAME.get(b, b)
            org = (min(x + 12, w - 90), max(y - 8, 14))
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, tv.OFF_BGR, 2, cv2.LINE_AA)
        elif s == tv.STATE_KEPT:
            cv2.circle(img, (x, y), 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 4, colour, -1, cv2.LINE_AA)
        elif s == tv.STATE_DROPPED:
            cv2.circle(img, (x, y), 5, colour, 1, cv2.LINE_AA)
        elif s == tv.STATE_REMOVED:
            cv2.line(img, (x - 6, y - 6), (x + 6, y + 6), tv.REMOVED_BGR, 2, cv2.LINE_AA)
            cv2.line(img, (x - 6, y + 6), (x + 6, y - 6), tv.REMOVED_BGR, 2, cv2.LINE_AA)
    if head is not None:
        cv2.circle(img, head, 11, (255, 255, 255), 2, cv2.LINE_AA)
        if hd_vec is not None:
            tip = (int(round(head[0] + 34 * hd_vec[0])), int(round(head[1] + 34 * hd_vec[1])))
            cv2.arrowedLine(img, head, tip, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.3)
    if off:
        cv2.rectangle(img, (1, 1), (w - 2, h - 2), tv.OFF_BGR, 3)


def draw_hud(
    img: np.ndarray,
    y0: int,
    strip: np.ndarray,
    column: int,
    status: str,
    banner: str | None,
    parts: list[str],
    banner_bgr: tuple[int, int, int] = tv.OFF_BGR,
) -> None:
    """Draw the strip, the cursor, the status line, the banner and the colour key below *y0*."""
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    img[y0 + 2 : y0 + 2 + strip.shape[0]] = strip
    cv2.line(img, (column, y0), (column, y0 + strip.shape[0] + 3), (255, 255, 255), 1)
    cv2.putText(img, status, (8, y0 + 46), font, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    if banner:
        cv2.putText(img, banner, (8, y0 + 66), font, 0.5, banner_bgr, 2, cv2.LINE_AA)
    x = 8
    for b in parts:
        name = tv.SHORT_NAME.get(b, b)
        cv2.circle(
            img, (x + 5, y0 + 84), 4, tv.KEYPOINT_BGR.get(b, (255, 255, 255)), -1, cv2.LINE_AA
        )
        cv2.putText(img, name, (x + 13, y0 + 88), font, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        x += 22 + 8 * len(name)
    cv2.putText(img, "filled=kept ring=dropped x=removed", (x + 6, y0 + 88),
                font, 0.38, (150, 150, 150), 1, cv2.LINE_AA)  # fmt: skip


def render(
    session: dict[str, Any], out: Path, video: Path | None = None, max_frames: int | None = None
) -> dict[str, Any]:  # pragma: no cover - video I/O
    """Render one session to *out*; returns frame, off-mouse and removed counts."""
    import cv2

    import hm2p.qc.frames as qfr

    parts, states, kp = session["parts"], session["states"], session["kp"]
    cap = cv2.VideoCapture(str(video or session["background"]))
    if not cap.isOpened():
        raise FileNotFoundError(str(video or session["background"]))
    n_pose = len(kp[parts[0]]["x"])
    n = min(n_pose, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max_frames or n_pose)
    fps = 30.0
    sx, sy = OUT_W / session["src_size"][0], OUT_H / session["src_size"][1]
    any_off = np.zeros(n, dtype=bool)
    any_removed = np.zeros(n, dtype=bool)
    for b in parts:
        any_off |= states[b][:n] == tv.STATE_OFF
        any_removed |= states[b][:n] == tv.STATE_REMOVED
    reasons = session.get("reasons") or {}
    zero = np.zeros(n_pose, dtype=np.uint8)
    hd_r, head_r, body_r = (
        reasons.get(name, zero) for name in ("hd_reason", "head_reason", "body_reason")
    )
    strip = tv.timeline_strip(
        any_off,
        session["light"][:n],
        session["bad"][:n],
        OUT_W,
        removed=any_removed,
        not_reported=hd_r[:n] != 0,
    )
    cols = tv.frame_column(n, OUT_W)
    px = {b: (np.asarray(kp[b]["x"]) * sx, np.asarray(kp[b]["y"]) * sy) for b in parts}
    hx, hy = qfr.mm_to_video_px(
        session["x_head_mm"],
        session["y_head_mm"],
        session["scale"],
        session["orient"],
        session["centre_px"],
    )
    vx, vy = qfr.hd_to_video_vector(session["hd_deg"], session["orient"])
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.mp4")
    ff = subprocess.Popen(  # noqa: S603 - fixed ffmpeg command
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-nostats",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{OUT_W}x{OUT_H + HUD_H}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(partial),
        ],  # fmt: skip
        stdin=subprocess.PIPE,
    )
    assert ff.stdin is not None
    done = 0
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        img = np.zeros((OUT_H + HUD_H, OUT_W, 3), dtype=np.uint8)
        img[:OUT_H] = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
        st = {b: int(states[b][i]) for b in parts}
        pts = {
            b: (int(round(px[b][0][i])), int(round(px[b][1][i])))
            for b in parts
            if st[b] != tv.STATE_MISSING
        }
        head = hd = None
        if np.isfinite(hx[i]) and np.isfinite(hy[i]):
            head = (int(round(hx[i] * sx)), int(round(hy[i] * sy)))
            if np.isfinite(vx[i]) and np.isfinite(vy[i]):
                hd = (float(vx[i]), float(vy[i]))
        draw_overlay(img[:OUT_H], pts, st, head, hd)
        status = tv.hud_text(
            session["exp_id"], i, fps, bool(session["light"][i]), bool(session["bad"][i])
        )
        banner, banner_bgr = tv.off_banner(st), tv.OFF_BGR
        if banner is None:
            banner, banner_bgr = tv.removed_banner(st), tv.REMOVED_BGR
        if banner is None:
            banner = tv.not_reported_banner(int(hd_r[i]), int(head_r[i]), int(body_r[i]))
            banner_bgr = tv.NOT_REPORTED_BGR
        draw_hud(img, OUT_H, strip, int(cols[i]), status, banner, parts, banner_bgr)
        ff.stdin.write(img.tobytes())
        done += 1
    ff.stdin.close()
    rc = ff.wait()
    cap.release()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")
    os.replace(partial, out)
    return {
        "frames": done,
        "off_frames": int(any_off[:done].sum()),
        "removed_frames": int(any_removed[:done].sum()),
        "hd_not_reported_frames": int((hd_r[:done] != 0).sum()),
    }


def all_sessions() -> list[str]:
    """Experiment ids in ``metadata/experiments.csv`` (every session, whatever its flags)."""
    with open(REPO / "metadata" / "experiments.csv", newline="") as fh:
        return [r["exp_id"] for r in csv.DictReader(fh)]


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - file and video I/O
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--session", nargs="+", help="exp_id values")
    g.add_argument("--all", action="store_true", help="every session in metadata/experiments.csv")
    ap.add_argument(
        "--mirror",
        type=Path,
        default=Path(os.environ.get("HM2P_DERIVATIVES_MIRROR", DEFAULT_MIRROR)),
        help="local mirror of the derivatives bucket",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--video", type=Path, help="background video for a single --session")
    ap.add_argument(
        "--kinematics", type=Path, help="kinematics.h5 to use for a single --session (trial runs)"
    )
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ids = all_sessions() if a.all else a.session
    if (a.video or a.kinematics) and len(ids) != 1:
        ap.error("--video and --kinematics need exactly one --session")
    failed = 0
    for exp_id in ids:
        out = video_path(a.out_dir, exp_id)
        if a.skip_existing and out.exists():
            log.info("%s exists, skipped", out.name)
            continue
        try:
            session = load_session(a.mirror, exp_id, a.kinematics)
            res = render(session, out, a.video, a.max_frames)
            log.info("%s: %d frames, %d with a kept keypoint off the mouse, "
                     "%d with a keypoint removed by stage 3, %.0f MB",
                     out.name, res["frames"], res["off_frames"], res["removed_frames"],
                     out.stat().st_size / 1e6)  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - one session must not stop the batch
            failed += 1
            log.error("%s failed: %s", exp_id, exc)
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
