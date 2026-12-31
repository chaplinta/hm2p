#!/usr/bin/env python3
"""Fill a local folder with the stage outputs that the reports are built from.

The QC collection (``make_qc_reports.py --local-root``), the annotated tracking
videos (``render_tracking_qc_videos.py --mirror``) and the main findings scripts
(``HM2P_STAGE_ROOT``, see ``scripts/main_findings/stage_paths.py``) read the stage
outputs from a folder that has the same keys as ``s3://hm2p-derivatives``. This
script makes that folder.

S3 is only read (``list_objects_v2``, ``get_object``, ``download_file``). Nothing
is written to S3 and nothing is deleted there.

Fetched for each recording of ``metadata/experiments.csv`` (group name first):

    movement       movement/<sub>/<ses>/timestamps.h5
    pose           pose/<sub>/<ses>/: the pose file of the model named in
                   dlc-champion.json, its ``_meta.pickle``, and ``dlc_meta.json``
    kinematics     kinematics/<sub>/<ses>/ (kinematics.h5, syllables.npz and its
                   provenance file)
    calcium        calcium/<sub>/<ses>/
    sync           sync/<sub>/<ses>/
    analysis       analysis/<sub>/<ses>/
    ca_extraction  ca_extraction/<sub>/<ses>/suite2p/plane0/

and once:

    champion       dlc-champion.json, dlc-champion-history/, and the test errors
                   of the training run it names (``_per_bodypart_eval.json``);
                   always fetched with ``pose``
    kinematics     kinematics/kpms_summary.json, kinematics/kpms_status.json and
                   the text files of kinematics/kpms_model/ (not ``results.h5``)

With ``--videos`` the cropped overhead videos of ``s3://hm2p-rawdata`` go to
``--raw-root`` with their keys (about 3 GB; that bucket charges for retrieval).

After the downloads two folders of links are made in the root, for the main
findings scripts:

    kin-flat/<exp_id>.kinematics.h5      -> kinematics/<sub>/<ses>/kinematics.h5
    syllables/<sub>/<ses>/syllables.npz  -> kinematics/<sub>/<ses>/syllables.npz

A local file is kept when it has the size of the object and is not older than
it. When the object is newer, the MD5 of the local file is compared with the
ETag of the object. A local file that differs is reported and left as it is;
with ``--replace`` it is moved to ``<root>/_replaced/<time>/`` and the object is
fetched. No local file is deleted or overwritten.

The exit code is 1 when a download failed, when a local file differs and was
left, or when a recording has no object for a group.

Usage:
    python scripts/fetch_stage_outputs.py --root DIR --dry-run
    python scripts/fetch_stage_outputs.py --root DIR
    python scripts/fetch_stage_outputs.py --root DIR --groups kinematics pose \
        --sessions 20220804_13_52_02_1117646
    python scripts/fetch_stage_outputs.py --root DIR --groups champion --videos
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from hm2p.pose.select import ChampionMismatchError, select_champion_h5  # noqa: E402
from hm2p.session import parse_session_id, session_id_to_neuroblueprint  # noqa: E402

BUCKET = "hm2p-derivatives"
RAW_BUCKET = "hm2p-rawdata"
EXPERIMENTS = REPO / "metadata" / "experiments.csv"
DEFAULT_RAW_ROOT = REPO / "data" / "s3" / "hm2p-rawdata"
CROPPED_SUFFIX = "overhead.camera-cropped.mp4"
SESSION_GROUPS = ("movement", "pose", "kinematics", "calcium", "sync", "analysis", "ca_extraction")
GROUPS = ("champion", *SESSION_GROUPS)
MANIFEST_KEY = "dlc-champion.json"
HISTORY_PREFIX = "dlc-champion-history/"
EVAL_FILE = "_per_bodypart_eval.json"
KPMS_KEYS = ("kinematics/kpms_summary.json", "kinematics/kpms_status.json")
KPMS_MODEL_PREFIX = "kinematics/kpms_model/"
KPMS_TEXT = (".json", ".yml", ".yaml")
REPLACED_DIR = "_replaced"


@dataclass(frozen=True)
class Obj:
    """One object of a bucket, as listed."""

    bucket: str
    key: str
    size: int
    etag: str
    modified: float  # seconds since the epoch


@dataclass(frozen=True)
class Fetch:
    """An object and the local folder that takes its key."""

    obj: Obj
    base: Path

    @property
    def dest(self) -> Path:
        return self.base / self.obj.key


# ---------------------------------------------------------------------------
# Recordings
# ---------------------------------------------------------------------------


def session_rel(exp_id: str) -> str:
    """``sub-<animal>/ses-<date>T<time>`` of a session id."""
    animal = parse_session_id(exp_id)["animal_id"]
    return f"sub-{animal}/{session_id_to_neuroblueprint(exp_id)}"


def read_sessions(sheet: Path = EXPERIMENTS, only: list[str] | None = None) -> list[str]:
    """Session ids of the sheet, or those of *only* (each must be in the sheet)."""
    with open(sheet, newline="") as f:
        exp_ids = [row["exp_id"] for row in csv.DictReader(f)]
    if not only:
        return exp_ids
    unknown = sorted(set(only) - set(exp_ids))
    if unknown:
        raise ValueError(f"not in {sheet.name}: {', '.join(unknown)}")
    return [e for e in exp_ids if e in set(only)]


# ---------------------------------------------------------------------------
# What is on S3 (read-only)
# ---------------------------------------------------------------------------


def list_objects(s3: Any, bucket: str, prefix: str) -> list[Obj]:
    """Objects under *prefix*, without the empty keys that stand for folders."""
    out: list[Obj] = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            if o["Key"].endswith("/"):
                continue
            out.append(
                Obj(
                    bucket=bucket,
                    key=o["Key"],
                    size=int(o["Size"]),
                    etag=str(o.get("ETag", "")).strip('"'),
                    modified=o["LastModified"].timestamp(),
                )
            )
    return out


def read_manifest(s3: Any) -> dict:
    """``dlc-champion.json`` of the derivatives bucket."""
    return json.loads(s3.get_object(Bucket=BUCKET, Key=MANIFEST_KEY)["Body"].read())


def session_prefix(group: str, rel: str) -> str:
    """Prefix that holds the objects of one group for one recording."""
    if group == "ca_extraction":
        return f"ca_extraction/{rel}/suite2p/plane0/"
    return f"{group}/{rel}/"


def pick_pose(objects: list[Obj], champion_id: str) -> list[Obj]:
    """The pose file of the model in use, with its ``_meta.pickle`` and ``dlc_meta.json``.

    Empty when no pose file of that model is listed.
    """
    by_key = {o.key: o for o in objects}
    try:
        key = select_champion_h5(sorted(by_key), champion_id)
    except ChampionMismatchError:
        return []
    folder = key.rsplit("/", 1)[0]
    wanted = (key, key.removesuffix(".h5") + "_meta.pickle", f"{folder}/dlc_meta.json")
    return [by_key[k] for k in wanted if k in by_key]


def pick_session(group: str, objects: list[Obj], champion_id: str | None) -> list[Obj]:
    """The objects of one recording that belong to *group*."""
    if group == "movement":
        return [o for o in objects if o.key.endswith("/timestamps.h5")]
    if group == "pose":
        return pick_pose(objects, champion_id) if champion_id else []
    return list(objects)


def champion_objects(s3: Any, manifest: dict) -> list[Obj]:
    """The manifest, its history, and the test errors of the training run it names."""
    out = list_objects(s3, BUCKET, MANIFEST_KEY)
    out = [o for o in out if o.key == MANIFEST_KEY]
    out += list_objects(s3, BUCKET, HISTORY_PREFIX)
    prefix = manifest.get("training_s3_prefix")
    if prefix:
        key = f"{prefix.rstrip('/')}/{EVAL_FILE}"
        out += [o for o in list_objects(s3, BUCKET, key) if o.key == key]
    return out


def kpms_objects(s3: Any) -> list[Obj]:
    """Summary, status and the text files of the keypoint-MoSeq fit (not ``results.h5``)."""
    out: list[Obj] = []
    for key in KPMS_KEYS:
        out += [o for o in list_objects(s3, BUCKET, key) if o.key == key]
    model = list_objects(s3, BUCKET, KPMS_MODEL_PREFIX)
    out += [
        o
        for o in model
        if "/" not in o.key[len(KPMS_MODEL_PREFIX) :] and o.key.endswith(KPMS_TEXT)
    ]
    return out


def video_objects(s3: Any, rel: str) -> list[Obj]:
    """The cropped overhead video of one recording in the raw-data bucket."""
    found = list_objects(s3, RAW_BUCKET, f"rawdata/{rel}/behav/")
    return [o for o in found if o.key.endswith(CROPPED_SUFFIX)]


def plan(
    s3: Any,
    root: Path,
    exp_ids: list[str],
    groups: list[str],
    raw_root: Path | None = None,
) -> tuple[list[Fetch], list[str]]:
    """Every object to have locally, and the recordings that have none for a group.

    *raw_root* set means the cropped overhead videos are wanted too. The group
    ``pose`` brings ``champion`` with it: the readers choose the pose file by
    the local ``dlc-champion.json``, so the two have to be of the same model.
    """
    fetches: list[Fetch] = []
    absent: list[str] = []
    champion_id = None
    if "champion" in groups or "pose" in groups:
        manifest = read_manifest(s3)
        champion_id = manifest.get("champion_id")
        fetches += [Fetch(o, root) for o in champion_objects(s3, manifest)]
    if "kinematics" in groups:
        fetches += [Fetch(o, root) for o in kpms_objects(s3)]
    for exp_id in exp_ids:
        rel = session_rel(exp_id)
        for group in SESSION_GROUPS:
            if group not in groups:
                continue
            listed = list_objects(s3, BUCKET, session_prefix(group, rel))
            picked = pick_session(group, listed, champion_id)
            if not picked:
                absent.append(f"{exp_id}: no {group} object on S3")
            fetches += [Fetch(o, root) for o in picked]
        if raw_root is not None:
            videos = video_objects(s3, rel)
            if not videos:
                absent.append(f"{exp_id}: no cropped overhead video on S3")
            fetches += [Fetch(o, raw_root) for o in videos]
    return fetches, absent


# ---------------------------------------------------------------------------
# Local files
# ---------------------------------------------------------------------------


def md5_of(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    """MD5 of a file as a hex string, read in chunks."""
    h = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def local_state(dest: Path, obj: Obj) -> str:
    """``missing``, ``same`` or ``differs`` for the local file of an object.

    Same size and not older than the object: ``same``. Same size but older: the
    MD5 decides when the ETag is one (an object uploaded in parts has an ETag
    with a ``-`` that is not an MD5; the file then counts as ``differs``).
    """
    if not dest.is_file():
        return "missing"
    stat = dest.stat()
    if stat.st_size != obj.size:
        return "differs"
    if stat.st_mtime >= obj.modified:
        return "same"
    if obj.etag and "-" not in obj.etag:
        return "same" if md5_of(dest) == obj.etag else "differs"
    return "differs"


def set_aside(fetch: Fetch, stamp: str) -> Path:
    """Move the local file of *fetch* to ``<base>/_replaced/<stamp>/<key>``."""
    kept = fetch.base / REPLACED_DIR / stamp / fetch.obj.key
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(fetch.dest), str(kept))
    return kept


def download(s3: Any, fetch: Fetch) -> None:
    """Download one object to a ``.part`` file and rename it when the size is right."""
    dest = fetch.dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    s3.download_file(fetch.obj.bucket, fetch.obj.key, str(part))
    got = part.stat().st_size
    if got != fetch.obj.size:
        raise OSError(f"{fetch.obj.key}: {got} bytes downloaded, {fetch.obj.size} listed")
    os.replace(part, dest)


def fetch_one(s3: Any, fetch: Fetch, replace: bool, dry_run: bool, stamp: str) -> str:
    """Bring one object to its local place, or say why not.

    Returns ``there`` (the local file is kept), ``fetched``, ``replaced``,
    ``differs`` (left as it is), ``failed``, and with *dry_run* ``would fetch``
    or ``would replace``.
    """
    state = local_state(fetch.dest, fetch.obj)
    if state == "same":
        return "there"
    if state == "differs" and not replace:
        return "differs"
    if dry_run:
        return "would replace" if state == "differs" else "would fetch"
    try:
        if state == "differs":
            set_aside(fetch, stamp)
        download(s3, fetch)
    except Exception as exc:  # one failed object must not stop the others
        print(f"FAILED {fetch.obj.key}: {exc}", file=sys.stderr)
        return "failed"
    return "replaced" if state == "differs" else "fetched"


# ---------------------------------------------------------------------------
# Links for the main findings scripts
# ---------------------------------------------------------------------------


def link_plan(root: Path, exp_ids: list[str]) -> list[tuple[Path, Path]]:
    """``(link, target)`` pairs of ``kin-flat/`` and ``syllables/`` under *root*."""
    pairs: list[tuple[Path, Path]] = []
    for exp_id in exp_ids:
        rel = session_rel(exp_id)
        folder = root / "kinematics" / rel
        pairs.append((root / "kin-flat" / f"{exp_id}.kinematics.h5", folder / "kinematics.h5"))
        pairs.append((root / "syllables" / rel / "syllables.npz", folder / "syllables.npz"))
    return pairs


def make_link(link: Path, target: Path, dry_run: bool) -> str:
    """Make a relative link to *target*, never in place of something that is there.

    Returns ``no target``, ``there`` (already a link to the target), ``kept``
    (a file, or a link to something else, is there and stays), ``would link``
    or ``linked``.
    """
    if not target.is_file():
        return "no target"
    if link.is_symlink() or link.exists():
        same = link.is_symlink() and link.resolve() == target.resolve()
        return "there" if same else "kept"
    if dry_run:
        return "would link"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(target, link.parent))
    return "linked"


LINK_NOTES = {
    "kept": "a file or another link is there and was left as it is",
    "no target": "the file to link to is missing; no link made",
}


def make_links(
    root: Path, exp_ids: list[str], dry_run: bool, pending: frozenset[Path] = frozenset()
) -> tuple[dict[str, int], list[str]]:
    """Make the links of :func:`link_plan`; counts by result, and notes on those not made.

    *pending* are the files a dry run would fetch: a link to one of them counts
    as ``would link``.
    """
    counts: dict[str, int] = {}
    notes: list[str] = []
    for link, target in link_plan(root, exp_ids):
        free = not (link.is_symlink() or link.exists())
        if dry_run and free and target in pending:
            result = "would link"
        else:
            result = make_link(link, target, dry_run)
        counts[result] = counts.get(result, 0) + 1
        if result in LINK_NOTES:
            notes.append(f"{link}: {LINK_NOTES[result]}")
    return counts, notes


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def group_of(fetch: Fetch) -> str:
    """Name under which an object is counted in the summary."""
    if fetch.obj.bucket == RAW_BUCKET:
        return "videos"
    top = fetch.obj.key.split("/", 1)[0]
    return top if top in SESSION_GROUPS else "champion"


def summarise(results: list[tuple[Fetch, str]]) -> list[str]:
    """One line per group: number of objects and megabytes, by result."""
    counts: dict[str, dict[str, list[int]]] = {}
    for fetch, result in results:
        n = counts.setdefault(group_of(fetch), {}).setdefault(result, [0, 0])
        n[0] += 1
        n[1] += fetch.obj.size
    lines = []
    for group in sorted(counts):
        parts = [f"{r} {n} ({b / 1e6:.1f} MB)" for r, (n, b) in sorted(counts[group].items())]
        lines.append(f"{group:14s} " + ", ".join(parts))
    return lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="folder that takes the keys")
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    ap.add_argument("--sessions", nargs="+", metavar="EXP_ID", help="default: every recording")
    ap.add_argument("--videos", action="store_true", help="also the cropped overhead videos")
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT, help="folder for --videos")
    ap.add_argument("--replace", action="store_true", help="set a differing local file aside")
    ap.add_argument("--dry-run", action="store_true", help="list S3 and report; write nothing")
    ap.add_argument("--verbose", "-v", action="store_true", help="one line per object")
    ap.add_argument(
        "--profile",
        default=os.environ.get("HM2P_AWS_PROFILE", "hm2p-agent"),
        help="AWS profile (default: HM2P_AWS_PROFILE, else hm2p-agent)",
    )
    return ap.parse_args(argv)


QUIET = ("there", "would fetch")  # results printed only with --verbose


def main(argv: list[str] | None = None, s3: Any = None) -> int:
    a = parse_args(argv)
    if s3 is None:
        import boto3

        s3 = boto3.Session(profile_name=a.profile).client("s3")
    exp_ids = read_sessions(EXPERIMENTS, a.sessions)
    root = a.root.resolve()
    fetches, absent = plan(s3, root, exp_ids, a.groups, a.raw_root.resolve() if a.videos else None)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    results: list[tuple[Fetch, str]] = []
    for fetch in fetches:
        result = fetch_one(s3, fetch, a.replace, a.dry_run, stamp)
        results.append((fetch, result))
        if a.verbose or result not in QUIET:
            print(f"{result:13s} {fetch.obj.size / 1e6:9.1f} MB  {fetch.dest}", flush=True)
    print(f"\n{len(exp_ids)} recordings, {len(fetches)} objects, root {root}")
    for line in summarise(results):
        print(line)
    notes = list(absent)
    if "kinematics" in a.groups:
        pending = frozenset(f.dest for f, r in results if r.startswith("would"))
        counts, link_notes = make_links(root, exp_ids, a.dry_run, pending)
        print("links          " + ", ".join(f"{r} {n}" for r, n in sorted(counts.items())))
        notes += link_notes
    for note in notes:
        print("NOTE", note)
    bad = [r for _, r in results if r in ("differs", "failed")]
    if bad:
        print(f"{len(bad)} local files differ from S3 and were left, or failed (listed above)")
    return 1 if bad or absent else 0


if __name__ == "__main__":
    sys.exit(main())
