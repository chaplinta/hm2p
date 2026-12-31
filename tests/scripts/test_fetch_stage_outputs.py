"""Tests for ``scripts/fetch_stage_outputs.py`` (S3 is a stand-in that holds bytes)."""

from __future__ import annotations

import hashlib
import io
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import fetch_stage_outputs as fso

D, RAW = fso.BUCKET, fso.RAW_BUCKET
E1, E2 = "20210101_00_00_00_1", "20210102_10_20_30_2"
R1, R2 = "sub-1/ses-20210101T000000", "sub-2/ses-20210102T102030"
CHAMPION = "dlc-20261227-hrnetw32-snap180"
POSE = "clipDLC_HrnetW32_hm2pshuffle1_snapshot_best-{n}"
OLD, NEW = 1_000_000_000.0, 4_000_000_000.0  # object times: before and after any local file


class FakeS3:
    """The three read calls the script makes, on objects held in memory.

    It has no other method: a call that writes to S3 or deletes there fails.
    """

    def __init__(self, objects: dict[tuple[str, str], bytes], modified: float = OLD) -> None:
        self.objects = dict(objects)
        self.modified = modified
        self.etags: dict[tuple[str, str], str] = {}
        self.calls: list[tuple[str, str, str]] = []

    def get_paginator(self, name: str) -> FakeS3:
        assert name == "list_objects_v2"
        return self

    def paginate(self, Bucket: str, Prefix: str) -> list[dict]:
        self.calls.append(("list", Bucket, Prefix))
        keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        contents = [
            {
                "Key": k,
                "Size": len(self.objects[Bucket, k]),
                "ETag": '"' + self.etags.get((Bucket, k), _md5(self.objects[Bucket, k])) + '"',
                "LastModified": datetime.fromtimestamp(self.modified, tz=UTC),
            }
            for k in keys
        ]
        if not contents:
            return [{}]
        half = len(contents) // 2
        return [{"Contents": contents[:half]}, {"Contents": contents[half:]}]

    def get_object(self, Bucket: str, Key: str) -> dict:
        self.calls.append(("get", Bucket, Key))
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        self.calls.append(("download", bucket, key))
        Path(filename).write_bytes(self.objects[bucket, key])


def _md5(b: bytes) -> str:
    return hashlib.md5(b, usedforsecurity=False).hexdigest()


def _obj(key: str, body: bytes = b"abc", modified: float = OLD, etag: str | None = None):
    return fso.Obj(D, key, len(body), _md5(body) if etag is None else etag, modified)


def _bucket() -> dict[tuple[str, str], bytes]:
    """Two recordings with every group, and objects that must not be fetched."""
    manifest = (
        b'{"champion_id": "' + CHAMPION.encode() + b'", '
        b'"training_s3_prefix": "dlc-retrain/runs/r1/models/"}'
    )
    objects = {
        (D, "dlc-champion.json"): manifest,
        (D, "dlc-champion.json.bak"): b"no",
        (D, "dlc-champion-history/promotions.log"): b"log",
        (D, "dlc-champion-history/dlc-old.json"): b"{}",
        (D, "dlc-retrain/runs/r1/models/_per_bodypart_eval.json"): b"{}",
        (D, "dlc-retrain/runs/r1/models/snapshot-180.pt"): b"weights",
        (D, "kinematics/kpms_summary.json"): b"{}",
        (D, "kinematics/kpms_status.json"): b"{}",
        (D, "kinematics/kpms_model/config.yml"): b"a: 1",
        (D, "kinematics/kpms_model/fit_info.json"): b"{}",
        (D, "kinematics/kpms_model/results.h5"): b"large",
        (D, "kinematics/kpms_model/checkpoints/x.json"): b"{}",
    }
    for rel in (R1, R2):
        objects |= {
            (D, f"movement/{rel}/timestamps.h5"): b"times",
            (D, f"movement/{rel}/kinematics.h5"): b"an earlier layout",
            (D, f"pose/{rel}/"): b"",
            (D, f"pose/{rel}/{POSE.format(n=180)}.h5"): b"pose-180",
            (D, f"pose/{rel}/{POSE.format(n=180)}_meta.pickle"): b"meta",
            (D, f"pose/{rel}/{POSE.format(n=100)}.h5"): b"pose-100",
            (D, f"pose/{rel}/dlc_meta.json"): b"{}",
            (D, f"pose/{rel}/labelled.mp4"): b"video",
            (D, f"kinematics/{rel}/kinematics.h5"): b"kin",
            (D, f"kinematics/{rel}/syllables.npz"): b"syl",
            (D, f"calcium/{rel}/ca.h5"): b"calcium",
            (D, f"sync/{rel}/sync.h5"): b"sync",
            (D, f"analysis/{rel}/analysis.h5"): b"analysis",
            (D, f"ca_extraction/{rel}/suite2p/plane0/stat.npy"): b"stat",
            (D, f"ca_extraction/{rel}/suite2p/run.log"): b"not plane0",
            (RAW, f"rawdata/{rel}/behav/v_overhead.camera-cropped.mp4"): b"cropped",
            (RAW, f"rawdata/{rel}/behav/v_overhead.camera.mp4"): b"full",
        }
    return objects


@pytest.fixture
def sheet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "experiments.csv"
    path.write_text(f"exp_index,exp_id,exclude\n1,{E1},0\n2,{E2},1\n")
    monkeypatch.setattr(fso, "EXPERIMENTS", path)
    return path


def _age(path: Path, seconds: float) -> None:
    os.utime(path, (seconds, seconds))


# --- recordings ---------------------------------------------------------------


def test_session_rel():
    assert fso.session_rel(E2) == R2


def test_session_rel_refuses_a_malformed_id():
    with pytest.raises(ValueError):
        fso.session_rel("20210102_1020_2")


def test_read_sessions_takes_every_row_excluded_ones_too(sheet):
    assert fso.read_sessions(sheet) == [E1, E2]


def test_read_sessions_subset_keeps_the_order_of_the_sheet(sheet):
    assert fso.read_sessions(sheet, [E2, E1]) == [E1, E2]
    assert fso.read_sessions(sheet, [E2]) == [E2]


def test_read_sessions_refuses_an_id_that_is_not_in_the_sheet(sheet):
    with pytest.raises(ValueError, match="20990101_00_00_00_9"):
        fso.read_sessions(sheet, [E1, "20990101_00_00_00_9"])


def test_the_sheet_of_the_repository_has_26_recordings():
    assert len(fso.read_sessions()) == 26


# --- what is on S3 ------------------------------------------------------------


def test_list_objects_reads_every_page_and_skips_folder_keys():
    s3 = FakeS3(_bucket(), modified=1234.0)
    got = fso.list_objects(s3, D, f"pose/{R1}/")
    assert [o.key.rsplit("/", 1)[1] for o in got] == [
        POSE.format(n=100) + ".h5",
        POSE.format(n=180) + ".h5",
        POSE.format(n=180) + "_meta.pickle",
        "dlc_meta.json",
        "labelled.mp4",
    ]
    first = got[0]
    assert (first.bucket, first.size, first.etag, first.modified) == (
        D,
        len(b"pose-100"),
        _md5(b"pose-100"),
        1234.0,
    )


def test_list_objects_of_an_empty_prefix():
    assert fso.list_objects(FakeS3({}), D, "sync/") == []


def test_read_manifest():
    assert fso.read_manifest(FakeS3(_bucket()))["champion_id"] == CHAMPION


def test_session_prefix():
    assert fso.session_prefix("sync", R1) == f"sync/{R1}/"
    assert fso.session_prefix("ca_extraction", R1) == f"ca_extraction/{R1}/suite2p/plane0/"


def test_pick_pose_takes_the_file_of_the_model_in_use_and_what_goes_with_it():
    listed = fso.list_objects(FakeS3(_bucket()), D, f"pose/{R1}/")
    names = [o.key.rsplit("/", 1)[1] for o in fso.pick_pose(listed, CHAMPION)]
    assert names == [
        POSE.format(n=180) + ".h5",
        POSE.format(n=180) + "_meta.pickle",
        "dlc_meta.json",
    ]


def test_pick_pose_without_the_optional_files():
    only = [_obj(f"pose/{R1}/{POSE.format(n=180)}.h5")]
    assert fso.pick_pose(only, CHAMPION) == only


def test_pick_pose_is_empty_when_no_file_is_of_the_model_in_use():
    listed = [_obj(f"pose/{R1}/{POSE.format(n=100)}.h5")]
    assert fso.pick_pose(listed, CHAMPION) == []
    assert fso.pick_pose([], CHAMPION) == []


def test_pick_session_by_group():
    s3 = FakeS3(_bucket())
    movement = fso.list_objects(s3, D, f"movement/{R1}/")
    assert [o.key for o in fso.pick_session("movement", movement, CHAMPION)] == [
        f"movement/{R1}/timestamps.h5"
    ]
    kin = fso.list_objects(s3, D, f"kinematics/{R1}/")
    assert fso.pick_session("kinematics", kin, CHAMPION) == kin
    pose = fso.list_objects(s3, D, f"pose/{R1}/")
    assert len(fso.pick_session("pose", pose, CHAMPION)) == 3
    assert fso.pick_session("pose", pose, None) == []


def test_champion_objects_are_the_manifest_its_history_and_the_test_errors():
    s3 = FakeS3(_bucket())
    keys = [o.key for o in fso.champion_objects(s3, fso.read_manifest(s3))]
    assert keys == [
        "dlc-champion.json",
        "dlc-champion-history/dlc-old.json",
        "dlc-champion-history/promotions.log",
        "dlc-retrain/runs/r1/models/_per_bodypart_eval.json",
    ]


def test_champion_objects_without_a_training_run():
    keys = [o.key for o in fso.champion_objects(FakeS3(_bucket()), {"champion_id": CHAMPION})]
    assert "dlc-retrain/runs/r1/models/_per_bodypart_eval.json" not in keys
    assert keys[0] == "dlc-champion.json"


def test_kpms_objects_are_the_text_files_of_the_fit():
    assert [o.key for o in fso.kpms_objects(FakeS3(_bucket()))] == [
        "kinematics/kpms_summary.json",
        "kinematics/kpms_status.json",
        "kinematics/kpms_model/config.yml",
        "kinematics/kpms_model/fit_info.json",
    ]


def test_video_objects_takes_the_cropped_overhead_video_only():
    got = fso.video_objects(FakeS3(_bucket()), R1)
    assert [(o.bucket, o.key) for o in got] == [
        (RAW, f"rawdata/{R1}/behav/v_overhead.camera-cropped.mp4")
    ]


def test_plan_of_every_group(tmp_path):
    root, raw = tmp_path / "root", tmp_path / "raw"
    fetches, absent = fso.plan(FakeS3(_bucket()), root, [E1, E2], list(fso.GROUPS), raw)
    assert absent == []
    keys = {f.obj.key for f in fetches}
    for rel in (R1, R2):
        assert {
            f"movement/{rel}/timestamps.h5",
            f"pose/{rel}/{POSE.format(n=180)}.h5",
            f"kinematics/{rel}/kinematics.h5",
            f"kinematics/{rel}/syllables.npz",
            f"calcium/{rel}/ca.h5",
            f"sync/{rel}/sync.h5",
            f"analysis/{rel}/analysis.h5",
            f"ca_extraction/{rel}/suite2p/plane0/stat.npy",
            f"rawdata/{rel}/behav/v_overhead.camera-cropped.mp4",
        } <= keys
    assert {"dlc-champion.json", "kinematics/kpms_summary.json"} <= keys
    left_out = {
        f"movement/{R1}/kinematics.h5",
        f"pose/{R1}/{POSE.format(n=100)}.h5",
        f"pose/{R1}/labelled.mp4",
        f"ca_extraction/{R1}/suite2p/run.log",
        f"rawdata/{R1}/behav/v_overhead.camera.mp4",
        "kinematics/kpms_model/results.h5",
        "dlc-retrain/runs/r1/models/snapshot-180.pt",
        "dlc-champion.json.bak",
    }
    assert not left_out & keys
    assert len(keys) == len(fetches)
    video = next(f for f in fetches if f.obj.bucket == RAW)
    assert video.dest == raw / video.obj.key
    assert all(f.base == root for f in fetches if f.obj.bucket == D)


def test_plan_of_some_groups_and_recordings(tmp_path):
    fetches, absent = fso.plan(FakeS3(_bucket()), tmp_path, [E2], ["sync", "analysis"])
    assert [f.obj.key for f in fetches] == [f"sync/{R2}/sync.h5", f"analysis/{R2}/analysis.h5"]
    assert absent == []


def test_plan_with_pose_also_takes_the_manifest(tmp_path):
    fetches, _ = fso.plan(FakeS3(_bucket()), tmp_path, [E1], ["pose"])
    keys = [f.obj.key for f in fetches]
    assert "dlc-champion.json" in keys
    assert f"pose/{R1}/{POSE.format(n=180)}.h5" in keys


def test_plan_names_the_recordings_that_have_nothing_for_a_group(tmp_path):
    objects = _bucket()
    del objects[D, f"sync/{R2}/sync.h5"]
    del objects[D, f"pose/{R1}/{POSE.format(n=180)}.h5"]
    del objects[RAW, f"rawdata/{R1}/behav/v_overhead.camera-cropped.mp4"]
    _, absent = fso.plan(FakeS3(objects), tmp_path, [E1, E2], ["pose", "sync"], tmp_path)
    assert absent == [
        f"{E1}: no pose object on S3",
        f"{E1}: no cropped overhead video on S3",
        f"{E2}: no sync object on S3",
    ]


# --- local files --------------------------------------------------------------


def test_md5_of_reads_in_chunks(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"0123456789")
    assert fso.md5_of(path, chunk=3) == _md5(b"0123456789")


def test_local_state_missing(tmp_path):
    assert fso.local_state(tmp_path / "f", _obj("f")) == "missing"
    assert fso.local_state(tmp_path, _obj("f")) == "missing"  # a folder is not the file


def test_local_state_another_size_differs(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"abcd")
    assert fso.local_state(path, _obj("f", b"abc")) == "differs"


def test_local_state_same_size_and_not_older_is_kept_without_reading_it(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"xyz")  # other content than the object, same size
    assert fso.local_state(path, _obj("f", b"abc", modified=OLD)) == "same"


def test_local_state_same_size_but_older_is_decided_by_the_md5(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    _age(path, OLD)
    assert fso.local_state(path, _obj("f", b"abc", modified=NEW)) == "same"
    assert fso.local_state(path, _obj("f", b"xyz", modified=NEW)) == "differs"


def test_local_state_older_than_an_object_uploaded_in_parts_differs(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    _age(path, OLD)
    assert fso.local_state(path, _obj("f", b"abc", modified=NEW, etag="0f-2")) == "differs"
    assert fso.local_state(path, _obj("f", b"abc", modified=NEW, etag="")) == "differs"


def test_set_aside_moves_the_file_out_of_the_keys(tmp_path):
    fetch = fso.Fetch(_obj("sync/a/sync.h5"), tmp_path)
    fetch.dest.parent.mkdir(parents=True)
    fetch.dest.write_bytes(b"earlier")
    kept = fso.set_aside(fetch, "20270101T000000Z")
    assert kept == tmp_path / "_replaced" / "20270101T000000Z" / "sync/a/sync.h5"
    assert kept.read_bytes() == b"earlier"
    assert not fetch.dest.exists()


def test_download_writes_the_file_and_leaves_no_part_file(tmp_path):
    s3 = FakeS3({(D, "sync/a/sync.h5"): b"sync"})
    fetch = fso.Fetch(_obj("sync/a/sync.h5", b"sync"), tmp_path)
    fso.download(s3, fetch)
    assert fetch.dest.read_bytes() == b"sync"
    assert [p.name for p in fetch.dest.parent.iterdir()] == ["sync.h5"]


def test_download_refuses_a_file_of_another_size_than_listed(tmp_path):
    s3 = FakeS3({(D, "sync/a/sync.h5"): b"cut"})
    fetch = fso.Fetch(_obj("sync/a/sync.h5", b"complete"), tmp_path)
    with pytest.raises(OSError, match="3 bytes downloaded, 8 listed"):
        fso.download(s3, fetch)
    assert not fetch.dest.exists()


def _fetch(tmp_path: Path, body: bytes = b"new", modified: float = OLD):
    s3 = FakeS3({(D, "sync/a/sync.h5"): body}, modified)
    return s3, fso.Fetch(_obj("sync/a/sync.h5", body, modified), tmp_path)


def test_fetch_one_downloads_a_missing_file(tmp_path):
    s3, fetch = _fetch(tmp_path)
    assert fso.fetch_one(s3, fetch, False, False, "t") == "fetched"
    assert fetch.dest.read_bytes() == b"new"


def test_fetch_one_keeps_a_file_that_is_there(tmp_path):
    s3, fetch = _fetch(tmp_path)
    fetch.dest.parent.mkdir(parents=True)
    fetch.dest.write_bytes(b"new")
    assert fso.fetch_one(s3, fetch, False, False, "t") == "there"
    assert s3.calls == []


def test_fetch_one_leaves_a_file_that_differs(tmp_path):
    s3, fetch = _fetch(tmp_path)
    fetch.dest.parent.mkdir(parents=True)
    fetch.dest.write_bytes(b"earlier")
    assert fso.fetch_one(s3, fetch, False, False, "t") == "differs"
    assert fetch.dest.read_bytes() == b"earlier"
    assert s3.calls == []


def test_fetch_one_with_replace_keeps_the_earlier_file_aside(tmp_path):
    s3, fetch = _fetch(tmp_path)
    fetch.dest.parent.mkdir(parents=True)
    fetch.dest.write_bytes(b"earlier")
    assert fso.fetch_one(s3, fetch, True, False, "t") == "replaced"
    assert fetch.dest.read_bytes() == b"new"
    assert (tmp_path / "_replaced" / "t" / "sync/a/sync.h5").read_bytes() == b"earlier"


def test_fetch_one_dry_run_writes_nothing(tmp_path):
    s3, fetch = _fetch(tmp_path)
    assert fso.fetch_one(s3, fetch, False, True, "t") == "would fetch"
    assert list(tmp_path.iterdir()) == []
    fetch.dest.parent.mkdir(parents=True)
    fetch.dest.write_bytes(b"earlier")
    assert fso.fetch_one(s3, fetch, True, True, "t") == "would replace"
    assert fetch.dest.read_bytes() == b"earlier"
    assert not (tmp_path / "_replaced").exists()
    assert s3.calls == []


def test_fetch_one_reports_a_failed_download(tmp_path, capsys):
    s3 = FakeS3({})  # the object has gone since it was listed
    fetch = fso.Fetch(_obj("sync/a/sync.h5"), tmp_path)
    assert fso.fetch_one(s3, fetch, False, False, "t") == "failed"
    assert "FAILED sync/a/sync.h5" in capsys.readouterr().err
    assert not fetch.dest.exists()


# --- links --------------------------------------------------------------------


def test_link_plan(tmp_path):
    assert fso.link_plan(tmp_path, [E2]) == [
        (
            tmp_path / "kin-flat" / f"{E2}.kinematics.h5",
            tmp_path / "kinematics" / R2 / "kinematics.h5",
        ),
        (
            tmp_path / "syllables" / R2 / "syllables.npz",
            tmp_path / "kinematics" / R2 / "syllables.npz",
        ),
    ]


@pytest.fixture
def target(tmp_path: Path) -> Path:
    path = tmp_path / "kinematics" / R1 / "kinematics.h5"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"kin")
    return path


def test_make_link_is_relative_and_reads_the_target(tmp_path, target):
    link = tmp_path / "kin-flat" / f"{E1}.kinematics.h5"
    assert fso.make_link(link, target, dry_run=False) == "linked"
    assert link.read_bytes() == b"kin"
    assert os.readlink(link) == f"../kinematics/{R1}/kinematics.h5"
    assert fso.make_link(link, target, dry_run=False) == "there"


def test_make_link_accepts_an_absolute_link_to_the_same_file(tmp_path, target):
    link = tmp_path / "kin-flat" / "a.h5"
    link.parent.mkdir()
    link.symlink_to(target)
    assert fso.make_link(link, target, dry_run=False) == "there"


def test_make_link_never_replaces_a_file_or_another_link(tmp_path, target):
    other = tmp_path / "other.h5"
    other.write_bytes(b"other")
    real = tmp_path / "syllables" / "a.npz"
    real.parent.mkdir()
    real.write_bytes(b"a file")
    assert fso.make_link(real, target, dry_run=False) == "kept"
    assert real.read_bytes() == b"a file" and not real.is_symlink()
    elsewhere = tmp_path / "kin-flat" / "a.h5"
    elsewhere.parent.mkdir()
    elsewhere.symlink_to(other)
    assert fso.make_link(elsewhere, target, dry_run=False) == "kept"
    assert elsewhere.read_bytes() == b"other"
    broken = tmp_path / "kin-flat" / "b.h5"
    broken.symlink_to(tmp_path / "gone.h5")
    assert fso.make_link(broken, target, dry_run=False) == "kept"


def test_make_link_needs_the_target(tmp_path):
    link = tmp_path / "kin-flat" / "a.h5"
    assert fso.make_link(link, tmp_path / "gone.h5", dry_run=False) == "no target"
    assert not link.parent.exists()


def test_make_link_dry_run_makes_nothing(tmp_path, target):
    link = tmp_path / "kin-flat" / "a.h5"
    assert fso.make_link(link, target, dry_run=True) == "would link"
    assert not link.parent.exists()


def test_make_links_counts_and_notes(tmp_path, target):
    real = tmp_path / "syllables" / R1 / "syllables.npz"
    real.parent.mkdir(parents=True)
    real.write_bytes(b"a file")
    (target.parent / "syllables.npz").write_bytes(b"syl")
    counts, notes = fso.make_links(tmp_path, [E1, E2], dry_run=False)
    assert counts == {"linked": 1, "kept": 1, "no target": 2}
    assert len(notes) == 3
    assert notes[0].startswith(str(real)) and "left as it is" in notes[0]
    assert "no link made" in notes[1]


def test_make_links_in_a_dry_run_counts_the_files_that_would_be_fetched(tmp_path):
    kin = tmp_path / "kinematics" / R1 / "kinematics.h5"
    counts, notes = fso.make_links(tmp_path, [E1], dry_run=True, pending=frozenset({kin}))
    assert counts == {"would link": 1, "no target": 1}
    assert len(notes) == 1 and "syllables.npz" in notes[0]
    assert list(tmp_path.iterdir()) == []


# --- report -------------------------------------------------------------------


def test_group_of(tmp_path):
    def group(bucket: str, key: str) -> str:
        return fso.group_of(fso.Fetch(fso.Obj(bucket, key, 1, "", 0.0), tmp_path))

    assert group(D, f"sync/{R1}/sync.h5") == "sync"
    assert group(D, "kinematics/kpms_summary.json") == "kinematics"
    assert group(D, "dlc-champion.json") == "champion"
    assert group(D, "dlc-champion-history/promotions.log") == "champion"
    assert group(D, "dlc-retrain/runs/r1/models/_per_bodypart_eval.json") == "champion"
    assert group(RAW, f"rawdata/{R1}/behav/v.mp4") == "videos"


def test_summarise_counts_objects_and_megabytes_by_group_and_result(tmp_path):
    def result(key: str, size: int, what: str):
        return fso.Fetch(fso.Obj(D, key, size, "", 0.0), tmp_path), what

    lines = fso.summarise(
        [
            result("sync/a/sync.h5", 1_500_000, "fetched"),
            result("sync/b/sync.h5", 500_000, "fetched"),
            result("sync/c/sync.h5", 100_000, "there"),
            result("calcium/a/ca.h5", 2_000_000, "differs"),
        ]
    )
    assert lines == [
        "calcium        differs 1 (2.0 MB)",
        "sync           fetched 2 (2.0 MB), there 1 (0.1 MB)",
    ]


# --- the whole run ------------------------------------------------------------

READS = {"list", "get", "download"}


def test_main_fills_the_root_and_a_second_run_fetches_nothing(tmp_path, sheet, capsys):
    root, raw = tmp_path / "root", tmp_path / "raw"
    argv = ["--root", str(root), "--videos", "--raw-root", str(raw)]
    s3 = FakeS3(_bucket())
    assert fso.main(argv, s3) == 0
    for rel, exp_id in ((R1, E1), (R2, E2)):
        assert (root / "calcium" / rel / "ca.h5").read_bytes() == b"calcium"
        assert (root / "pose" / rel / f"{POSE.format(n=180)}.h5").read_bytes() == b"pose-180"
        assert not (root / "pose" / rel / f"{POSE.format(n=100)}.h5").exists()
        assert (root / "kin-flat" / f"{exp_id}.kinematics.h5").read_bytes() == b"kin"
        assert (root / "syllables" / rel / "syllables.npz").read_bytes() == b"syl"
        video = raw / "rawdata" / rel / "behav" / "v_overhead.camera-cropped.mp4"
        assert video.read_bytes() == b"cropped"
    assert (root / "dlc-champion.json").is_file()
    assert not list(root.rglob("*.part"))
    assert {c[0] for c in s3.calls} == READS
    out = capsys.readouterr().out
    assert "2 recordings" in out and "links          linked 4" in out

    again = FakeS3(_bucket())
    assert fso.main(argv, again) == 0
    assert "download" not in {c[0] for c in again.calls}
    assert "links          there 4" in capsys.readouterr().out


def test_main_dry_run_writes_nothing(tmp_path, sheet, capsys):
    root = tmp_path / "root"
    s3 = FakeS3(_bucket())
    assert fso.main(["--root", str(root), "--dry-run"], s3) == 0
    assert not root.exists()
    assert "download" not in {c[0] for c in s3.calls}
    out = capsys.readouterr().out
    assert "would fetch" in out and "links          would link 4" in out


def test_main_exits_1_when_a_recording_has_no_object(tmp_path, sheet, capsys):
    objects = _bucket()
    del objects[D, f"sync/{R2}/sync.h5"]
    code = fso.main(["--root", str(tmp_path / "root"), "--groups", "sync"], FakeS3(objects))
    assert code == 1
    assert f"NOTE {E2}: no sync object on S3" in capsys.readouterr().out
    assert (tmp_path / "root" / "sync" / R1 / "sync.h5").is_file()


def test_main_exits_1_and_leaves_a_local_file_that_differs(tmp_path, sheet, capsys):
    root = tmp_path / "root"
    local = root / "sync" / R1 / "sync.h5"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"an earlier run")
    argv = ["--root", str(root), "--groups", "sync", "--sessions", E1]
    assert fso.main(argv, FakeS3(_bucket())) == 1
    assert local.read_bytes() == b"an earlier run"
    assert "differs" in capsys.readouterr().out
    assert fso.main([*argv, "--replace"], FakeS3(_bucket())) == 0
    assert local.read_bytes() == b"sync"
    kept = list((root / "_replaced").rglob("sync.h5"))
    assert len(kept) == 1 and kept[0].read_bytes() == b"an earlier run"


def test_main_refuses_an_unknown_recording_before_any_s3_call(tmp_path, sheet):
    s3 = FakeS3(_bucket())
    with pytest.raises(ValueError):
        fso.main(["--root", str(tmp_path), "--sessions", "20990101_00_00_00_9"], s3)
    assert s3.calls == []
