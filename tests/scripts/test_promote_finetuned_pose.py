"""Tests for ``scripts/pipeline/promote_finetuned_pose.py`` (S3 is a stand-in)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "pipeline"))

import promote_finetuned_pose as pfp  # noqa: E402

A, B = "sub-1/ses-20210101T000000", "sub-2/ses-20210102T000000"
H5 = "clipDLC_HrnetW32_hm2p-retrainMar20shuffle1_snapshot_best-{n}.h5"


def _s3(*keys: str) -> MagicMock:
    s3 = MagicMock()

    def paginate(Bucket, Prefix):  # noqa: N803
        return [{"Contents": [{"Key": k} for k in keys if k.startswith(Prefix)]}, {}]

    s3.get_paginator.return_value.paginate.side_effect = paginate
    return s3


def _run(run: str, recording: str, *names: str) -> list[str]:
    return [f"dlc-retrain/runs/{run}/pose/{recording}/{n}" for n in names]


def test_recordings_reads_the_sheet(tmp_path):
    sheet = tmp_path / "experiments.csv"
    sheet.write_text("exp_id,exclude\n20210101_00_00_00_1,0\n20210102_00_00_00_2,1\n")
    assert pfp.recordings(sheet) == {A, B}


def test_recordings_of_the_repository():
    assert len(pfp.recordings()) == 26


def test_files_of_run_ignores_other_runs_and_loose_files():
    s3 = _s3(
        *_run("r1", A, "a.h5", "a_meta.pickle"),
        *_run("r2", B, "b.h5"),
        "dlc-retrain/runs/r1/pose/note.json",
    )
    assert pfp.files_of_run(s3, "r1") == {A: _run("r1", A, "a.h5", "a_meta.pickle")}


class TestNetworkOf:
    def test_shared_network(self):
        files = {A: [H5.format(n=90), "x.pickle"], B: [H5.format(n=90)]}
        assert pfp.network_of(files) == ("hm2p-retrainMar20", "HrnetW32", "90")

    def test_different_networks(self):
        with pytest.raises(ValueError, match="different networks"):
            pfp.network_of({A: [H5.format(n=90)], B: [H5.format(n=100)]})

    @pytest.mark.parametrize("names", [[], [H5.format(n=90), H5.format(n=100)]])
    def test_needs_exactly_one_pose_file(self, names):
        with pytest.raises(ValueError, match="expected one"):
            pfp.network_of({A: names})

    def test_untrained_network_is_refused(self):
        with pytest.raises(ValueError, match="cannot read"):
            pfp.network_of({A: ["clipDLC_superanimal.h5"]})


class TestPromote:
    def _setup(self, monkeypatch, *keys):
        declared = MagicMock(return_value={"champion_id": "x"})
        monkeypatch.setattr(pfp, "declare_champion", declared)
        return _s3(*keys), declared

    def test_copies_declares_and_deletes_nothing(self, monkeypatch):
        s3, declared = self._setup(
            monkeypatch, *_run("r1", A, H5.format(n=90)), *_run("r1", B, H5.format(n=90))
        )
        pfp.promote(s3, "r1", {A, B})
        targets = [c.kwargs["Key"] for c in s3.copy_object.call_args_list]
        assert targets == [f"pose/{A}/{H5.format(n=90)}", f"pose/{B}/{H5.format(n=90)}"]
        s3.delete_object.assert_not_called()
        kwargs = declared.call_args.kwargs
        assert kwargs["snapshot"] == "90"
        assert kwargs["training_s3_prefix"] == "dlc-retrain/runs/r1/models/"

    def test_missing_recording_stops_before_copying(self, monkeypatch):
        s3, declared = self._setup(monkeypatch, *_run("r1", A, H5.format(n=90)))
        with pytest.raises(ValueError, match="ses-20210102T000000"):
            pfp.promote(s3, "r1", {A, B})
        s3.copy_object.assert_not_called()
        declared.assert_not_called()

    def test_dry_run_copies_nothing(self, monkeypatch):
        s3, declared = self._setup(monkeypatch, *_run("r1", A, H5.format(n=90)))
        pfp.promote(s3, "r1", {A}, dry_run=True)
        s3.copy_object.assert_not_called()
        assert declared.call_args.kwargs["dry_run"] is True


def test_main_reports_a_refusal(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["promote", "--run-id", "r1"])
    monkeypatch.setattr(pfp.boto3, "client", lambda *a, **k: _s3())
    with pytest.raises(SystemExit, match="Not promoted"):
        pfp.main()
