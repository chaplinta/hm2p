"""Tests for scripts/pipeline/run_transients.py (synthetic ca.h5 files in a temp folder)."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "pipeline"))

import run_transients as rt  # noqa: E402

from tests.calcium.test_transients import FPS, _trace  # noqa: E402


def _ca(path: Path, with_optional: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dff = np.stack([_trace(seed=0), _trace(onsets=(500,), seed=1)]).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset("dff", data=dff)
        f.create_dataset("frame_times", data=np.arange(dff.shape[1]) / FPS)
        f.create_dataset("spikes", data=np.zeros_like(dff))
        if with_optional:
            f.create_dataset("F_corr", data=np.clip(dff, 0, None) + 1.0)
            bad = np.zeros(dff.shape[1], bool)
            bad[880:960] = True
            f.create_dataset("bad_imaging_frames", data=bad)
        f.attrs["fps_imaging"] = FPS
        f.attrs["spikes_model"] = "kept"


def test_session_files_lists_and_filters(tmp_path):
    for sub, ses in (("sub-1", "ses-20990101T100000"), ("sub-2", "ses-20990102T100000")):
        _ca(tmp_path / sub / ses / "ca.h5")
    assert len(rt.session_files(tmp_path)) == 2
    only = rt.session_files(tmp_path, ["sub-2"])
    assert [f.parts[-3] for f in only] == ["sub-2"]
    assert rt.session_files(tmp_path, ["nothing"]) == []


def test_add_transients_writes_table_and_keeps_the_rest(tmp_path):
    p = tmp_path / "ca.h5"
    _ca(p)
    n = rt.add_transients(p)
    assert n == {"n_rois": 2, "n_transients": 4}  # one of the five is on masked frames
    with h5py.File(p) as f:
        assert f["transients/roi"][:].tolist() == [0, 0, 0, 1]
        assert f["transient_masks"].shape == f["dff"].shape and f["transient_masks"].dtype == bool
        assert f["transients_roi/count"][:].tolist() == [3, 1]
        assert f.attrs["transient_threshold_sd"] == 5.0 and "transient_method" in f.attrs
        assert f.attrs["spikes_model"] == "kept" and "spikes" in f
    # running again replaces the table; a higher threshold finds no more
    again = rt.add_transients(p, k=8.0)
    assert again["n_transients"] <= 4
    with h5py.File(p) as f:
        assert f.attrs["transient_threshold_sd"] == 8.0
        assert f["transients/roi"].shape[0] == again["n_transients"]


def test_add_transients_without_optional_datasets_and_length_check(tmp_path):
    p = tmp_path / "ca.h5"
    _ca(p, with_optional=False)
    assert rt.add_transients(p)["n_transients"] == 5
    with h5py.File(p, "r+") as f:
        f.create_dataset("bad_imaging_frames", data=np.zeros(10, bool))
    with pytest.raises(ValueError, match="bad_imaging_frames"):
        rt.add_transients(p)


def test_main_copies_to_out_root_and_leaves_the_source(tmp_path, capsys):
    src = tmp_path / "in"
    _ca(src / "sub-1" / "ses-20990101T100000" / "ca.h5")
    out = tmp_path / "out"
    assert rt.main(["--ca-root", str(src), "--out-root", str(out)]) == 0
    with h5py.File(src / "sub-1" / "ses-20990101T100000" / "ca.h5") as f:
        assert "transients" not in f
    with h5py.File(out / "sub-1" / "ses-20990101T100000" / "ca.h5") as f:
        assert "transients" in f
    assert "4 transients" in capsys.readouterr().out
    assert rt.main(["--ca-root", str(src), "--in-place", "--sessions", "sub-1"]) == 0
    with h5py.File(src / "sub-1" / "ses-20990101T100000" / "ca.h5") as f:
        assert "transients" in f


def test_main_needs_one_destination_and_some_files(tmp_path):
    with pytest.raises(SystemExit):
        rt.main(["--ca-root", str(tmp_path)])
    with pytest.raises(SystemExit):
        rt.main(["--ca-root", str(tmp_path), "--in-place", "--out-root", str(tmp_path / "o")])
    assert rt.main(["--ca-root", str(tmp_path), "--in-place"]) == 1
