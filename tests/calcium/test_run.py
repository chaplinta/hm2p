"""Tests for calcium/run.py — Stage 4 end-to-end pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hm2p.calcium.run import load_suite2p, run

# ---------------------------------------------------------------------------
# Helpers: synthetic Suite2p plane0 directory + timestamps.h5
# ---------------------------------------------------------------------------


def _write_roi_class(
    plane: Path,
    codes: np.ndarray | list[int],
    *,
    with_probs: bool = False,
) -> None:
    """Write the classifier outputs Stage 4 consumes (no fallback in ``run``).

    The XGBoost 3-way ROI classifier runs at the end of Stage 1 and writes
    ``roi_class.npy`` (and optionally ``roi_class_prob.npy``) alongside the
    Suite2p arrays; ``calcium.run`` requires ``roi_class.npy`` and reads the
    per-class probabilities when present. Tests therefore write these files
    to mirror a completed Stage 1.

    ``codes`` use the classifier encoding ``0=artefact, 1=soma, 2=dend``.
    ``roi_class_prob.npy`` columns are ``[P(artefact), P(soma), P(dend)]``.
    """
    codes = np.asarray(codes, dtype=np.int64)
    np.save(plane / "roi_class.npy", codes)
    if with_probs:
        probs = np.full((codes.size, 3), 0.1, dtype=np.float32)
        probs[np.arange(codes.size), codes] = 0.8
        probs /= probs.sum(axis=1, keepdims=True)
        np.save(plane / "roi_class_prob.npy", probs.astype(np.float32))


def _write_suite2p_plane0(
    suite2p_dir: Path,
    n_rois: int = 12,
    n_cells: int = 8,
    n_frames: int = 300,
    rng: np.random.Generator | None = None,
) -> None:
    """Write minimal synthetic Suite2p plane0 numpy files."""
    if rng is None:
        rng = np.random.default_rng(0)
    plane = suite2p_dir / "plane0"
    plane.mkdir(parents=True)

    F = rng.uniform(100, 500, (n_rois, n_frames)).astype(np.float32)
    Fneu = rng.uniform(50, 200, (n_rois, n_frames)).astype(np.float32)

    # First n_cells rows are cells; rest are non-cells
    iscell = np.zeros((n_rois, 2), dtype=np.float32)
    iscell[:n_cells, 0] = 1.0

    np.save(plane / "F.npy", F)
    np.save(plane / "Fneu.npy", Fneu)
    np.save(plane / "iscell.npy", iscell)
    # roi_class.npy is required by run(); no probabilities here so the
    # "no p_soma without probabilities" path is exercised.
    _write_roi_class(plane, np.ones(n_rois, dtype=np.int64))


def _write_timestamps(path: Path, n_frames: int = 300, fps: float = 30.0) -> None:
    """Write minimal synthetic timestamps.h5."""
    from hm2p.io.hdf5 import write_h5

    frame_times_camera = np.linspace(0.0, n_frames / 100.0, n_frames * 3, dtype=np.float64)
    frame_times_imaging = np.linspace(0.0, n_frames / fps, n_frames, dtype=np.float64)
    write_h5(
        path,
        {
            "frame_times_camera": frame_times_camera,
            "frame_times_imaging": frame_times_imaging,
            "light_on_times": np.array([0.0, 60.0], dtype=np.float64),
            "light_off_times": np.array([60.0, 120.0], dtype=np.float64),
        },
        attrs={"session_id": "test", "fps_camera": 100.0, "fps_imaging": fps},
    )


# ---------------------------------------------------------------------------
# load_suite2p
# ---------------------------------------------------------------------------


class TestLoadSuite2p:
    def test_returns_correct_shapes(self, tmp_path: Path) -> None:
        """F and Fneu have shape (n_rois_all, n_frames); cell_mask is 1D bool."""
        _write_suite2p_plane0(tmp_path / "suite2p", n_rois=12, n_cells=8, n_frames=300)
        F, Fneu, cell_mask = load_suite2p(tmp_path / "suite2p")
        assert F.shape == (12, 300)
        assert Fneu.shape == (12, 300)
        assert cell_mask.shape == (12,)
        assert cell_mask.dtype == bool

    def test_cell_mask_correct_count(self, tmp_path: Path) -> None:
        """cell_mask has exactly n_cells True values."""
        _write_suite2p_plane0(tmp_path / "suite2p", n_rois=15, n_cells=10, n_frames=100)
        _, _, cell_mask = load_suite2p(tmp_path / "suite2p")
        assert cell_mask.sum() == 10

    def test_dtypes_float32(self, tmp_path: Path) -> None:
        """F and Fneu are cast to float32."""
        _write_suite2p_plane0(tmp_path / "suite2p")
        F, Fneu, _ = load_suite2p(tmp_path / "suite2p")
        assert F.dtype == np.float32
        assert Fneu.dtype == np.float32

    def test_missing_plane0_raises(self, tmp_path: Path) -> None:
        """FileNotFoundError if plane0/ does not exist."""
        (tmp_path / "suite2p").mkdir()
        with pytest.raises(FileNotFoundError, match="plane0"):
            load_suite2p(tmp_path / "suite2p")

    def test_missing_npy_raises(self, tmp_path: Path) -> None:
        """FileNotFoundError if a required .npy file is absent."""
        plane = tmp_path / "suite2p" / "plane0"
        plane.mkdir(parents=True)
        np.save(plane / "F.npy", np.zeros((5, 100), dtype=np.float32))
        # Fneu.npy and iscell.npy missing
        with pytest.raises(FileNotFoundError):
            load_suite2p(tmp_path / "suite2p")


# ---------------------------------------------------------------------------
# run()
# ---------------------------------------------------------------------------


class TestFissaProvenance:
    """FISSA is never silently replaced, and its dF/F uses the raw-trace baseline."""

    def _setup(self, tmp_path: Path) -> tuple[Path, Path]:
        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_plane0(suite2p_dir, n_rois=10, n_cells=6, n_frames=300)
        ts_h5 = tmp_path / "timestamps.h5"
        _write_timestamps(ts_h5, n_frames=300)
        return suite2p_dir, ts_h5

    def test_fissa_without_inputs_raises(self, tmp_path: Path) -> None:
        import pytest

        suite2p_dir, ts_h5 = self._setup(tmp_path)
        with pytest.raises(ValueError, match="fissa"):
            run(
                suite2p_dir,
                ts_h5,
                session_id="t",
                output_path=tmp_path / "ca.h5",
                neuropil_method="fissa",
            )

    def test_default_is_estimated_and_labelled(self, tmp_path: Path) -> None:
        import h5py

        suite2p_dir, ts_h5 = self._setup(tmp_path)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="t", output_path=out)
        with h5py.File(out, "r") as f:
            assert f.attrs["neuropil_method"] == "estimated"
            assert f.attrs["dff_denominator"] == "F0 of F_corr"

    def test_fissa_dff_divides_by_raw_baseline(self, tmp_path: Path) -> None:
        import h5py

        suite2p_dir, ts_h5 = self._setup(tmp_path)
        F = np.load(suite2p_dir / "plane0" / "F.npy").astype(np.float32)
        # FISSA-like output: raw minus most of its baseline (separated signal near 0)
        F_corr = (F - F.mean(axis=1, keepdims=True) + 2.0).astype(np.float32)
        out = tmp_path / "ca.h5"
        run(
            suite2p_dir,
            ts_h5,
            session_id="t",
            output_path=out,
            neuropil_method="fissa",
            precomputed_F_corr=F_corr,
            dark_level=30.0,
        )
        from hm2p.calcium.dff import DFF_CLIP_HIGH, DFF_CLIP_LOW, compute_baseline

        with h5py.File(out, "r") as f:
            assert f.attrs["dff_denominator"] == "F0 of F_raw - dark_level"
            dff = f["dff"][:]
            F0c = f["F0_rolling"][:]
            fps = float(f.attrs["fps_imaging"])
            assert f.attrs["dark_level"] == 30.0
            np.testing.assert_array_equal(f["F_raw"][:], F)  # stored as recorded
        F0_raw = compute_baseline(F - 30.0, fps=fps, window_s=60.0, gaussian_sigma_s=10.0)
        expected = np.clip((F_corr - F0c) / np.maximum(F0_raw, 1.0), DFF_CLIP_LOW, DFF_CLIP_HIGH)
        np.testing.assert_allclose(dff, expected, rtol=1e-4, atol=1e-5)


class TestDarkLevelInRun:
    def test_coefficient_methods_subtract_it_from_both_traces(self, tmp_path: Path) -> None:
        """An offset in F and Fneu must not change the corrected trace or dF/F."""
        from hm2p.io.hdf5 import read_h5

        out = []
        for offset in (0.0, 40.0):
            d = tmp_path / f"o{offset:.0f}"
            suite2p_dir = d / "suite2p"
            _write_suite2p_plane0(suite2p_dir, n_rois=4, n_cells=4, n_frames=200)
            for name in ("F.npy", "Fneu.npy"):
                path = suite2p_dir / "plane0" / name
                np.save(path, np.load(path) + np.float32(offset))
            _write_timestamps(d / "ts.h5", n_frames=200)
            run(
                suite2p_dir,
                d / "ts.h5",
                session_id="t",
                output_path=d / "ca.h5",
                neuropil_method="fixed",
                dark_level=offset,
            )
            out.append(read_h5(d / "ca.h5"))
        np.testing.assert_allclose(out[0]["F_corr"], out[1]["F_corr"], atol=1e-3)
        np.testing.assert_allclose(out[0]["dff"], out[1]["dff"], atol=1e-3)
        assert not np.allclose(out[0]["F_raw"], out[1]["F_raw"])


class TestImagingTimes:
    def _files(self, d: Path, n_times: int) -> tuple[Path, Path]:
        _write_suite2p_plane0(d / "suite2p", n_rois=3, n_cells=3, n_frames=200)
        _write_timestamps(d / "ts.h5", n_frames=n_times)
        return d / "suite2p", d / "ts.h5"

    def test_extra_times_are_trimmed_and_counted(self, tmp_path: Path) -> None:
        from hm2p.io.hdf5 import read_attrs, read_h5

        s2p, ts = self._files(tmp_path, 201)
        run(s2p, ts, session_id="t", output_path=tmp_path / "ca.h5")
        assert len(read_h5(tmp_path / "ca.h5")["frame_times"]) == 200
        assert read_attrs(tmp_path / "ca.h5")["n_extra_imaging_times"] == 1

    def test_many_extra_or_missing_times_are_refused(self, tmp_path: Path) -> None:
        from pandera.errors import SchemaError

        s2p, ts = self._files(tmp_path / "a", 210)
        with pytest.raises(ValueError, match="210 imaging times for 200 frames"):
            run(s2p, ts, session_id="t", output_path=tmp_path / "ca.h5")
        s2p, ts = self._files(tmp_path / "b", 190)
        with pytest.raises((SchemaError, ValueError)):
            run(s2p, ts, session_id="t", output_path=tmp_path / "ca.h5")
        assert not (tmp_path / "ca.h5").exists()


class TestCalciumRun:
    def test_creates_output_file(self, tmp_path: Path) -> None:
        """run() creates ca.h5 at output_path."""
        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_plane0(suite2p_dir, n_rois=10, n_cells=6, n_frames=300)
        ts_h5 = tmp_path / "timestamps.h5"
        _write_timestamps(ts_h5, n_frames=300)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)
        assert out.exists()

    def test_roi_keep_follows_the_stage1_flags(self, tmp_path: Path, caplog) -> None:
        """ca.h5 says which ROIs count as cells; without flags it has no roi_keep."""
        from hm2p.io.hdf5 import read_h5, validate_ca_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_plane0(suite2p_dir, n_rois=4, n_cells=4, n_frames=200)
        ts_h5 = tmp_path / "timestamps.h5"
        _write_timestamps(ts_h5, n_frames=200)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)
        assert "roi_keep" not in read_h5(out) and "without roi_keep" in caplog.text

        flags = suite2p_dir / "plane0" / "hm2p_roi_flags.npz"
        low = np.array([False, True, False, False])
        np.savez(flags, low_prob=low, part_of=np.array([-1, -1, 0, -1]))
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)
        ca = read_h5(out)
        assert ca["roi_keep"].tolist() == [True, False, False, True]
        assert ca["dff"].shape[0] == 4  # every ROI is still processed
        validate_ca_h5(ca)
        ca["roi_keep"] = ca["roi_keep"][:3]
        with pytest.raises(Exception, match="roi_keep"):
            validate_ca_h5(ca)

    def test_dff_shape(self, tmp_path: Path) -> None:
        """dff in ca.h5 has shape (n_cells, n_imaging_frames)."""
        from hm2p.io.hdf5 import read_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_plane0(suite2p_dir, n_rois=10, n_cells=6, n_frames=300)
        ts_h5 = tmp_path / "timestamps.h5"
        _write_timestamps(ts_h5, n_frames=300)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        # run() processes ALL ROIs (not just iscell=True) so shape is (n_rois, n_frames)
        assert ca["dff"].shape == (10, 300)

    def test_dff_dtype_float32(self, tmp_path: Path) -> None:
        """dff is stored as float32."""
        from hm2p.io.hdf5 import read_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_plane0(suite2p_dir, n_rois=8, n_cells=5, n_frames=200)
        ts_h5 = tmp_path / "timestamps.h5"
        _write_timestamps(ts_h5, n_frames=200)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        assert ca["dff"].dtype == np.float32

    def test_frame_times_in_output(self, tmp_path: Path) -> None:
        """frame_times in ca.h5 matches imaging frame times from timestamps.h5."""
        from hm2p.io.hdf5 import read_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_plane0(suite2p_dir, n_rois=6, n_cells=4, n_frames=200)
        ts_h5 = tmp_path / "timestamps.h5"
        _write_timestamps(ts_h5, n_frames=200, fps=30.0)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        ts = read_h5(ts_h5)
        np.testing.assert_array_equal(ca["frame_times"], ts["frame_times_imaging"])

    def test_attrs_session_id(self, tmp_path: Path) -> None:
        """session_id attribute in ca.h5 matches argument."""
        from hm2p.io.hdf5 import read_attrs

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_plane0(suite2p_dir, n_rois=5, n_cells=3, n_frames=150)
        ts_h5 = tmp_path / "timestamps.h5"
        _write_timestamps(ts_h5, n_frames=150)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="20220804_13_52_02_1117646", output_path=out)

        attrs = read_attrs(out)
        assert attrs["session_id"] == "20220804_13_52_02_1117646"

    def test_no_spikes_by_default(self, tmp_path: Path) -> None:
        """'spikes' key is absent in ca.h5 when run_cascade=False (default)."""
        from hm2p.io.hdf5 import read_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_plane0(suite2p_dir, n_rois=5, n_cells=3, n_frames=150)
        ts_h5 = tmp_path / "timestamps.h5"
        _write_timestamps(ts_h5, n_frames=150)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        assert "spikes" not in ca

    def test_neuropil_coefficient_applied(self, tmp_path: Path) -> None:
        """Different neuropil coefficients produce different dff values."""
        from hm2p.io.hdf5 import read_h5

        rng = np.random.default_rng(7)
        suite2p_dir = tmp_path / "s2p"
        _write_suite2p_plane0(suite2p_dir, n_rois=5, n_cells=5, n_frames=200, rng=rng)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=200)

        out_a = tmp_path / "ca_a.h5"
        out_b = tmp_path / "ca_b.h5"
        run(
            suite2p_dir,
            ts_h5,
            session_id="test",
            output_path=out_a,
            neuropil_method="fixed",
            neuropil_coefficient=0.3,
        )
        run(
            suite2p_dir,
            ts_h5,
            session_id="test",
            output_path=out_b,
            neuropil_method="fixed",
            neuropil_coefficient=0.9,
        )

        dff_a = read_h5(out_a)["dff"]
        dff_b = read_h5(out_b)["dff"]
        assert not np.allclose(dff_a, dff_b)

    def test_output_validates_ca_schema(self, tmp_path: Path) -> None:
        """ca.h5 output passes the pandera schema validator."""
        from hm2p.io.hdf5 import read_h5, validate_ca_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_plane0(suite2p_dir, n_rois=8, n_cells=5, n_frames=300)
        ts_h5 = tmp_path / "timestamps.h5"
        _write_timestamps(ts_h5, n_frames=300)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        validate_ca_h5(read_h5(out))  # should not raise


# ---------------------------------------------------------------------------
# bad_imaging_frames — Suite2p badframes → ca.h5
# ---------------------------------------------------------------------------


def _write_suite2p_with_ops(
    suite2p_dir: Path,
    n_rois: int = 10,
    n_frames: int = 200,
    bad_frame_indices: list[int] | None = None,
) -> None:
    """Write synthetic Suite2p plane0 including ops.npy with badframes."""
    rng = np.random.default_rng(42)
    plane = suite2p_dir / "plane0"
    plane.mkdir(parents=True)

    F = rng.uniform(100, 500, (n_rois, n_frames)).astype(np.float32)
    Fneu = rng.uniform(50, 200, (n_rois, n_frames)).astype(np.float32)
    iscell = np.ones((n_rois, 2), dtype=np.float32)

    np.save(plane / "F.npy", F)
    np.save(plane / "Fneu.npy", Fneu)
    np.save(plane / "iscell.npy", iscell)
    _write_roi_class(plane, np.ones(n_rois, dtype=np.int64))

    ops = {"fs": 9.6, "Ly": 64, "Lx": 64, "nframes": n_frames}
    if bad_frame_indices:
        ops["badframes"] = np.array(bad_frame_indices, dtype=np.int64)
    else:
        ops["badframes"] = np.array([], dtype=np.int64)
    np.save(plane / "ops.npy", ops)


class TestBadImagingFrames:
    def test_stage1_frame_mask_joins_suite2p_bad_frames(self, tmp_path: Path) -> None:
        """Frames of hm2p_frame_mask.npy are bad imaging frames too."""
        from hm2p.extraction.roi_flags import FRAME_MASK_FILE
        from hm2p.io.hdf5 import read_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_ops(suite2p_dir, n_rois=8, n_frames=200, bad_frame_indices=[5])
        mask = np.zeros(200, dtype=np.uint8)
        mask[150:] = 2  # image lost
        np.save(suite2p_dir / "plane0" / FRAME_MASK_FILE, mask)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=200, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)
        bad = read_h5(out)["bad_imaging_frames"].astype(bool)
        assert bad[5] and bad[150:].all() and bad.sum() == 51

    def test_bad_imaging_frames_present_when_ops_has_badframes(self, tmp_path: Path) -> None:
        """bad_imaging_frames written to ca.h5 when ops.npy has badframes."""
        from hm2p.io.hdf5 import read_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_ops(suite2p_dir, n_rois=8, n_frames=200, bad_frame_indices=[5, 10, 99])
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=200, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        assert "bad_imaging_frames" in ca

    def test_bad_imaging_frames_is_bool(self, tmp_path: Path) -> None:
        """bad_imaging_frames dtype is bool."""
        from hm2p.io.hdf5 import read_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_ops(suite2p_dir, n_rois=6, n_frames=150, bad_frame_indices=[3])
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=150, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        assert ca["bad_imaging_frames"].dtype == bool

    def test_bad_imaging_frames_marks_correct_indices(self, tmp_path: Path) -> None:
        """Indices from ops['badframes'] are True in bad_imaging_frames."""
        from hm2p.io.hdf5 import read_h5

        n = 200
        bad_idx = [5, 10, 99]
        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_ops(suite2p_dir, n_rois=6, n_frames=n, bad_frame_indices=bad_idx)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=n, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        for i in bad_idx:
            assert ca["bad_imaging_frames"][i], f"Expected frame {i} to be marked bad"
        # A clean frame (not in bad_idx) should be False
        assert not ca["bad_imaging_frames"][0]

    def test_bad_imaging_frames_all_false_when_no_badframes(self, tmp_path: Path) -> None:
        """bad_imaging_frames is all False when ops['badframes'] is empty."""
        from hm2p.io.hdf5 import read_h5

        n = 150
        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_ops(suite2p_dir, n_rois=5, n_frames=n, bad_frame_indices=[])
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=n, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        assert "bad_imaging_frames" in ca
        assert not np.any(ca["bad_imaging_frames"])

    def test_bad_imaging_frames_out_of_range_indices_warn(self, tmp_path: Path, caplog) -> None:
        """QA 1.10 — badframes indices >= n_total_frames log a warning.

        Previously the implementation silently dropped any badframes
        index beyond the F.npy length via ``valid_idx``, hiding a real
        Suite2p frame-count inconsistency. The fix logs a warning when
        this happens so the discrepancy is auditable.
        """
        import logging

        from hm2p.io.hdf5 import read_h5

        n = 100
        suite2p_dir = tmp_path / "suite2p"
        # ops['badframes'] points at frames 5, 50, 150, 200 — the latter
        # two are beyond F.npy length (100). Without the fix they would
        # be silently discarded.
        _write_suite2p_with_ops(
            suite2p_dir,
            n_rois=4,
            n_frames=n,
            bad_frame_indices=[5, 50, 150, 200],
        )
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=n, fps=9.6)
        out = tmp_path / "ca.h5"

        with caplog.at_level(logging.WARNING, logger="hm2p.calcium.run"):
            run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        # Two indices were beyond range — expect one warning record.
        assert any(
            "beyond F.npy length" in rec.message
            and rec.levelno == logging.WARNING
            and rec.name == "hm2p.calcium.run"
            for rec in caplog.records
        ), "Out-of-range badframes indices must log a warning."
        # Output is still aligned to dff length, with valid indices marked
        ca = read_h5(out)
        assert ca["bad_imaging_frames"][5]
        assert ca["bad_imaging_frames"][50]
        assert len(ca["bad_imaging_frames"]) == ca["dff"].shape[1]

    def test_bad_imaging_frames_length_matches_dff(self, tmp_path: Path) -> None:
        """bad_imaging_frames length equals dff frame count."""
        from hm2p.io.hdf5 import read_h5

        n = 300
        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_ops(suite2p_dir, n_rois=8, n_frames=n, bad_frame_indices=[1, 2, 3])
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=n, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        assert len(ca["bad_imaging_frames"]) == ca["dff"].shape[1]


# ---------------------------------------------------------------------------
# Soma-classifier probabilities — written when stat.npy is present
# ---------------------------------------------------------------------------


def _write_suite2p_with_stat(
    suite2p_dir: Path,
    n_rois: int = 8,
    n_frames: int = 200,
) -> None:
    """Write synthetic Suite2p plane0 including stat.npy and ops.npy."""
    rng = np.random.default_rng(123)
    plane = suite2p_dir / "plane0"
    plane.mkdir(parents=True)

    F = rng.uniform(100, 500, (n_rois, n_frames)).astype(np.float32)
    Fneu = rng.uniform(50, 200, (n_rois, n_frames)).astype(np.float32)
    iscell = np.ones((n_rois, 2), dtype=np.float32)

    np.save(plane / "F.npy", F)
    np.save(plane / "Fneu.npy", Fneu)
    np.save(plane / "iscell.npy", iscell)

    stat = []
    for i in range(n_rois):
        stat.append(
            {
                "radius": 6.0 if i % 2 == 0 else 1.0,  # mix of soma and artefact shapes
                "compact": 0.7,
                "aspect_ratio": 1.5,
                "npix": 200,
                "npix_norm": 1.5,
                "skew": 1.0,
                "std": 1.0,
                "ypix": np.array([0, 1, 2], dtype=int),
                "xpix": np.array([0, 1, 2], dtype=int),
                "lam": np.ones(3, dtype=np.float32),
            }
        )
    np.save(plane / "stat.npy", np.array(stat, dtype=object), allow_pickle=True)
    # roi_class.npy + roi_class_prob.npy so run() writes roi_qc/p_* arrays.
    # Even ROIs are soma (radius 6), odd ROIs are artefact (radius 1).
    codes = np.array([1 if i % 2 == 0 else 0 for i in range(n_rois)], dtype=np.int64)
    _write_roi_class(plane, codes, with_probs=True)
    ops = {
        "fs": 9.6,
        "Ly": 64,
        "Lx": 64,
        "nframes": n_frames,
        "badframes": np.array([], dtype=np.int64),
    }
    np.save(plane / "ops.npy", ops)


class TestSomaClassifierProbabilities:
    def test_p_soma_p_dend_p_artefact_written(self, tmp_path: Path) -> None:
        """When stat.npy is present, ca.h5 contains roi_qc/p_soma etc."""
        from hm2p.io.hdf5 import read_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_stat(suite2p_dir, n_rois=8, n_frames=300)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=300, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        assert "roi_qc/p_soma" in ca
        assert "roi_qc/p_dend" in ca
        assert "roi_qc/p_artefact" in ca

    def test_probabilities_sum_to_one(self, tmp_path: Path) -> None:
        from hm2p.io.hdf5 import read_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_stat(suite2p_dir, n_rois=6, n_frames=300)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=300, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        sums = ca["roi_qc/p_soma"] + ca["roi_qc/p_dend"] + ca["roi_qc/p_artefact"]
        assert np.allclose(sums, 1.0, atol=1e-5)

    def test_probabilities_length_matches_n_rois(self, tmp_path: Path) -> None:
        from hm2p.io.hdf5 import read_h5

        n_rois = 8
        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_stat(suite2p_dir, n_rois=n_rois, n_frames=300)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=300, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        assert ca["roi_qc/p_soma"].shape == (n_rois,)
        assert ca["roi_qc/p_dend"].shape == (n_rois,)
        assert ca["roi_qc/p_artefact"].shape == (n_rois,)

    def test_no_p_soma_when_probs_missing(self, tmp_path: Path) -> None:
        """When roi_class_prob.npy is absent, p_soma is not written.

        run() requires roi_class.npy but the per-class probabilities are
        optional; without them the roi_qc/p_* arrays are omitted.
        """
        from hm2p.io.hdf5 import read_h5

        suite2p_dir = tmp_path / "suite2p"
        # _write_suite2p_plane0 writes roi_class.npy but not roi_class_prob.npy.
        _write_suite2p_plane0(suite2p_dir, n_rois=6, n_cells=4, n_frames=200)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=200, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        assert "roi_qc/p_soma" not in ca


# ---------------------------------------------------------------------------
# ROI-axis alignment — every ROI-axis array in ca.h5 must have shape[0] == n_rois
# ---------------------------------------------------------------------------


def _write_suite2p_with_spks(
    suite2p_dir: Path,
    n_rois: int = 12,
    n_cells: int = 7,
    n_frames: int = 200,
) -> None:
    """Write synthetic Suite2p plane0 including spks.npy, ops.npy."""
    rng = np.random.default_rng(2024)
    plane = suite2p_dir / "plane0"
    plane.mkdir(parents=True)

    F = rng.uniform(100, 500, (n_rois, n_frames)).astype(np.float32)
    Fneu = rng.uniform(50, 200, (n_rois, n_frames)).astype(np.float32)
    iscell = np.zeros((n_rois, 2), dtype=np.float32)
    iscell[:n_cells, 0] = 1.0  # mixed cell / non-cell so the bug is visible

    spks = rng.exponential(1.0, (n_rois, n_frames)).astype(np.float32)

    np.save(plane / "F.npy", F)
    np.save(plane / "Fneu.npy", Fneu)
    np.save(plane / "iscell.npy", iscell)
    np.save(plane / "spks.npy", spks)
    _write_roi_class(plane, np.ones(n_rois, dtype=np.int64))
    np.save(
        plane / "ops.npy",
        {
            "fs": 9.6,
            "Ly": 64,
            "Lx": 64,
            "nframes": n_frames,
            "badframes": np.array([], dtype=np.int64),
        },
    )


class TestNTiffFramesAttr:
    """QA issue 1.9 — Stage 4 stamps n_tiff_frames onto ca.h5 root attrs.

    Stage 5 reads this attr (preferring it over the post-extraction
    ``dff.shape[1]``) to compare imaging-pulse count against the
    pre-trim TIFF count. ``dff.shape[1]`` always equals Suite2p's
    post-extraction ``nframes`` and therefore cannot detect frames
    Suite2p silently dropped during registration.
    """

    def test_n_tiff_frames_taken_from_ops_nframes_init(self, tmp_path: Path) -> None:
        """Pre-trim count from ops['nframes_init'] is preferred."""
        from hm2p.io.hdf5 import read_attrs

        rng = np.random.default_rng(0)
        n_rois, n_frames = 6, 200
        suite2p_dir = tmp_path / "suite2p"
        plane = suite2p_dir / "plane0"
        plane.mkdir(parents=True)
        F = rng.uniform(100, 500, (n_rois, n_frames)).astype(np.float32)
        Fneu = rng.uniform(50, 200, (n_rois, n_frames)).astype(np.float32)
        np.save(plane / "F.npy", F)
        np.save(plane / "Fneu.npy", Fneu)
        np.save(plane / "iscell.npy", np.ones((n_rois, 2), dtype=np.float32))
        _write_roi_class(plane, np.ones(n_rois, dtype=np.int64))
        # ops with both nframes_init (pre-trim, 205) and nframes (post-trim, 200)
        np.save(
            plane / "ops.npy",
            {
                "fs": 9.6,
                "Ly": 64,
                "Lx": 64,
                "nframes": n_frames,
                "nframes_init": 205,
                "badframes": np.array([], dtype=np.int64),
            },
        )

        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=n_frames, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        attrs = read_attrs(out)
        assert int(attrs["n_tiff_frames"]) == 205, (
            "n_tiff_frames must come from ops['nframes_init'] (pre-trim "
            "count), not from dff.shape[1] (post-extraction count)."
        )

    def test_n_tiff_frames_falls_back_to_nframes(self, tmp_path: Path) -> None:
        """When ops lacks nframes_init, fall back to ops['nframes']."""
        from hm2p.io.hdf5 import read_attrs

        rng = np.random.default_rng(1)
        n_rois, n_frames = 5, 150
        suite2p_dir = tmp_path / "suite2p"
        plane = suite2p_dir / "plane0"
        plane.mkdir(parents=True)
        np.save(plane / "F.npy", rng.uniform(100, 500, (n_rois, n_frames)).astype(np.float32))
        np.save(plane / "Fneu.npy", rng.uniform(50, 200, (n_rois, n_frames)).astype(np.float32))
        np.save(plane / "iscell.npy", np.ones((n_rois, 2), dtype=np.float32))
        _write_roi_class(plane, np.ones(n_rois, dtype=np.int64))
        np.save(
            plane / "ops.npy",
            {
                "fs": 9.6,
                "Ly": 64,
                "Lx": 64,
                "nframes": n_frames,
                "badframes": np.array([], dtype=np.int64),
                # No nframes_init — fall back to nframes.
            },
        )

        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=n_frames, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        attrs = read_attrs(out)
        assert int(attrs["n_tiff_frames"]) == n_frames


class TestRoiTypeEncoding:
    """Regression tests for QA issue 1.2 — roi_types and iscell are separate.

    Per docs/sync-pipeline-design.md and CLAUDE.md, ``roi_types`` is the
    soma/dend/artefact label from the classifier (encoded 0/1/2 per spec),
    and ``iscell`` is Suite2p's accept/reject flag. Conflating them loses
    the artefact distinction.
    """

    def test_roi_types_are_classifier_labels_not_iscell_merge(self, tmp_path: Path) -> None:
        """roi_types reflects classifier output; iscell is a separate flag.

        Build a Suite2p plane0 where every ROI has soma-shape stats but
        only n_cells of them are accepted by Suite2p (iscell=True). The
        classifier should label all of them as soma (code 0), and ``iscell``
        should hold the Suite2p flag separately.
        """
        from hm2p.io.hdf5 import read_h5

        n_rois = 8
        n_cells = 3
        suite2p_dir = tmp_path / "suite2p"
        # Use the with-stat helper but with mixed iscell.
        rng = np.random.default_rng(7)
        plane = suite2p_dir / "plane0"
        plane.mkdir(parents=True)
        F = rng.uniform(100, 500, (n_rois, 200)).astype(np.float32)
        Fneu = rng.uniform(50, 200, (n_rois, 200)).astype(np.float32)
        iscell_in = np.zeros((n_rois, 2), dtype=np.float32)
        iscell_in[:n_cells, 0] = 1.0
        np.save(plane / "F.npy", F)
        np.save(plane / "Fneu.npy", Fneu)
        np.save(plane / "iscell.npy", iscell_in)
        stat = [
            {
                "radius": 6.0,
                "compact": 0.7,
                "aspect_ratio": 1.5,
                "npix": 200,
                "npix_norm": 1.5,
                "skew": 1.0,
                "std": 1.0,
                "ypix": np.array([0, 1, 2], dtype=int),
                "xpix": np.array([0, 1, 2], dtype=int),
                "lam": np.ones(3, dtype=np.float32),
            }
            for _ in range(n_rois)
        ]
        np.save(plane / "stat.npy", np.array(stat, dtype=object), allow_pickle=True)
        # All ROIs are soma per the classifier, independent of iscell.
        _write_roi_class(plane, np.ones(n_rois, dtype=np.int64))
        np.save(
            plane / "ops.npy",
            {
                "fs": 9.6,
                "Ly": 64,
                "Lx": 64,
                "nframes": 200,
                "badframes": np.array([], dtype=np.int64),
            },
        )

        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=200, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        # iscell preserves Suite2p's flag — mixed True/False
        assert "iscell" in ca
        assert ca["iscell"].dtype == bool
        assert ca["iscell"].shape == (n_rois,)
        assert ca["iscell"].sum() == n_cells
        # roi_types reflects soma-shape classifier output, NOT merged with iscell.
        # No "non-cell" code 2 appears just because iscell is False.
        assert ca["roi_types"].dtype == np.uint8
        assert ca["roi_types"].shape == (n_rois,)
        # All ROIs have soma-like shape — none should land at code 2 (artefact)
        # solely because iscell=False; that conflation is the QA-flagged bug.
        assert not np.any(ca["roi_types"][n_cells:] == 2), (
            "iscell=False ROIs were incorrectly mapped to artefact (code 2). "
            "iscell and roi_types must be persisted independently."
        )

    def test_roi_types_artefact_code_distinct_from_iscell_rejected(self, tmp_path: Path) -> None:
        """Artefact-shape ROIs land at code 2 even when iscell=True.

        Distinguishes a physical artefact (small radius) from a
        Suite2p-rejected dendrite. The two cases must produce different
        roi_types codes.
        """
        from hm2p.io.hdf5 import read_h5

        rng = np.random.default_rng(11)
        suite2p_dir = tmp_path / "suite2p"
        plane = suite2p_dir / "plane0"
        plane.mkdir(parents=True)
        # Two ROIs: 0=artefact-shape (radius=1) iscell=True;
        #           1=soma-shape (radius=6)     iscell=False
        F = rng.uniform(100, 500, (2, 200)).astype(np.float32)
        Fneu = rng.uniform(50, 200, (2, 200)).astype(np.float32)
        iscell_in = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
        np.save(plane / "F.npy", F)
        np.save(plane / "Fneu.npy", Fneu)
        np.save(plane / "iscell.npy", iscell_in)
        stat = [
            {  # Artefact: radius < 2
                "radius": 1.0,
                "compact": 0.7,
                "aspect_ratio": 1.5,
                "npix": 5,
                "npix_norm": 0.1,
                "skew": 0.0,
                "std": 1.0,
                "ypix": np.array([0], dtype=int),
                "xpix": np.array([0], dtype=int),
                "lam": np.ones(1, dtype=np.float32),
            },
            {  # Soma shape, but Suite2p rejected
                "radius": 6.0,
                "compact": 0.7,
                "aspect_ratio": 1.5,
                "npix": 200,
                "npix_norm": 1.5,
                "skew": 1.0,
                "std": 1.0,
                "ypix": np.array([0, 1, 2], dtype=int),
                "xpix": np.array([0, 1, 2], dtype=int),
                "lam": np.ones(3, dtype=np.float32),
            },
        ]
        np.save(plane / "stat.npy", np.array(stat, dtype=object), allow_pickle=True)
        # ROI 0 = artefact (classifier code 0), ROI 1 = soma (code 1),
        # independent of Suite2p's iscell flag.
        _write_roi_class(plane, np.array([0, 1], dtype=np.int64))
        np.save(
            plane / "ops.npy",
            {
                "fs": 9.6,
                "Ly": 64,
                "Lx": 64,
                "nframes": 200,
                "badframes": np.array([], dtype=np.int64),
            },
        )

        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=200, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        # Artefact-shape ROI: roi_types == 2 (artefact), iscell == True
        assert ca["roi_types"][0] == 2
        assert ca["iscell"][0]
        # Soma-shape but iscell=False: roi_types == 0 (soma), iscell == False
        assert ca["roi_types"][1] == 0
        assert not ca["iscell"][1]

    def test_ca_h5_validates_roi_types_and_iscell(self, tmp_path: Path) -> None:
        """ca.h5 with roi_types + iscell passes the schema validator."""
        from hm2p.io.hdf5 import read_h5, validate_ca_h5

        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_stat(suite2p_dir, n_rois=6, n_frames=200)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=200, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        validate_ca_h5(read_h5(out))


class TestRoiAxisAlignment:
    """Regression tests for QA issue 1.1 — deconv ROI axis must match dff."""

    def test_deconv_roi_axis_matches_dff(self, tmp_path: Path) -> None:
        """deconv shape[0] must equal dff shape[0] (full ROI population)."""
        from hm2p.io.hdf5 import read_h5

        n_rois = 12
        n_cells = 7  # iscell != n_rois — the misalignment bug surfaces
        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_spks(suite2p_dir, n_rois=n_rois, n_cells=n_cells, n_frames=200)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=200, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        assert "deconv" in ca
        assert ca["deconv"].shape[0] == ca["dff"].shape[0] == n_rois, (
            f"deconv ROI axis ({ca['deconv'].shape[0]}) must match dff "
            f"({ca['dff'].shape[0]}) — full ROI population, not iscell-filtered."
        )
        assert ca["deconv_norm"].shape[0] == n_rois

    def test_all_roi_axis_arrays_have_consistent_n_rois(self, tmp_path: Path) -> None:
        """F, Fneu, F_corr, F0_*, dff, deconv, roi_types must share ROI axis."""
        from hm2p.io.hdf5 import read_h5

        n_rois = 10
        n_cells = 4
        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_spks(suite2p_dir, n_rois=n_rois, n_cells=n_cells, n_frames=200)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=200, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out)

        ca = read_h5(out)
        roi_axis_keys = (
            "F_raw",
            "Fneu_raw",
            "F_corr",
            "F0_rolling",
            "F0_percentile",
            "dff",
            "dff_percentile",
            "event_masks",
            "event_masks_sd",
            "noise_probs",
            "roi_types",
            "deconv",
            "deconv_norm",
        )
        for key in roi_axis_keys:
            assert key in ca, f"missing array {key!r}"
            assert ca[key].shape[0] == n_rois, (
                f"{key!r} has shape[0]={ca[key].shape[0]} != n_rois={n_rois} — "
                "ROI axis must be the full Suite2p population."
            )

    def test_transients_written_beside_the_event_masks(self, tmp_path: Path) -> None:
        """Stage 4 writes the transient table, per-ROI values, mask and settings."""
        from hm2p.io.hdf5 import read_attrs, read_h5, validate_ca_h5

        n_rois = 6
        suite2p_dir = tmp_path / "suite2p"
        _write_suite2p_with_spks(suite2p_dir, n_rois=n_rois, n_cells=3, n_frames=200)
        ts_h5 = tmp_path / "ts.h5"
        _write_timestamps(ts_h5, n_frames=200, fps=9.6)
        out = tmp_path / "ca.h5"
        run(suite2p_dir, ts_h5, session_id="test", output_path=out, transient_threshold_sd=4.0)

        ca = read_h5(out)
        assert ca["transient_masks"].shape == ca["dff"].shape
        assert ca["transient_masks"].dtype == bool
        assert ca["transients_roi/count"].shape == (n_rois,)
        assert ca["transients_roi/count"].sum() == ca["transients/roi"].size
        assert "event_masks" in ca  # the percentile detector is still written
        validate_ca_h5(ca)
        attrs = read_attrs(out)
        assert attrs["transient_threshold_sd"] == 4.0 and "transient_method" in attrs
