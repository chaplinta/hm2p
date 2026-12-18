"""Tests for extraction/run_suite2p.py — Suite2p execution wrapper."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from hm2p.extraction import run_suite2p as rs
from hm2p.extraction.run_suite2p import (
    _deep_update,
    default_ops,
    default_settings,
    fps_from_timestamps,
    run_suite2p,
    tau_for_indicator,
)

# ---------------------------------------------------------------------------
# default_settings / default_ops
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _stub_roi_classifier(request, monkeypatch):
    """Stub classify_session: these tests use placeholder Suite2p outputs.

    run_suite2p now raises if classification fails (no silent skip), so the
    wiring tests replace the classifier unless marked ``real_classifier``.
    """
    if request.node.get_closest_marker("real_classifier"):
        return
    import hm2p.extraction.roi_classify as rc

    monkeypatch.setattr(
        rc,
        "classify_session",
        lambda plane_dir, fps, **kw: {"n_soma": 0, "n_dend": 0, "n_artefact": 0},
    )
    import hm2p.extraction.roi_flags as rf

    calls = []
    monkeypatch.setattr(rf, "flag_session", lambda plane_dir, fps, **kw: calls.append(fps) or {})
    request.node.flag_calls = calls


_suite2p_available = False
try:
    import suite2p  # noqa: F401

    _suite2p_available = True
except ImportError:
    pass


class TestDefaultSettings:
    """Tests for the Suite2p 1.0 API default_settings."""

    def test_returns_dict(self):
        settings = default_settings()
        assert isinstance(settings, dict)

    def test_fs_matches_arg(self):
        settings = default_settings(fps=15.0)
        assert settings["fs"] == 15.0

    def test_default_fs(self):
        settings = default_settings()
        assert settings["fs"] == 9.6

    def test_tau_default(self):
        # The default profile takes the decay time of the legacy pipeline.
        settings = default_settings()
        assert settings["tau"] == 0.7

    def test_tau_of_the_october_2026_profile(self):
        assert default_settings(profile="2026-10")["tau"] == 1.0

    def test_tau_from_arg(self):
        settings = default_settings(fps=9.6, tau=0.4)
        assert settings["tau"] == 0.4

    @pytest.mark.skipif(not _suite2p_available, reason="suite2p not installed")
    def test_deconvolution_off(self):
        """CASCADE handles spikes — Suite2p deconvolution should be off."""
        settings = default_settings()
        assert settings["run"]["do_deconvolution"] is False

    @pytest.mark.skipif(not _suite2p_available, reason="suite2p not installed")
    def test_nonrigid_registration(self):
        settings = default_settings()
        assert settings["registration"]["nonrigid"] is True

    @pytest.mark.skipif(not _suite2p_available, reason="suite2p not installed")
    def test_delete_bin_true(self):
        settings = default_settings()
        assert settings["io"]["delete_bin"] is True


class TestDefaultOps:
    """Tests for the backward-compatible default_ops alias."""

    def test_returns_dict(self):
        ops = default_ops()
        assert isinstance(ops, dict)

    def test_fs_matches_arg(self):
        ops = default_ops(fps=15.0)
        assert ops["fs"] == 15.0

    def test_default_fs(self):
        ops = default_ops()
        assert ops["fs"] == 9.6


# ---------------------------------------------------------------------------
# _deep_update
# ---------------------------------------------------------------------------


class TestDeepUpdate:
    def test_flat_update(self):
        base = {"a": 1, "b": 2}
        result = _deep_update(base, {"b": 3, "c": 4})
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_update(self):
        base = {"x": {"y": 1, "z": 2}, "a": 10}
        result = _deep_update(base, {"x": {"z": 99}})
        assert result["x"]["y"] == 1
        assert result["x"]["z"] == 99
        assert result["a"] == 10

    def test_nested_override_with_non_dict(self):
        base = {"x": {"y": 1}}
        result = _deep_update(base, {"x": 42})
        assert result["x"] == 42


# ---------------------------------------------------------------------------
# run_suite2p
# ---------------------------------------------------------------------------


class TestRunSuite2p:
    def test_missing_tiff_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="TIFF directory"):
            run_suite2p(tmp_path / "nonexistent", tmp_path / "output")

    def test_classifier_failure_propagates(self, tmp_path, monkeypatch):
        """A missing model must raise, not leave the session without roi_class.npy."""
        import hm2p.extraction.roi_classify as rc

        def missing(plane_dir, fps, **kw):
            raise FileNotFoundError("roi_classifier_xgb.joblib")

        monkeypatch.setattr(rc, "classify_session", missing)
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "a.tif").write_bytes(b"")
        mock_suite2p = MagicMock()

        def fake_run_s2p(db, settings):
            d = Path(db["save_path0"]) / "suite2p" / "plane0"
            d.mkdir(parents=True)
            for f in ("F.npy", "Fneu.npy", "iscell.npy", "stat.npy", "ops.npy"):
                np.save(d / f, np.zeros(1))

        mock_suite2p.run_s2p = fake_run_s2p
        with (
            patch.dict("sys.modules", {"suite2p": mock_suite2p}),
            pytest.raises(FileNotFoundError, match="joblib"),
        ):
            run_suite2p(tiff_dir, tmp_path / "out", fps=9.6)

    def test_empty_tiff_dir_raises(self, tmp_path):
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="No TIFF"):
            run_suite2p(tiff_dir, tmp_path / "output")

    def test_importerror_without_suite2p(self, tmp_path):
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "data_XYT.tif").write_bytes(b"\x00")

        with (
            patch.dict("sys.modules", {"suite2p": None}),
            pytest.raises(ImportError, match="suite2p"),
        ):
            run_suite2p(tiff_dir, tmp_path / "output")

    def test_successful_run_with_mock(self, tmp_path):
        """Mocked run_s2p creates plane0 with required files."""
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "data_XYT.tif").write_bytes(b"\x00")
        output_dir = tmp_path / "output"

        mock_suite2p = MagicMock()

        def fake_run_s2p(db, settings):
            """Simulate Suite2p 1.0 creating plane0/ with required files."""
            s2p_dir = Path(db["save_path0"]) / "suite2p" / "plane0"
            s2p_dir.mkdir(parents=True)
            np.save(s2p_dir / "F.npy", np.zeros((5, 100)))
            np.save(s2p_dir / "Fneu.npy", np.zeros((5, 100)))
            np.save(s2p_dir / "iscell.npy", np.ones((5, 2)))
            np.save(
                s2p_dir / "stat.npy",
                np.array([{"ypix": np.array([0]), "xpix": np.array([0])}] * 5, dtype=object),
                allow_pickle=True,
            )
            np.save(s2p_dir / "ops.npy", {"fs": 9.6, "Ly": 64, "Lx": 64})

        mock_suite2p.run_s2p = fake_run_s2p

        with patch.dict("sys.modules", {"suite2p": mock_suite2p}):
            # Pass fps explicitly so the test does not depend on timestamps.h5.
            result = run_suite2p(tiff_dir, output_dir, fps=9.6)

        assert result == output_dir / "suite2p"
        assert (result / "plane0" / "F.npy").exists()
        assert (result / "plane0" / "Fneu.npy").exists()
        assert (result / "plane0" / "iscell.npy").exists()

    def test_ops_overrides(self, tmp_path):
        """ops_overrides are deep-merged into settings."""
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "image.tif").write_bytes(b"\x00")
        output_dir = tmp_path / "output"

        mock_suite2p = MagicMock()
        # default_settings returns a real nested dict so deep_update works
        mock_suite2p.default_settings.return_value = {
            "fs": 29.97,
            "tau": 1.0,
            "run": {"do_deconvolution": False},
            "io": {"delete_bin": True},
            "registration": {
                "nonrigid": True,
                "block_size": (128, 128),
                "batch_size": 100,
                "maxregshift": 0.1,
                "smooth_sigma": 1.15,
                "th_badframes": 1.0,
                "subpixel": 10,
            },
            "detection": {
                "threshold_scaling": 1.0,
                "max_overlap": 0.75,
                "sparsery_settings": {"highpass_neuropil": 25},
            },
            "extraction": {
                "batch_size": 500,
                "neuropil_extract": True,
                "neuropil_coefficient": 0.7,
                "inner_neuropil_radius": 2,
                "min_neuropil_pixels": 350,
                "allow_overlap": False,
            },
            "classification": {"use_builtin_classifier": True},
        }
        captured = {}

        def fake_run_s2p(db, settings):
            captured["db"] = db
            captured["settings"] = settings
            s2p_dir = Path(db["save_path0"]) / "suite2p" / "plane0"
            s2p_dir.mkdir(parents=True)
            for name in ("F.npy", "Fneu.npy", "iscell.npy", "stat.npy", "ops.npy"):
                np.save(s2p_dir / name, np.zeros(1))

        mock_suite2p.run_s2p = fake_run_s2p

        with patch.dict("sys.modules", {"suite2p": mock_suite2p}):
            run_suite2p(tiff_dir, output_dir, ops_overrides={"tau": 2.0}, fps=9.6)

        assert captured["settings"]["tau"] == 2.0
        assert captured["settings"]["fs"] == 9.6  # explicit fps preserved

    def test_db_contains_paths(self, tmp_path):
        """db dict passed to run_s2p contains the right paths."""
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "image.tif").write_bytes(b"\x00")
        output_dir = tmp_path / "output"

        mock_suite2p = MagicMock()
        captured = {}

        def fake_run_s2p(db, settings):
            captured["db"] = db
            s2p_dir = Path(db["save_path0"]) / "suite2p" / "plane0"
            s2p_dir.mkdir(parents=True)
            for name in ("F.npy", "Fneu.npy", "iscell.npy", "stat.npy", "ops.npy"):
                np.save(s2p_dir / name, np.zeros(1))

        mock_suite2p.run_s2p = fake_run_s2p

        with patch.dict("sys.modules", {"suite2p": mock_suite2p}):
            run_suite2p(tiff_dir, output_dir, fps=9.6)

        assert str(tiff_dir) in captured["db"]["data_path"]
        assert captured["db"]["save_path0"] == str(output_dir)
        assert captured["db"]["nplanes"] == 1
        assert captured["db"]["nchannels"] == 1

    def test_missing_plane0_raises_runtime(self, tmp_path):
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "data.tif").write_bytes(b"\x00")
        output_dir = tmp_path / "output"

        mock_suite2p = MagicMock()
        mock_suite2p.run_s2p.return_value = None  # doesn't create plane0

        with (
            patch.dict("sys.modules", {"suite2p": mock_suite2p}),
            pytest.raises(RuntimeError, match="plane0"),
        ):
            run_suite2p(tiff_dir, output_dir, fps=9.6)

    def test_missing_output_file_raises_runtime(self, tmp_path):
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "data.tif").write_bytes(b"\x00")
        output_dir = tmp_path / "output"

        mock_suite2p = MagicMock()

        def fake_run_s2p(db, settings):
            # Create plane0 but only some files
            s2p_dir = Path(db["save_path0"]) / "suite2p" / "plane0"
            s2p_dir.mkdir(parents=True)
            np.save(s2p_dir / "F.npy", np.zeros(1))
            # Missing: Fneu.npy, iscell.npy, stat.npy, ops.npy

        mock_suite2p.run_s2p = fake_run_s2p

        with (
            patch.dict("sys.modules", {"suite2p": mock_suite2p}),
            pytest.raises(RuntimeError, match="missing"),
        ):
            run_suite2p(tiff_dir, output_dir, fps=9.6)

    def test_tiff_and_tiff_extension(self, tmp_path):
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "image.tiff").write_bytes(b"\x00")  # .tiff not .tif
        output_dir = tmp_path / "output"

        mock_suite2p = MagicMock()

        def fake_run_s2p(db, settings):
            s2p_dir = Path(db["save_path0"]) / "suite2p" / "plane0"
            s2p_dir.mkdir(parents=True)
            for name in ("F.npy", "Fneu.npy", "iscell.npy", "stat.npy", "ops.npy"):
                np.save(s2p_dir / name, np.zeros(1))

        mock_suite2p.run_s2p = fake_run_s2p

        with patch.dict("sys.modules", {"suite2p": mock_suite2p}):
            result = run_suite2p(tiff_dir, output_dir, fps=9.6)
        assert result.exists()

    def test_custom_fps(self, tmp_path):
        """Custom fps parameter is reflected in settings."""
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "data.tif").write_bytes(b"\x00")
        output_dir = tmp_path / "output"

        mock_suite2p = MagicMock()
        mock_suite2p.default_settings.return_value = {
            "fs": 29.97,
            "tau": 1.0,
            "run": {"do_deconvolution": False},
            "io": {"delete_bin": True},
            "registration": {
                "nonrigid": True,
                "block_size": (128, 128),
                "batch_size": 100,
                "maxregshift": 0.1,
                "smooth_sigma": 1.15,
                "th_badframes": 1.0,
                "subpixel": 10,
            },
            "detection": {
                "threshold_scaling": 1.0,
                "max_overlap": 0.75,
                "sparsery_settings": {"highpass_neuropil": 25},
            },
            "extraction": {
                "batch_size": 500,
                "neuropil_extract": True,
                "neuropil_coefficient": 0.7,
                "inner_neuropil_radius": 2,
                "min_neuropil_pixels": 350,
                "allow_overlap": False,
            },
            "classification": {"use_builtin_classifier": True},
        }
        captured = {}

        def fake_run_s2p(db, settings):
            captured["settings"] = settings
            s2p_dir = Path(db["save_path0"]) / "suite2p" / "plane0"
            s2p_dir.mkdir(parents=True)
            for name in ("F.npy", "Fneu.npy", "iscell.npy", "stat.npy", "ops.npy"):
                np.save(s2p_dir / name, np.zeros(1))

        mock_suite2p.run_s2p = fake_run_s2p

        with patch.dict("sys.modules", {"suite2p": mock_suite2p}):
            run_suite2p(tiff_dir, output_dir, fps=15.0)

        assert captured["settings"]["fs"] == 15.0


# ---------------------------------------------------------------------------
# tau_for_indicator
# ---------------------------------------------------------------------------


class TestTauForIndicator:
    def test_known_gcamps(self):
        from hm2p.extraction.run_suite2p import INDICATOR_TAU

        for name, expected in INDICATOR_TAU.items():
            assert tau_for_indicator(name) == expected

    def test_gcamps6s_value(self):
        assert tau_for_indicator("GCaMP6s") == 1.5

    def test_gcamps6f_value(self):
        assert tau_for_indicator("GCaMP6f") == 0.4

    def test_gcamps8f_value(self):
        assert tau_for_indicator("GCaMP8f") == 0.2

    def test_unknown_returns_default(self):
        result = tau_for_indicator("SomeNewIndicator")
        assert result == 1.0  # _INDICATOR_TAU_DEFAULT

    def test_unknown_logs_warning(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="hm2p.extraction.run_suite2p"):
            tau_for_indicator("FakeGCaMP99x")
        assert "FakeGCaMP99x" in caplog.text
        assert "default tau" in caplog.text.lower() or "using default" in caplog.text.lower()

    def test_empty_string_returns_default(self):
        result = tau_for_indicator("")
        assert result == 1.0

    def test_case_sensitive(self):
        # Lookup is case-sensitive; lowercase should fall back to default.
        result = tau_for_indicator("gcamps6s")
        assert result == 1.0


# ---------------------------------------------------------------------------
# fps_from_timestamps
# ---------------------------------------------------------------------------


def _write_timestamps_h5(path: Path, frame_times: np.ndarray) -> None:
    """Write a minimal timestamps.h5 for testing."""
    from hm2p.io.hdf5 import write_h5

    write_h5(path, {"frame_times_imaging": frame_times}, attrs={})


class TestFpsFromTimestamps:
    def test_uniform_10hz(self, tmp_path):
        """10 Hz uniform timestamps → fps ~ 10.0."""
        ts_path = tmp_path / "timestamps.h5"
        frame_times = np.arange(100) / 10.0  # 100 frames at 10 Hz
        _write_timestamps_h5(ts_path, frame_times)
        fps = fps_from_timestamps(ts_path)
        np.testing.assert_allclose(fps, 10.0, rtol=1e-4)

    def test_uniform_9p6hz(self, tmp_path):
        """9.6 Hz uniform timestamps → fps ~ 9.6."""
        ts_path = tmp_path / "timestamps.h5"
        frame_times = np.arange(200) / 9.6
        _write_timestamps_h5(ts_path, frame_times)
        fps = fps_from_timestamps(ts_path)
        np.testing.assert_allclose(fps, 9.6, rtol=1e-3)

    def test_missing_file_raises(self, tmp_path):
        """Missing timestamps.h5 raises (no silent 29.97 Hz default)."""
        with pytest.raises(FileNotFoundError):
            fps_from_timestamps(tmp_path / "nonexistent.h5")

    def test_fewer_than_2_frames_raises(self, tmp_path):
        ts_path = tmp_path / "timestamps.h5"
        _write_timestamps_h5(ts_path, np.array([0.0]))
        with pytest.raises(ValueError):
            fps_from_timestamps(ts_path)

    def test_returns_float(self, tmp_path):
        ts_path = tmp_path / "timestamps.h5"
        _write_timestamps_h5(ts_path, np.linspace(0, 10, 100))
        fps = fps_from_timestamps(ts_path)
        assert isinstance(fps, float)

    def test_jittered_timestamps(self, tmp_path):
        """Slightly jittered timestamps: mean fps should be close to nominal."""
        rng = np.random.default_rng(0)
        nominal_dt = 1.0 / 9.6
        dt = nominal_dt + rng.standard_normal(199) * 0.0001  # 0.1 ms jitter
        frame_times = np.concatenate([[0.0], np.cumsum(dt)])
        ts_path = tmp_path / "timestamps.h5"
        _write_timestamps_h5(ts_path, frame_times)
        fps = fps_from_timestamps(ts_path)
        np.testing.assert_allclose(fps, 9.6, rtol=0.01)

    def test_robust_to_single_dropped_frame(self, tmp_path):
        """QA 1.8: median ISI estimator is unbiased by a single dropped frame.

        Construct a 9.6 Hz train with one dropped frame in the middle (so
        one ISI is doubled). The previous mean-of-reciprocals estimator
        was biased high by Jensen's inequality plus the heavy-tailed ISI
        distribution that dropped frames produce. Median ISI is robust
        to that outlier.
        """
        nominal_dt = 1.0 / 9.6
        n = 200
        dt = np.full(n - 1, nominal_dt)
        # Drop one frame: double the ISI at index 100.
        dt[100] = 2.0 * nominal_dt
        frame_times = np.concatenate([[0.0], np.cumsum(dt)])
        ts_path = tmp_path / "timestamps.h5"
        _write_timestamps_h5(ts_path, frame_times)
        fps = fps_from_timestamps(ts_path)
        # Median ISI keeps 9.6 Hz exactly; the dropped frame is a single
        # outlier in 199 ISIs.
        np.testing.assert_allclose(fps, 9.6, rtol=1e-6)

    def test_estimator_matches_calcium_run_convention(self, tmp_path):
        """fps_from_timestamps must use the same estimator as calcium/run.py.

        Both pipeline stages must agree on the per-session fps. ``calcium/run``
        uses ``1 / median(diff(frame_times))``; this regression check pins
        the same convention here.
        """
        rng = np.random.default_rng(1)
        nominal_dt = 1.0 / 9.6
        # 1 ms jitter — Jensen bias on mean-of-reciprocals is then
        # noticeable at 4 dp, larger than the median estimator's noise.
        dt = nominal_dt + rng.standard_normal(499) * 0.001
        dt = np.clip(dt, 0.001, None)  # keep positive
        frame_times = np.concatenate([[0.0], np.cumsum(dt)])
        ts_path = tmp_path / "timestamps.h5"
        _write_timestamps_h5(ts_path, frame_times)
        fps = fps_from_timestamps(ts_path)
        # Both stages share this convention.
        expected = 1.0 / float(np.median(np.diff(frame_times)))
        np.testing.assert_allclose(fps, expected, rtol=1e-9)


# ---------------------------------------------------------------------------
# run_suite2p — indicator + timestamps_h5 wiring
# ---------------------------------------------------------------------------


class TestRunSuite2pWiring:
    """Tests for per-session fps/tau resolution inside run_suite2p."""

    def _make_tiffs(self, tmp_path):
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "data.tif").write_bytes(b"\x00")
        return tiff_dir

    def _make_mock_suite2p(self, captured: dict):
        mock = MagicMock()
        # Return a real dict so deep_update and key access work correctly.
        mock.default_settings.return_value = {
            "fs": 9.6,
            "tau": 1.0,
            "run": {"do_deconvolution": False},
            "io": {"delete_bin": True},
            "registration": {
                "nonrigid": True,
                "block_size": (96, 96),
                "batch_size": 100,
                "maxregshift": 0.15,
                "smooth_sigma": 1.15,
                "th_badframes": 1.0,
                "subpixel": 10,
            },
            "detection": {
                "threshold_scaling": 1.0,
                "max_overlap": 0.75,
                "sparsery_settings": {"highpass_neuropil": 25},
            },
            "extraction": {
                "batch_size": 500,
                "neuropil_extract": True,
                "neuropil_coefficient": 0.7,
                "inner_neuropil_radius": 2,
                "min_neuropil_pixels": 350,
                "allow_overlap": False,
            },
            "classification": {"use_builtin_classifier": True},
        }

        def fake_run_s2p(db, settings):
            captured["settings"] = settings
            captured["db"] = db
            s2p_dir = Path(db["save_path0"]) / "suite2p" / "plane0"
            s2p_dir.mkdir(parents=True)
            for name in ("F.npy", "Fneu.npy", "iscell.npy", "stat.npy", "ops.npy"):
                np.save(s2p_dir / name, np.zeros(1))

        mock.run_s2p = fake_run_s2p
        return mock

    def test_fps_read_from_timestamps_h5(self, tmp_path):
        """fps is read from timestamps.h5 when not supplied explicitly."""
        tiff_dir = self._make_tiffs(tmp_path)
        ts_path = tmp_path / "timestamps.h5"
        # Write 9.6 Hz uniform timestamps.
        _write_timestamps_h5(ts_path, np.arange(500) / 9.6)

        captured: dict = {}
        mock = self._make_mock_suite2p(captured)

        with patch.dict("sys.modules", {"suite2p": mock}):
            run_suite2p(tiff_dir, tmp_path / "out", timestamps_h5=ts_path)

        np.testing.assert_allclose(captured["settings"]["fs"], 9.6, rtol=0.01)

    def test_explicit_fps_overrides_timestamps(self, tmp_path):
        """Explicit fps= overrides reading from timestamps.h5."""
        tiff_dir = self._make_tiffs(tmp_path)
        ts_path = tmp_path / "timestamps.h5"
        _write_timestamps_h5(ts_path, np.arange(500) / 9.6)

        captured: dict = {}
        mock = self._make_mock_suite2p(captured)

        with patch.dict("sys.modules", {"suite2p": mock}):
            run_suite2p(tiff_dir, tmp_path / "out", fps=15.0, timestamps_h5=ts_path)

        assert captured["settings"]["fs"] == 15.0

    def test_indicator_sets_tau(self, tmp_path):
        """indicator='GCaMP6f' → tau=0.4 in settings."""
        tiff_dir = self._make_tiffs(tmp_path)
        captured: dict = {}
        mock = self._make_mock_suite2p(captured)

        with patch.dict("sys.modules", {"suite2p": mock}):
            run_suite2p(
                tiff_dir, tmp_path / "out", fps=9.6, indicator="GCaMP6f", profile="2026-10"
            )

        assert captured["settings"]["tau"] == pytest.approx(0.4)

    def test_october_2026_profile_defaults_to_gcamp6s(self, tmp_path):
        """Profile "2026-10" without an indicator: tau 1.5, as in the stored runs."""
        tiff_dir = self._make_tiffs(tmp_path)
        captured: dict = {}
        mock = self._make_mock_suite2p(captured)

        with patch.dict("sys.modules", {"suite2p": mock}):
            run_suite2p(tiff_dir, tmp_path / "out", fps=9.6, profile="2026-10")

        assert captured["settings"]["tau"] == pytest.approx(1.5)
        assert captured["settings"]["registration"]["block_size"] == (96, 96)
        assert captured["settings"]["extraction"]["min_neuropil_pixels"] == 350
        assert captured["settings"]["classification"]["use_builtin_classifier"] is True
        assert "keep_movie_raw" not in captured["db"]
        assert not (tiff_dir / "bad_frames.npy").exists()

    def test_default_profile_is_the_legacy_one(self, tmp_path):
        """No profile given: the legacy ops file and overrides, whatever the indicator."""
        tiff_dir = self._make_tiffs(tmp_path)
        captured: dict = {}
        mock = self._make_mock_suite2p(captured)

        with patch.dict("sys.modules", {"suite2p": mock}):
            run_suite2p(
                tiff_dir,
                tmp_path / "out",
                fps=9.6,
                indicator="GCaMP6s",
                bad_frames=[(3, 6), (5, 8)],
            )

        got = captured["settings"]
        assert got["tau"] == pytest.approx(0.7)
        assert got["fs"] == 9.6
        assert got["run"]["do_deconvolution"] is False and got["io"]["delete_bin"] is True
        reg = got["registration"]
        assert reg["block_size"] == (32, 32) and reg["maxregshift"] == 0.3
        assert reg["two_step_registration"] is True and reg["nimg_init"] == 300
        assert reg["spatial_taper"] == pytest.approx(3.45)
        det = got["detection"]
        assert det["algorithm"] == "sparsery" and det["denoise"] is True
        assert det["block_size"] == (16, 16) and det["nbins"] == 20000
        assert det["sparsery_settings"] == {
            "highpass_neuropil": 25,
            "spatial_scale": 0,
            "max_ROIs": 25000,
        }
        assert "anatomical_only" not in det and "anatomical_only" not in got
        assert got["extraction"]["min_neuropil_pixels"] == 100
        assert captured["db"]["keep_movie_raw"] is True
        assert got["classification"]["use_builtin_classifier"] is False
        assert got["classification"]["classifier_path"].endswith("classifier_soma.npy")
        np.testing.assert_array_equal(np.load(tiff_dir / "bad_frames.npy"), [3, 4, 5, 6, 7])

    def test_overrides_are_applied_after_the_profile(self, tmp_path):
        tiff_dir = self._make_tiffs(tmp_path)
        captured: dict = {}
        mock = self._make_mock_suite2p(captured)

        with patch.dict("sys.modules", {"suite2p": mock}):
            run_suite2p(
                tiff_dir,
                tmp_path / "out",
                fps=9.6,
                ops_overrides={"run": {"do_registration": 0}, "io": {"delete_bin": False}},
            )

        assert captured["settings"]["run"] == {"do_deconvolution": False, "do_registration": 0}
        assert captured["settings"]["io"]["delete_bin"] is False
        assert captured["settings"]["registration"]["block_size"] == (32, 32)
        # registration is off: the frames must go to the registered binary, so the raw
        # movie is not kept although the legacy profile asks for it
        assert captured["db"]["keep_movie_raw"] is False

    def test_unknown_profile(self, tmp_path):
        with pytest.raises(ValueError, match="unknown settings profile"):
            run_suite2p(self._make_tiffs(tmp_path), tmp_path / "out", fps=9.6, profile="new")
        with pytest.raises(ValueError, match="unknown settings profile"):
            default_settings(profile="new")
        with pytest.raises(ValueError, match="unknown settings profile"):
            rs.profile_db("new")


# ---------------------------------------------------------------------------
# Legacy ops file -> Suite2p 1.1 settings
# ---------------------------------------------------------------------------


class TestLegacyOps:
    def test_file_and_code_overrides(self):
        ops = rs.load_legacy_ops()
        # from the file
        assert ops["suite2p_version"] == "0.9.2"
        assert ops["diameter"] == 12 and ops["nimg_init"] == 300 and ops["neucoeff"] == 0.7
        assert ops["spatial_hp_detect"] == 25 and ops["high_pass"] == 100.0
        # set by the legacy code on top of the file (the file has 1.0, 0.1, [128, 128], 350)
        assert ops["tau"] == 0.7 and ops["maxregshift"] == 0.3
        assert ops["block_size"] == [32, 32] and ops["min_neuropil_pixels"] == 100
        assert ops["two_step_registration"] is True and ops["keep_movie_raw"] is True
        assert ops["denoise"] is True and ops["nbinned"] == 20000 and ops["max_iterations"] == 100

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="legacy Suite2p ops file"):
            rs.load_legacy_ops(tmp_path / "none.npy")

    def test_other_file(self, tmp_path):
        np.save(tmp_path / "ops.npy", {"tau": 2.0, "diameter": 9})
        ops = rs.load_legacy_ops(tmp_path / "ops.npy")
        assert ops["diameter"] == 9 and ops["tau"] == 0.7  # the code override wins

    def test_every_key_of_the_file_is_accounted_for(self):
        """No value of the ops file is dropped without a stated reason."""
        ops = rs.load_legacy_ops()
        known = set(rs.LEGACY_MAPPED) | set(rs.LEGACY_NOT_APPLIED) | set(rs.LEGACY_NO_COUNTERPART)
        assert set(ops) - known == set()
        assert set(rs.LEGACY_MAPPED) <= set(ops)
        assert set(rs.LEGACY_MAPPED) & set(rs.LEGACY_NO_COUNTERPART) == set()
        # every override of the legacy code is either mapped or explained
        assert set(rs.LEGACY_CODE_OVERRIDES) <= known


class TestLegacySettings:
    OPS = {
        "tau": 0.7, "diameter": 12, "nimg_init": 300, "maxregshift": 0.3, "do_bidiphase": False,
        "bidiphase": 0.0, "nonrigid": True, "maxregshiftNR": 5.0, "block_size": [32, 32],
        "smooth_sigma_time": 0.0, "smooth_sigma": 1.15, "th_badframes": 1.0, "snr_thresh": 1.2,
        "subpixel": 10, "two_step_registration": True, "sparse_mode": True, "denoise": True,
        "nbinned": 20000, "high_pass": 100.0, "threshold_scaling": 1.0, "max_overlap": 0.75,
        "spatial_hp_detect": 25, "spatial_scale": 0, "max_iterations": 100, "connected": True,
        "smooth_masks": True, "preclassify": 0.0, "neucoeff": 0.7, "inner_neuropil_radius": 2,
        "min_neuropil_pixels": 100, "allow_overlap": False, "keep_movie_raw": True,
        "spatial_taper": 40.0,
    }  # fmt: skip

    def test_mapping(self):
        settings, db = rs.legacy_settings(self.OPS)
        assert db == {"keep_movie_raw": True}
        assert settings["tau"] == 0.7 and settings["diameter"] == [12.0, 12.0]
        reg = settings["registration"]
        assert reg["block_size"] == (32, 32) and reg["maxregshiftNR"] == 5
        assert reg["maxregshift"] == 0.3 and reg["nimg_init"] == 300
        assert reg["two_step_registration"] is True and reg["nonrigid"] is True
        # the edge taper is 3 * smooth_sigma as in 0.12 for two-photon data, not the file's 40
        assert reg["spatial_taper"] == pytest.approx(3.45)
        det = settings["detection"]
        assert det["algorithm"] == "sparsery" and det["nbins"] == 20000
        assert det["highpass_time"] == 100 and isinstance(det["highpass_time"], int)
        assert det["denoise"] is True and det["block_size"] == (16, 16)
        assert det["sparsery_settings"]["max_ROIs"] == 25000
        assert det["sparsery_settings"]["highpass_neuropil"] == 25
        assert det["sourcery_settings"] == {
            "connected": True, "max_iterations": 100, "smooth_masks": True,
        }  # fmt: skip
        assert settings["extraction"] == {
            "neuropil_coefficient": 0.7, "inner_neuropil_radius": 2,
            "min_neuropil_pixels": 100, "allow_overlap": False,
        }  # fmt: skip
        assert settings["classification"] == {"preclassify": 0.0}

    def test_variants(self):
        ops = dict(
            self.OPS, sparse_mode=False, denoise=False, block_size=[128, 96], max_iterations=20
        )
        settings, _ = rs.legacy_settings(ops)
        assert settings["detection"]["algorithm"] == "sourcery"
        assert "block_size" not in settings["detection"]
        assert settings["detection"]["sparsery_settings"]["max_ROIs"] == 5000
        assert settings["registration"]["block_size"] == (128, 96)
        on = rs.legacy_settings(dict(ops, denoise=True))[0]
        assert on["detection"]["block_size"] == (64, 48)

    def test_missing_key(self):
        ops = dict(self.OPS)
        del ops["nbinned"]
        with pytest.raises(KeyError):
            rs.legacy_settings(ops)

    def test_only_mapped_keys_are_read(self):
        only = {k: self.OPS[k] for k in rs.LEGACY_MAPPED}
        assert rs.legacy_settings(only) == rs.legacy_settings(self.OPS)

    def test_profile_db(self):
        assert rs.profile_db() == {"keep_movie_raw": True}
        assert rs.profile_db("legacy", dict(self.OPS, keep_movie_raw=False)) == {
            "keep_movie_raw": False
        }
        assert rs.profile_db("2026-10") == {}

    def test_default_settings_without_suite2p(self):
        with patch.dict("sys.modules", {"suite2p": None}):
            assert default_settings(fps=9.77) == {"fs": 9.77, "tau": 0.7}
            assert default_settings(fps=9.77, tau=1.2) == {"fs": 9.77, "tau": 1.2}
            assert default_settings(fps=9.77, legacy_ops=dict(self.OPS, tau=0.9)) == {
                "fs": 9.77,
                "tau": 0.9,
            }
            assert default_settings(fps=9.77, profile="2026-10") == {"fs": 9.77, "tau": 1.0}


class TestBadFrames:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("16840-18000", [(16840, 18000)]),
            ("12561-14577;", [(12561, 14577)]),
            ("5-9; 20-30", [(5, 9), (20, 30)]),
            ("5-9,20-30", [(5, 9), (20, 30)]),
            ("", []),
            (None, []),
            ("?", []),
            ("  ", []),
        ],
    )
    def test_parse(self, text, expected):
        assert rs.parse_frame_ranges(text) == expected

    @pytest.mark.parametrize("text", ["12", "a-b", "9-5", "5-5", "1-2-3", "-4"])
    def test_parse_refuses(self, text):
        with pytest.raises(ValueError):
            rs.parse_frame_ranges(text)

    def test_write(self, tmp_path):
        assert rs.write_bad_frames(tmp_path, [(2, 5), (4, 7), (10, 12)]) == 7
        np.testing.assert_array_equal(
            np.load(tmp_path / "bad_frames.npy"), [2, 3, 4, 5, 6, 10, 11]
        )
        # frames past the end of the movie are dropped
        assert rs.write_bad_frames(tmp_path, [(8, 12)], n_frames=10) == 2
        np.testing.assert_array_equal(np.load(tmp_path / "bad_frames.npy"), [8, 9])
        # nothing bad: an earlier file is removed, none is written
        assert rs.write_bad_frames(tmp_path, []) == 0
        assert not (tmp_path / "bad_frames.npy").exists()
        assert rs.write_bad_frames(tmp_path, [(20, 30)], n_frames=10) == 0
        assert not (tmp_path / "bad_frames.npy").exists()


class TestStage1Record:
    def test_round_trip(self, tmp_path):
        path = rs.write_stage1_record(tmp_path, "legacy", 9.77, 0.7, [(3, 6), (10, 12)])
        assert path.name == rs.STAGE1_RECORD
        got = rs.read_stage1_record(tmp_path)
        assert got == {
            "profile": "legacy",
            "fs": 9.77,
            "tau": 0.7,
            "bad_frame_ranges": [[3, 6], [10, 12]],
            "scan_line_offsets": None,
            "legacy_ops_file": "ops_default.npy",
        }

    def test_other_profile_and_no_bad_frames(self, tmp_path):
        rs.write_stage1_record(tmp_path, "2026-10", 9.6, 1.5, None)
        got = rs.read_stage1_record(tmp_path)
        assert got["profile"] == "2026-10" and got["bad_frame_ranges"] == []
        assert got["legacy_ops_file"] is None

    def test_outputs_without_a_record_are_the_october_runs(self, tmp_path):
        assert rs.read_stage1_record(tmp_path) == {
            "profile": "2026-10",
            "bad_frame_ranges": [],
            "legacy_ops_file": None,
        }

    def test_run_suite2p_writes_the_record(self, request, tmp_path):
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        (tiff_dir / "data.tif").write_bytes(b"\x00")
        captured: dict = {}
        mock = TestRunSuite2pWiring()._make_mock_suite2p(captured)
        with patch.dict("sys.modules", {"suite2p": mock}):
            out = run_suite2p(tiff_dir, tmp_path / "out", fps=9.6, bad_frames=[(2, 4)])
        got = rs.read_stage1_record(out / "plane0")
        assert got["profile"] == "legacy" and got["tau"] == 0.7 and got["fs"] == 9.6
        assert got["bad_frame_ranges"] == [[2, 4]]
        # the ROI flags and frame mask are computed after classification, at the same rate
        assert request.node.flag_calls == [9.6]


class TestAlignScanLines:
    def test_suite2p_reads_a_realigned_copy_and_the_offsets_are_recorded(self, tmp_path):
        tifffile = pytest.importorskip("tifffile")
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        rng = np.random.default_rng(0)
        raw = rng.integers(100, 900, size=(8, 40, 50)).astype(np.uint16)
        tifffile.imwrite(tiff_dir / "data.tif", raw)
        captured: dict = {}
        mock = TestRunSuite2pWiring()._make_mock_suite2p(captured)
        with patch.dict("sys.modules", {"suite2p": mock}):
            out = run_suite2p(
                tiff_dir, tmp_path / "out", fps=9.6, bad_frames=[(2, 4)], align_scan_lines=True
            )
        record = rs.read_stage1_record(out / "plane0")
        assert set(record["scan_line_offsets"]) == {
            "offset_even_frames",
            "offset_odd_frames",
            "left_even_frames",
            "left_odd_frames",
        }
        # Suite2p got the copy, which is gone afterwards; the raw folder is as it was
        assert captured["db"]["data_path"] == [str(tmp_path / "out" / "scan_lines")]
        assert not (tmp_path / "out" / "scan_lines").exists()
        assert [p.name for p in tiff_dir.iterdir()] == ["data.tif"]
        np.testing.assert_array_equal(tifffile.imread(tiff_dir / "data.tif"), raw)

    def test_more_than_one_tiff_is_refused(self, tmp_path):
        tiff_dir = tmp_path / "tiffs"
        tiff_dir.mkdir()
        for name in ("a.tif", "b.tif"):
            (tiff_dir / name).write_bytes(b"0")
        with (
            patch.dict("sys.modules", {"suite2p": MagicMock()}),
            pytest.raises(ValueError, match="one TIFF"),
        ):
            run_suite2p(tiff_dir, tmp_path / "out", fps=9.6, align_scan_lines=True)
