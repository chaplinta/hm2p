"""Tests for analysis/save.py — save and load analysis results to/from HDF5."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from hm2p.analysis.run import AnalysisParams, CellResult
from hm2p.analysis.save import load_analysis_results, save_analysis_results


def _make_cell_result(roi_idx: int, n_bins: int = 36) -> CellResult:
    """Create a synthetic CellResult with realistic-looking data."""
    rng = np.random.default_rng(roi_idx)
    centers = np.linspace(5, 355, n_bins)

    def _make_hd(sig: bool = True):
        tc = rng.random(n_bins).astype(np.float64)
        return {
            "tuning_curve": tc,
            "bin_centers": centers,
            "mvl": float(rng.random() * 0.5),
            "preferred_direction": float(rng.random() * 360),
            "tuning_width": float(rng.random() * 90 + 30),
            "p_value": float(rng.random() * 0.1 if sig else rng.random()),
            "significant": sig,
        }

    def _make_place():
        return {
            "rate_map": rng.random((10, 10)),
            "occupancy_map": rng.random((10, 10)),
            "spatial_info": float(rng.random()),
            "spatial_coherence": float(rng.random()),
            "sparsity": float(rng.random()),
            "p_value": float(rng.random()),
            "significant": bool(rng.random() > 0.5),
        }

    return CellResult(
        roi_idx=roi_idx,
        activity={
            "moving_light_event_rate": float(rng.random()),
            "moving_dark_event_rate": float(rng.random()),
            "stationary_light_event_rate": float(rng.random()),
            "stationary_dark_event_rate": float(rng.random()),
            "moving_light_mean_signal": float(rng.random()),
            "moving_dark_mean_signal": float(rng.random()),
            "stationary_light_mean_signal": float(rng.random()),
            "stationary_dark_mean_signal": float(rng.random()),
            "moving_light_mean_amplitude": float(rng.random()),
            "moving_dark_mean_amplitude": float(rng.random()),
            "stationary_light_mean_amplitude": float(rng.random()),
            "stationary_dark_mean_amplitude": float(rng.random()),
            "movement_modulation": float(rng.random() * 2 - 1),
            "light_modulation": float(rng.random() * 2 - 1),
        },
        hd_all=_make_hd(True),
        hd_light=_make_hd(True),
        hd_dark=_make_hd(False),
        place_all=_make_place(),
        place_light=_make_place(),
        place_dark=_make_place(),
        hd_comparison={
            "correlation": float(rng.random()),
            "pd_shift": float(rng.random() * 30 - 15),
            "mvl_ratio_dark_over_light": float(rng.random() * 2),
        },
        place_comparison={
            "correlation": float(rng.random()),
        },
        gain={
            "gain_index": float(rng.random() * 2 - 1),
            "peak_light": float(rng.random()),
            "peak_dark": float(rng.random()),
            "dynamic_range_light": float(rng.random()),
            "dynamic_range_dark": float(rng.random()),
            "mean_rate_light": float(rng.random()),
            "mean_rate_dark": float(rng.random()),
        },
        junction={
            "act_junction_light": float(rng.random()),
            "act_corridor_light": float(rng.random()),
            "act_junction_dark": float(rng.random()),
            "act_corridor_dark": float(rng.random()),
            "mvl_junction_light": float(rng.random()),
            "mvl_corridor_light": float(rng.random()),
            "mvl_junction_dark": float(rng.random()),
            "mvl_corridor_dark": float(rng.random()),
        },
    )


class TestSaveLoad:
    """Test round-trip save and load of analysis results."""

    def test_save_creates_file(self, tmp_path: Path):
        out = tmp_path / "analysis.h5"
        results = [_make_cell_result(i) for i in range(5)]
        params = AnalysisParams()

        save_analysis_results(
            out,
            {"dff": results},
            params,
            session_id="test_session",
            n_rois=5,
            n_frames=1000,
            fps=30.0,
            signal_types_available=["dff"],
        )

        assert out.exists()
        assert out.stat().st_size > 0

    def test_round_trip(self, tmp_path: Path):
        out = tmp_path / "analysis.h5"
        n_rois = 3
        results_dff = [_make_cell_result(i) for i in range(n_rois)]
        results_events = [_make_cell_result(i + 100) for i in range(n_rois)]
        params = AnalysisParams(n_shuffles=200, hd_n_bins=36)

        save_analysis_results(
            out,
            {"dff": results_dff, "events": results_events},
            params,
            session_id="test_session",
            n_rois=n_rois,
            n_frames=500,
            fps=9.8,
            signal_types_available=["dff", "events"],
        )

        loaded = load_analysis_results(out)

        # Check metadata
        assert loaded["meta"]["session_id"] == "test_session"
        assert loaded["meta"]["n_rois"] == n_rois
        assert loaded["meta"]["fps"] == 9.8

        # Check params
        assert loaded["params"]["n_shuffles"] == 200
        assert loaded["params"]["hd_n_bins"] == 36

        # Check signal type data exists
        assert "dff" in loaded
        assert "events" in loaded

        # Check HD data
        dff_data = loaded["dff"]
        assert "hd" in dff_data
        assert "all" in dff_data["hd"]
        assert "mvl" in dff_data["hd"]["all"]
        assert len(dff_data["hd"]["all"]["mvl"]) == n_rois

        # Check activity data
        assert "activity" in dff_data
        assert "moving_light_event_rate" in dff_data["activity"]
        assert len(dff_data["activity"]["moving_light_event_rate"]) == n_rois

        # Check HD comparison
        assert "comparison" in dff_data["hd"]
        assert "correlation" in dff_data["hd"]["comparison"]
        assert len(dff_data["hd"]["comparison"]["correlation"]) == n_rois

        # Check gain modulation (H-N12)
        assert "gain" in dff_data
        assert "gain_index" in dff_data["gain"]
        assert len(dff_data["gain"]["gain_index"]) == n_rois

        # Check junction coding (H-N13)
        assert "junction" in dff_data
        assert "mvl_junction_light" in dff_data["junction"]
        assert len(dff_data["junction"]["mvl_junction_light"]) == n_rois

    def test_empty_conditions(self, tmp_path: Path):
        """Test saving results where some conditions have no data."""
        out = tmp_path / "analysis.h5"
        result = CellResult(roi_idx=0, activity={}, hd_all={}, hd_light={}, hd_dark={})
        params = AnalysisParams()

        save_analysis_results(
            out,
            {"dff": [result]},
            params,
            session_id="empty_test",
            n_rois=1,
            n_frames=100,
            fps=30.0,
            signal_types_available=["dff"],
        )

        loaded = load_analysis_results(out)
        assert loaded["meta"]["n_rois"] == 1
        assert "dff" in loaded

    def test_load_nonexistent_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_analysis_results(tmp_path / "nonexistent.h5")

    def test_multiple_signal_types(self, tmp_path: Path):
        """Test saving with all three signal types."""
        out = tmp_path / "analysis.h5"
        n = 4
        params = AnalysisParams()

        save_analysis_results(
            out,
            {
                "dff": [_make_cell_result(i) for i in range(n)],
                "deconv": [_make_cell_result(i + 10) for i in range(n)],
                "events": [_make_cell_result(i + 20) for i in range(n)],
            },
            params,
            session_id="multi_test",
            n_rois=n,
            n_frames=1000,
            fps=30.0,
            signal_types_available=["dff", "deconv", "events"],
        )

        loaded = load_analysis_results(out)
        assert "dff" in loaded
        assert "deconv" in loaded
        assert "events" in loaded

        # Each should have full structure
        for sig in ["dff", "deconv", "events"]:
            assert "hd" in loaded[sig]
            assert "place" in loaded[sig]
            assert "activity" in loaded[sig]

    def test_provenance_and_stage3_settings_are_stamped(self, tmp_path: Path):
        import h5py

        from hm2p.analysis.save import STAGE3_SETTING_KEYS

        out = tmp_path / "analysis.h5"
        save_analysis_results(
            out,
            {"dff": [_make_cell_result(0)]},
            AnalysisParams(),
            session_id="test_session",
            n_rois=1,
            n_frames=100,
            fps=30.0,
            signal_types_available=["dff"],
            dlc_provenance={"dlc_champion_id": "champ", "other": "ignored"},
            stage3_settings={
                "plausibility": "on",
                "max_dist_from_centre_mm": 100.0,
                "remaining_turn_deg": 180.0,
                "not_a_setting": 1.0,
            },
        )
        with h5py.File(out, "r") as f:
            attrs = dict(f.attrs)
        assert attrs["dlc_champion_id"] == "champ" and "other" not in attrs
        assert attrs["plausibility"] == "on"
        assert float(attrs["max_dist_from_centre_mm"]) == 100.0
        assert float(attrs["remaining_turn_deg"]) == 180.0
        assert "not_a_setting" not in attrs and "sheet_orientation_deg" not in attrs
        assert "plausibility" in STAGE3_SETTING_KEYS

    def test_no_stage3_settings_by_default(self, tmp_path: Path):
        import h5py

        out = tmp_path / "analysis.h5"
        save_analysis_results(
            out,
            {"dff": [_make_cell_result(0)]},
            AnalysisParams(),
            session_id="test_session",
            n_rois=1,
            n_frames=100,
            fps=30.0,
            signal_types_available=["dff"],
        )
        with h5py.File(out, "r") as f:
            assert "plausibility" not in f.attrs


def test_roi_info_is_stored_at_the_root(tmp_path: Path):
    import pytest

    kwargs = dict(session_id="s", n_rois=3, n_frames=10, fps=9.8, signal_types_available=["dff"])
    results = {"dff": [_make_cell_result(i) for i in range(3)]}
    info = {"roi_types": np.array([0, 1, 2], np.uint8), "roi_keep": np.array([True, False, False])}
    out = tmp_path / "a.h5"
    save_analysis_results(out, results, AnalysisParams(), roi_info=info, **kwargs)
    with h5py.File(out) as f:
        assert f["roi_keep"][:].tolist() == [True, False, False]
        assert f["roi_types"][:].tolist() == [0, 1, 2]
    assert set(load_analysis_results(out)) == {"meta", "params", "dff"}
    with pytest.raises(ValueError, match="roi_keep has length 2"):
        save_analysis_results(
            out, results, AnalysisParams(), roi_info={"roi_keep": np.ones(2, bool)}, **kwargs
        )


def test_event_source_is_stored(tmp_path: Path):
    import h5py

    out = tmp_path / "analysis.h5"
    kw = dict(session_id="s", n_rois=2, n_frames=100, fps=10.0, signal_types_available=["dff"])
    res = {"dff": [_make_cell_result(i) for i in range(2)]}
    save_analysis_results(out, res, AnalysisParams(), event_source="transients", **kw)
    with h5py.File(out) as f:
        assert f.attrs["event_source"] == "transients"
    save_analysis_results(out, res, AnalysisParams(), **kw)
    with h5py.File(out) as f:
        assert "event_source" not in f.attrs
