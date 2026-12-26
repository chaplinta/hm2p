"""Tests for hm2p.patching.run — pipeline orchestrator."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from hm2p.patching.config import PatchConfig
from hm2p.patching.run import (
    _build_cell_info,
    _build_ephys_data,
    _build_morph_data,
    _extract_active_features,
    cell_folders,
    load_metadata,
    process_cell,
    run_pca_analysis,
    run_pipeline,
    run_statistics,
)
from hm2p.patching.spike_features import Spike

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_config(tmp_path: Path) -> PatchConfig:
    """Return a PatchConfig pointing at tmp_path subdirectories."""
    for subdir in ("metadata", "ephys", "morph", "processed", "analysis"):
        (tmp_path / subdir).mkdir()
    return PatchConfig(
        metadata_dir=tmp_path / "metadata",
        ephys_dir=tmp_path / "ephys",
        morph_dir=tmp_path / "morph",
        processed_dir=tmp_path / "processed",
        analysis_dir=tmp_path / "analysis",
    )


@pytest.fixture()
def animals_csv(tmp_config: PatchConfig) -> Path:
    """Write a minimal animals.csv and return its path."""
    df = pd.DataFrame(
        {
            "animal_id": ["A001", "A002"],
            "cell_type": ["penk", "nonpenk"],
        }
    )
    p = tmp_config.metadata_dir / "animals.csv"
    df.to_csv(p, index=False)
    return p


@pytest.fixture()
def cells_csv(tmp_config: PatchConfig) -> Path:
    """Write a minimal cells.csv and return its path."""
    df = pd.DataFrame(
        {
            "cell_index": [1, 2, 3],
            "animal_id": ["A001", "A001", "A002"],
            "ephys_id": ["e001", "", "e003"],
            "good_morph": [True, False, True],
            "morph_id": ["m001", "", "m003"],
            "slice_id": ["s1", "s1", "s2"],
            "cell_slice_id": ["cs1", "cs2", "cs3"],
            "hemisphere": ["L", "L", "R"],
            "depth_slice": [100, 200, 150],
            "depth_pial": [50, 80, 60],
            "area": ["RSP", "RSP", "RSP"],
            "layer": ["5", "5", "2/3"],
        }
    )
    p = tmp_config.metadata_dir / "cells.csv"
    df.to_csv(p, index=False)
    return p


# ---------------------------------------------------------------------------
# load_metadata
# ---------------------------------------------------------------------------


class TestLoadMetadata:
    def test_merges_on_animal_id(
        self, tmp_config: PatchConfig, animals_csv: Path, cells_csv: Path
    ):
        df = load_metadata(tmp_config)
        assert len(df) == 3
        # cell_type should come from animals merge
        assert "cell_type" in df.columns
        assert df.loc[df["animal_id"] == "A001", "cell_type"].iloc[0] == "penk"

    def test_missing_animals_csv(self, tmp_config: PatchConfig, cells_csv: Path):
        with pytest.raises(FileNotFoundError, match="animals.csv"):
            load_metadata(tmp_config)

    def test_missing_cells_csv(self, tmp_config: PatchConfig, animals_csv: Path):
        with pytest.raises(FileNotFoundError, match="cells.csv"):
            load_metadata(tmp_config)

    def test_dates_stay_text_and_latin1_is_read(self, tmp_config: PatchConfig):
        meta = tmp_config.metadata_dir
        (meta / "animals.csv").write_text(
            "animal_id,date_slice,date_confocal\nA,220121,220124\nB,211217,\n"
        )
        (meta / "cells.csv").write_bytes(
            "cell_index,animal_id,slice_id,hemisphere,Orientation\n"
            "1,A,S1,L,58\xb0\n2,A,S1,R,0\xb0\n3,A,S2,L,0\xb0\n4,B,S1,,\n".encode("latin-1")
        )
        df = load_metadata(tmp_config)
        assert df["date_slice"].tolist() == ["220121"] * 3 + ["211217"]
        assert df["date_confocal"].iloc[0] == "220124"  # not 220124.0
        assert df["both_hemispheres"].tolist() == [True, True, False, False]

    def test_empty_csvs(self, tmp_config: PatchConfig):
        pd.DataFrame({"animal_id": []}).to_csv(
            tmp_config.metadata_dir / "animals.csv", index=False
        )
        pd.DataFrame({"animal_id": [], "cell_index": [], "ephys_id": []}).to_csv(
            tmp_config.metadata_dir / "cells.csv", index=False
        )
        df = load_metadata(tmp_config)
        assert len(df) == 0


# ---------------------------------------------------------------------------
# _build_cell_info
# ---------------------------------------------------------------------------


class TestBuildCellInfo:
    def test_extracts_metadata_keys(self):
        row = pd.Series(
            {
                "cell_index": 1,
                "animal_id": "A001",
                "slice_id": "s1",
                "cell_slice_id": "cs1",
                "hemisphere": "L",
                "cell_type": "penk",
                "depth_slice": 100,
                "depth_pial": 50,
                "area": "RSP",
                "layer": "5",
                "extra_col": "ignored",
            }
        )
        info = _build_cell_info(row)
        assert info["cell_index"] == 1
        assert info["animal_id"] == "A001"
        assert "extra_col" not in info

    def test_missing_keys_become_nan(self):
        row = pd.Series({"cell_index": 1})
        info = _build_cell_info(row)
        assert np.isnan(info["animal_id"])


# ---------------------------------------------------------------------------
# _build_ephys_data
# ---------------------------------------------------------------------------


class TestBuildEphysData:
    def test_with_all_protocols(self):
        iv_result = MagicMock()
        iv_result.rmp = -65.0
        iv_result.spike_counts = np.array([0, 1, 3, 5])

        passive_result = MagicMock()
        passive_result.rmp = -64.0
        passive_result.rin = 200.0
        passive_result.tau = 15.5

        rheo_result = MagicMock()
        rheo_result.rheo_current = 0.05

        sag_result = MagicMock()
        sag_result.sag_ratio = np.array([10.0, 12.0])

        protocols = {
            "iv": iv_result,
            "passive": passive_result,
            "rheobase": rheo_result,
            "sag": sag_result,
        }

        data = _build_ephys_data(protocols)
        assert data["passive"]["RMP"] == -65.0  # from the IV recording
        assert data["passive"]["rin"] == 200.0
        assert data["passive"]["tau"] == 15.5
        assert data["rheobase"] == 0.05
        assert data["max_spike_rate"] == 5.0
        assert data["passive"]["sag"] == pytest.approx(11.0)

    def test_iv_only(self):
        iv_result = MagicMock()
        iv_result.rmp = -65.0
        iv_result.spike_counts = np.array([0, 2])

        data = _build_ephys_data({"iv": iv_result})
        assert data["passive"]["RMP"] == -65.0
        assert np.isnan(data["rheobase"])
        assert data["max_spike_rate"] == 2.0

    def test_rmp_without_an_iv_recording(self):
        rheo, passive = MagicMock(rmp=-71.0, rheo_current=50.0), MagicMock(rmp=-64.0)
        assert _build_ephys_data({"passive": passive, "rheobase": rheo})["passive"]["RMP"] == -71.0
        assert _build_ephys_data({"passive": passive})["passive"]["RMP"] == -64.0

    def test_sag_that_could_not_be_measured(self):
        data = _build_ephys_data({"sag": MagicMock(sag_ratio=np.array([np.nan, np.nan]))})
        assert np.isnan(data["passive"]["sag"])

    def test_empty_protocols(self):
        data = _build_ephys_data({})
        assert np.isnan(data["rheobase"])
        assert np.isnan(data["max_spike_rate"])


# ---------------------------------------------------------------------------
# _extract_active_features
# ---------------------------------------------------------------------------


class TestExtractActiveFeatures:
    def test_no_rheobase_returns_none(self):
        assert _extract_active_features({}) is None

    def test_first_spike_of_the_rheobase_step(self):
        spike = Spike(
            peak_index=100,
            threshold_index=90,
            threshold=-40.0,
            peak=35.0,
            trough=-48.0,
            amplitude=75.0,
            half_width=1.8,
            upstroke=150.0,
            downstroke=-45.0,
            ahp=8.0,
        )
        assert _extract_active_features({"rheobase": MagicMock(first_spike=spike)}) == {
            "threshold": -40.0,
            "minVm": -48.0,
            "peakVm": 35.0,
            "maxVmSlope": 150.0,
            "minVmSlope": -45.0,
            "amplitude": 75.0,
            "maxAHP": 8.0,
            "halfWidth": 1.8,
        }


# ---------------------------------------------------------------------------
# _build_morph_data
# ---------------------------------------------------------------------------


class TestBuildMorphData:
    def test_nonexistent_dir_returns_none(self, tmp_path: Path):
        result = _build_morph_data(tmp_path / "nonexistent")
        assert result is None

    @patch("hm2p.patching.run.load_morphology")
    def test_no_soma_returns_none(self, mock_load, tmp_path: Path):
        mock_load.return_value = {"apical": MagicMock()}
        result = _build_morph_data(tmp_path)
        assert result is None

    def test_from_files(self, tmp_path: Path):
        """Tracing 100 um below a flat pia, apical up (image y runs down)."""
        surface = "".join(
            f"{i + 1} 3 {x} 0 0 1 {i if i else -1}\n" for i, x in enumerate(range(0, 401, 2))
        )
        files = {
            "Soma": "1 1 200 100 20 5 -1\n",
            "Apical_tree": "1 3 200 100 20 1 -1\n2 3 200 70 20 1 1\n3 3 200 40 20 1 2\n",
            "Basal1": "1 3 200 100 20 1 -1\n2 3 180 130 20 1 1\n",
            "Basal2": "1 3 200 100 20 1 -1\n2 3 220 130 20 1 1\n",
            "Surface": surface,
        }
        for name, text in files.items():
            (tmp_path / f"{name}.swc").write_text(text)
        out = _build_morph_data(tmp_path)
        assert out is not None
        assert out["depth_pial"] == pytest.approx(100.0)
        assert out["n_basal_trees"] == 2
        assert out["apical_stats"]["total_length"] == pytest.approx(60.0)
        assert out["apical_surface_dist"]["dist_superficial"] == pytest.approx(40.0)
        assert out["basal_surface_dist"]["dist_deep"] == pytest.approx(130.0)
        assert out["basal_stats"]["max_path_length"] == pytest.approx(np.hypot(20, 30))
        # Sholl circles are centred on the soma and given as radii.
        assert out["basal_sholl"] == {"peak_crossings": 2, "peak_distance": 1.0}
        assert out["apical_sholl"]["peak_crossings"] == 1

    def test_without_surface_or_dendrites(self, tmp_path: Path):
        (tmp_path / "Soma.swc").write_text("1 1 0 0 0 5 -1\n")
        out = _build_morph_data(tmp_path)
        assert out is not None
        assert "depth_pial" not in out
        assert out["apical_stats"] == {} and out["basal_sholl"] == {}


# ---------------------------------------------------------------------------
# cell_folders
# ---------------------------------------------------------------------------


class TestCellFolders:
    ROW = {
        "ephys_id": "SW0002 ",
        "good_morph": 1,
        "date_slice": "220121",
        "date_confocal": "220124",
        "slice_id": "S1",
        "hemisphere": "L",
        "cell_slice_id": 2,
        "both_hemispheres": True,
    }

    def test_folders(self, tmp_config: PatchConfig):
        ephys, morph = cell_folders(pd.Series(self.ROW), tmp_config)
        assert ephys == tmp_config.ephys_dir / "220121" / "SW0002"
        expected = Path("220124/220121_S1/220121_S1_L/Tracing/Cell2")
        assert morph == tmp_config.morph_dir / expected

    @pytest.mark.parametrize("ephys_id", ["", " ", np.nan])
    def test_nothing_recorded(self, tmp_config: PatchConfig, ephys_id: object):
        row = pd.Series({**self.ROW, "ephys_id": ephys_id, "good_morph": 0})
        assert cell_folders(row, tmp_config) == (None, None)


# ---------------------------------------------------------------------------
# process_cell
# ---------------------------------------------------------------------------


class TestProcessCell:
    def test_no_ephys_no_morph_returns_none(self, tmp_config: PatchConfig):
        row = pd.Series(
            {
                "cell_index": 1,
                "ephys_id": "",
                "good_morph": False,
            }
        )
        assert process_cell(row, tmp_config) is None

    def test_nan_ephys_id_no_morph(self, tmp_config: PatchConfig):
        row = pd.Series(
            {
                "cell_index": 2,
                "ephys_id": np.nan,
                "good_morph": False,
            }
        )
        assert process_cell(row, tmp_config) is None

    @patch("hm2p.patching.run.process_all_protocols")
    def test_ephys_only(self, mock_protocols, tmp_config: PatchConfig):
        iv = MagicMock()
        iv.rmp = -65.0
        iv.spike_counts = np.array([0, 1])
        mock_protocols.return_value = {"iv": iv}

        row = pd.Series(
            {
                "cell_index": 3,
                "ephys_id": "e003",
                "date_slice": "220121",
                "good_morph": False,
                "animal_id": "A001",
                "slice_id": "s1",
                "cell_slice_id": "cs1",
                "hemisphere": "L",
                "cell_type": "penk",
                "depth_slice": 100,
                "depth_pial": 50,
                "area": "RSP",
                "layer": "5",
            }
        )
        result = process_cell(row, tmp_config)
        assert result is not None
        assert result["ephys_passive_RMP"] == -65.0

    @patch("hm2p.patching.run._build_morph_data")
    def test_morph_only(self, mock_morph, tmp_config: PatchConfig):
        mock_morph.return_value = {
            "apical_stats": {"total_length": 500.0},
            "basal_stats": {},
            "apical_sholl": {"peak_crossings": 10, "peak_distance": 100.0},
            "basal_sholl": {},
            "apical_surface_dist": {},
            "basal_surface_dist": {},
            "n_basal_trees": 0,
        }
        row = pd.Series(
            {
                "cell_index": 4,
                "ephys_id": "",
                "good_morph": True,
                "date_slice": "220121",
                "date_confocal": "220124",
                "animal_id": "A002",
                "slice_id": "s2",
                "cell_slice_id": "cs4",
                "hemisphere": "R",
                "cell_type": "nonpenk",
                "depth_slice": 150,
                "depth_pial": 60,
                "area": "RSP",
                "layer": "2/3",
            }
        )
        result = process_cell(row, tmp_config)
        assert result is not None
        assert result["morph_api_shlpeakcr"] == 10

    @patch("hm2p.patching.run.process_all_protocols")
    def test_ephys_exception_doesnt_crash(self, mock_protocols, tmp_config: PatchConfig, caplog):
        mock_protocols.side_effect = RuntimeError("disk failure")
        row = pd.Series(
            {
                "cell_index": 5,
                "ephys_id": "e005",
                "date_slice": "220121",
                "good_morph": False,
                "animal_id": "A001",
            }
        )
        with caplog.at_level(logging.ERROR):
            result = process_cell(row, tmp_config)
        # No data extracted, returns None
        assert result is None

    @patch("hm2p.patching.run._build_morph_data")
    def test_morph_exception_doesnt_crash(self, mock_morph, tmp_config: PatchConfig, caplog):
        mock_morph.side_effect = ValueError("corrupt SWC")
        row = pd.Series(
            {
                "cell_index": 6,
                "ephys_id": "",
                "good_morph": True,
                "date_slice": "220121",
                "date_confocal": "220124",
                "slice_id": "s1",
                "hemisphere": "L",
                "cell_slice_id": 1,
                "animal_id": "A001",
            }
        )
        with caplog.at_level(logging.ERROR):
            result = process_cell(row, tmp_config)
        assert result is None


# ---------------------------------------------------------------------------
# run_pipeline
# ---------------------------------------------------------------------------


class TestRunPipeline:
    @patch("hm2p.patching.run.process_cell")
    @patch("hm2p.patching.run.load_metadata")
    def test_full_orchestration(self, mock_meta, mock_process, tmp_config: PatchConfig):
        mock_meta.return_value = pd.DataFrame(
            {
                "cell_index": [1, 2],
                "animal_id": ["A001", "A002"],
            }
        )
        # First cell returns metrics, second returns None
        mock_process.side_effect = [
            {"cell_index": 1, "animal_id": "A001", "ephys_passive_RMP": -65.0},
            None,
        ]

        df = run_pipeline(tmp_config)
        assert len(df) == 1
        assert df.iloc[0]["ephys_passive_RMP"] == -65.0
        assert (tmp_config.analysis_dir / "metrics.csv").exists()

    @patch("hm2p.patching.run.process_cell")
    @patch("hm2p.patching.run.load_metadata")
    def test_empty_metadata(self, mock_meta, mock_process, tmp_config: PatchConfig):
        mock_meta.return_value = pd.DataFrame(columns=["cell_index", "animal_id"])
        df = run_pipeline(tmp_config)
        assert len(df) == 0
        mock_process.assert_not_called()

    @patch("hm2p.patching.run.process_cell")
    @patch("hm2p.patching.run.load_metadata")
    def test_exception_in_one_cell_doesnt_crash(
        self, mock_meta, mock_process, tmp_config: PatchConfig
    ):
        mock_meta.return_value = pd.DataFrame(
            {
                "cell_index": [1, 2, 3],
                "animal_id": ["A001", "A002", "A003"],
            }
        )
        mock_process.side_effect = [
            {"cell_index": 1, "ephys_passive_RMP": -65.0},
            RuntimeError("boom"),
            {"cell_index": 3, "ephys_passive_RMP": -70.0},
        ]

        df = run_pipeline(tmp_config)
        # Cell 2 failed but 1 and 3 should be in the table
        assert len(df) == 2

    @patch("hm2p.patching.run.process_cell")
    @patch("hm2p.patching.run.load_metadata")
    def test_all_cells_return_none(self, mock_meta, mock_process, tmp_config: PatchConfig):
        mock_meta.return_value = pd.DataFrame(
            {"cell_index": [1, 2], "animal_id": ["A001", "A002"]}
        )
        mock_process.return_value = None
        df = run_pipeline(tmp_config)
        assert len(df) == 0

    @patch("hm2p.patching.run.process_cell")
    @patch("hm2p.patching.run.load_metadata")
    def test_saves_csv(self, mock_meta, mock_process, tmp_config: PatchConfig):
        mock_meta.return_value = pd.DataFrame({"cell_index": [1], "animal_id": ["A001"]})
        mock_process.return_value = {
            "cell_index": 1,
            "animal_id": "A001",
            "ephys_passive_RMP": -65.0,
        }
        run_pipeline(tmp_config)
        csv_path = tmp_config.analysis_dir / "metrics.csv"
        assert csv_path.exists()
        saved = pd.read_csv(csv_path)
        assert len(saved) == 1

    @patch("hm2p.patching.run.process_cell")
    def test_given_cells_without_saving(self, mock_process, tmp_config: PatchConfig):
        mock_process.return_value = {"cell_index": 7, "animal_id": "A"}
        some = pd.DataFrame({"cell_index": [7], "animal_id": ["A"]})
        assert len(run_pipeline(tmp_config, some, save=False)) == 1
        assert not (tmp_config.analysis_dir / "metrics.csv").exists()


# ---------------------------------------------------------------------------
# run_statistics
# ---------------------------------------------------------------------------


class TestRunStatistics:
    @patch("hm2p.patching.statistics", create=True)
    def test_saves_both_files(self, mock_stats_module, tmp_config: PatchConfig):
        mock_summary = pd.DataFrame({"metric": ["RMP"], "mean": [-65.0]})
        mock_mw = pd.DataFrame({"metric": ["RMP"], "pvalue": [0.05]})
        mock_stats_module.compute_summary_stats = MagicMock(return_value=mock_summary)
        mock_stats_module.mann_whitney_comparison = MagicMock(return_value=mock_mw)

        metrics_df = pd.DataFrame({"ephys_passive_RMP": [-65.0, -70.0]})

        with patch.dict(
            "sys.modules",
            {"hm2p.patching.statistics": mock_stats_module},
        ):
            run_statistics(metrics_df, tmp_config)

        assert (tmp_config.analysis_dir / "summary_stats.csv").exists()
        assert (tmp_config.analysis_dir / "mannwhitney.csv").exists()


# ---------------------------------------------------------------------------
# run_pca_analysis
# ---------------------------------------------------------------------------


class TestRunPcaAnalysis:
    @staticmethod
    def _table() -> pd.DataFrame:
        rng = np.random.default_rng(0)
        cols = ["ephys_passive_RMP", "ephys_passive_rin", "morph_api_width", "morph_api_len"]
        df = pd.DataFrame(rng.normal(size=(8, 4)), columns=cols)
        df.insert(0, "cell_index", range(1, 9))
        df.insert(1, "cell_type", ["penkpos", "penkneg"] * 4)
        df.loc[2, "morph_api_width"] = np.nan
        return df

    def test_scores_keep_the_cell_they_belong_to(self, tmp_config: PatchConfig):
        run_pca_analysis(self._table(), tmp_config)
        out = tmp_config.analysis_dir / "pca"
        ephys = pd.read_csv(out / "pca_ephys.csv")
        assert ephys["cell_index"].tolist() == list(range(1, 9))
        combined = pd.read_csv(out / "pca_all.csv")
        assert combined["cell_index"].tolist() == [1, 2, 4, 5, 6, 7, 8]
        assert {"cell_type", "PC1"} <= set(combined.columns)
        loadings = pd.read_csv(out / "pca_all_loadings.csv")
        assert "morph_api_len" not in set(loadings["metric"])  # follows the imaged range
        assert set(loadings["metric"]) == {
            "ephys_passive_RMP",
            "ephys_passive_rin",
            "morph_api_width",
        }
        variance = pd.read_csv(out / "pca_ephys_variance.csv")
        assert variance["explained_variance"].sum() == pytest.approx(1.0)

    def test_a_subset_without_data_does_not_stop_the_others(self, tmp_config: PatchConfig):
        table = self._table()
        table["morph_api_width"] = np.nan
        run_pca_analysis(table, tmp_config)
        out = tmp_config.analysis_dir / "pca"
        assert (out / "pca_ephys.csv").exists()
        assert not (out / "pca_morph.csv").exists()

    def test_missing_columns_are_skipped(self, tmp_config: PatchConfig):
        run_pca_analysis(self._table().filter(regex="cell|ephys"), tmp_config)
        assert not (tmp_config.analysis_dir / "pca" / "pca_morph.csv").exists()
