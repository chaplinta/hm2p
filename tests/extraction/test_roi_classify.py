"""Tests for hm2p.extraction.roi_classify."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hm2p.extraction.roi_classify import _write_outputs


class TestWriteOutputs:
    def test_writes_all_files(self, tmp_path: Path) -> None:
        labels = np.array([0, 1, 2, 1, 0], dtype=np.int8)
        probs = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.05, 0.9, 0.05],
                [0.85, 0.1, 0.05],
            ],
            dtype=np.float32,
        )

        _write_outputs(tmp_path, labels, probs)

        assert (tmp_path / "roi_class.npy").exists()
        assert (tmp_path / "roi_class_prob.npy").exists()
        assert (tmp_path / "iscell.npy").exists()

    def test_roi_class_values(self, tmp_path: Path) -> None:
        labels = np.array([0, 1, 2], dtype=np.int8)
        probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]], dtype=np.float32)
        _write_outputs(tmp_path, labels, probs)

        loaded = np.load(tmp_path / "roi_class.npy")
        np.testing.assert_array_equal(loaded, labels)

    def test_iscell_soma_only(self, tmp_path: Path) -> None:
        """iscell marks only soma (label=1) as cells."""
        labels = np.array([0, 1, 2, 1, 0], dtype=np.int8)
        probs = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.05, 0.9, 0.05],
                [0.85, 0.1, 0.05],
            ],
            dtype=np.float32,
        )
        _write_outputs(tmp_path, labels, probs)

        iscell = np.load(tmp_path / "iscell.npy")
        assert iscell.shape == (5, 2)
        # Only soma (indices 1, 3) should be marked as cell
        assert iscell[0, 0] == 0.0  # artefact
        assert iscell[1, 0] == 1.0  # soma
        assert iscell[2, 0] == 0.0  # dendrite
        assert iscell[3, 0] == 1.0  # soma
        assert iscell[4, 0] == 0.0  # artefact
        # Column 1 is P(soma)
        assert iscell[1, 1] == pytest.approx(0.8)
        assert iscell[3, 1] == pytest.approx(0.9)

    def test_empty_rois(self, tmp_path: Path) -> None:
        labels = np.array([], dtype=np.int8)
        probs = np.zeros((0, 3), dtype=np.float32)
        _write_outputs(tmp_path, labels, probs)

        iscell = np.load(tmp_path / "iscell.npy")
        assert iscell.shape == (0, 2)

    def test_keeps_suite2p_iscell_once(self, tmp_path: Path) -> None:
        """What Suite2p wrote is copied before the first overwrite, and only then."""
        original = np.array([[1.0, 0.7], [0.0, 0.2], [1.0, 0.9]])
        np.save(tmp_path / "iscell.npy", original)
        labels = np.array([0, 1, 2], dtype=np.int8)
        probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]], dtype=np.float32)
        _write_outputs(tmp_path, labels, probs)
        np.testing.assert_array_equal(np.load(tmp_path / "iscell_suite2p.npy"), original)
        # a second classification must not replace the copy with this module's own file
        _write_outputs(tmp_path, labels[::-1].copy(), probs[::-1].copy())
        np.testing.assert_array_equal(np.load(tmp_path / "iscell_suite2p.npy"), original)

    def test_no_copy_when_labels_already_exist(self, tmp_path: Path) -> None:
        """Outputs classified before this copy existed: iscell.npy is not Suite2p's."""
        np.save(tmp_path / "iscell.npy", np.zeros((2, 2)))
        np.save(tmp_path / "roi_class.npy", np.zeros(2, dtype=np.int8))
        _write_outputs(
            tmp_path, np.array([1, 0], dtype=np.int8), np.full((2, 3), 1 / 3, np.float32)
        )
        assert not (tmp_path / "iscell_suite2p.npy").exists()


class TestLoadModel:
    def _table(self, n: int = 120):
        import pandas as pd

        from hm2p.extraction.soma_features import FEATURE_COLUMNS

        rng = np.random.default_rng(0)
        y = np.repeat([0, 1, 2], n // 3)
        x = rng.normal(size=(len(y), len(FEATURE_COLUMNS))) + y[:, None]
        return pd.DataFrame(x, columns=list(FEATURE_COLUMNS)), y

    def test_loads_native_format_and_pickle(self, tmp_path: Path) -> None:
        import joblib

        from hm2p.extraction import roi_classifier_fit as fit
        from hm2p.extraction.roi_classify import load_model

        x, y = self._table()
        model, medians = fit.fit_classifier(x, y, params={"n_estimators": 5, "max_depth": 2})
        fit.save_classifier(model, medians, tmp_path, y)
        native, med, meta = load_model(tmp_path / fit.MODEL_FILE, tmp_path / fit.MEDIANS_FILE)
        assert meta["version"] == "3.0" and len(med) == x.shape[1]
        np.testing.assert_allclose(native.predict_proba(x.values), model.predict_proba(x.values))
        joblib.dump(model, tmp_path / "old.joblib")
        pickled, _, _ = load_model(tmp_path / "old.joblib", tmp_path / fit.MEDIANS_FILE)
        np.testing.assert_allclose(pickled.predict_proba(x.values), model.predict_proba(x.values))

    def test_missing_model_raises(self, tmp_path: Path) -> None:
        from hm2p.extraction.roi_classify import load_model

        with pytest.raises(FileNotFoundError):
            load_model(tmp_path / "none.ubj", tmp_path / "none.npy")
