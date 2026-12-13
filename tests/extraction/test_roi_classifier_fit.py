"""Tests for hm2p.extraction.roi_classifier_fit (synthetic tables only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hm2p.extraction import roi_classifier_fit as fit
from hm2p.extraction.soma_features import FEATURE_COLUMNS

SMALL = {"n_estimators": 8, "max_depth": 3, "subsample": 0.9, "colsample_bytree": 0.8}


def _data(n_per_class=(60, 20, 10), seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.full(n, k) for k, n in enumerate(n_per_class)])
    x = rng.normal(size=(len(y), len(FEATURE_COLUMNS))) + 1.5 * y[:, None]
    sessions = np.where(np.arange(len(y)) % 2 == 0, "ses_a", "ses_b")
    order = np.argsort(sessions, kind="stable")
    return pd.DataFrame(x[order], columns=list(FEATURE_COLUMNS)), y[order], sessions[order]


def test_balanced_sample_weights_give_classes_equal_total_weight():
    y = np.array([0] * 6 + [1] * 3 + [2])
    w = fit.balanced_sample_weights(y)
    totals = [w[y == k].sum() for k in range(3)]
    np.testing.assert_allclose(totals, len(y) / 3)
    assert w[y == 2][0] == pytest.approx(10 / 3)


def test_training_table_round_trip(tmp_path: Path):
    x, y, sessions = _data()
    path = fit.write_training_table(x, y, sessions, tmp_path / "sub" / "table.csv")
    table = pd.read_csv(path)
    assert list(table.columns[:3]) == ["session", "roi", "label"]
    # the ROI index restarts in every session
    assert (
        table.groupby("session")["roi"].apply(list).map(lambda v: v == list(range(len(v)))).all()
    )
    x2, y2, s2 = fit.read_training_table(path)
    np.testing.assert_array_equal(y2, y)
    np.testing.assert_array_equal(s2, sessions)
    np.testing.assert_array_equal(x2.to_numpy(), x.to_numpy())
    assert fit.file_sha256(path) == fit.file_sha256(path) and len(fit.file_sha256(path)) == 64


def test_write_training_table_rejects_unequal_lengths(tmp_path: Path):
    x, y, sessions = _data()
    with pytest.raises(ValueError, match="differ in length"):
        fit.write_training_table(x, y[:-1], sessions, tmp_path / "t.csv")


def test_read_training_table_rejects_bad_tables(tmp_path: Path):
    x, y, sessions = _data()
    path = fit.write_training_table(x, y, sessions, tmp_path / "t.csv")
    table = pd.read_csv(path)
    table.drop(columns=[FEATURE_COLUMNS[0]]).to_csv(tmp_path / "missing.csv", index=False)
    with pytest.raises(ValueError, match="lacks columns"):
        fit.read_training_table(tmp_path / "missing.csv")
    table.assign(label=7).to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(ValueError, match="labels outside"):
        fit.read_training_table(tmp_path / "labels.csv")


def test_fit_is_repeatable_and_learns_the_classes():
    x, y, _ = _data()
    a, med_a = fit.fit_classifier(x, y, params=SMALL)
    b, med_b = fit.fit_classifier(x, y, params=SMALL)
    pa, pb = fit.predict_labels(a, x, med_a), fit.predict_labels(b, x, med_b)
    np.testing.assert_array_equal(pa, pb)
    np.testing.assert_array_equal(med_a, med_b)
    assert pa.shape == (len(y), 3)
    assert (pa.argmax(axis=1) == y).mean() > 0.9
    # another seed is another model
    c, med_c = fit.fit_classifier(x, y, params=SMALL, seed=7)
    assert not np.array_equal(fit.predict_labels(c, x, med_c), pa)


def test_missing_values_are_filled_with_the_fit_medians():
    x, y, _ = _data()
    holes = x.copy()
    holes.iloc[::7, 3] = np.nan
    model, medians = fit.fit_classifier(holes, y, params=SMALL)
    assert medians[3] == pytest.approx(np.nanmedian(holes.iloc[:, 3]))
    filled = holes.fillna(pd.Series(medians, index=list(FEATURE_COLUMNS)))
    np.testing.assert_array_equal(
        fit.predict_labels(model, holes, medians), fit.predict_labels(model, filled, medians)
    )


def test_compare_probabilities():
    a = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]])
    b = np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]])
    out = fit.compare_probabilities(a, b)
    assert out == {"n": 2, "labels_differ": 1, "max_abs_diff": pytest.approx(0.4)}
    assert fit.compare_probabilities(a, a)["labels_differ"] == 0
    assert fit.compare_probabilities(np.zeros((0, 3)), np.zeros((0, 3)))["n"] == 0
    with pytest.raises(ValueError, match="shapes differ"):
        fit.compare_probabilities(a, b[:1])


def test_save_and_load_classifier(tmp_path: Path):
    x, y, sessions = _data()
    table = fit.write_training_table(x, y, sessions, tmp_path / "table.csv")
    model, medians = fit.fit_classifier(x, y, params=SMALL)
    meta = fit.save_classifier(
        model, medians, tmp_path / "out", y, table_path=table, params=SMALL, extra={"note": "x"}
    )
    out = tmp_path / "out"
    assert json.loads((out / fit.META_FILE).read_text()) == meta
    assert meta["n_training_rois"] == len(y) and meta["note"] == "x"
    assert meta["class_counts"] == {"artefact": 60, "soma": 20, "dend": 10}
    assert meta["training_table_checksum_file"] == "table.csv.sha256"
    assert (tmp_path / "table.csv.sha256").read_text() == f"{fit.file_sha256(table)}  table.csv\n"
    assert fit.checksum_matches(table) is True
    table.write_text(table.read_text() + "\n")
    assert fit.checksum_matches(table) is False
    assert fit.checksum_matches(tmp_path / "out" / fit.META_FILE) is None
    assert meta["fit"]["seed"] == fit.FIT_SEED and meta["best_params"] == SMALL
    assert {"xgboost", "numpy", "python", "platform"} <= set(meta["library_versions"])
    loaded = fit.load_classifier(out / fit.MODEL_FILE)
    np.testing.assert_array_equal(np.load(out / fit.MEDIANS_FILE), medians)
    np.testing.assert_allclose(
        fit.predict_labels(loaded, x, medians), fit.predict_labels(model, x, medians)
    )


def test_library_versions_marks_missing_packages(monkeypatch):
    monkeypatch.setattr(fit, "VERSION_PACKAGES", ("numpy", "no-such-package-hm2p"))
    v = fit.library_versions()
    assert v["no-such-package-hm2p"] == "not installed" and v["numpy"][0].isdigit()
