"""Tests for scripts/pipeline/fit_roi_classifier.py (synthetic tables only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "pipeline"))

import fit_roi_classifier as script  # noqa: E402

from hm2p.extraction import roi_classifier_fit as fit  # noqa: E402
from hm2p.extraction.soma_features import FEATURE_COLUMNS  # noqa: E402

SMALL = {"n_estimators": 6, "max_depth": 3}


def _table(path: Path) -> Path:
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1, 2], 30)
    x = pd.DataFrame(
        rng.normal(size=(len(y), len(FEATURE_COLUMNS))) + 2.0 * y[:, None],
        columns=list(FEATURE_COLUMNS),
    )
    return fit.write_training_table(x, y, np.repeat(["a", "b", "c"], 30), path)


def test_fit_then_check_agrees(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fit, "BEST_PARAMS", SMALL)
    table = _table(tmp_path / "table.csv")
    assert script.main(["--table", str(table), "--model-dir", str(tmp_path / "m")]) == 0
    assert (tmp_path / "m" / fit.MODEL_FILE).exists()
    assert script.main(["--table", str(table), "--model-dir", str(tmp_path / "m"), "--check"]) == 0
    assert "0 labels differ" in capsys.readouterr().out


def test_check_fails_when_the_table_changed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fit, "BEST_PARAMS", SMALL)
    table = _table(tmp_path / "table.csv")
    script.main(["--table", str(table), "--model-dir", str(tmp_path / "m")])
    t = pd.read_csv(table)
    t["label"] = np.roll(t["label"].to_numpy(), 30)  # every label moved to another class
    t.to_csv(table, index=False)
    assert script.main(["--table", str(table), "--model-dir", str(tmp_path / "m"), "--check"]) == 1
    assert "checksum" in capsys.readouterr().out
    fit.write_checksum(table)  # a table changed on purpose: the model no longer matches it
    assert script.main(["--table", str(table), "--model-dir", str(tmp_path / "m"), "--check"]) == 1
    assert "labels differ" in capsys.readouterr().out


def test_build_table_reads_the_legacy_loader(tmp_path, monkeypatch):
    import hm2p.extraction.roi_training_data as rtd

    y = np.array([0, 1, 2, 0])
    x = pd.DataFrame(
        np.arange(4 * len(FEATURE_COLUMNS), dtype=float).reshape(4, -1),
        columns=list(FEATURE_COLUMNS),
    )
    seen = {}

    def fake(root):
        seen["root"] = root
        return x, y, np.array(["s1", "s1", "s2", "s2"])

    monkeypatch.setattr(rtd, "load_all_sessions", fake)
    script.build_table(tmp_path / "legacy", tmp_path / "t.csv")
    assert seen["root"] == tmp_path / "legacy"
    x2, y2, s2 = fit.read_training_table(tmp_path / "t.csv")
    np.testing.assert_array_equal(y2, y)
    assert list(s2) == ["s1", "s1", "s2", "s2"]


def test_two_tables_are_fitted_together(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fit, "BEST_PARAMS", SMALL)
    tables = [str(_table(tmp_path / "one.csv")), str(_table(tmp_path / "two.csv"))]
    model_dir = str(tmp_path / "m")
    assert script.main(["--table", *tables, "--model-dir", model_dir]) == 0
    assert script.main(["--table", *tables, "--model-dir", model_dir, "--check"]) == 0
    assert "on 180 rows: 0 labels differ" in capsys.readouterr().out


def test_committed_tables_have_their_checksums():
    for table in script.TABLES:
        assert fit.checksum_matches(table) is True
        _, y, sessions = fit.read_training_table(table)
        assert set(np.unique(y)) == {0, 1, 2} and len(set(sessions)) > 20
