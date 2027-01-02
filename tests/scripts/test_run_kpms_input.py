"""Tests for the DeepLabCut input of ``scripts/pipeline/run_kpms.py``.

The script imports jax at module level (it runs in its own container), so the
function is extracted from the source and executed alone.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tables")

SRC = Path(__file__).resolve().parents[2] / "scripts" / "pipeline" / "run_kpms.py"


def _load(name: str):
    tree = ast.parse(SRC.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns: dict = {"np": np, "Path": Path, "log": logging.getLogger("test")}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SRC), "exec"), ns)
    return ns[name]


def _pose(tmp_path: Path, parts: list[str], individuals: list[str] | None) -> Path:
    coords = ["x", "y", "likelihood"]
    if individuals is None:
        cols = pd.MultiIndex.from_product(
            [["net"], parts, coords], names=["scorer", "bodyparts", "coords"]
        )
    else:
        cols = pd.MultiIndex.from_product(
            [["net"], individuals, parts, coords],
            names=["scorer", "individuals", "bodyparts", "coords"],
        )
    values = np.arange(4 * len(cols), dtype=float).reshape(4, -1)
    path = tmp_path / "rec.h5"
    pd.DataFrame(values, columns=cols).to_hdf(path, key="df_with_missing", mode="w")
    return path


@pytest.mark.parametrize("individuals", [None, ["individual_1"]])
def test_nose_tip_is_read_as_nose(tmp_path, individuals):
    source = _pose(tmp_path, ["nose_tip", "neck"], individuals)
    out = pd.read_hdf(_load("convert_madlc_to_single")(source, ["nose", "neck"]))
    assert out.columns.nlevels == 3
    assert list(out.columns.get_level_values("bodyparts").unique()) == ["nose", "neck"]
    np.testing.assert_array_equal(out.to_numpy(), pd.read_hdf(source).to_numpy())


def test_nose_is_left_alone(tmp_path):
    source = _pose(tmp_path, ["nose", "neck"], None)
    assert _load("convert_madlc_to_single")(source, ["nose", "neck"]) == source


def test_the_current_model_is_used():
    text = SRC.read_text()
    assert "select_champion_h5_s3(s3, args.s3_bucket, pose_prefix, champion_id)" in text
    assert "h5_keys[0]" not in text


def test_container_holds_the_selection_code():
    docker = (SRC.parents[2] / "docker" / "kpms.Dockerfile").read_text()
    assert "src/hm2p/pose/select.py" in docker
    assert "PYTHONPATH=/app/src" in docker


def test_check_latent_dim():
    check = _load("check_latent_dim")
    check({"ar_hypparams": {"latent_dim": 10}}, 10)
    for cfg in ({"ar_hypparams": {"latent_dim": 4}}, {"latent_dim": 10}, {}):
        with pytest.raises(RuntimeError, match="wanted 10"):
            check(cfg, 10)
