"""Tests for hm2p.anatomy.location."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from hm2p.anatomy.location import injection_ap_for_session, load_injection_ap


@pytest.fixture
def table(tmp_path: Path) -> pd.Series:
    path = tmp_path / "injection_ap.csv"
    path.write_text("animal_id,ap_mm,notes\n101,7.5,\n102,,No site painted\n")
    return load_injection_ap(path)


def test_load_is_indexed_by_animal_id_string(table: pd.Series) -> None:
    assert list(table.index) == ["101", "102"]
    assert table["101"] == 7.5
    assert math.isnan(table["102"])


def test_load_rejects_repeated_animal(tmp_path: Path) -> None:
    path = tmp_path / "injection_ap.csv"
    path.write_text("animal_id,ap_mm,notes\n101,7.5,\n101,7.6,\n")
    with pytest.raises(ValueError, match="101"):
        load_injection_ap(path)


def test_lookup_by_session(table: pd.Series) -> None:
    assert injection_ap_for_session("20220804_13_52_02_101", table) == 7.5
    assert injection_ap_for_session("20230101_09_00_00_101", table) == 7.5
    assert math.isnan(injection_ap_for_session("20220804_13_52_02_102", table))


def test_lookup_errors(table: pd.Series) -> None:
    with pytest.raises(KeyError, match="999"):
        injection_ap_for_session("20220804_13_52_02_999", table)
    with pytest.raises(ValueError, match="Invalid session ID"):
        injection_ap_for_session("101", table)
