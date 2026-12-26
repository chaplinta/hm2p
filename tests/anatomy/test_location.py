"""Tests for hm2p.anatomy.location."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from hm2p.anatomy.location import (
    injection_ap_for_session,
    injection_site_for_session,
    load_injection_ap,
    load_injection_sites,
    write_site_files,
)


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


# -- writing both files from the report table ----------------------------------


@pytest.fixture
def report() -> pd.DataFrame:
    """A right site, a left site, one without a closed spot and one without a site."""
    nan = float("nan")
    return pd.DataFrame(
        {
            "animal_id": ["101", "102", "103", "104"],
            "hemisphere": ["R", "L", "R", None],
            "center_ap_mm": [7.5, 7.93751, 7.6, nan],
            "center_ml_mm": [5.0875, 6.1875, 5.1, nan],
            "center_dv_mm": [0.3, 0.4, 0.5, nan],
            "volume_mm3": [0.1, 0.0151562, 0.009, nan],
            "expr_distinct": [True, True, False, False],
            "expr_center_ap_mm": [7.4, 7.9, 6.0, 6.1],
            "expr_center_ml_mm": [5.1875, 6.2875, 1.0, 1.1],
            "expr_center_dv_mm": [0.35, 0.45, 2.0, 2.1],
            "expr_volume_mm3": [0.02, 0.007, 3.0, 4.0],
            "expr_equiv_diameter_um": [336.7, 237.4, 1789.0, 1969.0],
        }
    )


def test_write_site_files(report: pd.DataFrame, tmp_path: Path) -> None:
    ap_path, sites_path = write_site_files(report, tmp_path)
    ap, sites = load_injection_ap(ap_path), load_injection_sites(sites_path)
    assert ap["102"] == 7.9375 and math.isnan(ap["104"])
    pd.testing.assert_series_equal(ap, sites["painted_ap_mm"], check_names=False)
    # ML stays on its own side; the distance from the midline does not depend on it
    assert list(sites["painted_side"].fillna("")) == ["R", "L", "R", ""]
    assert sites.loc["102", "painted_ml_mm"] == 6.1875
    assert sites.loc["101", "painted_from_midline_mm"] == 0.6
    assert sites.loc["102", "expression_from_midline_mm"] == 0.6
    assert sites.loc["102", "painted_volume_mm3"] == 0.01516
    assert sites.loc["101", "expression_diameter_um"] == 337


def test_expression_is_empty_without_a_closed_spot(report: pd.DataFrame, tmp_path: Path) -> None:
    sites = load_injection_sites(write_site_files(report, tmp_path)[1])
    expression = [c for c in sites.columns if c.startswith("expression_")]
    assert len(expression) == 6
    assert sites.loc[["103", "104"], expression].isna().all().all()
    assert sites.loc["103", "painted_ap_mm"] == 7.6


def test_writing_again_keeps_notes(report: pd.DataFrame, tmp_path: Path) -> None:
    for path in write_site_files(report, tmp_path):
        table = pd.read_csv(path, dtype=str)
        table.loc[1, "notes"] = f"note in {path.name}"
        table.to_csv(path, index=False)
    before = [p.read_text() for p in sorted(tmp_path.glob("*.csv"))]
    paths = write_site_files(report.iloc[::-1], tmp_path)
    assert load_injection_sites(paths[1]).loc["102", "notes"] == "note in injection_sites.csv"
    write_site_files(report, tmp_path)
    assert [p.read_text() for p in sorted(tmp_path.glob("*.csv"))] == before


def test_writing_a_partial_table_is_refused(report: pd.DataFrame, tmp_path: Path) -> None:
    """A report of a few animals must not remove the others from the files."""
    paths = write_site_files(report, tmp_path)
    before = [p.read_text() for p in paths]
    with pytest.raises(ValueError, match="103"):
        write_site_files(report.iloc[:2], tmp_path)
    assert [p.read_text() for p in paths] == before


def test_site_lookup_by_session(report: pd.DataFrame, tmp_path: Path) -> None:
    sites = load_injection_sites(write_site_files(report, tmp_path)[1])
    assert (
        injection_site_for_session("20220804_13_52_02_101", sites)["expression_volume_mm3"] == 0.02
    )
    with pytest.raises(KeyError, match="999"):
        injection_site_for_session("20220804_13_52_02_999", sites)
