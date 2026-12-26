"""Tests for hm2p.patching.statistics.mixed_model_comparison.

The LMM is a supplementary (non-primary) check for ICC reporting only;
the primary cell-type comparison remains Mann-Whitney U elsewhere.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from hm2p.patching.statistics import _random_intercept_fit, mixed_model_comparison


def _make_two_group_df(seed: int = 0, n_per_animal: int = 6) -> pd.DataFrame:
    """Synthetic table: 4 animals across 2 cell types, one metric."""
    rng = np.random.default_rng(seed)
    rows = []
    animals = {
        "penk": ["a1", "a2"],
        "nonpenk": ["a3", "a4"],
    }
    for cell_type, animal_ids in animals.items():
        offset = 0.0 if cell_type == "penk" else 2.0
        for animal in animal_ids:
            animal_effect = rng.normal(0, 0.3)
            for _ in range(n_per_animal):
                rows.append(
                    {
                        "cell_type": cell_type,
                        "animal_id": animal,
                        "vm": offset + animal_effect + rng.normal(0, 0.5),
                    }
                )
    return pd.DataFrame(rows)


def test_mixed_model_basic_columns() -> None:
    """Output has the documented columns and one row per metric."""
    df = _make_two_group_df()
    res = mixed_model_comparison(df, ["vm"])
    assert len(res) == 1
    for col in (
        "metric",
        "beta",
        "se",
        "z",
        "lmm_p_supplementary",
        "lmm_p_fdr",
        "lmm_significant",
        "icc",
        "n_groups",
        "converged",
    ):
        assert col in res.columns
    assert res.loc[0, "metric"] == "vm"


def test_mixed_model_fits_and_reports_icc() -> None:
    """A well-formed dataset yields a finite ICC in [0, 1] and n_groups=4."""
    df = _make_two_group_df()
    res = mixed_model_comparison(df, ["vm"])
    row = res.iloc[0]
    assert row["n_groups"] == 4
    if row["converged"]:
        assert np.isfinite(row["icc"])
        assert 0.0 <= row["icc"] <= 1.0
        assert np.isfinite(row["beta"])


def test_mixed_model_detects_group_difference() -> None:
    """With a strong cell-type offset, the fixed effect is non-trivial."""
    df = _make_two_group_df(seed=3, n_per_animal=10)
    res = mixed_model_comparison(df, ["vm"])
    row = res.iloc[0]
    if row["converged"] and np.isfinite(row["beta"]):
        assert abs(row["beta"]) > 0.5


def test_mixed_model_insufficient_animals() -> None:
    """Fewer than 2 animals → not fitted, NaN stats, converged=False."""
    df = pd.DataFrame(
        {
            "cell_type": ["penk"] * 3 + ["nonpenk"] * 3,
            "animal_id": ["only"] * 6,
            "vm": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    res = mixed_model_comparison(df, ["vm"])
    row = res.iloc[0]
    assert not row["converged"]
    assert np.isnan(row["beta"])
    assert np.isnan(row["lmm_p_supplementary"])
    assert row["n_groups"] == 1


def test_mixed_model_too_few_rows() -> None:
    """Fewer than 5 valid rows → skipped without fitting."""
    df = pd.DataFrame(
        {
            "cell_type": ["penk", "penk", "nonpenk", "nonpenk"],
            "animal_id": ["a1", "a2", "a3", "a4"],
            "vm": [1.0, 2.0, 3.0, 4.0],
        }
    )
    res = mixed_model_comparison(df, ["vm"])
    assert not res.iloc[0]["converged"]


def test_mixed_model_single_cell_type_skipped() -> None:
    """Only one cell type present → cannot fit fixed effect, skipped."""
    df = pd.DataFrame(
        {
            "cell_type": ["penk"] * 8,
            "animal_id": ["a1", "a1", "a2", "a2", "a3", "a3", "a4", "a4"],
            "vm": np.linspace(1, 8, 8),
        }
    )
    res = mixed_model_comparison(df, ["vm"])
    assert not res.iloc[0]["converged"]
    assert np.isnan(res.iloc[0]["beta"])


def test_mixed_model_nan_dropped() -> None:
    """NaN metric values are dropped before fitting."""
    df = _make_two_group_df(seed=5)
    df.loc[0:3, "vm"] = np.nan
    res = mixed_model_comparison(df, ["vm"])
    # Still fits from the remaining rows without raising.
    assert len(res) == 1


def test_mixed_model_multiple_metrics_fdr() -> None:
    """Multiple metrics get FDR-corrected p-values (>= raw where valid)."""
    df = _make_two_group_df(seed=7)
    df["cap"] = np.random.default_rng(7).normal(0, 1, size=len(df))
    res = mixed_model_comparison(df, ["vm", "cap"])
    assert len(res) == 2
    for _, row in res.iterrows():
        if np.isfinite(row["lmm_p_supplementary"]) and np.isfinite(row["lmm_p_fdr"]):
            assert row["lmm_p_fdr"] >= row["lmm_p_supplementary"] - 1e-9


def test_no_p_value_when_the_animal_variance_is_zero() -> None:
    """Identical animals: the fit ignores them, so its p-value is not given."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    df = pd.DataFrame(
        {
            "cell_type": ["penk"] * 10 + ["nonpenk"] * 10,
            "animal_id": [a for a in ("a1", "a2", "a3", "a4") for _ in values],
            "vm": values * 2 + [v + 1.0 for v in values] * 2,
        }
    )
    row = mixed_model_comparison(df, ["vm"]).iloc[0]
    assert row["singular"]
    assert row["icc"] == 0.0
    assert row["beta"] == pytest.approx(-1.0)  # penk minus nonpenk
    assert np.isnan([row["se"], row["z"], row["lmm_p_supplementary"]]).all()


@pytest.mark.parametrize("n_animals", [4, 6])
@pytest.mark.parametrize("animal_sd", [0.0, 0.5, 2.0])
@pytest.mark.parametrize("seed", range(4))
def test_icc_equals_the_analysis_of_variance_estimate(
    seed: int, animal_sd: float, n_animals: int
) -> None:
    """With equal numbers of cells the REML estimate has a closed form.

    The animal variance is (mean square between animals of a type - mean square
    within animals) / cells per animal, or zero when that is negative.
    """
    rng = np.random.default_rng(seed)
    n_cells = 5
    values = rng.normal(size=(n_animals, n_cells)) + animal_sd * rng.normal(size=(n_animals, 1))
    df = pd.DataFrame(
        {
            "cell_type": np.repeat(["nonpenk", "penk"], n_animals * n_cells // 2),
            "animal_id": np.repeat([f"a{i}" for i in range(n_animals)], n_cells),
            "vm": values.ravel(),
        }
    )
    means = values.mean(axis=1).reshape(2, -1)
    between = n_cells * ((means - means.mean(axis=1, keepdims=True)) ** 2).sum() / (n_animals - 2)
    within = values.var(axis=1, ddof=1).mean()
    animal_var = max((between - within) / n_cells, 0.0)

    row = mixed_model_comparison(df, ["vm"]).iloc[0]
    assert row["icc"] == pytest.approx(animal_var / (animal_var + within), abs=2e-3)
    assert row["beta"] == pytest.approx(means[1].mean() - means[0].mean(), abs=1e-3)
    if not row["singular"]:
        # Balanced design: the animal means carry all the information on the types.
        expected_se = np.sqrt(4 * between / (n_animals * n_cells))
        assert row["se"] == pytest.approx(expected_se, rel=1e-3)
        assert row["z"] == pytest.approx(row["beta"] / row["se"])


@pytest.mark.parametrize("seed", range(4))
def test_no_ratio_has_a_higher_likelihood(seed: int) -> None:
    """Unequal numbers of cells, checked against the likelihood of statsmodels."""
    smf = pytest.importorskip("statsmodels.formula.api")
    from statsmodels.regression.mixed_linear_model import MixedLMParams

    rng = np.random.default_rng(seed)
    sizes = [3, 9, 6, 2, 8, 9]
    animal = np.repeat(np.arange(6), sizes)
    x = (animal >= 3).astype(float)
    y = rng.normal(size=animal.size) + rng.normal(size=6)[animal] + x
    ratio, beta, _ = _random_intercept_fit(y, np.column_stack([np.ones_like(x), x]), animal)

    model = smf.mixedlm("y ~ x", pd.DataFrame({"y": y, "x": x}), groups=animal)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(reml=True)

    def loglike(r: float) -> float:
        params = MixedLMParams.from_components(fe_params=beta, cov_re=np.array([[r]]))
        return float(model.loglike(params, profile_fe=True))

    assert loglike(ratio) >= max(loglike(r) for r in np.logspace(-6, 3, 91)) - 1e-6


def test_constant_metric_is_not_fitted() -> None:
    df = pd.DataFrame(
        {
            "cell_type": ["penk", "nonpenk"] * 4,
            "animal_id": ["a", "a", "b", "b"] * 2,
            "vm": 5.0,
        }
    )
    row = mixed_model_comparison(df, ["vm"]).iloc[0]
    assert not row["converged"] and np.isnan(row["beta"])
