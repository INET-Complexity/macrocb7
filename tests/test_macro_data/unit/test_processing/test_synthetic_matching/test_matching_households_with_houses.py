"""Unit tests for BTL/social/matching logic in ``matching_households_with_houses``.

Logging: ``conftest.py`` in this same directory enables pytest **live log** (``log_cli``) at
**INFO** for every test collected under ``test_synthetic_matching/``. You should see a
``-------------------------------- live log call --------------------------------`` block for each
test, including ``housing_match_debug`` and ``_btl_allocation`` lines from
``matching_households_with_houses``. Use ``pytest -s`` if you also want :func:`print` readouts
uncaptured.

Integration coverage: :func:`test_set_housing_df_with_was_synthetic_population_pipeline` builds
:class:`~macro_data.processing.synthetic_population.was_synthetic_population.SyntheticWASPopulation`
via ``from_readers`` (shared :mod:`was_pipeline_helpers`) then runs ``set_housing_df``.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from macro_data.processing.synthetic_matching.matching_households_with_houses import (
    _btl_allocation,
    housing_info_from_population,
    match_renters_to_properties,
    set_housing_df,
)

from ..was_pipeline_helpers import build_synthetic_was_population_for_tests


def _print_tenure_and_landlord_readout(
    household_data: pd.DataFrame, label: str, *, fixture_note: bool = True
) -> None:
    """Print tenure distribution and landlord-related counts."""
    print(f"\n[{label}] n_households={len(household_data)}")
    if fixture_note:
        print(
            "  NOTE: counts here are from this test's tiny DataFrame (typically 3–4 rows). "
            "A full WAS / HFCS run has thousands of households; use INFO logs from "
            "`matching_households_with_houses` when running the real pipeline."
        )
    tc = (
        "Tenure"
        if "Tenure" in household_data.columns
        else ("Tenure Status of the Main Residence" if "Tenure Status of the Main Residence" in household_data.columns else None)
    )
    if tc is not None:
        t = pd.to_numeric(household_data[tc], errors="coerce")
        print(f"  {tc} value_counts:")
        print(t.value_counts(dropna=False).sort_index().to_string())
    else:
        print("  (no Tenure / Tenure Status of the Main Residence column)")
    if "Landlord" in household_data.columns:
        ll = pd.to_numeric(household_data["Landlord"], errors="coerce")
        n_coded = int(ll.notna().sum())
        print(f"  households with Landlord code (non-null): {n_coded}")
        if n_coded:
            print("  Landlord value_counts:")
            print(ll.value_counts(dropna=False).sort_index().to_string())
    if "Rental Income from Real Estate" in household_data.columns:
        rri = pd.to_numeric(household_data["Rental Income from Real Estate"], errors="coerce").fillna(0.0)
        n_inc = int((rri > 0).sum())
        print(
            f"  households with Rental Income from Real Estate > 0 (post-harmonisation landlords): {n_inc}"
        )
        if fixture_note:
            print(
                "    (often 0 in fixtures before `match_renters_to_properties`; WAS `Landlord` codes are separate.)"
            )
        else:
            print(
                "    (model landlords after harmonisation; WAS survey `Landlord` column is separate.)"
            )


def _print_housing_market_and_property_counts(
    household_data: pd.DataFrame, housing_df: pd.DataFrame, label: str
) -> None:
    """Summaries from real ``set_housing_df`` output: market rows + second-home/BTL stock in ``household_data``."""
    print(f"\n[{label}] housing_market_df: n_rows={len(housing_df)}")
    if len(housing_df) and "Is Owner-Occupied" in housing_df.columns:
        o = housing_df["Is Owner-Occupied"].astype("boolean").fillna(False).astype(bool)
        print(f"  main-residence owner-occupied units: {int(o.sum())}")
        print(f"  BTL / rented stock rows (not owner-occupied): {int((~o).sum())}")
    prop_cols = [
        "Number of Properties other than Household Main Residence",
        "Number of second homes",
        "number of buy to let properties",
    ]
    for c in prop_cols:
        if c not in household_data.columns:
            continue
        s = pd.to_numeric(household_data[c], errors="coerce").fillna(0).clip(lower=0)
        print(f"  sum({c!r}): {float(s.sum()):.0f}  households with >0: {int((s > 0).sum())}")


def test_btl_allocation_hfcs_style_all_non_primary_is_btl():
    df = pd.DataFrame(
        {
            "Number of Properties other than Household Main Residence": [3, 0],
            "Value of other Properties": [90.0, 0.0],
        }
    )
    btl, value_btl = _btl_allocation(df)
    np.testing.assert_array_equal(btl, [3, 0])
    np.testing.assert_array_almost_equal(value_btl, [90.0, 0.0])


def test_btl_allocation_second_homes_excluded_from_btl_counts():
    df = pd.DataFrame(
        {
            "Number of Properties other than Household Main Residence": [4],
            "Number of second homes": [2],
            "number of buy to let properties": [2],
            "Value of other Properties": [100.0],
        }
    )
    btl, value_btl = _btl_allocation(df)
    assert btl[0] == 2
    assert value_btl[0] == pytest.approx(50.0)


def test_btl_allocation_other_zero_but_split_columns_positive_restores_btl():
    """When total ``other`` is 0 but second-home + BTL columns imply stock (WAS inconsistency), BTL > 0."""
    df = pd.DataFrame(
        {
            "Number of Properties other than Household Main Residence": [0],
            "Number of second homes": [1],
            "number of buy to let properties": [2],
            "Value of other Properties": [300.0],
        }
    )
    btl, value_btl = _btl_allocation(df)
    assert btl[0] == 2
    assert value_btl[0] == pytest.approx(200.0)


def test_btl_allocation_placeholder_zero_split_falls_back_to_hfcs_style():
    df = pd.DataFrame(
        {
            "Number of Properties other than Household Main Residence": [2],
            "Number of second homes": [0],
            "number of buy to let properties": [0],
            "Value of other Properties": [80.0],
        }
    )
    btl, value_btl = _btl_allocation(df)
    assert btl[0] == 2
    assert value_btl[0] == pytest.approx(80.0)


def test_housing_info_overflow_reassigns_private_renters_without_landlord_column():
    df = pd.DataFrame(
        {
            "Tenure Status of the Main Residence": [3.0, 3.0, 3.0, 1.0],
            "Number of Properties other than Household Main Residence": [0, 0, 0, 0],
            "Value of other Properties": [0.0, 0.0, 0.0, 0.0],
            "Rental Income from Real Estate": [0.0, 0.0, 0.0, 0.0],
            "Rent Paid": [100.0, 200.0, 300.0, 0.0],
            "Income": [10.0, 20.0, 30.0, 100.0],
        }
    )
    pop = SimpleNamespace(household_data=df.copy(), social_housing_rent=500.0)
    _print_tenure_and_landlord_readout(pop.household_data, "housing_info_overflow (before)")
    housing_info_from_population(0.2, pop)
    _print_tenure_and_landlord_readout(pop.household_data, "housing_info_overflow (after)")
    assert (pop.household_data["Tenure Status of the Main Residence"] == -1).sum() == 3


def test_housing_info_skips_social_overflow_when_landlord_codes_present():
    df = pd.DataFrame(
        {
            "Tenure Status of the Main Residence": [3.0, 3.0, 3.0, 1.0],
            "Number of Properties other than Household Main Residence": [0, 0, 0, 0],
            "Value of other Properties": [0.0, 0.0, 0.0, 0.0],
            "Rental Income from Real Estate": [0.0, 0.0, 0.0, 0.0],
            "Rent Paid": [100.0, 200.0, 300.0, 0.0],
            "Income": [10.0, 20.0, 30.0, 100.0],
            "Landlord": [4.0, 4.0, 4.0, np.nan],
        }
    )
    pop = SimpleNamespace(household_data=df.copy(), social_housing_rent=500.0)
    _print_tenure_and_landlord_readout(pop.household_data, "housing_info_landlord_codes (before)")
    housing_info_from_population(0.2, pop)
    _print_tenure_and_landlord_readout(pop.household_data, "housing_info_landlord_codes (after)")
    assert (pop.household_data["Tenure Status of the Main Residence"] == 3).sum() == 3


def test_match_renters_rectangular_more_btl_rows_than_renters():
    """More BTL stock than private renters: cost matrix is rectangular; must not chunk incorrectly."""
    housing_market_df = pd.DataFrame(
        {
            "House ID": [0, 1, 2, 3],
            "Is Owner-Occupied": [True, False, False, False],
            "Rent": [50.0, 100.0, 110.0, 120.0],
            "Corresponding Owner Household ID": [0, 1, 1, 1],
            "Corresponding Inhabitant Household ID": [np.nan] * 4,
        }
    )
    pop = SimpleNamespace(
        household_data=pd.DataFrame(
            {
                "Tenure": [1.0, 3.0, 3.0, 1.0],
                "Rent Paid": [0.0, 100.0, 105.0, 0.0],
                "Rental Income from Real Estate": [0.0, 0.0, 0.0, 0.0],
                "Corresponding Additionally Owned Houses ID": [[], [], [], []],
            },
            index=[0, 1, 2, 3],
        )
    )
    _print_tenure_and_landlord_readout(pop.household_data, "match_renters_rectangular (before)")
    match_renters_to_properties(
        synthetic_population=pop,
        housing_market_df=housing_market_df,
        rental_income_taxes=0.2,
        max_matching_size=2,
    )
    _print_tenure_and_landlord_readout(pop.household_data, "match_renters_rectangular (after)")
    assert pop.household_data["Rent Paid"].notna().all()
    assert pop.household_data.loc[[1, 2], "Corresponding Inhabited House ID"].notna().all()


def test_tenure_float_three_counts_as_private_renter():
    """Regression: float tenure codes from WAS-style data must count as tenure 3."""
    df = pd.DataFrame(
        {
            "Tenure": [3.0, 3.0, 1.0],
            "Number of Properties other than Household Main Residence": [0, 0, 0],
            "Value of other Properties": [0.0, 0.0, 0.0],
            "Rental Income from Real Estate": [0.0, 0.0, 0.0],
            "Rent Paid": [1.0, 1.0, 0.0],
            "Income": [1.0, 2.0, 3.0],
        }
    )
    pop = SimpleNamespace(household_data=df.copy(), social_housing_rent=1.0)
    _print_tenure_and_landlord_readout(pop.household_data, "tenure_float_regression (before)")
    housing_info_from_population(0.0, pop)
    _print_tenure_and_landlord_readout(pop.household_data, "tenure_float_regression (after)")
    assert (pop.household_data["Tenure"] == -1).sum() == 2


def test_set_housing_df_with_was_synthetic_population_pipeline():
    """``SyntheticWASPopulation.from_readers`` → ``set_housing_df`` (full household–housing harmonisation).

    Placed last so ``pytest -s`` ends with **real** WAS-backed tenure, landlord, and housing-stock counts.
    """
    population = build_synthetic_was_population_for_tests()
    _print_tenure_and_landlord_readout(
        population.household_data, "WAS pipeline (before set_housing_df)", fixture_note=False
    )

    rental_income_taxes = 0.2
    social_housing_rent = 1000.0
    total_imputed_rent = 50000.0
    housing_df = set_housing_df(
        synthetic_population=population,
        rental_income_taxes=rental_income_taxes,
        social_housing_rent=social_housing_rent,
        total_imputed_rent=total_imputed_rent,
    )

    assert len(housing_df) > 0
    assert housing_df["House ID"].nunique() == len(housing_df)
    _print_tenure_and_landlord_readout(
        population.household_data, "WAS pipeline (after set_housing_df)", fixture_note=False
    )
    _print_housing_market_and_property_counts(
        population.household_data,
        housing_df,
        "WAS real data — summary (household stock vs housing_market_df)",
    )

    assert "Tenure" in population.household_data.columns
    t = pd.to_numeric(population.household_data["Tenure"], errors="coerce")
    assert len(t) == len(population.household_data)
