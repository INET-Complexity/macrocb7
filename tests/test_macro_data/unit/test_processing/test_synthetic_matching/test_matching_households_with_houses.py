"""Unit tests for BTL/social/matching logic in ``matching_households_with_houses``.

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
    scale_private_rents,
    set_housing_df,
)

from ..was_pipeline_helpers import build_synthetic_was_population_for_tests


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
    housing_info_from_population(0.2, pop)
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
    housing_info_from_population(0.2, pop)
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
    match_renters_to_properties(
        synthetic_population=pop,
        housing_market_df=housing_market_df,
        rental_income_taxes=0.2,
        max_matching_size=2,
    )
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
    housing_info_from_population(0.0, pop)
    assert (pop.household_data["Tenure"] == -1).sum() == 2


def test_scale_private_rents_meets_total_and_keeps_social_rent():
    households = pd.DataFrame(
        {
            "Tenure": [3, 3, -1, 1],
            "Rent Paid": [10.0, 30.0, 5.0, 0.0],
            "Rental Income from Real Estate": [0, 0, 0, 32.0],
        }
    )
    housing = pd.DataFrame({"Is Owner-Occupied": [True, False, False], "Rent": [7.0, 10.0, 30.0]})

    scale_private_rents(households, housing, total_paid_rent=85.0)

    assert households["Rent Paid"].tolist() == pytest.approx([20.0, 60.0, 5.0, 0.0])
    assert households["Rental Income from Real Estate"].iloc[3] == pytest.approx(64.0)
    assert housing["Rent"].tolist() == pytest.approx([7.0, 20.0, 60.0])


def test_set_housing_df_with_was_synthetic_population_pipeline():
    """``SyntheticWASPopulation.from_readers`` → ``set_housing_df`` (full household–housing harmonisation)."""
    population = build_synthetic_was_population_for_tests()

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

    assert "Tenure" in population.household_data.columns
    t = pd.to_numeric(population.household_data["Tenure"], errors="coerce")
    assert len(t) == len(population.household_data)
