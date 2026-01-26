import pathlib

import numpy as np
import pytest

from macro_data.configuration.countries import Country
from macro_data.processing.synthetic_population.was_synthetic_population import (
    SyntheticWASPopulation,
    sample_households,
)
from macro_data.readers import AGGREGATED_INDUSTRIES

PARENT = pathlib.Path(__file__).parent.parent.parent.parent.resolve()


class TestWASPopulation:
    def test__init(self, readers_with_was, configuration, industry_data_with_was, exogenous_data_with_was):
        # Check if WAS data is available
        gbr_country = Country("GBR")
        was_reader = None
        for key in readers_with_was.was.keys():
            if (isinstance(key, Country) and key == gbr_country) or (isinstance(key, str) and key == "GBR"):
                was_reader = readers_with_was.was[key]
                break
        
        if was_reader is None:
            pytest.skip("WAS data not available for GBR in test fixtures")

        france = Country("FRA")

        population = SyntheticWASPopulation.from_readers(
            readers=readers_with_was,
            country_name=Country("GBR"),
            year=2014,
            scale=10000,
            country_name_short=Country("GBR").c_map.loc[self.c_map["Alpha-3 code"] == country, "Alpha-2 code"].values[0],
            industries=AGGREGATED_INDUSTRIES,
            industry_data=industry_data_with_was[france],
            rent_as_fraction_of_unemployment_rate=0.5,
            total_unemployment_benefits=1000.0,
            quarter=1,
            exogenous_data=exogenous_data_with_was,
        )

        # Check if we have all the necessary fields
        for ind_field in [
            "Gender",
            "Age",
            "Education",
            "Activity Status",
            "Employment Industry",
            "Employee Income",
            "Income from Unemployment Benefits",
            "Income",
            "Corresponding Household ID",
        ]:
            assert ind_field in population.individual_data.columns
        for hh_field in [
            "Tenure Status of the Main Residence",
            "Rent Paid",
            "Number of Properties other than Household Main Residence",
            "Type",
            "Rental Income from Real Estate",
            "Income from Pensions",
            "Regular Social Transfers",
            "Value of the Main Residence",
            "Value of other Properties",
            "Value of Household Vehicles",
            "Value of Household Valuables",
            "Value of Self-Employment Businesses",
            "Wealth in Deposits",
            "Mutual Funds",
            "Bonds",
            "Value of Private Businesses",
            "Shares",
            "Managed Accounts",
            "Money owed to Households",
            "Other Assets",
            "Voluntary Pension",
            "Outstanding Balance of HMR Mortgages",
            "Outstanding Balance of Mortgages on other Properties",
            "Outstanding Balance of Credit Line",
            "Outstanding Balance of Credit Card Debt",
            "Outstanding Balance of other Non-Mortgage Loans",
            "Consumption of Consumer Goods/Services as a Share of Income",
            "Corresponding Individuals ID",
            "Wealth Other Real Assets",
            "Wealth in Real Assets",
            "Wealth in Other Financial Assets",
            "Wealth in Financial Assets",
            "Wealth",
            "Debt",
            "Net Wealth",
            "Employee Income",
            "Income",
        ]:
            assert hh_field in population.household_data.columns

        # Check individual gender
        assert np.all(population.individual_data["Gender"].isin([1, 2]))

        # Check individual age
        assert np.all(population.individual_data["Age"] >= 0)


def test__household_consumption(multic_readers_with_was, multic_industry_data_with_was, configuration, exogenous_data_with_was):
    # Check if WAS data is available
    gbr_country = Country("GBR")
    was_reader = None
    for key in multic_readers_with_was.was.keys():
        if (isinstance(key, Country) and key == gbr_country) or (isinstance(key, str) and key == "GBR"):
            was_reader = multic_readers_with_was.was[key]
            break
    
    if was_reader is None:
        pytest.skip("WAS data not available for GBR in test fixtures")

    industries = AGGREGATED_INDUSTRIES

    country = Country("GBR")
    proxy_country = Country("GBR")
    year = 2014
    population_ratio = multic_readers_with_was.world_bank.get_population(
        country=country, year=year
    ) / multic_readers_with_was.world_bank.get_population(country=proxy_country, year=year)

    # Use GBR industry_data from multic_industry_data_with_was
    industry_data_for_country = multic_industry_data_with_was.get(country)
    if industry_data_for_country is None:
        industry_data_for_country = multic_industry_data_with_was[Country("FRA")]

    population = SyntheticWASPopulation.from_readers(
        readers=multic_readers_with_was,
        country_name=proxy_country,
        year=2014,
        scale=10000,
        country_name_short=proxy_country.to_two_letter_code(),
        industries=industries,
        industry_data=industry_data_for_country,
        rent_as_fraction_of_unemployment_rate=0.5,
        total_unemployment_benefits=1000.0,
        population_ratio=population_ratio,
        exogenous_data=exogenous_data_with_was,
        quarter=1,
    )

    assert True


def test__household_sampling(readers_with_was):
    country_name = "GBR"
    year = 2014
    scale = 10_000
    n_households = int(readers_with_was.eurostat.number_of_households(country_name, year) / scale)
    
    # Try to get WAS data - check if available, otherwise skip test
    was_reader = None
    gbr_country = Country("GBR")
    for key in readers_with_was.was.keys():
        if (isinstance(key, Country) and key == gbr_country) or (isinstance(key, str) and key == "GBR"):
            was_reader = readers_with_was.was[key]
            break
    
    if was_reader is None:
        pytest.skip("WAS data not available for GBR in test fixtures")
    
    was_individuals_data = was_reader.individuals_df
    was_households_data = was_reader.households_df

    household_selection, individual_selection = sample_households(
        was_households_data, was_individuals_data, n_households
    )

    assert household_selection.shape[0] == n_households
    assert individual_selection["New Household ID"].nunique() == n_households
    assert np.all(
        individual_selection.groupby(["New Household ID"])["Gender"].count()
        == household_selection["Corresponding Individuals ID"].apply(len)
    )

    large_households = household_selection["Corresponding Individuals ID"].apply(len) > 2

    sample = np.random.choice(household_selection.index[large_households], size=10)

    for i in sample:
        individuals = household_selection.loc[i, "Corresponding Individuals ID"]
        assert individual_selection.loc[individuals, "Corresponding Household ID"].nunique() == 1
        assert np.all(individual_selection.loc[individuals, "Corresponding Household ID"] == i)
    assert True
