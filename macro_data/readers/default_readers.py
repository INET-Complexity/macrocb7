"""
This module provides centralized data reader management for the macro_data package.
It handles the initialization and coordination of various data readers for different
types of economic data, including ICIO tables, Eurostat data, World Bank indicators,
and more.

The module centers around two main classes:
1. DataPaths: Manages file paths for all data sources
2. DataReaders: Coordinates multiple data readers and provides unified access

Key features:
- Centralized data source management
- Automatic reader initialization
- Data validation and preprocessing
- Exchange rate handling
- Industry aggregation
- Country-specific data processing
"""

import logging
import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from macro_data.configuration.countries import Country
from macro_data.configuration.dataconfiguration import assert_ons_io_allowed
from macro_data.configuration.region import Region
from macro_data.readers.criticality_data.goods_criticality_reader import (
    GoodsCriticalityReader,
)
from macro_data.readers.economic_data.ecb_reader import ECBReader
from macro_data.readers.economic_data.eurostat_reader import EuroStatReader
from macro_data.readers.economic_data.exchange_rates import ExchangeRatesReader
from macro_data.readers.economic_data.imf_reader import IMFReader
from macro_data.readers.economic_data.oecd_economic_data import OECDEconData
from macro_data.readers.economic_data.ons_reader import ONSReader
from macro_data.readers.economic_data.policy_rates import PolicyRatesReader
from macro_data.readers.economic_data.world_bank_reader import WorldBankReader
from macro_data.readers.emissions.emissions_reader import EmissionsReader
from macro_data.readers.icio_sea_matching import (
    add_investment_matrix_to_icio,
    get_investment_fractions,
    match_iot_with_sea,
    reconcile_value_added,
)
from macro_data.readers.io_tables.icio_reader import ICIOReader, split_gfcf_column
from macro_data.readers.io_tables.industries import (
    AGGREGATED_INDUSTRIES,
    ONS_SECTION,
    uses_ons_industries,
)
from macro_data.readers.io_tables.mappings import ICIO_AGGREGATE, ICIO_ALL
from macro_data.readers.io_tables.ons_io_reader import ONSIOReader
from macro_data.readers.population_data.compustat_banks_reader import (
    CompustatBanksReader,
)
from macro_data.readers.population_data.compustat_firms_reader import (
    CompustatFirmsReader,
)
from macro_data.readers.population_data.hfcs_reader import HFCSReader
from macro_data.readers.population_data.was_reader import WASReader
from macro_data.readers.socioeconomic_data.structural_data_reader import (
    StructuralDataReader,
)
from macro_data.readers.util.prune_util import DataFilterWarning


@dataclass
class DataPaths:
    """Manages file paths for all data sources used in the model.

    This class provides a centralized way to manage and access file paths for
    various data sources, including ICIO tables, Eurostat data, World Bank
    indicators, and more.

    Attributes:
        goods_criticality_path (Path): Path to goods criticality data
        exchange_rates_path (Path): Path to exchange rates data
        eurostat_path (Path): Path to Eurostat data directory
        hfcs_path (Path): Path to Household Finance and Consumption Survey data
        icio_paths (dict[int, Path]): Paths to ICIO tables by year
        icio_pivot_paths (dict[int, Path]): Paths to pivoted ICIO data by year
        oecd_econ_path (Path): Path to OECD economic data
        oecd_econ_mapping_path (Path): Path to OECD economic data mappings
        policy_rates_path (Path): Path to policy rates data
        country_codes_path (Path): Path to country codes mapping
        imf_path (Path): Path to IMF data
        ons_path (Path): Path to ONS data
        world_bank_path (Path): Path to World Bank data
        ecb_path (Path): Path to ECB data
        compustat_firms_annual_path (Path): Path to annual Compustat firms data
        compustat_firms_quarterly_path (Path): Path to quarterly Compustat firms data
        compustat_banks_path (Path): Path to Compustat banks data
        emissions_path (Path): Path to emissions data
        dmo_path (Path): Path to UK DMO gilt data
    """

    goods_criticality_path: Path
    exchange_rates_path: Path
    eurostat_path: Path
    hfcs_path: Path
    was_path: Path
    icio_paths: dict[int, Path]
    icio_pivot_paths: dict[int, Path]
    oecd_econ_path: Path
    oecd_econ_mapping_path: Path
    policy_rates_path: Path
    country_codes_path: Path
    imf_path: Path
    ons_path: Path
    world_bank_path: Path
    ecb_path: Path
    compustat_firms_annual_path: Path
    compustat_firms_quarterly_path: Path
    compustat_banks_path: Path
    emissions_path: Path
    dmo_path: Path

    @classmethod
    def default_paths(cls, raw_data_path: Path, icio_years: Iterable[int]):
        """Create default paths for all data sources.

        Args:
            raw_data_path (Path): Base path for raw data
            icio_years (Iterable[int]): Years to include for ICIO data

        Returns:
            DataPaths: Configured paths for all data sources
        """
        return cls(
            goods_criticality_path=raw_data_path / "ihs_markit_goods_criticality" / "UK_2020.csv",
            exchange_rates_path=raw_data_path / "exchange_rates" / "exchange_rates.csv",
            eurostat_path=raw_data_path / "eurostat",
            hfcs_path=raw_data_path / "hfcs",
            was_path=raw_data_path / "was" / "stata",
            icio_paths={year: raw_data_path / "icio" / f"{year}_SML.csv" for year in icio_years},
            icio_pivot_paths={year: raw_data_path / "icio" / f"{year}_SML_P.csv" for year in icio_years},
            oecd_econ_path=raw_data_path / "oecd_econ",
            oecd_econ_mapping_path=raw_data_path / "oecd_econ" / "mappings.json",
            policy_rates_path=raw_data_path / "policy_rates" / "bis_cb_policy_rates.csv",
            country_codes_path=raw_data_path / "notation" / "wikipedia-iso-country-codes.csv",
            imf_path=raw_data_path / "imf",
            ons_path=raw_data_path / "ons",
            world_bank_path=raw_data_path / "world_bank",
            ecb_path=raw_data_path / "ecb",
            compustat_firms_annual_path=raw_data_path / "compustat" / "firms_annual.csv",
            compustat_firms_quarterly_path=raw_data_path / "compustat" / "firms_quarterly.csv",
            compustat_banks_path=raw_data_path / "compustat" / "banks.csv",
            emissions_path=raw_data_path / "emissions",
            dmo_path=raw_data_path / "DMO",
        )

    # @classmethod
    # def all_industries(cls, raw_data_path: Path, icio_years: Iterable[int]):
    #     paths = cls.default_paths(raw_data_path, icio_years)
    #     paths.icio_agg_path = raw_data_path / "icio" / "mappings_all_industries.json"
    #     paths.wiod_sea_agg_path = raw_data_path / "wiod_sea" / "mappings_all_industries.json"
    #     return paths


@dataclass
class DataReaders:
    """Centralized management of all data readers for the model.

    This class coordinates multiple data readers and provides unified access to
    various types of economic data. It handles initialization, data validation,
    and preprocessing for all data sources.

    Attributes:
        icio (dict[int, ICIOReader]): ICIO table readers by year
        structural_data (StructuralDataReader): Historical structural-data reader
        oecd_econ (OECDEconData): OECD economic data reader
        world_bank (WorldBankReader): World Bank data reader
        hfcs (dict[str, HFCSReader]): Household Finance and Consumption Survey readers
        was (dict[str, WASReader]): Wealth and Assets Survey readers
        eurostat (EuroStatReader): Eurostat data reader
        ons (ONSReader): ONS data reader
        policy_rates (PolicyRatesReader): Policy rates reader
        imf_reader (IMFReader): IMF data reader
        exchange_rates (ExchangeRatesReader): Exchange rates reader
        goods_criticality (GoodsCriticalityReader): Goods criticality reader
        ecb_reader (ECBReader): ECB data reader
        compustat_firms (CompustatFirmsReader): Compustat firms data reader
        compustat_banks (CompustatBanksReader): Compustat banks data reader
        emissions (EmissionsReader): Emissions data reader
        dmo_path (Path): Path to UK DMO gilt data
        regions_dict (Optional[dict[Country, list[Region]]]): Regional disaggregation mapping
    """

    icio: dict[int, ICIOReader]
    structural_data: StructuralDataReader
    oecd_econ: OECDEconData
    world_bank: WorldBankReader
    hfcs: dict[str, HFCSReader]
    was: dict[str, WASReader]
    eurostat: EuroStatReader
    ons: ONSReader
    policy_rates: PolicyRatesReader
    imf_reader: IMFReader
    exchange_rates: ExchangeRatesReader
    goods_criticality: GoodsCriticalityReader
    ecb_reader: ECBReader
    compustat_firms: CompustatFirmsReader
    compustat_banks: CompustatBanksReader
    emissions: EmissionsReader
    dmo_path: Path
    regions_dict: Optional[dict[Country, list[Region]]] = None

    @classmethod
    def from_raw_data(
        cls,
        raw_data_path: Path | str,
        country_list: list[Country | Region],
        simulation_year: int,
        scale_dict: dict[Country, int],
        industries: list[str],
        aggregate_industries: bool = True,
        imputed_rent_year: int = 2017,
        exog_data_range: Tuple[int, int] = (2010, 2018),
        prune_date: Optional[date] = None,
        force_single_hfcs_survey: bool = False,
        single_icio_survey: bool = False,
        proxy_country_dict: dict[Country, Country] = None,
        use_disagg_can_2014_reader: bool = False,
        use_provincial_can_reader: bool = False,
        use_ons_io: bool = False,
        regions_dict: dict[Country, list[Region]] = None,
    ):
        if regions_dict:
            all_regions = [region for regions in regions_dict.values() for region in regions]
            country_list = list(set(country_list) - set(all_regions))

        if proxy_country_dict is None:
            proxy_country_dict = {country: country for country in country_list}

        if use_ons_io:
            foreign_proxies = [
                proxy
                for country, proxy in proxy_country_dict.items()
                if proxy not in (None, country) and country in country_list
            ]
            assert_ons_io_allowed(
                countries=country_list,
                proxy_countries=foreign_proxies,
                aggregate_industries=aggregate_industries,
                can_disaggregation=use_disagg_can_2014_reader,
                aggregation_structure=regions_dict,
            )

        raw_data_path = Path(raw_data_path)
        short_names = {country_name: country_name.to_two_letter_code() for country_name in country_list}

        if single_icio_survey:
            all_years = [simulation_year]
        else:
            all_years = range(exog_data_range[0], exog_data_range[1] + 1)

        datapaths = DataPaths.default_paths(raw_data_path, all_years)

        icio_mapping = ICIO_AGGREGATE if aggregate_industries else ICIO_ALL

        goods_criticality = GoodsCriticalityReader.from_csv(path=datapaths.goods_criticality_path)
        exchange_rates = ExchangeRatesReader.from_csv(path=datapaths.exchange_rates_path)

        eurostat = EuroStatReader(path=datapaths.eurostat_path, country_code_path=datapaths.country_codes_path)

        eu_only = [country for country in country_list if country.is_eu_country]
        proxy_eu = list(proxy_country_dict.values())

        eu_only = list(set(eu_only).union(set(proxy_eu)))

        microdata_only = [country for country in country_list if country.has_microdata]
        proxy_microdata = list(proxy_country_dict.values())
        microdata_only = list(set(microdata_only).union(set(proxy_microdata)))

        def get_investment_year(year: int, country_names_: Optional[list[Country | Region]] = None):
            if country_names_ is None:
                country_names_ = country_list
            return get_investment_fractions(country_names_, eurostat, proxy_country_dict, year)

        if use_ons_io:
            workbook = datapaths.ons_path / "ons_input_output_supply_use_tables.xlsx"
            icio = {
                year: ONSIOReader.from_supply_use(
                    path=workbook,
                    year=year,
                    exchange_rates=exchange_rates,
                    investment_fractions=_gbr_investment_fractions(eurostat, country_list[0], year),
                    considered_countries=country_list,
                )
                for year in all_years
            }
        else:
            icio = {
                year: ICIOReader.agg_from_csv(
                    path=datapaths.icio_paths[year],
                    pivot_path=datapaths.icio_pivot_paths[year],
                    considered_countries=country_list,
                    industries=industries,
                    year=year,
                    exchange_rates=exchange_rates,
                    imputed_rent_fraction=eurostat.get_imputed_rent_fraction(microdata_only, imputed_rent_year),
                    investment_fractions=get_investment_year(year),
                    proxy_country_dict=proxy_country_dict,
                    aggregation_type="Aggregate" if aggregate_industries else "All",
                )
                for year in all_years
            }

        total_output = {}
        for country in country_list:
            total_output[country] = icio[simulation_year].get_total_output(country).sum()

        eurostat = EuroStatReader(
            path=datapaths.eurostat_path, country_code_path=datapaths.country_codes_path, total_output=total_output
        )

        # Resolve each country to the source whose microdata should back it: an
        # explicit proxy override always wins, otherwise fall back to the country
        # itself. This ensures, for example, that GBR→FRA loads HFCS under the FRA
        # key rather than GBR.
        proxified = [proxy_country_dict.get(country, country) for country in country_list]

        hfcs = {
            proxy_country: HFCSReader.from_csv(
                country_name=proxy_country,
                country_name_short=proxy_country.to_two_letter_code(),
                hfcs_data_path=datapaths.hfcs_path,
                year=2017,  # temporary fix
                exchange_rates=exchange_rates,
                num_surveys=1 if force_single_hfcs_survey else 5,
            )
            for country_name, proxy_country in zip(country_list, proxified)
        }

        # Load WAS only when GBR is present without an explicit proxy override —
        # when a proxy is set the dispatch in DataWrapper will route GBR through
        # the HFCS proxy path and WAS will be unused.
        was = {}
        for country_name in country_list:
            two_letter_code = country_name.to_two_letter_code()
            country_code = country_name.convert_two_letter_to_three(two_letter_code)
            if country_code != "GBR":
                continue
            if proxy_country_dict.get(country_name) not in (None, country_name):
                continue
            try:
                was[country_name] = WASReader.from_stata(
                    country_name=country_name,
                    country_name_short=country_name.to_two_letter_code(),
                    was_data_path=datapaths.was_path,
                    year=simulation_year,
                )
            except FileNotFoundError:
                logging.warning("WAS data files not found for GBR. Falling back to HFCS data.")

        if use_disagg_can_2014_reader:
            # check that only Canada is in the country names
            if country_list != [Country("CAN")]:
                raise ValueError("Only Canada is supported for this reader.")

            if simulation_year != 2014:
                raise ValueError("Only 2014 is supported for this reader.")
            disagg_path = raw_data_path / "icio" / "icio_can_2014_disagg.csv"
            df = pd.read_csv(disagg_path, header=[0, 1], index_col=[0, 1])
            icio[simulation_year].iot = df
            industries = df.loc["ROW"].index.unique()
            if "Household Fixed Capital Formation" not in df["CAN"].columns:
                df = split_gfcf_column(
                    considered_countries=[Country("CAN")],
                    industries=industries,
                    iot=df,
                    investment_fractions=get_investment_year(simulation_year, [Country("CAN")]),
                )
            icio[simulation_year].iot = df
            icio[simulation_year].industries = industries

        if use_provincial_can_reader:
            # check that Canada is in the country names
            if Country("CAN") not in country_list:
                raise ValueError("Canada must be in the country names for this reader.")
            if not regions_dict:
                raise ValueError("Must provide regional disaggregation dictionary.")
            if simulation_year != 2014:
                raise ValueError("Only 2014 is supported for this reader.")
            disagg_path = raw_data_path / "icio" / "icio_2014_can_provinces.csv"
            df = pd.read_csv(disagg_path, header=[0, 1], index_col=[0, 1])

            df *= 1e6  # Scale to millions

            all_provinces = []
            for key, value in regions_dict.items():
                all_provinces.extend(value)

            countries_set = set(all_provinces).union(set(country_list)) - set(regions_dict.keys())
            # countries_set = countries_set.union(Country("ROW"))

            countries_and_regions = list(countries_set)

            # df = normalise_iot(
            #     iot=df,
            #     industries=industries,
            #     considered_countries=countries_and_regions,
            #     investment_fractions=get_investment_year(simulation_year, countries_and_regions),
            # )

            industry_cols = df.columns.get_level_values(1).isin(industries)
            non_total_rows = df.index.get_level_values(0) != "TOTAL"

            df.loc[("TOTAL", "Intermediate Inputs"), industry_cols] = df.loc[non_total_rows, industry_cols].sum(axis=0)

            outputs = df.loc[("TOTAL", "Output"), industry_cols].groupby(level=0).sum()

            for large_country, regions in regions_dict.items():
                renorm_output = outputs.loc[regions] / outputs.loc[regions].sum()
                renorm_output = renorm_output.to_dict()

            df.rename(columns={"OUT": "TOTAL"}, level=0, inplace=True)

            df = split_gfcf_column(
                considered_countries=countries_and_regions,
                industries=industries,
                iot=df,
                investment_fractions=get_investment_year(simulation_year, countries_and_regions),
            )

            icio[simulation_year].iot = df.sort_index()
            icio[simulation_year].considered_countries = countries_and_regions

            for large_country, regions in regions_dict.items():
                for rents in (icio[simulation_year].imputed_rents, icio[simulation_year].paid_rents):
                    for region in regions:
                        rents[region] = rents[large_country] * renorm_output[region]
                    del rents[large_country]

            # country_names = all_countries
        else:
            countries_and_regions = None

        ons_reader = ONSReader(path=datapaths.ons_path)

        if countries_and_regions is None:
            value_added_dict = {
                country_name: icio[simulation_year].get_value_added_series(country_name)
                * icio[simulation_year].yearly_factor
                for country_name in country_list
            }
        else:
            value_added_dict = {
                country_name: icio[simulation_year].get_value_added_series(country_name)
                * icio[simulation_year].yearly_factor
                for country_name in countries_and_regions
            }
            for key, value in regions_dict.items():
                value_added_dict[key] = sum([value_added_dict[region] for region in value])

        structural_data = StructuralDataReader.from_downloaded_tables(
            year=simulation_year,
            industries=industries,
            exchange_rates=exchange_rates,
            country_names=country_list,
            value_added_dict=value_added_dict,
            aggregation_type="Aggregate" if aggregate_industries else "All",
            proxy_country_dict=proxy_country_dict,
            regions_dict=regions_dict,
            eurostat_reader=eurostat,
            ons_reader=ons_reader,
            use_ons_industries=use_ons_io,
        )

        reconcile_value_added(
            icio_reader=icio[simulation_year],
            sea_reader=structural_data,
            country_names=country_list,
            regions_dict=regions_dict,
        )

        add_investment_matrix_to_icio(
            icio_reader=icio[simulation_year],
            sea_reader=structural_data,
            country_names=country_list,
            regions_dict=regions_dict,
        )

        match_iot_with_sea(
            icio_reader=icio[simulation_year],
            sea_reader=structural_data,
            country_names=country_list,
            regions_dict=regions_dict,
        )

        oecd_econ = OECDEconData(
            path=datapaths.oecd_econ_path,
            scale_dict=scale_dict,
        )

        policy_rates = PolicyRatesReader(
            path=datapaths.policy_rates_path, country_code_path=datapaths.country_codes_path
        )

        imf_reader = IMFReader.from_data(data_path=datapaths.imf_path, scale_dict=scale_dict)

        world_bank = WorldBankReader(path=datapaths.world_bank_path)

        ecb_reader = ECBReader(path=datapaths.ecb_path)

        all_countries = list(set(country_list).union(set(proxy_country_dict.values())))

        compustat_firms = CompustatFirmsReader.from_raw_data(
            year=simulation_year,
            quarter=1,
            countries=all_countries,
            raw_annual_path=datapaths.compustat_firms_annual_path,
            raw_quarterly_path=datapaths.compustat_firms_quarterly_path,
        )

        compustat_banks = CompustatBanksReader.from_raw_data(
            year=simulation_year, quarter=1, raw_quarterly_path=datapaths.compustat_banks_path, countries=all_countries
        )

        if prune_date:
            exchange_rates.prune(prune_date)
            eurostat.prune(prune_date)
            icio = prune_icio_dict(icio, prune_date)
            structural_data.prune(prune_date)
            oecd_econ.prune(prune_date)
            policy_rates.prune(prune_date)
            imf_reader.prune(prune_date)
            world_bank.prune(prune_date)

        emissions = EmissionsReader.read_price_data(datapaths.emissions_path)

        return cls(
            icio=icio,
            structural_data=structural_data,
            oecd_econ=oecd_econ,
            world_bank=world_bank,
            hfcs=hfcs,
            was=was,
            eurostat=eurostat,
            ons=ons_reader,
            policy_rates=policy_rates,
            imf_reader=imf_reader,
            exchange_rates=exchange_rates,
            goods_criticality=goods_criticality,
            ecb_reader=ecb_reader,
            compustat_firms=compustat_firms,
            compustat_banks=compustat_banks,
            emissions=emissions,
            dmo_path=datapaths.dmo_path,
            regions_dict=regions_dict,
        )

    @classmethod
    def get_investment_fractions(
        cls,
        country_names: list[Country],
        eurostat: EuroStatReader,
        proxy_country_dict: dict[Country, Country],
        year: int,
    ) -> dict[Country, dict[str, float]]:
        """Calculate investment fractions for each country.

        This method computes the distribution of investment across different sectors
        (firms, households, government) for each country, using either direct data
        for EU countries or proxy data for non-EU countries.

        Args:
            country_names (list[Country]): List of countries to process
            eurostat (EuroStatReader): Eurostat data reader instance
            proxy_country_dict (dict[Country, Country]): Mapping of countries to their proxy countries
            year (int): Reference year for the data

        Returns:
            dict[Country, dict[str, float]]: Investment fractions by country and sector
        """
        investment_fractions = {}
        for country_name in country_names:
            if country_name.is_eu_country:
                investment_fractions[country_name] = eurostat.get_investment_fractions_of_country(
                    country_name, year=year
                )
            else:
                investment_fractions[country_name] = eurostat.get_investment_fractions_of_country(
                    proxy_country_dict[country_name], year=year
                )
        return investment_fractions

    def get_exogenous_data(self, country_name: Country) -> Optional[dict[str, Any]]:
        """Retrieve exogenous economic data for a country.

        This method collects various exogenous economic indicators for a country,
        including inflation, sectoral growth, unemployment rates, and other key
        economic metrics.

        Args:
            country_name (Country): Country to get data for

        Returns:
            Optional[dict[str, Any]]: Dictionary of economic indicators, or None if data is unavailable
        """
        try:
            return {
                "log_inflation": self.world_bank.get_log_inflation(country_name),
                "sectoral_growth": self.eurostat.get_perc_sectoral_growth(country_name),
                "unemployment_rate": self.oecd_econ.get_unemployment_rate(country_name),
                "house_price_index": self.oecd_econ.get_house_price_index(country_name),
                "vacancy_rate": self.oecd_econ.get_vacancy_rate(country_name),
                "total_firm_deposits_and_debt": self.eurostat.get_total_industry_debt_and_deposits(country_name),
            }
        except KeyError:
            return None

    def get_benefits_inflation_data(
        self, country_name: Country, year_min: int, year_max: int, exogenous_data: dict[str, Any]
    ) -> pd.DataFrame:
        """Calculate benefits and inflation data for a country.

        This method processes unemployment benefits, other benefits, and inflation
        data for a country over a specified time period. It interpolates quarterly
        values and merges with inflation and unemployment rate data.

        Args:
            country_name (Country): Country to analyze
            year_min (int): Start year for the analysis
            year_max (int): End year for the analysis
            exogenous_data (dict[str, Any]): Dictionary containing exogenous economic data

        Returns:
            pd.DataFrame: DataFrame containing benefits and inflation data with quarterly frequency
        """
        years = range(year_min, year_max)
        unemp = [
            self.oecd_econ.unemployment_benefits_gdp_pct(country_name, year)
            * self.world_bank.get_current_scaled_gdp(country_name, year)
            for year in years
        ]
        other = [
            self.oecd_econ.all_benefits_gdp_pct(country_name, year)
            * self.world_bank.get_current_scaled_gdp(country_name, year)
            - unemp[i]
            for i, year in enumerate(years)
        ]

        benefits_data = pd.DataFrame(
            data={"Unemployment Benefits": unemp, "Other Total Benefits": other},
            index=pd.DatetimeIndex(
                pd.date_range(
                    start=f"{years[0]}-01-01",
                    end=f"{years[-1] + 1}-01-01",
                    freq="YE",
                )
            ),
        )

        benefits_data = benefits_data.resample("QE").interpolate("linear")
        benefits_data.index = pd.DatetimeIndex([pd.Timestamp(d.year, d.month, 1) for d in benefits_data.index])
        log_inflation = exogenous_data["log_inflation"]["Real CPI Inflation"].copy()
        log_inflation.index = pd.to_datetime(log_inflation.index, format="%Y-%m")
        data = pd.merge_asof(benefits_data, log_inflation, left_index=True, right_index=True)
        unemployment_rate = exogenous_data["unemployment_rate"]["Unemployment Rate"].copy()
        unemployment_rate.index = pd.to_datetime(unemployment_rate.index, format="%Y-%m")
        data = pd.merge_asof(data, unemployment_rate, left_index=True, right_index=True)
        return data

    def get_total_benefits_lcu(self, country_name: Country, year: int) -> float:
        """Calculate total benefits in local currency units.

        This method computes the total benefits (including unemployment and other benefits)
        for a country in its local currency units.

        Args:
            country_name (Country): Country to analyze
            year (int): Reference year

        Returns:
            float: Total benefits in local currency units
        """
        return self.oecd_econ.all_benefits_gdp_pct(country_name, year) * self.world_bank.get_current_scaled_gdp(
            country_name, year
        )

    def get_total_unemployment_benefits_lcu(self, country_name: Country, year: int) -> float:
        """Calculate total unemployment benefits in local currency units.

        This method computes the total unemployment benefits for a country
        in its local currency units.

        Args:
            country_name (Country): Country to analyze
            year (int): Reference year

        Returns:
            float: Total unemployment benefits in local currency units
        """
        return self.oecd_econ.unemployment_benefits_gdp_pct(
            country_name, year
        ) * self.world_bank.get_current_scaled_gdp(country_name, year)

    def get_govt_debt_lcu(self, country: Country, year: int) -> float:
        """Calculate government debt in local currency units.

        This method computes the total government debt for a country
        in its local currency units.

        Args:
            country (Country): Country to analyze
            year (int): Reference year

        Returns:
            float: Government debt in local currency units
        """
        return self.oecd_econ.general_gov_debt(country, year) * self.exchange_rates.from_usd_to_lcu(country, year)

    def get_export_taxes(self, country: Country, year: int) -> float:
        """Calculate export taxes for a country.

        This method computes the total export taxes for a country based on
        its exports and exchange rates.

        Args:
            country (Country): Country to analyze
            year (int): Reference year

        Returns:
            float: Total export taxes
        """
        return (
            self.world_bank.get_lcu_exports(country, year)
            * self.exchange_rates.from_usd_to_lcu(country, year)
            / self.icio[year].get_exports(country).sum()
        )

    def get_national_accounts_growth(self, country: Country) -> pd.DataFrame:
        """Calculate national accounts growth rates.

        This method combines growth rate data from both IMF and OECD sources,
        with IMF data taking precedence for overlapping indicators.

        Args:
            country (Country): Country to analyze

        Returns:
            pd.DataFrame: Combined growth rate data from IMF and OECD sources
        """
        if isinstance(country, Region):
            country = country.parent_country
        imf_growth = self.imf_reader.get_na_growth_rates(country)
        oecd_growth = self.oecd_econ.get_na_growth_rates(country)

        # pick columns of oecd growth not in imf growth
        oecd_growth = oecd_growth[oecd_growth.columns.difference(imf_growth.columns)]

        # merge the two dataframes, ensuring that imf growth has the index
        merged = pd.merge_asof(imf_growth, oecd_growth, left_index=True, right_index=True)
        merged = merged.loc[imf_growth.index]
        return merged

    def expand_weights_by_income(self, year: int, country: str | Country):
        """Expand consumption weights by income quantile.

        This method calculates consumption weights for each industry and income
        quantile, using OECD data for income distribution and ICIO data for
        consumption shares. An ONS industry list takes its industry mix from the
        104-sector household-consumption column. The OECD table only tilts that
        mix across quintiles.

        Args:
            year (int): Reference year
            country (str | Country): Country to analyze

        Returns:
            pd.DataFrame: Consumption weights by industry and income quantile
        """
        reader = self.icio[year]
        if uses_ons_industries(list(reader.industries)):
            household_consumption = reader.get_hh_consumption_series(country).reindex(reader.industries)
            section_weights = self.oecd_econ.get_household_consumption_by_income_quantile(country=country, year=year)
            section_weights.index = AGGREGATED_INDUSTRIES
            return ons_household_quantile_weights(household_consumption, section_weights)

        weights_by_income = self.oecd_econ.get_household_consumption_by_income_quantile(country=country, year=year)
        weights_by_income.index = AGGREGATED_INDUSTRIES
        consumption_shares = reader.get_consumption_shares_series(country)

        weights_by_income_all = pd.DataFrame(index=consumption_shares.index, columns=weights_by_income.columns)

        dictionary = self.icio[year].get_updated_dictionary()

        for aggregate_industry in AGGREGATED_INDUSTRIES:
            sub_industries = dictionary.get(aggregate_industry, [])
            if not sub_industries:
                continue

            sub_industries = [s_ind for s_ind in sub_industries if s_ind in consumption_shares.index]

            shares = consumption_shares.loc[sub_industries]
            # Sections households no longer buy from firms (rent in L) get zero weight.
            shares = shares.div(shares.sum()).fillna(0.0)
            agg_weights = weights_by_income.loc[aggregate_industry]
            sub_weights = pd.DataFrame(
                np.outer(shares.values, agg_weights.values), index=sub_industries, columns=weights_by_income.columns
            )
            weights_by_income_all.loc[sub_industries] = sub_weights

        weights_by_income_all = weights_by_income_all.astype(float)
        weights_by_income_all /= weights_by_income_all.sum(axis=0)
        weights_by_income_all.index = range(weights_by_income_all.shape[0])
        weights_by_income = weights_by_income_all
        return weights_by_income

    @property
    def wiod_sea(self) -> StructuralDataReader:
        """Backward-compatible alias for the structural-data reader."""
        return self.structural_data


def ons_household_quantile_weights(
    household_consumption: pd.Series,
    section_quantile_weights: pd.DataFrame,
) -> pd.DataFrame:
    """Quintile consumption shares whose industry mix is the ONS household column.

    ``section_quantile_weights`` is the OECD section-by-quintile table. It changes
    how much of a section each quintile buys. The products inside a section stay in
    the proportions of ``household_consumption``.
    """
    consumption = household_consumption.astype(float).clip(lower=0).fillna(0.0)
    if float(consumption.sum()) <= 0:
        consumption = pd.Series(1.0, index=consumption.index)
    ons_share = consumption / float(consumption.sum())

    section_weights = section_quantile_weights.astype(float).clip(lower=0).fillna(0.0)
    section_mean = section_weights.mean(axis=1).replace(0.0, np.nan)
    tilt = section_weights.div(section_mean, axis=0).fillna(1.0)
    neutral = pd.Series(1.0, index=tilt.columns)

    def section_tilt(code: str) -> pd.Series:
        section = ONS_SECTION[str(code)]
        return tilt.loc[section] if section in tilt.index else neutral

    aligned_tilt = pd.DataFrame(
        [section_tilt(code) for code in ons_share.index],
        index=ons_share.index,
        columns=tilt.columns,
    )

    weighted = aligned_tilt.mul(ons_share, axis=0)
    column_totals = weighted.sum(axis=0).replace(0.0, np.nan)
    weighted = weighted.div(column_totals, axis=1).fillna(0.0)
    weighted.index = range(len(weighted))
    return weighted


def _gbr_investment_fractions(
    eurostat: EuroStatReader,
    country: Country | str,
    year: int,
) -> dict[Country | str, dict[str, float]]:
    """Firm, household and government GFCF shares for the ONS reader.

    Eurostat's investment file has no GBR row. Falling through to the reader proxy
    would either recurse or use another country, so stop here instead.
    """
    code = country.value if isinstance(country, Country) else str(country)
    investment = eurostat.data["investment_percentage_of_gdp"]
    if investment.loc[investment["geo"] == code].empty:
        raise ValueError(
            "ONS supply and use tables need Eurostat investment shares for GBR "
            "(firm, household and government), and tec00132 has no GBR row."
        )
    return {country: eurostat.get_investment_fractions_of_country(country, year)}


def prune_icio_dict(icio_dict: dict[int, Any], prune_date: date):
    """Prune ICIO dictionary to remove data before a specific date.

    This function filters the ICIO dictionary to keep only data from years
    after the specified prune date.

    Args:
        icio_dict (dict[int, Any]): Dictionary of ICIO data by year
        prune_date (date): Date to prune from

    Returns:
        dict[int, Any]: Filtered ICIO dictionary
    """
    # make sure prune date is the year in int format

    icio_dict = {year: icio for year, icio in icio_dict.items() if year >= prune_date.year}

    if not icio_dict:
        warnings.warn(
            f"No ICIO data was kept for date {prune_date}.",
            DataFilterWarning,
        )
    return icio_dict
