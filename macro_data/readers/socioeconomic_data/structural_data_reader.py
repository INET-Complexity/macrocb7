from __future__ import annotations

import warnings
from datetime import date
from typing import Literal, Optional

import numpy as np
import pandas as pd

from macro_data.configuration.countries import Country
from macro_data.configuration.region import Region
from macro_data.readers.economic_data.eurostat_reader import EuroStatReader
from macro_data.readers.economic_data.exchange_rates import ExchangeRatesReader
from macro_data.readers.economic_data.ons_reader import ONSReader
from macro_data.readers.io_tables.mappings import WIOD_AGGREGATE, WIOD_ALL
from macro_data.readers.util.prune_util import prune_index

IDX = pd.IndexSlice


def _country_label(country: str | Country | Region) -> str:
    if isinstance(country, Country):
        # Use ISO3 code as the canonical key to match exchange rates and table indices.
        return country.value
    return str(country)


class StructuralDataReader:
    """Harmonized structural-data reader replacing WIOD-SEA monetary fields."""

    def __init__(
        self,
        df: pd.DataFrame,
        year: int,
        industries: list[str],
        exchange_rates: ExchangeRatesReader,
        source_years: Optional[dict[str, dict[str, int]]] = None,
    ):
        self.df = df
        self.year = year
        self.industries = industries
        self.exchange_rates = exchange_rates
        self.source_years = source_years or {}
        self.clean_data()

    @classmethod
    def from_downloaded_tables(
        cls,
        aggregation_type: Literal["All", "Aggregate"],
        year: int,
        country_names: list[str | Country | Region],
        industries: list[str],
        exchange_rates: ExchangeRatesReader,
        value_added_dict: dict[str | Country | Region, pd.Series],
        proxy_country_dict: Optional[dict[Country, Country]] = None,
        regions_dict: Optional[dict[Country, list[Region]]] = None,
        eurostat_reader: Optional[EuroStatReader] = None,
        ons_reader: Optional[ONSReader] = None,
        use_ons_industries: bool = False,
    ) -> "StructuralDataReader":
        proxy_country_dict = proxy_country_dict or {}
        if eurostat_reader is None or ons_reader is None:
            raise ValueError("Both EuroStatReader and ONSReader must be provided.")

        raw_rows: list[dict[str, object]] = []
        source_years: dict[str, dict[str, int]] = {}
        for country_name in country_names:
            target_country = _country_label(country_name)
            source_country = cls._resolve_source_country(country_name, proxy_country_dict)
            if source_country == Country("GBR"):
                country_rows, years_used = ons_reader.get_structural_country_rows(
                    country=source_country,
                    requested_year=year,
                    output_country=target_country,
                    use_ons_industries=use_ons_industries,
                )
            else:
                country_rows, years_used = eurostat_reader.get_structural_country_rows(
                    country=source_country,
                    requested_year=year,
                    output_country=target_country,
                )
            raw_rows.extend(country_rows)
            source_years[target_country] = years_used

        if not raw_rows:
            raise ValueError("No historical structural data was loaded.")

        raw_df = pd.DataFrame(raw_rows)
        sea = cls._aggregate_and_rescale(
            raw_df=raw_df,
            aggregation_type=aggregation_type,
            country_names=country_names,
            industries=industries,
            exchange_rates=exchange_rates,
            value_added_dict=value_added_dict,
            year=year,
            regions_dict=regions_dict,
            use_ons_industries=use_ons_industries,
        )

        for country, year_map in source_years.items():
            pretty_years = ", ".join(f"{field}={value}" for field, value in sorted(year_map.items()))
            if any(value != year for value in year_map.values()):
                warnings.warn(
                    f"Using latest structural data <= {year} for {country}: {pretty_years}",
                    stacklevel=2,
                )

        return cls(
            df=sea,
            year=year,
            industries=industries,
            exchange_rates=exchange_rates,
            source_years=source_years,
        )

    @staticmethod
    def _resolve_source_country(
        country_name: str | Country | Region,
        proxy_country_dict: dict[Country, Country],
    ) -> Country:
        if isinstance(country_name, Region):
            country = country_name.parent_country
        elif isinstance(country_name, Country):
            country = country_name
        else:
            country = Country(str(country_name))

        if country == Country("GBR"):
            return country
        if country.is_eu_country:
            return country
        if country not in proxy_country_dict:
            raise ValueError(
                f"{country} requires a proxy country for historical structural data, " "but none was provided."
            )
        return proxy_country_dict[country]

    @classmethod
    def _aggregate_and_rescale(
        cls,
        raw_df: pd.DataFrame,
        aggregation_type: Literal["All", "Aggregate"],
        country_names: list[str | Country | Region],
        industries: list[str],
        exchange_rates: ExchangeRatesReader,
        value_added_dict: dict[str | Country | Region, pd.Series],
        year: int,
        regions_dict: Optional[dict[Country, list[Region]]] = None,
        use_ons_industries: bool = False,
    ) -> pd.DataFrame:
        if use_ons_industries:
            agg_dict_full = {code: code for code in industries}
        else:
            aggregation = WIOD_AGGREGATE if aggregation_type == "Aggregate" else WIOD_ALL
            agg_dict_full = {}
            for key, values in aggregation.items():
                for value in values:
                    agg_dict_full[value] = key

        value_added_by_label = {_country_label(key): value for key, value in value_added_dict.items()}

        def get_value_added(country_key: str | Country | Region) -> pd.Series:
            label = _country_label(country_key)
            if label not in value_added_by_label:
                available = ", ".join(sorted(value_added_by_label.keys()))
                raise KeyError(f"Missing value-added data for '{label}'. Available keys: {available}")
            return value_added_by_label[label]

        working = raw_df.copy()
        working["Value"] = np.maximum(1.0, working["Value"])
        working["Value"] /= working["country"].map(exchange_rates.exchange_rates_dict(year))
        working["Value"] *= 1e6
        working["new_code"] = working["code"].map(agg_dict_full)

        sea = working.groupby(["country", "new_code", "variable"])["Value"].sum().unstack()
        sea = sea.loc[sea.index.get_level_values(0).isin([_country_label(country) for country in country_names])]

        sea_industries = sea.index.get_level_values(1).unique()
        not_present_industries = [industry for industry in sea_industries if industry not in industries]
        industry_to_fix = [
            any(industry.startswith(sea_industry[0]) for industry in industries)
            for sea_industry in not_present_industries
        ]

        for sea_industry, should_fix in zip(not_present_industries, industry_to_fix, strict=True):
            if not should_fix:
                continue
            sub_industries = [industry for industry in industries if industry.startswith(sea_industry[0])]
            for country in [_country_label(country) for country in country_names]:
                va_factors = get_value_added(country).loc[sub_industries].values.copy()
                va_total = va_factors.sum()
                if va_total > 0:
                    va_factors /= va_total
                else:
                    va_factors = np.ones_like(va_factors) / len(va_factors)

                for field in sea.columns:
                    field_vals = np.array(
                        [
                            sea.loc[(country, sub_industry), field] if (country, sub_industry) in sea.index else 0.0
                            for sub_industry in sub_industries
                        ]
                    )
                    field_total = field_vals.sum()
                    field_factors = field_vals / field_total if field_total > 0 else va_factors
                    parent_val = sea.loc[(country, sea_industry), field]
                    for sub_industry, factor in zip(sub_industries, field_factors, strict=True):
                        sea.loc[(country, sub_industry), field] = parent_val * factor

        sea = sea.loc[sea.index.get_level_values(1).isin(industries)]
        sea.index.names = ["Country", "Industry"]
        sea.columns.name = "Field"
        sea.rename(
            {
                "VA": "Value Added",
                "COMP": "Labour Compensation",
                "CAP": "Capital Compensation",
                "K": "Capital Stock",
            },
            axis=1,
            inplace=True,
        )

        # Eurostat GVA files may omit na_item B2G_B3G (CAP). Approximate gross operating
        # surplus as residual GVA at basic prices vs compensation; rescaling below then
        # aligns industry totals with OECD ICIO value added like other SEA fields.
        if (
            "Capital Compensation" not in sea.columns
            and "Value Added" in sea.columns
            and "Labour Compensation" in sea.columns
        ):
            sea["Capital Compensation"] = np.maximum(
                0.0,
                sea["Value Added"] - sea["Labour Compensation"],
            )

        for country in [_country_label(country) for country in country_names]:
            scale = get_value_added(country) / sea.loc[country, "Value Added"]
            scale = np.copy(scale.values)
            for field in ["Value Added", "Labour Compensation", "Capital Compensation", "Capital Stock"]:
                if field in sea.columns:
                    sea.loc[country, field] = (sea.loc[country, field] * scale).values

        if regions_dict is not None:
            for country, regions in regions_dict.items():
                country_label = _country_label(country)
                for region in regions:
                    region_label = _country_label(region)
                    ratios = (get_value_added(region_label) / get_value_added(country_label)).values
                    region._va_ratio = get_value_added(region_label).sum() / get_value_added(country_label).sum()
                    new = (sea.loc[country_label].copy().T * ratios).T
                    new = pd.concat([new], keys=[region_label])
                    new.index.names = sea.index.names
                    new.columns.names = sea.columns.names
                    new = new.fillna(0)
                    sea = pd.concat([sea, new])
                sea.drop(country_label, inplace=True)

        sea = sea.fillna(0)
        sea.sort_index(inplace=True)
        return sea

    def clean_data(self) -> None:
        if "Capital Compensation" in self.df.columns:
            self.df.loc[:, "Capital Compensation"] = np.maximum(0.0, self.df.loc[:, "Capital Compensation"])

    def get_values_in_usd(self, country: str | Country | Region, field: str) -> np.ndarray:
        country_label = _country_label(country)
        return self.df.loc[IDX[country_label, self.industries], field].to_numpy()

    def set_values_in_usd(self, country: str | Country | Region, field: str, values: np.ndarray) -> None:
        country_label = _country_label(country)
        self.df.loc[IDX[country_label, self.industries], field] = values

    def prune(self, prune_date: date):
        mask = prune_index(self.exchange_rates.df.columns, prune_date)
        self.exchange_rates.df = self.exchange_rates.df.loc[:, mask]
