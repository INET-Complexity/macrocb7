from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from macro_data.configuration.countries import Country
from macro_data.readers.exogenous_data import ExogenousCountryData
OBSERVED_DATA_COLUMNS = (
    "GDP",
    "CPI",
    "Household Consumption",
    "Government Consumption",
    "Gross Fixed Capital Formation",
)

# The calibration frame stores every observable twice, as a quarter-on-quarter
# rate and as a level, by suffixing the concept name. OBSERVED_DATA_COLUMNS
# holds the bare concept names, so this suffix is appended when looking them up.
CALIBRATION_GROWTH_SUFFIX = " (Growth)"


def _country_code(country: object) -> str:
    """Return a country code from either a string or Country enum."""
    return str(getattr(country, "value", country))


def _period_index(index: pd.Index) -> pd.PeriodIndex:
    """Convert a calibration-data index to quarterly periods."""
    return pd.PeriodIndex([pd.Period(value, freq="Q") for value in index], freq="Q")

def country_scaled_exports(
        country: str | Country,
        industry_data: dict[str | Country, dict[str, pd.DataFrame]],
        scaled_exports: pd.DataFrame,
) -> pd.DataFrame:
    """
    Scale country exports based on a time series of relative export values.

    Takes a time series indicating the relative scaling of exports (normalized to 1 at base period)
    and multiplies by the base period exports to get scaled exports by industry over time.

    Args:
        country (str | Country): The country code or Country object
        industry_data (dict[str | Country, dict[str, pd.DataFrame]]): Industry data by country
        scaled_exports (pd.DataFrame): Time series of relative export scales

    Returns:
        pd.DataFrame: Scaled exports by industry over time
    """
    exports = industry_data[country]["industry_vectors"]["Exports in USD"]
    scaled = scaled_exports[country]
    return pd.DataFrame(exports.values * scaled.values[:, np.newaxis], index=scaled.index).fillna(0)


def country_scaled_imports(
        country: str | Country,
        industry_data: dict[str | Country, dict[str, pd.DataFrame]],
        scaled_imports: pd.DataFrame,
) -> pd.DataFrame:
    """
    Scale country imports based on a time series of relative import values.

    Takes a time series indicating the relative scaling of imports (normalized to 1 at base period)
    and multiplies by the base period imports to get scaled imports by industry over time.

    Args:
        country (str | Country): The country code or Country object
        industry_data (dict[str | Country, dict[str, pd.DataFrame]]): Industry data by country
        scaled_imports (pd.DataFrame): Time series of relative import scales

    Returns:
        pd.DataFrame: Scaled imports by industry over time
    """
    imports = industry_data[country]["industry_vectors"]["Imports in USD"]
    scaled = scaled_imports[country]
    return pd.DataFrame(imports.values * scaled.values[:, np.newaxis], index=scaled.index).fillna(0)


def add_row_to_calibration(
        calibration_data: pd.DataFrame,
        industry_data: dict[str | Country, dict[str, pd.DataFrame]],
        year: int,
        quarter: int,
) -> pd.DataFrame:
    """
    Add Rest of World (ROW) data to the calibration dataset.

    This function computes and adds ROW exports, imports, and PPI data to the calibration dataset
    based on the data from other countries.

    Args:
        calibration_data (pd.DataFrame): Existing calibration data for all countries
        industry_data (dict[str | Country, dict[str, pd.DataFrame]]): Industry-level data by country
        year (int): The year for calibration
        quarter (int): The quarter for calibration

    Returns:
        pd.DataFrame: Calibration data with ROW information added
    """
    countries = list(calibration_data.columns.get_level_values(0).unique())

    total_country_imports_base = sum(
        [industry_data[country]["industry_vectors"]["Imports in USD"] for country in countries]
    )
    total_country_exports_base = sum(
        [industry_data[country]["industry_vectors"]["Exports in USD"] for country in countries]
    )  # type: ignore

    all_exports = calibration_data.xs("Exports (Value)", axis=1, level=1)
    all_imports = calibration_data.xs("Imports (Value)", axis=1, level=1)

    scaled_exports = all_exports / all_exports.loc[f"{year}-Q{quarter}"].iloc[0]
    scaled_imports = all_imports / all_imports.loc[f"{year}-Q{quarter}"].iloc[0]

    total_country_exports = sum(
        [country_scaled_exports(country, industry_data, scaled_exports) for country in countries]
    )

    row_scale_exports = total_country_exports / total_country_exports_base.values  # type: ignore
    row_exports_base = industry_data["ROW"]["industry_vectors"]["Exports in USD"]

    # TODO is this OK ? I'd fill with the mean
    row_scale_exports.fillna(1, inplace=True)

    row_exports = row_scale_exports * row_exports_base.values
    total_row_exports = row_exports.sum(axis=1)

    total_country_imports = sum(
        [country_scaled_imports(country, industry_data, scaled_imports) for country in countries]
    )

    row_imports = total_country_exports + row_exports - total_country_imports
    # clip to be positive imports
    total_row_imports = row_imports.sum(axis=1)

    total_nominal_output = calibration_data.xs("Gross Output (Value)", axis=1, level=1).sum(axis=1)
    total_real_output = calibration_data.xs("Real Gross Output (Value)", axis=1, level=1).sum(axis=1)

    row_ppi = total_nominal_output / total_real_output

    calibration_data[("ROW", "Exports (Value)")] = total_row_exports
    calibration_data[("ROW", "Imports (Value)")] = total_row_imports
    calibration_data[("ROW", "Exports (Growth)")] = calibration_data[("ROW", "Exports (Value)")].pct_change(
        fill_method=None
    )
    calibration_data[("ROW", "Imports (Growth)")] = calibration_data[("ROW", "Imports (Value)")].pct_change(
        fill_method=None
    )

    calibration_data[("ROW", "PPI (Value)")] = row_ppi
    calibration_data[("ROW", "PPI (Growth)")] = calibration_data[("ROW", "PPI (Value)")].pct_change(fill_method=None)

    # real imports are imports over ppi
    calibration_data[("ROW", "Real Imports (Value)")] = (
            calibration_data[("ROW", "Imports (Value)")] / calibration_data[("ROW", "PPI (Value)")]
    )

    # same for exports
    calibration_data[("ROW", "Real Exports (Value)")] = (
            calibration_data[("ROW", "Exports (Value)")] / calibration_data[("ROW", "PPI (Value)")]
    )
    return calibration_data


def extract_calibration_data_for_initialisation(
        exogenous_data: dict[Country, ExogenousCountryData],
        industry_data: dict[str | Country, dict[str, pd.DataFrame]],
        country_names: list[Country],
        year: int,
        quarter: int
):
    """
    Extract calibration data for initialisation.

    This function is a placeholder for extracting calibration data for initialisation.
    It currently returns an empty DataFrame.

    Returns:
        pd.DataFrame: Empty DataFrame (to be implemented)
    """
    return extract_calibration_data(
        exogenous_data=exogenous_data,
        industry_data=industry_data,
        country_names=country_names,
        year_end=year,
        quarter_end=quarter
    )


def extract_calibration_data(
        exogenous_data: dict[Country, ExogenousCountryData],
        industry_data: dict[str | Country, dict[str, pd.DataFrame]],
        country_names: list[Country],
        year_end: int,
        quarter_end: int,
        year_start: Optional[int] = None,
        quarter_start: Optional[int] = None,
) -> pd.DataFrame:
    """
    Extract calibration data for an economic model.

    Each country contributes a frame keyed on (country, observable), and those
    are concatenated into one frame. The Rest of World block is then appended,
    as ROW has no data source of its own and is derived from the other countries.

    Args:
        exogenous_data (dict[Country, ExogenousCountryData]): Exogenous data by country
        industry_data (dict[str | Country, dict[str, pd.DataFrame]]): Industry-level data by country,
            including ROW
        country_names (list[Country]): Countries to include, excluding ROW
        year_start (int): The starting year for calibration
        quarter_start (int): The starting quarter for calibration
        year_end (int): The ending year for calibration
        quarter_end (int): The ending quarter for calibration

    Returns:
        pd.DataFrame: Calibration data for every country, with ROW added
    """

    calibration_data = pd.DataFrame()

    if year_start is None or quarter_start is None:
        for country in country_names:
            calibration_data = pd.concat(
                [calibration_data, exogenous_data[country].get_calibration_data(year_end, quarter_end)], axis=1)
    else:
        for country in country_names:
            all_data = pd.concat([all_data, exogenous_data[country].get_calibration_data(year_start, quarter_start)],
                                 axis=1)
            # Filter the data to only include the specified years and quarters for country in country_names
            calibration_data = all_data.loc[
                (all_data.index.year >= year_start) & (all_data.index.year <= year_end) &
                (all_data.index.quarter >= quarter_start) & (
                            all_data.index.quarter <= quarter_end) & all_data.columns.get_level_values(0) == country
                ]
            calibration_data = pd.concat([calibration_data, all_data], axis=1)

    return add_row_to_calibration(
        calibration_data=calibration_data,
        industry_data=industry_data,
        year=year_end,
        quarter=quarter_end,
    )


def _find_country_columns(data: pd.DataFrame, country: str | None) -> DataFrame:
    """Return the five calibration observables belonging to one country.

    The calibration frame is keyed on (country, observable) and stores each
    observable under a suffixed name. Since a single country is selected, the
    country level carries no information, so it is dropped and the columns are
    labelled with the OBSERVED_DATA_COLUMNS names. Each column therefore keeps
    the name of the observable it holds.
    """
    if not isinstance(data.columns, pd.MultiIndex) or data.columns.nlevels < 2:
        raise ValueError("Calibration data must have country and observable column levels.")

    country_values = list(data.columns.get_level_values(0).unique())
    if country is None:
        candidates = [value for value in country_values if _country_code(value) != "ROW"]
        if len(candidates) != 1:
            raise ValueError("Specify country when calibration data contains multiple countries.")
        country_value = candidates[0]
    else:
        matching_values = [value for value in country_values if _country_code(value) == country]
        if not matching_values:
            raise ValueError(f"Country {country!r} is not present in calibration data.")
        country_value = matching_values[0]

    matches = []
    for observable in OBSERVED_DATA_COLUMNS:
        # The bare concept name is preferred, so a frame that already uses it
        # keeps working, and the growth-suffixed name is the fallback.
        match = next(
            (
                column
                for candidate in (observable, f"{observable}{CALIBRATION_GROWTH_SUFFIX}")
                for column in data.columns
                if column[0] == country_value and column[1] == candidate
            ),
            None,
        )
        if match is None:
            raise ValueError(f"Calibration data is missing {observable!r} for {_country_code(country_value)}.")
        matches.append(match)

    observables = data.loc[:, matches]
    observables.columns = list(OBSERVED_DATA_COLUMNS)
    return observables
