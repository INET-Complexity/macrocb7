"""Helpers for locating the calibration observables inside a calibration frame."""

from __future__ import annotations

import pandas as pd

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


def _find_country_columns(data: pd.DataFrame, country: str | None) -> list[object]:
    """Find the five calibration columns belonging to one country."""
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

    columns = []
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
        columns.append(match)
    return columns
