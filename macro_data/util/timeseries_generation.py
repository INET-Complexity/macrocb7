"""Utilities for creating empirical time-series inputs for calibration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from macro_data.data_wrapper import DataWrapper


OBSERVED_DATA_COLUMNS = (
    "GDP (Growth)",
    "CPI (Growth)",
    "Household Consumption (Growth)",
    "Government Consumption (Growth)",
    "Gross Fixed Capital Formation (Growth)",
)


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
        matches = [
            column
            for column in data.columns
            if column[0] == country_value and column[1] == observable
        ]
        if not matches:
            raise ValueError(f"Calibration data is missing {observable!r} for {_country_code(country_value)}.")
        columns.append(matches[0])
    return columns


def create_observed_data(
    datawrapper: DataWrapper,
    start_date: str | pd.Timestamp | int,
    n_quarters: int,
    country: str | None = None,
) -> np.ndarray:
    """Create empirical observables for a quarterly calibration window.

    The returned array has shape ``(1, n_quarters * 5)`` so it can be passed
    directly as ``x`` to the posterior after ``data_simulated`` is flattened.
    Columns follow the simulation observer order: GDP growth, CPI inflation,
    household-consumption growth, government-consumption growth, and
    investment growth.

    Args:
        datawrapper: Preprocessed data containing real calibration series.
        start_date: First quarter, such as ``"2017-Q1"`` or ``"2017-01-01"``.
            An integer year is interpreted as its first quarter.
        n_quarters: Number of consecutive quarters to return.
        country: Optional country code. If omitted, the only non-ROW country
            in the calibration data is selected.

    Raises:
        ValueError: If the window, country, or required observables are absent,
            or if the window contains missing values.
    """
    if n_quarters <= 0:
        raise ValueError("n_quarters must be positive.")

    if isinstance(start_date, int):
        start_period = pd.Period(f"{start_date}-Q1", freq="Q")
    else:
        start_period = pd.Period(start_date, freq="Q")
    target_periods = pd.period_range(start=start_period, periods=n_quarters, freq="Q")

    calibration_data = datawrapper.calibration_data
    periods = _period_index(calibration_data.index)
    period_positions = {period: position for position, period in enumerate(periods)}
    missing_periods = [period for period in target_periods if period not in period_positions]
    if missing_periods:
        raise ValueError(f"Calibration data is missing requested quarters: {missing_periods}.")

    columns = _find_country_columns(calibration_data, country)
    row_positions = [period_positions[period] for period in target_periods]
    values = calibration_data.iloc[row_positions].loc[:, columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Calibration data contains missing or non-finite observable values.")

    return values.reshape(1, -1)
