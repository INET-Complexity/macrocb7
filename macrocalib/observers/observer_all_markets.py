"""Observers used to summarize simulations for macroeconomic calibration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from macromodel.simulation import Simulation


# The order follows Section 4.3 of Wiese et al.: GDP, inflation, household
# consumption, government consumption, and investment.
ALL_MARKETS_OBSERVABLES = (
    "gdp",
    "inflation",
    "household_consumption",
    "government_consumption",
    "investment",
)


def _scalar_history(history: list[object]) -> np.ndarray:
    """Convert scalar or one-dimensional time-series entries to one series."""
    return np.asarray([np.asarray(value, dtype=float).sum() for value in history], dtype=float)


def _log_growth(history: list[object], observable: str) -> np.ndarray:
    """Return one log-growth value for each completed simulation timestep."""
    levels = _scalar_history(history)
    if levels.size < 2:
        raise ValueError(f"{observable} needs at least two observations to calculate growth.")

    previous = levels[:-1]
    current = levels[1:]
    valid = np.isfinite(previous) & np.isfinite(current) & (previous > 0.0) & (current > 0.0)
    growth = np.full(levels.size - 1, np.nan, dtype=float)
    growth[valid] = np.log(current[valid]) - np.log(previous[valid])
    return growth


def _observe_country(country: object) -> np.ndarray:
    """Return timestamped values for the five paper observables."""
    time_series = country.economy.ts
    levels = {
        "gdp": "gdp_output",
        "inflation": "cpi",
        "household_consumption": "total_household_fce",
        "government_consumption": "total_government_fce",
        "investment": "total_gross_fixed_capital_formation",
    }
    growth_by_observable = [_log_growth(time_series.historic(series), name) for name, series in levels.items()]
    if len({growth.size for growth in growth_by_observable}) != 1:
        raise ValueError("The observable time series do not have matching timestamps.")
    return np.column_stack(growth_by_observable)


def observe(simulation: Simulation) -> np.ndarray:
    """Return paper calibration observables at every simulation timestamp.

    The result maps each country code to an array with shape
    ``(number_of_completed_timesteps, 5)``. Rows are ordered chronologically.
    The five columns are GDP growth, inflation, household-consumption growth,
    government-consumption growth, and investment growth.
    """
    countries = sorted(simulation.countries.items(), key=lambda item: str(item[0]))
    if not countries:
        raise ValueError("The simulation contains no countries to observe.")

    if len(countries) > 1:
        raise ValueError(
            "The simulation contains more than one country. This observer only supports single-country simulations."
        )
    # return the np array of the first country
    country_code, country = countries[0]
    return _observe_country(country)
