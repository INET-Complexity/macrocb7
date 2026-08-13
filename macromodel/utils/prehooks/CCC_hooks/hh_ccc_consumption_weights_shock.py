"""CCC household energy consumption-weight shock tied to retrofit status.

Fixed industry multipliers are applied only to households linked to houses that
were retrofitted in a *previous* timestep. Every eligible household receives the
same multipliers.
"""

from __future__ import annotations

import logging
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from macromodel.simulation import Simulation

# Easy-to-edit defaults for retrofit energy consumption response.
DEFAULT_ENERGY_MULTIPLIERS: dict[str, float] = {
    "D": 1.5,
    "B05": 0.1,
}


def create_hh_consumption_weights_prehook(
    country_code: str,
    energy_multipliers: Mapping[str, float] | None = None,
) -> Callable[[Simulation, int, int, int], None]:
    """Create a prehook that updates energy consumption after retrofit.

    Args:
        country_code: Country in the simulation to apply the shock to.
        energy_multipliers: Fixed industry-code → multiplier map applied to
            eligible households. Defaults to ``DEFAULT_ENERGY_MULTIPLIERS``
            (``D=1.5``, ``B05=0.1``). Pass a new dict to override, e.g.
            ``{"D": 1.2, "B05": 0.5}``.
    """
    applied = [False]

    multipliers = dict(DEFAULT_ENERGY_MULTIPLIERS if energy_multipliers is None else energy_multipliers)

    def _households_eligible_for_energy_change(properties: pd.DataFrame, t: int, n_households: int) -> np.ndarray:
        """Households linked to houses retrofitted strictly before this timestep."""
        if "retrofitted" not in properties.columns or "retrofitted_at" not in properties.columns:
            return np.array([], dtype=int)

        eligible_houses = properties.index[
            properties["retrofitted"].astype(bool) & (properties["retrofitted_at"].to_numpy(dtype=int) < t)
        ]
        if len(eligible_houses) == 0:
            return np.array([], dtype=int)

        selected = properties.loc[eligible_houses]
        owners = selected["Corresponding Owner Household ID"].to_numpy(dtype=int)
        inhabitants = selected["Corresponding Inhabitant Household ID"].to_numpy(dtype=int)
        household_ids = np.where(owners >= 0, owners, inhabitants)
        valid = (household_ids >= 0) & (household_ids < n_households)
        return np.unique(household_ids[valid])

    def hh_consumption_weights_prehook(simulation: Simulation, t: int, year: int, month: int) -> None:
        if country_code not in simulation.countries:
            logging.warning(
                f"Household Consumption Weights Hook: Country '{country_code}' not found in simulation. "
                f"Available countries: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        households = country.households
        industries = country.firms.industries
        n_industries = country.firms.n_industries
        n_households = int(households.ts.n_households[0])
        properties = country.housing_market.states["properties"]

        missing = [code for code in multipliers if code not in industries]
        if missing:
            logging.warning(
                f"Household Consumption Weights Hook: Industries {sorted(missing)} not found in country '{country_code}'. "
                f"Available industries: {industries}"
            )
            return

        if month not in [1, 4, 7, 10]:
            logging.warning(
                f"Household Consumption Weights Hook: current month {month} not start of a quarter (months: 1,4,7,10)."
            )

        # Keep a pristine industry-weight baseline; do not mutate the shared 1D weights in place
        # for only a subset of households.
        if not hasattr(households, "initial_consumption_weights"):
            baseline = np.asarray(households.consumption_weights, dtype=float).copy()
            if baseline.ndim == 2:
                baseline = baseline[0]
            households.initial_consumption_weights = baseline
        else:
            baseline = np.asarray(households.initial_consumption_weights, dtype=float).reshape(-1)

        households.consumption_weights = baseline.copy()

        energy_factors = np.ones(n_industries, dtype=float)
        for industry_code, factor in multipliers.items():
            energy_factors[list(industries).index(industry_code)] = float(factor)

        scale = np.ones((n_households, n_industries), dtype=float)
        eligible_hh = _households_eligible_for_energy_change(properties, t=t, n_households=n_households)
        if len(eligible_hh) > 0:
            # Same fixed energy change for every eligible household.
            scale[eligible_hh, :] = energy_factors
            applied[0] = True

        households.states["retrofit_energy_scale"] = scale

    return hh_consumption_weights_prehook
