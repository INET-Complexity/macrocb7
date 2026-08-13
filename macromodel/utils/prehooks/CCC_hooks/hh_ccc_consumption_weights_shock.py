"""CCC household energy consumption-weight shock tied to retrofit status.

Energy consumption factors from the CCC pathway are applied only to households
linked to houses that were retrofitted in a *previous* timestep. Every eligible
household receives the same industry energy multipliers.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd

from macromodel.simulation import Simulation


def create_hh_consumption_weights_prehook(
    country_code: str,
    yearly_CCC_data: pd.DataFrame,
    energy_split: dict | None = None,
) -> Callable[[Simulation, int, int, int], None]:
    """Create a prehook that updates energy consumption after retrofit.

    Args:
        country_code: Country in the simulation to apply the shock to.
        yearly_CCC_data: Household energy pathway (must include ``year`` and the
            keys in ``energy_split``).
        energy_split: Map from CCC energy column names to model industry codes.
            Defaults to ``{"electricity": "D", "fossil fuel + gas": "B05"}``.
    """
    applied = [False]

    if energy_split is None:
        energy_split = {"electricity": "D", "fossil fuel + gas": "B05"}

    yearly_energy_updates = (
        yearly_CCC_data.loc[:, ["year", *energy_split.keys()]]
        .rename(columns=energy_split)
        .drop_duplicates(subset="year")
        .set_index("year")
        .sort_index()
    )

    def _energy_factors_for_year(year: int, industries: list[str]) -> np.ndarray | None:
        if year in yearly_energy_updates.index:
            row = yearly_energy_updates.loc[year]
        elif year > yearly_energy_updates.index.max():
            row = yearly_energy_updates.loc[yearly_energy_updates.index.max()]
        else:
            return None
        return row.reindex(industries, fill_value=1.0).to_numpy(dtype=float)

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

        for energy_code in yearly_energy_updates.columns:
            if energy_code not in industries:
                logging.warning(
                    f"Household Consumption Weights Hook: Industry '{energy_code}' not found in country '{country_code}'. "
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

        # Restore shared weights to baseline so non-eligible households keep original energy shares.
        households.consumption_weights = baseline.copy()

        energy_factors = _energy_factors_for_year(year, industries)
        scale = np.ones((n_households, n_industries), dtype=float)

        if energy_factors is None:
            households.states["retrofit_energy_scale"] = scale
            return

        eligible_hh = _households_eligible_for_energy_change(properties, t=t, n_households=n_households)
        if len(eligible_hh) > 0:
            # Same absolute/multiplicative energy change for every eligible household.
            scale[eligible_hh, :] = energy_factors
            applied[0] = True

        households.states["retrofit_energy_scale"] = scale

    return hh_consumption_weights_prehook
