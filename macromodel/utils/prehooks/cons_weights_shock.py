"""Consumption weights shock pre-hook.

This module provides a function to create a pre-hook that exogenously shocks
the household consumption weights that determine consumer demand.
"""

import logging
from typing import Callable

import numpy as np

from macromodel.simulation import Simulation


def create_cons_weights_shock_hook(
    country_code: str,
    industry_up_list: list[str],
    industry_down_list: list[str],
    up_magnitude: float,
    down_magnitude: float,
    target_year: int,
    target_month: int,
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook that applies a one-time shock to consumption weights by industry.

    The hook multiplies current consumption weights by (1 + up_magnitude) for industries
    in industry_up_list and by (1 - down_magnitude) for industries in industry_down_list,
    then renormalises so weights sum to one.

    Args:
        country_code: Country code (e.g. "CAN").
        industry_up_list: Industry codes whose weights are scaled by (1 + up_magnitude).
        industry_down_list: Industry codes whose weights are scaled by (1 - down_magnitude).
        up_magnitude: Multiplicative uplift for industries in industry_up_list.
        down_magnitude: Multiplicative reduction for industries in industry_down_list.
        target_year: Year when the shock is applied.
        target_month: Month when the shock is applied.

    Returns:
        A pre-hook with signature (simulation, year, month) -> None.

    Example:
        >>> from macromodel.utils.prehooks.cons_weights_shock import create_cons_weights_shock_hook
        >>> hook = create_cons_weights_shock_hook(
        ...     country_code="FRA",
        ...     industry_up_list=["D35", "D36"],
        ...     industry_down_list=["D01", "D02"],
        ...     up_magnitude=0.1,
        ...     down_magnitude=0.1,
        ...     target_year=2016,
        ...     target_month=7,
        ... )
        >>> simulation.prehooks.append(hook)
        >>> simulation.run()
    """
    applied = [False]

    def cons_weights_shock_hook(simulation: Simulation, year: int, month: int) -> None:
        if applied[0]:
            return
        if year != target_year or month != target_month:
            return

        if country_code not in simulation.countries:
            logging.warning(
                f"Consumption weights shock hook: Country '{country_code}' not found. "
                f"Available: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms
        industries = list(firms.industries)
        households = country.households

        # Resolve industry codes to indices
        def indices_for_codes(codes: list[str]) -> list[int]:
            out = []
            for code in codes:
                if code not in industries:
                    logging.warning(
                        f"Consumption weights shock hook: Industry '{code}' not in country '{country_code}'. "
                        f"Available: {industries}"
                    )
                    continue
                out.append(industries.index(code))
            return out

        up_indices = indices_for_codes(industry_up_list)
        down_indices = indices_for_codes(industry_down_list)
        if not up_indices and not down_indices:
            return

        # Consumption weights are a household attribute, shape (n_industries,) or (n_households, n_industries)
        weights = np.asarray(households.consumption_weights, dtype=float).copy()
        if weights.ndim == 1:
            shock = np.ones(weights.shape[0])
            for i in up_indices:
                shock[i] = 1.0 + up_magnitude
            for i in down_indices:
                shock[i] = 1.0 - down_magnitude
            weights = weights * shock
            total = weights.sum()
            if total > 0:
                households.consumption_weights = weights / total
        else:
            shock = np.ones(weights.shape[1])
            for i in up_indices:
                shock[i] = 1.0 + up_magnitude
            for i in down_indices:
                shock[i] = 1.0 - down_magnitude
            weights = weights * shock
            row_sums = weights.sum(axis=1, keepdims=True)
            np.place(row_sums, row_sums <= 0, 1.0)
            households.consumption_weights = weights / row_sums

        logging.info(
            f"Consumption weights shock applied for country '{country_code}' at {year}-{month}: "
            f"up_magnitude={up_magnitude}, down_magnitude={down_magnitude}, "
            f"n_industries_up={len(up_indices)}, n_industries_down={len(down_indices)}"
        )
        applied[0] = True

    return cons_weights_shock_hook
