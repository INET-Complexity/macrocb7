"""Firm capex shock pre-hook.

This module provides a pre-hook that forces firms in a target industry 
to spend an extra amount of money on capital purchases at a specific timestep.

"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

from macromodel.simulation import Simulation


def create_firm_capex_shock_hook(
    country_code: str,
    industry_code: str,
    extra_capital_purchase_cost_lcu: float,
    target_year: int,
    target_month: int,
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook to add extra capex spending at (target_year, target_month).

    Args:
        country_code: Country code present in `simulation.countries` (e.g. "FRA").
        industry_code: Industry code present in `firms.industries` (e.g. "C29").
        extra_capital_purchase_cost_lcu: Extra capital purchase spending in local currency units.
        target_year: Intervention year.
        target_month: Intervention month (simulation timestep month).

    Returns:
        Callable with signature `(simulation, t, year, month) -> None`.
    """

    if extra_capital_purchase_cost_lcu < 0:
        raise ValueError("extra_capital_purchase_cost_lcu must be >= 0")

    # We clear `additional_capital_depreciation` one timestep after activation so the shock is one-shot.
    applied = [False]

    def hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        # Clear the effect after the intervention timestep.
        if applied[0] and (year != target_year or month != target_month):
            for ccode, country in simulation.countries.items():
                if ccode != country_code:
                    continue
                if "additional_capital_depreciation" in country.firms.states:
                    country.firms.states["additional_capital_depreciation"] = np.zeros_like(
                        country.firms.states["additional_capital_depreciation"]
                    )
            applied[0] = False
            return

        if year != target_year or month != target_month:
            return

        if country_code not in simulation.countries:
            logging.warning(
                f"Extra capital purchase hook: Country '{country_code}' not found. "
                f"Available: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms

        industries = list(firms.industries)
        if industry_code not in industries:
            logging.warning(
                f"Extra capital purchase hook: Industry '{industry_code}' not found for '{country_code}'. "
                f"Available: {industries}"
            )
            return

        industry_index = industries.index(industry_code)

        # Select target firms in the industry.
        firm_industries = firms.states["Industry"]
        target_firm_mask = firm_industries == industry_index
        n_target_firms = int(np.sum(target_firm_mask))
        if n_target_firms == 0:
            logging.warning(
                f"Extra capital purchase hook: No firms found in industry '{industry_code}' "
                f"for country '{country_code}'"
            )
            return

        # Allocate extra capex across firms using realised production weights (available pre target-setting).
        firm_weights = np.asarray(firms.ts.current("production"), dtype=float)[target_firm_mask]
        firm_weights = np.nan_to_num(firm_weights, nan=0.0, posinf=0.0, neginf=0.0)
        total_firm_weights = float(np.sum(firm_weights))
        target_firm_indices = np.where(target_firm_mask)[0]

        if total_firm_weights <= 0:
            firm_shares = np.full(n_target_firms, 1.0 / n_target_firms, dtype=float)
        else:
            firm_shares = firm_weights / total_firm_weights

        # Allocate across capital-good types using the industry technology composition.
        capital_productivity_rates = np.asarray(
            firms.base_capital_inputs_productivity_matrix[:, industry_index], dtype=float
        )
        non_zero = capital_productivity_rates > 0
        if np.any(non_zero):
            relative_shares = np.zeros_like(capital_productivity_rates, dtype=float)
            relative_shares[non_zero] = capital_productivity_rates[non_zero] / np.sum(
                capital_productivity_rates[non_zero]
            )
        else:
            relative_shares = np.full_like(capital_productivity_rates, 1.0 / len(capital_productivity_rates))

        # Convert desired extra spending into extra `additional_capital_depreciation` units.
        current_good_prices = np.asarray(country.economy.ts.current("good_prices"), dtype=float)
        avg_capital_price = float(relative_shares @ current_good_prices)
        if avg_capital_price <= 0:
            logging.warning(
                "Extra capital purchase hook: Cannot convert cost -> capital units because "
                f"(relative_shares @ good_prices) is non-positive: {avg_capital_price}"
            )
            return

        total_additional_capital_units = extra_capital_purchase_cost_lcu / avg_capital_price
        additional_per_firm_scalar = firm_shares * total_additional_capital_units

        # Build the full additional depreciation array: [n_firms, n_industries]
        n_firms = int(len(firms.states["Industry"]))
        n_industries = len(firms.industries)
        additional_depreciation = np.zeros((n_firms, n_industries), dtype=float)

        for i, firm_idx in enumerate(target_firm_indices):
            additional_depreciation[firm_idx] = additional_per_firm_scalar[i] * relative_shares

        firms.states["additional_capital_depreciation"] = additional_depreciation

        applied[0] = True
        logging.info(
            "Extra capital purchase hook: Added +%.2f LCU of capex for %d firm(s) "
            "in industry '%s' (%s) at %d-%02d",
            extra_capital_purchase_cost_lcu,
            n_target_firms,
            industry_code,
            country_code,
            target_year,
            target_month,
        )

    return hook

