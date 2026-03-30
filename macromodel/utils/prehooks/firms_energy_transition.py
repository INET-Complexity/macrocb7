"""Firms energy transition pre-hook.

This pre-hook applies a **temporary** shock-year adjustment to intermediate input
technical multipliers for electricity inputs (sector "D") for a set of target
industries.

Behavior:
- If current year is a shock year: for firms in target industries, multiply the
  electricity-input multiplier by an extra factor.
- If not a shock year: use the original multiplier (no extra factor applied).

No-compounding / no-persistence property:
The hook stores only the *last applied extra factor* per firm so it can undo the
previous timestep's shock before (re-)applying the current timestep's factor.
This ensures the applied multiplier always derives from the original at the start
of the timestep.
"""

import logging
from pathlib import Path
from typing import Callable, Union

import numpy as np
import pandas as pd

from macromodel.simulation import Simulation


def create_firms_energy_transition_hook(
    country_code: str,
    target_industries: list[str],
    shock_years: set[int] | list[int] | tuple[int, ...],
    extra_factor: float,
    electricity_sector_code: str = "D",
    applied_factor_state_key: str = "firms_energy_transition_last_applied_extra_factor",
) -> Callable[[Simulation, int, int, int], None]:
    """Create the firms energy transition pre-hook.

    Args:
        country_code: Country code present in the simulation (e.g. "FRA").
        target_industries: List of industry codes to apply the multiplier to
            (e.g. ["C25", "C26", "C27"]).
        shock_years: Years in which the shock is active.
        extra_factor: Extra factor applied to electricity inputs for target-industry firms
            in shock years. Use 1.0 for no effect.
        electricity_sector_code: Industry code representing electricity inputs. Defaults to "D".
        applied_factor_state_key: Internal key used to store the last-applied extra factor
            per firm so the previous timestep's effect can be undone.
    """
    shock_years_set = set(int(y) for y in shock_years)
    extra_factor = float(extra_factor)
    if not np.isfinite(extra_factor) or extra_factor <= 0.0:
        raise ValueError(
            "Firms energy transition hook: extra_factor must be a finite positive number. "
            f"Got {extra_factor}."
        )

    def firms_energy_transition_hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        if country_code not in simulation.countries:
            logging.warning(
                "Firms energy transition hook: Country '%s' not found. Available: %s",
                country_code,
                list(simulation.countries.keys()),
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms
        industries = firms.industries

        if electricity_sector_code not in industries:
            logging.warning(
                "Firms energy transition hook: Electricity sector '%s' not found. Available: %s",
                electricity_sector_code,
                industries,
            )
            return

        missing_targets = [c for c in target_industries if c not in industries]
        if missing_targets:
            logging.warning(
                "Firms energy transition hook: Some target industries not found: %s. Available: %s",
                missing_targets,
                industries,
            )

        electricity_idx = industries.index(electricity_sector_code)
        target_indices = [industries.index(c) for c in target_industries if c in industries]
        if not target_indices:
            return

        firm_industry_idx = firms.states["Industry"]
        target_firms_mask = np.isin(firm_industry_idx, np.array(target_indices, dtype=firm_industry_idx.dtype))
        if not np.any(target_firms_mask):
            return

        n_firms = len(firm_industry_idx)
        n_industries = len(industries)

        multipliers = firms.states.get("intermediate_tech_multipliers")
        if multipliers is None or multipliers.shape != (n_firms, n_industries):
            multipliers = np.ones((n_firms, n_industries), dtype=float)
            firms.states["intermediate_tech_multipliers"] = multipliers
        elif not np.issubdtype(multipliers.dtype, np.floating):
            multipliers = multipliers.astype(float, copy=False)
            firms.states["intermediate_tech_multipliers"] = multipliers

        last_applied = firms.states.get(applied_factor_state_key)
        if last_applied is None or np.shape(last_applied) != (n_firms,):
            last_applied = np.ones((n_firms,), dtype=float)
            firms.states[applied_factor_state_key] = last_applied
        elif not np.issubdtype(np.asarray(last_applied).dtype, np.floating):
            last_applied = np.asarray(last_applied, dtype=float)
            firms.states[applied_factor_state_key] = last_applied

        # Undo previous timestep's extra factor so we start from the original multiplier.
        safe_prev = np.where(last_applied == 0.0, 1.0, last_applied)
        multipliers[:, electricity_idx] /= safe_prev

        # Apply current timestep's extra factor only if we're in a shock year.
        is_shock_year = int(year) in shock_years_set
        desired = np.ones((n_firms,), dtype=float)
        if is_shock_year:
            desired[target_firms_mask] = extra_factor

        multipliers[:, electricity_idx] *= desired
        last_applied[:] = desired

    return firms_energy_transition_hook

