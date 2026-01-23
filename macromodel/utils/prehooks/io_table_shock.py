"""Input-Output table shock pre-hook for simulating structural changes.

This module provides a factory function to create a pre-hook that implements
a one-time shock to input-output coefficients, allowing simulation of changes
in production technology or input requirements.

For example, this can be used to simulate:
- Reduced dependence on coal inputs in motor vehicle production
- Changes in intermediate input requirements due to technological shifts
- Policy-induced changes in production structures
"""

import logging
from typing import Callable

import numpy as np

from macromodel.simulation import Simulation


def create_io_table_shock_hook(
    country_code: str,
    producing_industry_code: str,
    input_industry_code: str,
    target_year: int,
    target_month: int,
    reduction_factor: float,
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook that applies a one-time shock to input-output coefficients.

    This factory function creates a pre-hook callable that:
    1. Checks if the current timestep matches the target year and month
    2. Identifies firms in the specified producing industry
    3. Modifies their intermediate input multipliers to reduce dependence on
       the specified input industry
    4. The shock persists for the remainder of the simulation

    The shock is applied by modifying the `intermediate_tech_multipliers` state
    for firms in the target industry. A reduction_factor of 0.5 means the firms
    will need 50% less of the specified input to produce the same output.

    Args:
        country_code (str): Country code (e.g., "FRA", "CAN")
        producing_industry_code (str): Industry code that produces output
            (e.g., "C29" for motor vehicles)
        input_industry_code (str): Industry code that provides inputs
            (e.g., "B" for coal mining)
        target_year (int): Year when shock should be applied
        target_month (int): Month when shock should be applied
        reduction_factor (float): Factor by which to reduce input requirements.
            Must be between 0.0 and 1.0. A value of 0.5 means 50% reduction
            (firms need half the input), 0.0 means complete elimination.

    Returns:
        Callable: A pre-hook function with signature (simulation, year, month) -> None

    """
    # Track whether shock has been applied (to ensure one-time application)
    applied = [False]

    def io_table_shock_hook(simulation: Simulation, year: int, month: int) -> None:
        """Pre-hook that applies IO table shock at the specified timestep."""
        # Check if we've already applied the shock
        if applied[0]:
            return

        # Check if this is the target timestep
        if year != target_year or month != target_month:
            return

        # Validate reduction factor
        if not 0.0 <= reduction_factor <= 1.0:
            raise ValueError(
                f"reduction_factor must be between 0.0 and 1.0, got {reduction_factor}"
            )

        # Check if the country exists in the simulation
        if country_code not in simulation.countries:
            logging.warning(
                f"IO table shock hook: Country '{country_code}' not found in simulation. "
                f"Available countries: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms

        # Get the industry indices
        industries = firms.industries
        if producing_industry_code not in industries:
            logging.warning(
                f"IO table shock hook: Producing industry '{producing_industry_code}' "
                f"not found in country '{country_code}'. "
                f"Available industries: {list(industries)}"
            )
            return

        if input_industry_code not in industries:
            logging.warning(
                f"IO table shock hook: Input industry '{input_industry_code}' "
                f"not found in country '{country_code}'. "
                f"Available industries: {list(industries)}"
            )
            return

        producing_industry_index = list(industries).index(producing_industry_code)
        input_industry_index = list(industries).index(input_industry_code)

        # Find firms in the target producing industry
        firm_industries = firms.states["Industry"]
        target_firm_mask = firm_industries == producing_industry_index
        n_target_firms = np.sum(target_firm_mask)

        if n_target_firms == 0:
            logging.warning(
                f"IO table shock hook: No firms found in producing industry "
                f"'{producing_industry_code}' for country '{country_code}'"
            )
            return

        # Get or initialize intermediate tech multipliers
        if "intermediate_tech_multipliers" not in firms.states:
            # Initialize multipliers to 1.0 (no modification) if they don't exist
            n_firms = len(firm_industries)
            n_industries = len(industries)
            firms.states["intermediate_tech_multipliers"] = np.ones(
                (n_firms, n_industries)
            )

        multipliers = firms.states["intermediate_tech_multipliers"]

        # Apply the shock: reduce the multiplier for the input industry
        # for firms in the producing industry
        # A reduction_factor of 0.5 means multiply by 0.5 (need half the input)
        multipliers[target_firm_mask, input_industry_index] *= reduction_factor

        logging.info(
            f"IO table shock applied: Reduced {input_industry_code} input requirements "
            f"by {(1 - reduction_factor) * 100:.1f}% for {n_target_firms} firm(s) "
            f"in producing industry '{producing_industry_code}' of country '{country_code}' "
            f"at {year}-{month:02d}"
        )

        # Log the actual multiplier values for verification
        affected_multipliers = multipliers[target_firm_mask, input_industry_index]
        logging.debug(
            f"Affected multipliers - min: {affected_multipliers.min():.4f}, "
            f"max: {affected_multipliers.max():.4f}, "
            f"mean: {affected_multipliers.mean():.4f}"
        )

        # Mark as applied
        applied[0] = True

    return io_table_shock_hook
