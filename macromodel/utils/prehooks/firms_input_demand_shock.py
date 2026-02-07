"""
Pre-hook to shock input DEMAND (not productivity) for firms.

This hook increases the actual quantity of intermediate/capital inputs that firms
want to purchase, which will propagate upstream as increased demand.
"""

import logging
from typing import Callable, Literal

import numpy as np

from macromodel.simulation import Simulation

"""
Usage example:
``` python
from macromodel.utils.prehooks.firms_input_demand_shock import create_firms_input_demand_shock_hook

model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)

# Create hook to increase input demand for industry "B" by 20%
input_demand_shock_hook = create_firms_input_demand_shock_hook(
    country_code="FRA",
    target_year=2020,
    target_month=1,
    industry_codes=["B"],
    shock_percentages=[0.2],  # 20% increase in input demand
    input_type="intermediate",  # or "capital" or "both"
)

model.prehooks.append(input_demand_shock_hook)
```
"""


def create_firms_input_demand_shock_hook(
    country_code: str,
    target_year: int,
    target_month: int,
    industry_codes: list[str],
    shock_percentages: list[float],
    input_type: Literal["intermediate", "capital", "both"] = "both",
    persistent: bool = False,
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook that shocks input DEMAND for specified industries.

    This hook works by DECREASING the productivity coefficient, which causes
    firms to require MORE inputs for the same production level.

    Args:
        country_code: Target country code
        target_year: Year to apply shock
        target_month: Month to apply shock
        industry_codes: List of industry codes to shock
        shock_percentages: Percentage increase in input demand (0.2 = 20% more inputs needed)
        input_type: Type of inputs to shock ("intermediate", "capital", or "both")
        persistent: If True, shock persists; if False, only applied once

    Returns:
        Pre-hook callable
    """
    shock_applied = [False]  # Use list to allow mutation in closure

    def firms_input_demand_shock_hook(
        simulation: Simulation, year: int, month: int
    ) -> None:
        """Pre-hook that increases input demand by reducing productivity."""

        # Check if this is the target timestep
        if year != target_year or month != target_month:
            return

        # Only apply once if not persistent
        if shock_applied[0] and not persistent:
            return

        # Check if the country exists
        if country_code not in simulation.countries:
            logging.warning(
                f"Input demand shock hook: Country '{country_code}' not found. "
                f"Available: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms
        industries = firms.industries

        # Validate industry codes
        invalid_codes = [c for c in industry_codes if c not in industries]
        if invalid_codes:
            logging.warning(
                f"Input demand shock hook: Industries {invalid_codes} not found. "
                f"Available: {industries}"
            )
            return

        # Apply the shock by DECREASING productivity (which INCREASES input needs)
        # The formula: inputs_needed = production / productivity
        # So: new_productivity = old_productivity / (1 + shock_percentage)
        # This makes inputs_needed increase by shock_percentage

        for i, code in enumerate(industry_codes):
            industry_idx = industries.index(code)
            shock_pct = shock_percentages[i]
            
            # Reduce productivity to increase input demand
            # new_productivity = old / (1 + shock) means inputs increase by shock%
            reduction_factor = 1.0 / (1.0 + shock_pct)

            if input_type in ("intermediate", "both"):
                # Affect all firms that USE this industry's goods as inputs
                # The matrix is [input_industry, producing_industry]
                # To make ALL firms need more of this input, we modify the ROW
                current_values = firms.base_intermediate_inputs_productivity_matrix[industry_idx, :]
                firms.base_intermediate_inputs_productivity_matrix[industry_idx, :] = (
                    current_values * reduction_factor
                )
                logging.info(
                    f"Input demand shock: Increased intermediate demand for industry "
                    f"'{code}' by {shock_pct*100:.1f}% (productivity reduced by factor {reduction_factor:.3f})"
                )

            if input_type in ("capital", "both"):
                current_cap_values = firms.base_capital_inputs_productivity_matrix[industry_idx, :]
                firms.base_capital_inputs_productivity_matrix[industry_idx, :] = (
                    current_cap_values * reduction_factor
                )
                # Also affect depreciation (more capital usage)
                current_dep_values = firms.base_capital_inputs_depreciation_matrix[industry_idx, :]
                firms.base_capital_inputs_depreciation_matrix[industry_idx, :] = (
                    current_dep_values * (1.0 + shock_pct)
                )
                logging.info(
                    f"Input demand shock: Increased capital demand for industry "
                    f"'{code}' by {shock_pct*100:.1f}%"
                )

        shock_applied[0] = True

    return firms_input_demand_shock_hook


def create_production_target_shock_hook(
    country_code: str,
    target_year: int,
    target_month: int,
    industry_codes: list[str],
    shock_percentages: list[float],
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook that directly increases production targets.

    This is a more direct way to increase upstream demand - by making
    firms want to produce more, they will demand more inputs.

    Args:
        country_code: Target country code
        target_year: Year to apply shock
        target_month: Month to apply shock  
        industry_codes: List of industry codes to shock
        shock_percentages: Percentage increase in production targets

    Returns:
        Pre-hook callable
    """

    def production_target_shock_hook(
        simulation: Simulation, year: int, month: int
    ) -> None:
        """Pre-hook that increases production targets."""

        if year != target_year or month != target_month:
            return

        if country_code not in simulation.countries:
            logging.warning(f"Production target shock: Country '{country_code}' not found.")
            return

        country = simulation.countries[country_code]
        firms = country.firms
        industries = firms.industries

        for i, code in enumerate(industry_codes):
            if code not in industries:
                logging.warning(f"Production target shock: Industry '{code}' not found.")
                continue

            industry_idx = industries.index(code)
            shock_pct = shock_percentages[i]

            # Find firms in this industry
            firm_mask = firms.states["Industry"] == industry_idx

            # Increase their target production
            current_targets = firms.ts.current("target_production")
            current_targets[firm_mask] *= (1.0 + shock_pct)

            # Also increase their estimated demand to make the change persist
            current_demand = firms.ts.current("estimated_demand")
            current_demand[firm_mask] *= (1.0 + shock_pct)

            logging.info(
                f"Production target shock: Increased targets for industry "
                f"'{code}' by {shock_pct*100:.1f}%"
            )

    return production_target_shock_hook
