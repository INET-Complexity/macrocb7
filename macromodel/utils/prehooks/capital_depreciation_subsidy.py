"""Capital depreciation subsidy pre-hook for government interventions.

This module provides a factory function to create a pre-hook that:
1. Adds total additional capital depreciation (representing ) for an industry, split proportionally among firms by production
2. For each firm, splits additional depreciation among capital inputs proportionally to their contribution
3. Provides a government subsidy equal to the extra capital replacement costs
"""

import logging
from typing import Callable, Optional

import numpy as np

from macromodel.simulation import Simulation


def create_capital_depreciation_subsidy_hook(
    country_code: str,
    industry_code: str,
    total_additional_depreciation: float,
    start_year: int,
    start_month: int,
    end_year: Optional[int] = None,
    end_month: Optional[int] = None,
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook that adds total additional depreciation and provides matching subsidy.

    This factory function creates a pre-hook callable that:
    1. Takes a total additional capital depreciation amount for the industry
    2. Splits it among firms proportionally to their production levels
    3. For each firm, splits its share among capital inputs proportionally to their relative
       contribution (based on depreciation rates)
    4. Calculates the extra capital replacement costs
    5. Provides a government subsidy equal to the extra costs

    The total additional depreciation is distributed:
    - Among firms: proportionally to production (firm_i gets production_i / total_production * total)
    - Among capital goods per firm: proportionally to depreciation rates (capital_j gets rate_j / sum(rates) * firm_share)

    Args:
        country_code (str): Country code (e.g., "CAN")
        industry_code (str): Industry code (e.g., "D35" for electric power)
        total_additional_depreciation (float): Total additional capital depreciation for the industry
            (absolute amount, not a rate)
        start_year (int): Year when the intervention should start
        start_month (int): Month when the intervention should start
        end_year (Optional[int]): Year when the intervention should end (None = continues indefinitely)
        end_month (Optional[int]): Month when the intervention should end (None = continues indefinitely)

    Returns:
        Callable: A pre-hook function with signature (simulation, year, month) -> None

    Example:
        >>> hook = create_capital_depreciation_subsidy_hook(
        ...     country_code="CAN",
        ...     industry_code="D35",
        ...     total_additional_depreciation=1000.0,  # Total additional depreciation for the industry
        ...     start_year=2014,
        ...     start_month=7,
        ...     end_year=2016,
        ...     end_month=6
        ... )
        >>> simulation.prehooks.append(hook)
        >>> simulation.run()
    """
    # Store original depreciation rates for the target industry
    # Use a list to allow modification from nested function
    original_depreciation_rates = [None]
    intervention_active = [False]

    def capital_depreciation_subsidy_hook(simulation: Simulation, year: int, month: int) -> None:
        """Pre-hook that applies additional depreciation and subsidy at the specified timestep."""
        # Check if the country exists in the simulation
        if country_code not in simulation.countries:
            logging.warning(
                f"Capital depreciation subsidy hook: Country '{country_code}' not found in simulation. "
                f"Available countries: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms

        # Get the industry index
        industries = firms.industries
        if industry_code not in industries:
            logging.warning(
                f"Capital depreciation subsidy hook: Industry '{industry_code}' not found in country '{country_code}'. "
                f"Available industries: {industries}"
            )
            return

        industry_index = list(industries).index(industry_code)

        # Find firms in the target industry
        firm_industries = firms.states["Industry"]
        target_firm_mask = firm_industries == industry_index
        n_target_firms = np.sum(target_firm_mask)

        if n_target_firms == 0:
            logging.warning(
                f"Capital depreciation subsidy hook: No firms found in industry '{industry_code}' "
                f"for country '{country_code}'"
            )
            return

        # Check if we're in the active period
        is_active = False
        if year > start_year or (year == start_year and month >= start_month):
            if end_year is None and end_month is None:
                is_active = True
            elif year < end_year or (year == end_year and month <= end_month):
                is_active = True

        # Store original depreciation rates on first activation
        if is_active and not intervention_active[0]:
            original_depreciation_rates[0] = firms.base_capital_inputs_depreciation_matrix[:, industry_index].copy()
            intervention_active[0] = True
            logging.info(
                f"Capital depreciation subsidy hook: Activating intervention for industry '{industry_code}' "
                f"in country '{country_code}' starting at {year}-{month} "
                f"(total additional depreciation: {total_additional_depreciation})"
            )

        # Restore original depreciation if intervention ended
        if not is_active and intervention_active[0]:
            if original_depreciation_rates[0] is not None:
                firms.base_capital_inputs_depreciation_matrix[:, industry_index] = original_depreciation_rates[0]
            intervention_active[0] = False
            logging.info(
                f"Capital depreciation subsidy hook: Deactivating intervention for industry '{industry_code}' "
                f"in country '{country_code}' at {year}-{month}"
            )
            return

        # Apply additional depreciation if active
        if is_active:
            # Ensure we have original rates stored
            if original_depreciation_rates[0] is None:
                original_depreciation_rates[0] = firms.base_capital_inputs_depreciation_matrix[:, industry_index].copy()

            # Restore original rates first (in case they were already modified)
            firms.base_capital_inputs_depreciation_matrix[:, industry_index] = original_depreciation_rates[0]

            # Get production levels for target firms
            # Try to use target production if available, otherwise use previous production
            try:
                if hasattr(firms.ts, "target_production") and len(firms.ts.target_production) > 0:
                    production = firms.ts.current("target_production")
                elif len(firms.ts.production) > 1:
                    production = firms.ts.prev("production")
                else:
                    production = firms.ts.current("production")
            except (KeyError, AttributeError):
                # Fallback to previous production if target_production is not available
                if len(firms.ts.production) > 1:
                    production = firms.ts.prev("production")
                else:
                    production = firms.ts.current("production")

            target_firm_production = production[target_firm_mask]
            total_production = target_firm_production.sum()

            if total_production == 0:
                logging.warning(
                    f"Capital depreciation subsidy hook: Total production is zero for industry '{industry_code}'. "
                    f"Cannot distribute additional depreciation."
                )
                return

            # Step 1: Split total additional depreciation among firms proportionally to production
            # Each firm gets: (firm_production / total_production) * total_additional_depreciation
            additional_depreciation_per_firm = (
                target_firm_production / total_production * total_additional_depreciation
            )

            # Step 2: For each firm, split its additional depreciation among capital goods
            # proportionally to their actual relative shares needed for production
            # Use capital inputs productivity matrix to determine capital needs per unit of production
            # Get productivity coefficients for the target industry
            # Shape: [n_industries (capital goods), n_industries (producing industries)]
            # For target industry, get column industry_index
            capital_productivity_rates = firms.base_capital_inputs_productivity_matrix[:, industry_index]
            n_industries = len(capital_productivity_rates)

            # Calculate capital needs for each firm based on production
            # Capital needed = production × productivity_rate (per capital good type)
            # Shape: [n_target_firms, n_industries] - capital needed per capital good type per firm
            target_firm_capital_needs = (
                target_firm_production[:, None] * capital_productivity_rates[None, :]
            )

            # Calculate relative shares for each firm based on capital needs
            # For each firm, normalize across capital goods to get relative contributions
            # Shape: [n_target_firms, n_industries]
            total_capital_needs_per_firm = target_firm_capital_needs.sum(axis=1, keepdims=True)  # Shape: [n_target_firms, 1]
            
            # Handle case where a firm has no capital needs
            relative_shares = np.zeros_like(target_firm_capital_needs)
            firms_with_capital = total_capital_needs_per_firm[:, 0] > 0
            if np.any(firms_with_capital):
                relative_shares[firms_with_capital] = (
                    target_firm_capital_needs[firms_with_capital] 
                    / total_capital_needs_per_firm[firms_with_capital]
                )
            # For firms with no capital needs, split evenly among all capital goods
            firms_without_capital = ~firms_with_capital
            if np.any(firms_without_capital):
                relative_shares[firms_without_capital] = 1.0 / n_industries

            # Step 3: Calculate firm-level additional depreciation per capital good
            # For each firm: additional_depreciation_per_capital = firm_share * relative_share_per_capital
            # Shape: [n_target_firms, n_industries]
            additional_depreciation_per_firm_per_capital = (
                additional_depreciation_per_firm[:, None] * relative_shares
            )

            # Step 4: Convert to industry-level rates and add to depreciation matrix
            # The depreciation matrix contains rates (per unit of production), so we need to convert
            # the firm-level additional depreciation to industry-level rates.
            # For each capital good, calculate the average rate across firms weighted by production
            # Rate for capital good j = sum(additional_depreciation_firm_i_j) / total_production
            additional_depreciation_per_capital_good = additional_depreciation_per_firm_per_capital.sum(axis=0)
            additional_rates_per_capital_good = additional_depreciation_per_capital_good / total_production

            # Add to depreciation matrix
            # Shape: [n_industries (capital goods), n_industries (producing industries)]
            firms.base_capital_inputs_depreciation_matrix[:, industry_index] += additional_rates_per_capital_good

            # Step 5: Calculate subsidy based on actual additional depreciation amounts per firm
            # Get prices for cost calculation
            if len(firms.ts.price) > 1:
                prices_for_calculation = firms.ts.prev("price")
            else:
                prices_for_calculation = firms.ts.current("price")

            # Calculate extra cost: additional_depreciation × prices
            # Shape: [n_target_firms, n_industries] × [n_industries] -> [n_target_firms]
            extra_costs = (additional_depreciation_per_firm_per_capital * prices_for_calculation[None, :]).sum(axis=1)

            # Total subsidy needed
            total_subsidy = extra_costs.sum()

            if total_subsidy > 0:
                # Add subsidy to firm deposits (as government transfer)
                current_deposits = firms.ts.current("deposits").copy()
                current_deposits[target_firm_mask] += extra_costs
                firms.ts.time_series["deposits"][-1] = current_deposits

                # Record subsidy in government time series as debt increase
                country.central_government.ts.debt[-1] += total_subsidy

                logging.debug(
                    f"Capital depreciation subsidy: {total_subsidy:,.2f} provided to {n_target_firms} firm(s) "
                    f"in industry '{industry_code}' of country '{country_code}' at {year}-{month}. "
                    f"Additional depreciation per firm: {additional_depreciation_per_firm}"
                )

    return capital_depreciation_subsidy_hook
