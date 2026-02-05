"""Capital depreciation pre-hook.

This module provides a pre-hook that:
1. Adds total additional capital depreciation for an industry.
2. For each firm, the additional depreciation is split among capital inputs proportionally to their contribution to production.
"""

import logging
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd

from macromodel.simulation import Simulation


def create_capital_depreciation_subsidy_hook(
    country_code: str,
    industry_code: str,
    total_additional_depreciation: Union[float, str, Path],  # Define a constant value or a path to a CSV file
    start_year: int,
    start_month: int,
    end_year: Optional[int] = None,
    end_month: Optional[int] = None,
    provide_subsidy: bool = False,
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook that forces additional capital depreciation for a target industry.

    This pre-hook:
    1. Takes a total additional capital depreciation amount for the target industry.
    2. Splits it among firms proportionally to their production levels.
    3. For each firm, splits its share among capital inputs proportionally to their relative
       contribution to production.
    4. Optionally provides a government subsidy equal to each firm's target long-term credit
       (computed after the additional depreciation is applied).

    Args:
        country_code (str): Country code (e.g., "FRA")
        industry_code (str): Industry code (e.g., "B05")
        total_additional_depreciation (Union[float, str, Path]): Total additional capital depreciation for the industry.
            - A float: constant value for all timesteps during the intervention period.
            - A str or Path: path to a CSV file with columns 'year', 'month', 'total_additional_depreciation'.
        start_year (int): Year when the intervention should start
        start_month (int): Month when the intervention should start
        end_year (Optional[int]): Year when the intervention should end (None = continues indefinitely)
        end_month (Optional[int]): Month when the intervention should end (None = continues indefinitely)
        provide_subsidy (bool): If True, firms in the target industry receive a government subsidy
            equal to their target long-term credit (computed after additional depreciation is applied).
            Defaults to False.

    Returns:
        Callable: A pre-hook function with signature (simulation, year, month) -> None
    """
    # Handle CSV input for time-varying depreciation
    depreciation_schedule = None
    constant_depreciation = None
    
    if isinstance(total_additional_depreciation, (str, Path)):
        # Read CSV file with time-varying values
        csv_path = Path(total_additional_depreciation)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Capital depreciation subsidy hook: CSV file not found: {csv_path}"
            )
        
        df = pd.read_csv(csv_path)
        required_columns = ['year', 'month', 'total_additional_depreciation']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(
                f"Capital depreciation subsidy hook: CSV file missing required columns: {missing_columns}. "
                f"Found columns: {list(df.columns)}"
            )
        
        # Create a lookup dictionary: (year, month) -> total_additional_depreciation
        depreciation_schedule = {}
        for _, row in df.iterrows():
            key = (int(row['year']), int(row['month']))
            depreciation_schedule[key] = float(row['total_additional_depreciation'])
        
        logging.info(
            f"Capital depreciation subsidy hook: Loaded {len(depreciation_schedule)} time-varying "
            f"depreciation values from {csv_path}"
        )
    else:
        # Constant value
        constant_depreciation = float(total_additional_depreciation)
    
    intervention_active = [False]

    def get_current_depreciation(year: int, month: int) -> float:
        """Get the total additional depreciation value for the current timestep."""
        if depreciation_schedule is not None:
            # Time-varying: look up value for current (year, month)
            key = (year, month)
            if key in depreciation_schedule:
                return depreciation_schedule[key]
            else:
                # If exact match not found, log warning and return 0
                logging.warning(
                    f"Capital depreciation subsidy hook: No value found for {year}-{month:02d} "
                    f"in depreciation schedule. Available keys: {sorted(depreciation_schedule.keys())[:10]}..."
                )
                return 0.0
        else:
            # Constant value
            return constant_depreciation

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

        # Check if the industry exists in the simulation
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

        # Check that n firms exist in the industry
        if n_target_firms == 0:  # For now, n>0
            logging.warning(
                f"Capital depreciation subsidy hook: No firms found in industry '{industry_code}' "
                f"for country '{country_code}'"
            )
            return

        # Check if we are in the intervention period
        is_active = False
        if year > start_year or (year == start_year and month >= start_month):
            if end_year is None and end_month is None:
                is_active = True
            elif year < end_year or (year == end_year and month <= end_month):
                is_active = True

        # Activate intervention on first activation
        if is_active and not intervention_active[0]:
            intervention_active[0] = True
            current_total_additional_depreciation = get_current_depreciation(year, month)
            logging.info(
                f"Capital depreciation subsidy hook: Activating intervention for industry '{industry_code}' "
                f"in country '{country_code}' starting at {year}-{month} "
                f"(total additional depreciation: {current_total_additional_depreciation})"
            )

        # If we are not in the intervention period, clear additional depreciation values
        if not is_active and intervention_active[0]:
            # Clear additional depreciation values in firms.states
            if "additional_capital_depreciation" in firms.states:
                firms.states["additional_capital_depreciation"] = np.zeros_like(firms.states["additional_capital_depreciation"])
            
            intervention_active[0] = False
            logging.info(
                f"Capital depreciation subsidy hook: Deactivating intervention for industry '{industry_code}' "
                f"in country '{country_code}' at {year}-{month}"
            )
            return

        # If we are in the intervention period, apply additional depreciation
        if is_active:
            # Get current depreciation value for this timestep
            current_total_additional_depreciation = get_current_depreciation(year, month)
            
            # Skip if value is zero or negative
            if current_total_additional_depreciation <= 0:
                return

            # Get production levels for target firms
            production = firms.ts.current("target_production")
            target_firm_production = production[target_firm_mask]
            total_production = target_firm_production.sum()

            # Step 1: Split total additional depreciation among firms proportionally to production
            # Each firm gets: (firm_production / total_production) * current_total_additional_depreciation
            additional_depreciation_per_firm = (
                target_firm_production / total_production * current_total_additional_depreciation
            )

            # Step 2: Calculate relative shares across capital goods at industry level
            # All firms in an industry use the same production technology (same productivity matrix),
            # so relative shares are the same for all firms
            # Shape: [n_industries (capital goods)] - productivity rates per capital good type
            capital_productivity_rates = firms.base_capital_inputs_productivity_matrix[:, industry_index]
            n_industries = len(capital_productivity_rates)

            # Filter out capital goods with zero productivity
            non_zero_mask = capital_productivity_rates > 0
            non_zero_productivity = capital_productivity_rates[non_zero_mask]
            
            # Calculate relative shares: normalize productivity rates across non-zero capital goods
            # This gives the proportion of each capital good type needed for production
            total_productivity = non_zero_productivity.sum()
            relative_shares = np.zeros(n_industries)
            relative_shares[non_zero_mask] = non_zero_productivity / total_productivity

            # Step 3: Calculate firm-level additional depreciation per capital good
            # For each firm: additional_depreciation_per_capital = firm_share * relative_share_per_capital
            # Shape: [n_target_firms, n_industries]
            additional_depreciation_per_firm_per_capital = (
                additional_depreciation_per_firm[:, None] * relative_shares[None, :]
            )

            # Step 4: Store firm-specific additional depreciation values in firms.states
            # Initialize the state array if it doesn't exist
            if "additional_capital_depreciation" not in firms.states:
                n_firms = len(firms.states["Industry"])
                n_industries = len(firms.industries)
                firms.states["additional_capital_depreciation"] = np.zeros((n_firms, n_industries))
            
            # Create a full array for all firms (zeros for non-target firms)
            target_firm_indices = np.where(target_firm_mask)[0]
            additional_depreciation_array = np.zeros_like(firms.states["additional_capital_depreciation"])
            
            # Set values for target firms
            for i, firm_idx in enumerate(target_firm_indices):
                additional_depreciation_array[firm_idx] = additional_depreciation_per_firm_per_capital[i].copy()
            
            # Store in firms.states (core code will pick this up automatically)
            firms.states["additional_capital_depreciation"] = additional_depreciation_array

            # If subsidy is enabled, compute target long-term credit and provide subsidy
            if provide_subsidy:
                # Compute unconstrained capital inputs (which will use the additional depreciation we just set)
                current_good_prices = country.economy.ts.current("good_prices")
                unconstrained_target_capital_inputs = firms.compute_unconstrained_demand_for_capital_inputs(
                    good_prices=current_good_prices
                )
                
                # Compute unconstrained capital inputs costs
                unconstrained_target_capital_inputs_costs = np.matmul(
                    unconstrained_target_capital_inputs,
                    current_good_prices,
                )
                
                # Compute estimated deposits (needed for target credit calculation)
                estimated_growth = country.economy.ts.current("estimated_growth")[0]
                estimated_inflation = country.economy.ts.current("estimated_ppi_inflation")[0]
                estimated_corporate_taxes = (
                    (1 + estimated_growth) * (1 + estimated_inflation) * firms.ts.current("corporate_taxes_paid")
                )
                estimated_change_in_deposits = (
                    firms.ts.current("price") * firms.ts.current("production")
                    - firms.ts.current("total_wage")
                    - firms.ts.current("labour_costs")
                    - firms.ts.current("taxes_paid_on_production")
                    - estimated_corporate_taxes
                    - firms.ts.current("interest_paid")
                    - firms.ts.current("debt_installments")
                )
                estimated_deposits = firms.ts.current("deposits") + estimated_change_in_deposits
                
                # Compute unconstrained intermediate inputs (needed before computing costs)
                unconstrained_target_intermediate_inputs = firms.compute_unconstrained_demand_for_intermediate_inputs(
                    good_prices=current_good_prices
                )
                
                # Compute unconstrained intermediate inputs costs
                unconstrained_target_intermediate_inputs_costs = np.matmul(
                    unconstrained_target_intermediate_inputs,
                    current_good_prices,
                )
                
                # Compute target long-term credit using the same logic as firms.compute_target_credit()
                _, target_long_term_credit = firms.functions["target_credit"].compute_target_credit(
                    estimated_deposits=estimated_deposits,
                    unconstrained_target_intermediate_inputs_costs=unconstrained_target_intermediate_inputs_costs,
                    unconstrained_target_capital_inputs_costs=unconstrained_target_capital_inputs_costs,
                )
                
                # Provide subsidy to target firms equal to their target long-term credit
                subsidy_per_firm = np.zeros(len(firm_industries))
                subsidy_per_firm[target_firm_mask] = target_long_term_credit[target_firm_mask]
                
                # Add subsidy to firm deposits (as government transfer)
                current_deposits = firms.ts.current("deposits").copy()
                current_deposits[target_firm_mask] += subsidy_per_firm[target_firm_mask]
                firms.ts.override_current("deposits", current_deposits)  # Modify current value
                
                # Calculate total subsidy amount for logging and government debt
                total_subsidy = subsidy_per_firm[target_firm_mask].sum()
                
                logging.info(
                    f"Capital depreciation subsidy hook: Provided credit subsidy of {total_subsidy:,.2f} "
                    f"to {n_target_firms} firm(s) in industry '{industry_code}' "
                    f"of country '{country_code}' at {year}-{month}"
                )
                
                # Record subsidy in government time series as debt increase
                country.central_government.ts.debt[-1] += total_subsidy

    return capital_depreciation_subsidy_hook
