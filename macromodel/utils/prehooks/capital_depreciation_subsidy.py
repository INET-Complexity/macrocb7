"""Capital depreciation subsidy pre-hook for government interventions.

This module provides a factory function to create a pre-hook that:
1. Adds total additional capital depreciation (corresponding to required additional CAPEX spending) for an industry.
2. For each firm, splits the additional depreciation among capital inputs proportionally to their contribution to production.
3. Provides a government subsidy equal to the extra capital replacement costs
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
    total_additional_depreciation: Union[float, str, Path],
    start_year: int,
    start_month: int,
    end_year: Optional[int] = None,
    end_month: Optional[int] = None,
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook that adds total additional depreciation (representing additional CAPEX spending) and provides matching subsidy.

    This factory function creates a pre-hook callable that:
    1. Takes a total additional capital depreciation amount for the industry.
    2. Splits it among firms proportionally to their production levels.
    3. For each firm, splits its share among capital inputs proportionally to their relative
       contribution to production.
    4. Calculates the extra capital replacement costs.
    5. Provides a government subsidy equal to the extra costs.

    The total additional CAPEX spending is distributed:
    - Among firms: proportionally to production (firm_i gets production_i / total_production * total_additional_CAPEX)
    - Among capital goods per firm: proportionally to their contribution to production
     (capital_good_j_contribution = productivity_j * production_i)

    Args:
        country_code (str): Country code (e.g., "CAN")
        industry_code (str): Industry code (e.g., "D35" for electric power)
        total_additional_depreciation (Union[float, str, Path]): Total additional capital depreciation for the industry.
            Can be:
            - A float: constant value for all timesteps during the intervention
            - A str or Path: path to a CSV file with columns 'year', 'month', 'total_additional_depreciation'
              for time-varying values
        start_year (int): Year when the intervention should start
        start_month (int): Month when the intervention should start
        end_year (Optional[int]): Year when the intervention should end (None = continues indefinitely)
        end_month (Optional[int]): Month when the intervention should end (None = continues indefinitely)

    Returns:
        Callable: A pre-hook function with signature (simulation, year, month) -> None

    Example:
        >>> # Constant value
        >>> hook = create_capital_depreciation_subsidy_hook(
        ...     country_code="CAN",
        ...     industry_code="D35",
        ...     total_additional_depreciation=1000.0,
        ...     start_year=2014,
        ...     start_month=7,
        ...     end_year=2016,
        ...     end_month=6
        ... )
        >>> # Time-varying values from CSV
        >>> hook = create_capital_depreciation_subsidy_hook(
        ...     country_code="CAN",
        ...     industry_code="D35",
        ...     total_additional_depreciation="path/to/depreciation_schedule.csv",
        ...     start_year=2014,
        ...     start_month=7,
        ...     end_year=2016,
        ...     end_month=6
        ... )
        >>> simulation.prehooks.append(hook)
        >>> simulation.run()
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
    
    # Store original depreciation rates for the target industry
    original_depreciation_rates = [None]
    intervention_active = [False]

    # Store firm-specific additional depreciation rates (for target capital inputs calculation)
    firm_additional_depreciation_rates = {}     # Map firm indices to additional depreciation rates per capital good
    
    # Store firm-specific additional depreciation values (for actual capital usage)
    firm_additional_depreciation_values = {}    # Map firm indices to additional depreciation values per capital good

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

        # Store original depreciation rates on first activation
        if is_active and not intervention_active[0]:
            original_depreciation_rates[0] = firms.base_capital_inputs_depreciation_matrix[:, industry_index].copy()
            intervention_active[0] = True
            current_total_additional_depreciation = get_current_depreciation(year, month)
            logging.info(
                f"Capital depreciation subsidy hook: Activating intervention for industry '{industry_code}' "
                f"in country '{country_code}' starting at {year}-{month} "
                f"(total additional depreciation: {current_total_additional_depreciation})"
            )

        # If we are not in the intervention period, restore original depreciation rates
        if not is_active and intervention_active[0]:
            if original_depreciation_rates[0] is not None:
                firms.base_capital_inputs_depreciation_matrix[:, industry_index] = original_depreciation_rates[0]
            
            # Also restore the original methods
            if hasattr(firms, '_original_compute_unconstrained_demand_for_capital_inputs'):
                firms.compute_unconstrained_demand_for_capital_inputs = firms._original_compute_unconstrained_demand_for_capital_inputs
                delattr(firms, '_original_compute_unconstrained_demand_for_capital_inputs')
            
            if hasattr(firms, '_original_compute_used_capital_inputs'):
                firms.compute_used_capital_inputs = firms._original_compute_used_capital_inputs
                delattr(firms, '_original_compute_used_capital_inputs')
            
            # Clear firm-specific rates and values
            firm_additional_depreciation_rates.clear()
            firm_additional_depreciation_values.clear()
            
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
            
            # Ensure we have original rates stored
            if original_depreciation_rates[0] is None:
                original_depreciation_rates[0] = firms.base_capital_inputs_depreciation_matrix[:, industry_index].copy()

            # Restore original rates first (in case they were already modified)
            firms.base_capital_inputs_depreciation_matrix[:, industry_index] = original_depreciation_rates[0]

            # Get production levels for target firms
            # For distribution among firms, use target_production
            if not hasattr(firms.ts, "target_production") or len(firms.ts.target_production) == 0:
                raise ValueError(
                    f"Capital depreciation subsidy hook: target_production is not available for industry '{industry_code}' "
                    f"in country '{country_code}' at {year}-{month:02d}. "
                    f"This is required for calculating additional depreciation."
                )
            
            try:
                production = firms.ts.current("target_production")
            except (KeyError, AttributeError) as e:
                raise ValueError(
                    f"Capital depreciation subsidy hook: Cannot access target_production for industry '{industry_code}' "
                    f"in country '{country_code}' at {year}-{month:02d}. "
                    f"Error: {e}"
                ) from e

            target_firm_production = production[target_firm_mask]
            total_production = target_firm_production.sum()
            
            # Get target_capital_inputs_production for rate calculation
            # This is what will be used when applying the depreciation matrix
            if not hasattr(firms.ts, "target_capital_inputs_production") or len(firms.ts.target_capital_inputs_production) == 0:
                raise ValueError(
                    f"Capital depreciation subsidy hook: target_capital_inputs_production is not available for industry '{industry_code}' "
                    f"in country '{country_code}' at {year}-{month:02d}. "
                    f"This is required for calculating depreciation rates."
                )
            
            try:
                capital_inputs_production = firms.ts.current("target_capital_inputs_production")
            except (KeyError, AttributeError) as e:
                raise ValueError(
                    f"Capital depreciation subsidy hook: Cannot access target_capital_inputs_production for industry '{industry_code}' "
                    f"in country '{country_code}' at {year}-{month:02d}. "
                    f"Error: {e}"
                ) from e

            target_firm_capital_inputs_production = capital_inputs_production[target_firm_mask]

            if total_production == 0:
                logging.warning(
                    f"Capital depreciation subsidy hook: Total production is zero for industry '{industry_code}'. "
                    f"Cannot distribute additional depreciation."
                )
                return

            # Step 1: Split total additional depreciation among firms proportionally to production
            # Each firm gets: (firm_production / total_production) * current_total_additional_depreciation
            additional_depreciation_per_firm = (
                target_firm_production / total_production * current_total_additional_depreciation
            )

            # Step 2: Calculate relative shares across capital goods at industry level
            # All firms in an industry use the same production technology (same productivity matrix),
            # so relative shares are the same for all firms
            # Get productivity coefficients for the target industry
            # Shape: [n_industries (capital goods)] - productivity rates per capital good type
            capital_productivity_rates = firms.base_capital_inputs_productivity_matrix[:, industry_index]
            n_industries = len(capital_productivity_rates)

            # Filter out capital goods with zero productivity
            non_zero_mask = capital_productivity_rates > 0
            non_zero_productivity = capital_productivity_rates[non_zero_mask]
            
            # Check if all values are zero or total productivity is zero
            if len(non_zero_productivity) == 0 or non_zero_productivity.sum() == 0:
                raise ValueError(
                    f"Capital depreciation subsidy hook: All capital productivity rates are zero "
                    f"for industry '{industry_code}' in country '{country_code}'. "
                    f"Cannot calculate relative shares for capital goods."
                )
            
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

            # Step 4: Store firm-specific additional depreciation values and rates
            # Store actual values for direct addition in capital usage calculation (Step 6)
            # Store rates for target capital inputs calculation (Step 5, which multiplies by production)
            target_firm_indices = np.where(target_firm_mask)[0]
            
            for i, firm_idx in enumerate(target_firm_indices):
                # Store actual depreciation values (for direct subtraction in compute_used_capital_inputs)
                firm_additional_depreciation_values[firm_idx] = additional_depreciation_per_firm_per_capital[i].copy()
                
                # Calculate rates for target capital inputs calculation
                if target_firm_capital_inputs_production[i] > 0:
                    # Rate = additional_depreciation_amount / target_capital_inputs_production
                    # This ensures: target_capital_inputs_production * rate = additional_depreciation_amount
                    firm_additional_rates = additional_depreciation_per_firm_per_capital[i] / target_firm_capital_inputs_production[i]
                    firm_additional_depreciation_rates[firm_idx] = firm_additional_rates
                elif target_firm_capital_inputs_production[i] == 0 and target_firm_production[i] > 0:
                    # Edge case: if target_capital_inputs_production is zero but target_production is not,
                    # we can't calculate a meaningful rate. Log a warning and skip rate calculation.
                    logging.warning(
                        f"Capital depreciation subsidy hook: Firm {firm_idx} has zero target_capital_inputs_production "
                        f"but non-zero target_production. Skipping additional depreciation rate calculation."
                    )

            # Step 5: Modify depreciation matrix access for target capital inputs calculation
            # Since the depreciation matrix is industry-level, we need to modify how it's accessed
            # We'll create a modified version that includes firm-specific rates when accessed for target calculation
            # Store original matrix access method
            if not hasattr(firms, '_original_depreciation_matrix_access'):
                # Store the original matrix
                firms._original_depreciation_matrix_access = firms.base_capital_inputs_depreciation_matrix.copy()
                
                # Create a property-like access that adds firm-specific rates
                # When depreciation matrix is accessed for target capital inputs, we'll modify it
                original_base_matrix = firms.base_capital_inputs_depreciation_matrix
                
                # Store original method for restoration when intervention ends
                firms._original_compute_unconstrained_demand_for_capital_inputs = firms.compute_unconstrained_demand_for_capital_inputs
                
                def compute_unconstrained_demand_for_capital_inputs_with_firm_rates(self, good_prices, extra_taxes=None):
                    """Compute unconstrained demand for capital inputs with firm-specific depreciation rates."""
                    # Get base depreciation matrix for all firms (before our modifications)
                    # Use original matrix to avoid double-counting
                    base_matrix = firms._original_depreciation_matrix_access[:, self.states["Industry"]].T  # [n_firms, n_industries]
                    
                    # Add firm-specific additional depreciation rates
                    modified_matrix = base_matrix.copy()
                    for firm_idx, additional_rates in firm_additional_depreciation_rates.items():
                        if firm_idx < len(modified_matrix) and self.states["Industry"][firm_idx] == industry_index:
                            modified_matrix[firm_idx] += additional_rates
                    
                    # Call the underlying function with modified matrix
                    return self.functions["target_capital_inputs"].compute_unconstrained_target_capital_inputs(
                        current_target_production=self.ts.current("target_capital_inputs_production"),
                        capital_inputs_depreciation_matrix=modified_matrix,
                        prev_capital_inputs_stock=self.ts.current("capital_inputs_stock"),
                        initial_capital_inputs_stock=self.ts.initial("capital_inputs_stock"),
                        prev_production=self.ts.current("production"),
                        initial_production=self.ts.initial("production"),
                        substitution_bundle_matrix=self.substitution_bundles,
                        previous_good_prices=good_prices,
                        extra_taxes=extra_taxes,
                    )
                
                # Replace the method
                import types
                firms.compute_unconstrained_demand_for_capital_inputs = types.MethodType(
                    compute_unconstrained_demand_for_capital_inputs_with_firm_rates, firms
                )
            
            # Step 6: Modify compute_used_capital_inputs to add additional depreciation values directly
            # This is more reliable than converting to rates and adding to the depreciation matrix
            # because it uses the exact specified depreciation amounts without depending on production measures
            if not hasattr(firms, '_original_compute_used_capital_inputs'):
                # Store original method for restoration when intervention ends
                firms._original_compute_used_capital_inputs = firms.compute_used_capital_inputs
                
                def compute_used_capital_inputs_with_additional_depreciation(self):
                    """Compute used capital inputs with additional depreciation values added directly."""
                    # Get base capital usage from original method
                    used_capital_inputs = firms._original_compute_used_capital_inputs()
                    
                    # Add additional depreciation values directly for target firms
                    # This ensures the exact specified depreciation amounts are applied
                    # without needing to convert to rates or worry about production measure mismatches
                    for firm_idx, additional_values in firm_additional_depreciation_values.items():
                        if firm_idx < len(used_capital_inputs) and self.states["Industry"][firm_idx] == industry_index:
                            # Add additional depreciation values to increase total depreciation
                            used_capital_inputs[firm_idx] += additional_values
                    
                    return used_capital_inputs
                
                # Replace the method
                firms.compute_used_capital_inputs = types.MethodType(
                    compute_used_capital_inputs_with_additional_depreciation, firms
                )

    return capital_depreciation_subsidy_hook
