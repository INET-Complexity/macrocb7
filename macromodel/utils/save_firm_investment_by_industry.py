"""
Extract and save firm-level time series data aggregated by industry as CSV.

This module provides a function to extract any firm-level time series variable
from a running Simulation object and aggregate it by industry.

Main Function:
- extract_from_simulation(): Extract any variable from a running Simulation object

Supported Variables:
Any variable tracked in FirmTimeSeries, including:
- Production: production, production_nominal, total_sales
- Labor: number_of_employees, total_wage, labour_costs
- Financial: profits, equity, deposits, debt
- Investment: executed_productivity_investment, planned_productivity_investment
- And many more (see FirmTimeSeries class documentation)

Aggregation Methods:
- sum: Total across all firms in industry (default for most variables)
- mean: Average across firms in industry
- median: Median across firms in industry
- min: Minimum value in industry
- max: Maximum value in industry
"""

from pathlib import Path
import pandas as pd
import numpy as np


def extract_from_simulation(
    simulation,
    country_name: str,
    variable_name: str,
    output_path: Path | str | None = None,
    aggregation_method: str = "sum",
) -> pd.DataFrame:
    """
    Extract any firm-level time series variable by industry directly from a running Simulation object.

    Args:
        simulation: Simulation object with countries
        country_name: Country code (e.g., "FRA", "GBR", "USA")
        variable_name: Name of the time series variable to extract
        output_path: Optional path to save CSV
        aggregation_method: Method to aggregate ("sum", "mean", "median", "min", "max")

    Returns:
        pd.DataFrame: DataFrame with time as index and industries as columns
        
    Examples:
        >>> # Extract total production by industry
        >>> df = extract_from_simulation(
        ...     model, "FRA", "production", "output/production_by_industry.csv"
        ... )
        
        >>> # Extract average profits by industry
        >>> df = extract_from_simulation(
        ...     model, "FRA", "profits", 
        ...     "output/profits_by_industry.csv", aggregation_method="mean"
        ... )
        
        >>> # Extract productivity investment by industry
        >>> df = extract_from_simulation(
        ...     model, "FRA", "executed_productivity_investment",
        ...     "output/investment_by_industry.csv"
        ... )
    """
    if country_name not in simulation.countries:
        available = list(simulation.countries.keys())
        raise ValueError(
            f"Country '{country_name}' not found. Available: {available}"
        )
    
    country = simulation.countries[country_name]
    firms = country.firms
    
    # Check if variable exists
    if variable_name not in firms.ts.get_keys():
        available = firms.ts.get_keys()
        raise ValueError(
            f"Variable '{variable_name}' not found. Available variables: {available}"
        )
    
    # Get time series data
    variable_series = firms.ts.historic(variable_name)
    # Convert to numpy array: shape (time_steps, n_firms)
    variable_data = np.array(variable_series)
    
    # Get industry assignments
    industry_indices = firms.states["Industry"]
    industry_names = [firms.industries[i] for i in industry_indices]
    
    # Create DataFrame
    n_timesteps, n_firms = variable_data.shape
    variable_df = pd.DataFrame(
        variable_data,
        index=pd.Index(range(n_timesteps), name="Time"),
        columns=pd.Index(industry_names, name="Industry")
    )
    
    # Aggregate by industry
    if aggregation_method == "sum":
        aggregated_df = variable_df.T.groupby(level=0).sum().T
    elif aggregation_method == "mean":
        aggregated_df = variable_df.T.groupby(level=0).mean().T
    elif aggregation_method == "median":
        aggregated_df = variable_df.T.groupby(level=0).median().T
    elif aggregation_method == "min":
        aggregated_df = variable_df.T.groupby(level=0).min().T
    elif aggregation_method == "max":
        aggregated_df = variable_df.T.groupby(level=0).max().T
    else:
        raise ValueError(
            f"Invalid aggregation_method: {aggregation_method}. "
            f"Must be one of: sum, mean, median, min, max"
        )
    
    # Create date index
    try:
        if hasattr(simulation, 'timestep'):
            # Use simulation timestep if available
            dates = []
            current = simulation.timestep.current
            for i in range(n_timesteps):
                dates.append(current)
                # This is a simplified approach - adjust based on your timestep implementation
            if len(dates) == n_timesteps:
                aggregated_df.index = pd.Index(dates, name="Date")
    except Exception:
        pass
    
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        aggregated_df.to_csv(output_path)
        print(f"Saved {variable_name} by industry ({aggregation_method}) to: {output_path}")
    
    return aggregated_df
