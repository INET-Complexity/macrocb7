"""
Extract industry-to-industry sales time series from simulation.

This script extracts how much one industry (seller) sells to another industry (buyer)
at each timestep and saves it as a CSV file.

Example:
    Extract how much C24 sells to C29:
    >>> from extract_industry_to_industry_sales import extract_industry_sales
    >>> df = extract_industry_sales(
    ...     simulation=model,
    ...     country_name="FRA",
    ...     seller_industry="C24",
    ...     buyer_industry="C29",
    ...     output_path="output/c24_to_c29_sales.csv"
    ... )
"""

from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np


def extract_industry_sales(
    simulation,
    country_name: str,
    seller_industry: str,
    buyer_industry: str,
    output_path: Optional[Path | str] = None,
) -> pd.DataFrame:
    """
    Extract time series of sales from one industry to another.
    
    This function calculates how much the seller_industry sells to buyer_industry
    by looking at what buyer_industry firms spend on seller_industry goods.
    
    Args:
        simulation: Simulation object with countries
        country_name: Country code (e.g., "FRA")
        seller_industry: Industry code of the seller (e.g., "C24")
        buyer_industry: Industry code of the buyer (e.g., "C29")
        output_path: Optional path to save CSV file
        
    Returns:
        pd.DataFrame: DataFrame with timestep as index and a single column
            containing the sales amount in LCU
        
    Example:
        >>> df = extract_industry_sales(
        ...     model, "FRA", "C24", "C29", "output/c24_to_c29_sales.csv"
        ... )
    """
    if country_name not in simulation.countries:
        available = list(simulation.countries.keys())
        raise ValueError(
            f"Country '{country_name}' not found. Available: {available}"
        )
    
    country = simulation.countries[country_name]
    firms = country.firms
    
    # Check if industries exist
    if seller_industry not in firms.industries:
        available = list(firms.industries)
        raise ValueError(
            f"Seller industry '{seller_industry}' not found. Available: {available}"
        )
    
    if buyer_industry not in firms.industries:
        available = list(firms.industries)
        raise ValueError(
            f"Buyer industry '{buyer_industry}' not found. Available: {available}"
        )
    
    # Get industry indices
    seller_industry_idx = list(firms.industries).index(seller_industry)
    buyer_industry_idx = list(firms.industries).index(buyer_industry)
    
    # Get firm industry assignments
    firm_industries = firms.states["Industry"]
    
    # Find all firms in the buyer industry (C29)
    buyer_firm_mask = firm_industries == buyer_industry_idx
    
    if not np.any(buyer_firm_mask):
        raise ValueError(
            f"No firms found in buyer industry '{buyer_industry}'"
        )
    
    # Check if variable exists
    if "nominal_amount_spent_in_lcu" not in firms.ts.get_keys():
        available = firms.ts.get_keys()
        raise ValueError(
            f"Variable 'nominal_amount_spent_in_lcu' not found. "
            f"Available variables: {available}"
        )
    
    # Get time series data
    # Shape: (n_timesteps, n_firms, n_industries)
    spending_series = firms.ts.historic("nominal_amount_spent_in_lcu")
    spending_data = np.array(spending_series)
    
    n_timesteps = spending_data.shape[0]
    
    # Extract spending by buyer industry firms on seller industry goods
    # For each timestep:
    #   1. Get spending data for buyer industry firms: spending_data[t, buyer_firm_mask, :]
    #   2. Extract column for seller industry: [:, seller_industry_idx]
    #   3. Sum across all buyer firms
    sales_time_series = []
    
    for t in range(n_timesteps):
        # Get spending by buyer industry firms at timestep t
        buyer_firm_spending = spending_data[t, buyer_firm_mask, :]  # Shape: (n_buyer_firms, n_industries)
        
        # Extract spending on seller industry goods
        spending_on_seller = buyer_firm_spending[:, seller_industry_idx]  # Shape: (n_buyer_firms,)
        
        # Sum across all buyer firms to get total sales
        total_sales = np.nansum(spending_on_seller)
        sales_time_series.append(total_sales)
    
    # Create DataFrame
    df = pd.DataFrame(
        {
            f"{seller_industry}_to_{buyer_industry}_sales_LCU": sales_time_series
        },
        index=pd.Index(range(n_timesteps), name="Timestep")
    )
    
    # Try to add date index if available
    try:
        if hasattr(simulation, 'timestep') and hasattr(simulation.timestep, 'year'):
            # Create date index based on timestep
            dates = []
            initial_year = simulation.initial_year if hasattr(simulation, 'initial_year') else None
            initial_month = 1  # Assuming starting from month 1
            
            for t in range(n_timesteps):
                # Assuming quarterly timesteps (adjust if different)
                year = initial_year + (t // 4) if initial_year else None
                quarter = (t % 4) + 1
                if year:
                    dates.append(f"{year}-Q{quarter}")
                else:
                    dates.append(f"T{t}")
            
            if dates:
                df.index = pd.Index(dates, name="Date")
    except Exception:
        # If date creation fails, keep numeric index
        pass
    
    # Save to CSV if path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path)
        print(f"Saved industry sales data to: {output_path}")
    
    return df


def aggregate_industry_sales_mc_outputs(
    input_dir: str | Path,
    output_path: Optional[str | Path] = None,
    file_pattern: str = "*.csv"
) -> pd.DataFrame:
    """
    Aggregate Monte Carlo outputs for industry-to-industry sales by calculating the mean
    across all CSV files in the input directory.
    
    This function reads all industry_to_industry_sales CSV files from a directory,
    calculates the mean across all runs for each timestep, and saves the result.
    
    Args:
        input_dir: Directory containing the CSV files to aggregate
        output_path: Optional path to save the aggregated CSV file.
                     If None, saves to input_dir/aggregated_mean.csv
        file_pattern: Pattern to match CSV files (default: "*.csv")
        
    Returns:
        pd.DataFrame: DataFrame with timestep/index as index and mean sales as column
        
    Example:
        >>> df = aggregate_industry_sales_mc_outputs(
        ...     input_dir="dev/output/no_subsidy/mc_baseline_c24_to_c29_sales",
        ...     output_path="dev/output/no_subsidy/mc_baseline_c24_to_c29_sales/aggregated_mean.csv"
        ... )
    """
    input_dir = Path(input_dir)
    
    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    
    if not input_dir.is_dir():
        raise ValueError(f"Input path is not a directory: {input_dir}")
    
    # Find all CSV files matching the pattern
    csv_files = list(input_dir.glob(file_pattern))
    
    if not csv_files:
        raise ValueError(f"No CSV files found in {input_dir} matching pattern '{file_pattern}'")
    
    print(f"Found {len(csv_files)} CSV files to aggregate")
    
    # Read all CSV files
    dataframes = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, index_col=0)
            dataframes.append(df)
            print(f"  Loaded: {csv_file.name}")
        except Exception as e:
            print(f"  Warning: Could not read {csv_file.name}: {e}")
            continue
    
    if not dataframes:
        raise ValueError("No valid CSV files could be read")
    
    # Align all dataframes to have the same index
    # Find common index across all dataframes
    common_index = dataframes[0].index
    
    for df in dataframes[1:]:
        common_index = common_index.intersection(df.index)
    
    if len(common_index) == 0:
        raise ValueError("No common index found across dataframes")
    
    # Align all dataframes to common index
    # Extract the first (and typically only) column from each dataframe
    # This handles cases where column names might differ slightly
    aligned_series = []
    for df in dataframes:
        aligned_df = df.loc[common_index]
        # Use the first column (industry sales should have only one column)
        if len(aligned_df.columns) == 0:
            raise ValueError("DataFrame has no columns")
        series = aligned_df.iloc[:, 0]  # Get first column as Series
        aligned_series.append(series)
    
    # Get column name from first dataframe for output naming
    first_df = dataframes[0].loc[common_index]
    original_column_name = first_df.columns[0] if len(first_df.columns) > 0 else "sales_LCU"
    
    # Stack all series into a 2D array: (n_files, n_timesteps)
    stacked = np.array([s.values for s in aligned_series])
    
    # Calculate mean across the first dimension (files)
    mean_values = np.mean(stacked, axis=0)
    
    # Create DataFrame with mean values
    mean_df = pd.DataFrame(
        {f"{original_column_name}_mean": mean_values},
        index=common_index
    )
    
    # Save to CSV if path provided
    if output_path is None:
        output_path = input_dir / "aggregated_mean.csv"
    else:
        output_path = Path(output_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mean_df.to_csv(output_path)
    print(f"\nAggregated mean saved to: {output_path}")
    print(f"Shape: {mean_df.shape}")
    print(f"Column: {list(mean_df.columns)}")
    
    return mean_df


if __name__ == "__main__":
    # Example usage
    print("This script provides the extract_industry_sales() function.")
    print("Use it like this:")
    print("  from extract_industry_to_industry_sales import extract_industry_sales")
    print("  df = extract_industry_sales(model, 'FRA', 'C24', 'C29', 'output/c24_to_c29_sales.csv')")

