"""
Script to aggregate Monte Carlo simulation outputs by taking the mean across runs.

This script:
1. Reads all CSV files in each subfolder within the specified output directory
2. Calculates the mean across all files for each subfolder
3. Filters by chosen industry codes
4. Creates a new CSV file with subfolders as columns and time as index
"""

from pathlib import Path
import pandas as pd
import numpy as np
from typing import List, Optional


def aggregate_mc_outputs(
    base_dir: str | Path,
    industry_codes: List[str],
    output_path: str | Path,
    subfolder_pattern: Optional[str] = None,
    sum_industries: bool = True
) -> pd.DataFrame:
    """
    Aggregate Monte Carlo outputs by taking the mean across runs for selected industries.
    
    Args:
        base_dir: Path to the base directory containing subfolders (e.g., "dev/output/no_subsidy")
        industry_codes: List of industry codes to include (e.g., ["C29"])
        output_path: Path where the aggregated CSV will be saved
        subfolder_pattern: Optional pattern to filter subfolders
        sum_industries: If True, sum across selected industries. If False, create separate columns
                       for each subfolder-industry combination (e.g., "subfolder_C29", "subfolder_C30")
    
    Returns:
        pd.DataFrame: DataFrame with time as index and variable names (or variable-industry) as columns
    """
    base_dir = Path(base_dir)
    
    if not base_dir.exists():
        raise ValueError(f"Base directory does not exist: {base_dir}")
    
    # Get all subfolders
    subfolders = [d for d in base_dir.iterdir() if d.is_dir()]
    
    if subfolder_pattern:
        import fnmatch
        subfolders = [d for d in subfolders if fnmatch.fnmatch(d.name, subfolder_pattern)]
    
    if not subfolders:
        raise ValueError(f"No subfolders found in {base_dir}")
    
    print(f"Found {len(subfolders)} subfolders to process")
    
    # Dictionary to store aggregated data for each subfolder
    aggregated_data = {}
    
    def extract_variable_name(subfolder_name: str) -> str:
        """
        Extract variable name from subfolder name.
        Pattern: mc_{industry_file_id}_{variable_name}
        Returns: variable_name
        """
        if subfolder_name.startswith("mc_"):
            # Remove 'mc_' prefix
            remaining = subfolder_name[3:]
            # Find first underscore (separates industry_file_id from variable_name)
            first_underscore = remaining.find("_")
            if first_underscore != -1:
                # Return everything after the first underscore
                return remaining[first_underscore + 1:]
            else:
                # Fallback: return the whole thing if no underscore found
                return remaining
        else:
            # If pattern doesn't match, return as is
            return subfolder_name
    
    for subfolder in subfolders:
        print(f"Processing subfolder: {subfolder.name}")
        
        # Get all CSV files in the subfolder
        csv_files = list(subfolder.glob("*.csv"))
        
        if not csv_files:
            print(f"  Warning: No CSV files found in {subfolder.name}")
            continue
        
        print(f"  Found {len(csv_files)} CSV files")
        
        # Read all CSV files and store in a list
        dataframes = []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file, index_col=0)
                dataframes.append(df)
            except Exception as e:
                print(f"  Warning: Could not read {csv_file.name}: {e}")
                continue
        
        if not dataframes:
            print(f"  Warning: No valid CSV files in {subfolder.name}")
            continue
        
        # Align all dataframes to have the same index and columns
        # Find common index and columns across all dataframes
        common_index = dataframes[0].index
        common_cols = dataframes[0].columns
        
        for df in dataframes[1:]:
            common_index = common_index.intersection(df.index)
            common_cols = common_cols.intersection(df.columns)
        
        if len(common_index) == 0 or len(common_cols) == 0:
            print(f"  Warning: No common index/columns in {subfolder.name}, skipping")
            continue
        
        # Align all dataframes to common index and columns
        aligned_dataframes = []
        for df in dataframes:
            aligned_df = df.loc[common_index, common_cols]
            aligned_dataframes.append(aligned_df)
        
        dataframes = aligned_dataframes
        first_df = dataframes[0]
        
        # Calculate mean across all dataframes
        # Stack all dataframes into a 3D array: (n_files, n_timesteps, n_industries)
        stacked = np.array([df.values for df in dataframes])
        
        # Calculate mean across the first dimension (files)
        mean_data = np.mean(stacked, axis=0)
        
        # Create DataFrame with mean values
        mean_df = pd.DataFrame(
            mean_data,
            index=first_df.index,
            columns=first_df.columns
        )
        
        # Filter by industry codes
        available_industries = set(mean_df.columns)
        requested_industries = set(industry_codes)
        
        # Find industries that exist in the data
        valid_industries = available_industries.intersection(requested_industries)
        missing_industries = requested_industries - available_industries
        
        if missing_industries:
            print(f"  Warning: Industries not found in data: {missing_industries}")
        
        if not valid_industries:
            print(f"  Warning: No valid industries found for {subfolder.name}")
            continue
        
        # Extract variable name from subfolder name
        variable_name = extract_variable_name(subfolder.name)
        
        # Remove "shocked_" prefix from variable name if present
        if variable_name.startswith("shocked_"):
            variable_name = variable_name[8:]  # Remove "shocked_" (8 characters)
        
        # Process industries based on sum_industries flag
        if sum_industries:
            # Sum across selected industries
            aggregated_data[variable_name] = mean_df[list(valid_industries)].sum(axis=1)
        else:
            # Create separate columns for each industry
            for industry in valid_industries:
                col_name = f"{variable_name}_{industry}"
                aggregated_data[col_name] = mean_df[industry]
    
    if not aggregated_data:
        raise ValueError("No data was aggregated. Check industry codes and file structure.")
    
    # Combine all subfolders into a single DataFrame
    result_df = pd.DataFrame(aggregated_data)
    
    # Save to CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path)
    
    print(f"\nAggregated data saved to: {output_path}")
    print(f"Shape: {result_df.shape}")
    print(f"Columns (variables): {list(result_df.columns)}")
    
    return result_df


def main(output_folder_name="no_subsidy", industry_codes=None, subfolder_pattern=None, sum_industries=True):
    """
    Example usage of the aggregation function.
    
    Args:
        output_folder_name: Name of the output folder (e.g., "no_subsidy", "with_subsidy")
        industry_codes: List of industry codes to include (e.g., ["C29"]). Defaults to ["C29"]
        subfolder_pattern: Optional pattern to filter subfolders (e.g., "mc_baseline_*")
        sum_industries: If True, sum across industries. If False, create separate columns per industry
    
    Returns:
        pd.DataFrame: Aggregated results
    """
    if industry_codes is None:
        industry_codes = ["C29"]  # Example: Manufacturing of motor vehicles
    
    # Configuration
    base_dir = Path(f"dev/output/{output_folder_name}")
    output_path = Path(f"dev/output/{output_folder_name}/aggregated_means.csv")
    
    # Run aggregation
    result_df = aggregate_mc_outputs(
        base_dir=base_dir,
        industry_codes=industry_codes,
        output_path=output_path,
        subfolder_pattern=subfolder_pattern,
        sum_industries=sum_industries
    )
    
    return result_df


if __name__ == "__main__":
    result = main()

