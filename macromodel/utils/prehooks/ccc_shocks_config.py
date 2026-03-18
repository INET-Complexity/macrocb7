"""ccc_shocks_config.py
This script is ran to generate an array of prehooks that can be appended to a simulation"""

import pandas as pd


def create_ccc_shocks_prehook(run_shock_a, run_shock_b, run_shock_c, run_shock_d):
    # Load CSV files
    sectors_df = pd.read_csv("../dev/data/raw_data/ccc/ccc_data_sectors.csv", encoding="latin1")
    subsectors_df = pd.read_csv("../dev/data/raw_data/ccc/ccc_data_subsectors.csv", encoding="latin1")
    alignment_df = pd.read_csv("../dev/data/raw_data/ccc/ccc_sector_alignment.csv")

    # Merge sectors_df and alignment_df on 'sector' and 'CCC_sector'
    merged_df = pd.merge(sectors_df, alignment_df, left_on="sector", right_on="CCC_sector", how="inner")

    prehooks_array = []

    if run_shock_a:
        # Filter ABM_sector != 'Households'
        filtered = merged_df[merged_df["ABM_sector"] != "Households"]
        # Multiply value by 1,000,000
        if "value" in filtered.columns:
            filtered["value"] = filtered["value"] * 1000000
        # Keep only ABM_sector, year, value columns
        filtered = filtered[["ABM_sector", "year", "value"]]

        # Make the prehooks, one per row

        # Then append the prehooks to prehooks_array

        # prehooks_array.append(filtered)
    if run_shock_b:
        # Filter ABM_sector == 'Households'
        filtered = merged_df[merged_df["ABM_sector"] == "Households"]
        # Multiply value by 1,000,000
        if "value" in filtered.columns:
            filtered["value"] = filtered["value"] * 1000000
        # Keep only ABM_sector, year, value columns
        filtered = filtered[["ABM_sector", "year", "value"]]
        prehooks_array.append(filtered)
    # Make the prehooks, one per row

    # Then append the prehooks to prehooks_array

    # prehooks_array.append(filtered)
    if run_shock_c:
        prehooks_array.append("hook_for_shock_c")
    if run_shock_d:
        prehooks_array.append("hook_for_shock_d")

    return prehooks_array
