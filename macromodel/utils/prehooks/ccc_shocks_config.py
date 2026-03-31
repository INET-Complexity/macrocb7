"""ccc_shocks_config.py
This script is ran to generate an array of prehooks that can be appended to a simulation"""

# This script sets out my vision for the config for running ccc prehooks aligned to data. I suspect there is a better way of doing this. Any improvements very welcome.
# I hope it is useful having this down in code as a starting point
# NB. This code has not yet successfully ran. It should be treated as good pseudocode

import pandas as pd


# Suggested running this with from wherever you run the simulation using:
# model.extend(
#     phook.create_ccc_shocks_prehook(
#         shock_a=phook.create_capital_depreciation_subsidy_hook,
#         shock_b=phook.create_hh_investment_prehook,
#         shock_c=phook.create_firms_intermediate_inputs_shock_hook,
#         shock_d=phook.create_cons_weights_shock_hook,
#     )
# )
def create_ccc_shocks_prehook(shock_a=None, shock_b=None, shock_c=None, shock_d=None):
    # Load CSV files
    # This can be replaced by Emma's clever data processing rather than just reading in the green tabs
    # This would improve reproducibility as well as incorporating in subsector matching (these csvs have only been matched on sector)

    print(f"Running shocks {shock_a}, {shock_b}, {shock_c}, {shock_d}")

    shock_a_df = pd.read_csv("../dev/data/raw_data/ccc/shock_firms_capex.csv", encoding="latin1")
    shock_b_df = pd.read_csv("../dev/data/raw_data/ccc/shock_households_capex.csv", encoding="latin1")
    shock_c_df = pd.read_csv("../dev/data/raw_data/ccc/shock_firms_energy.csv", encoding="latin1")
    shock_d_df = pd.read_csv("../dev/data/raw_data/ccc/shock_households_capex.csv", encoding="latin1")

    map_energy_to_sector = mapping = {
        "Energy: gross demand electricity": "D",  # This isn't used yet, but is there for Pirta's innovative gas sector idea
        "Energy: gross demand gas": "B05_06",  # This isn't used yet, but is there for Pirta's innovative gas sector idea
        "Energy: gross demand oil": "C19",  # This could be both B05_06 and C19 with some small tweaking to the for loop
        "Energy: gross demand electricity and gas": "D",
    }

    ccc_prehooks_array = []

    if shock_a is not None:

        # Make the prehooks, four per row (one for each quarter)
        for row in shock_a_df:
            # NB. this needs the other inputs for the prehook, the ones that aren't dependent on the ccc data input
            for month in [1, 4, 7, 10]:
                ccc_prehooks_array.append(
                    shock_a(
                        industry_code=row["industry_code"],
                        total_additional_depreciation=row["extra_capex_pounds"] / 4,
                        start_year=row["year"],
                        start_month=month,
                    )
                )

    if shock_b is not None:

        # Make the prehooks, four per row (one for each quarter)
        for row in shock_b_df:
            # NB. this needs the other inputs for the prehook, the ones that aren't dependent on the ccc data input
            for month in [1, 4, 7, 10]:
                ccc_prehooks_array.append(
                    shock_a(investment_amount=row["extra_capex_pounds"], target_year=row["year"], target_month=month)
                )

    if shock_c is not None:

        # Filter out the electricity if using Pirta's innovative energy sector implementation
        filtered_shock_c_df = shock_c_df[shock_c_df["variable"] != "Energy: gross demand electricity"]
        filtered_shock_c_df = filtered_shock_c_df[filtered_shock_c_df["variable"] != "Energy: gross demand gas"]

        # Make the prehooks, four per row (one for each quarter)
        for row in filtered_shock_c_df:
            # NB. this needs the other inputs for the prehook, the ones that aren't dependent on the ccc data input
            for month in [1, 4, 7, 10]:
                ccc_prehooks_array.append(
                    shock_c(
                        shock_sector=row["ABM_sector"],  # This is the same as "industry_code"
                        shock_energy_type=row["variable"].map(map_energy_to_sector),
                        total_additional_depreciation=row["ratio"],
                        target_year=row["year"],
                        target_month=month,
                    )
                )

    if shock_d is not None:

        # Filter out the electricity if using Pirta's innovative energy sector implementation
        filtered_shock_d_df = shock_d_df[shock_d_df["variable"] != "Energy: gross demand electricity"]
        filtered_shock_d_df = filtered_shock_d_df[filtered_shock_c_df["variable"] != "Energy: gross demand gas"]

        # Make the prehooks, four per row (one for each quarter)
        for row in filtered_shock_d_df:
            # NB. this needs the other inputs for the prehook, the ones that aren't dependent on the ccc data input
            for month in [1, 4, 7, 10]:
                ccc_prehooks_array.append(
                    shock_d(
                        shock_energy_type=row["variable"].map(map_energy_to_sector),
                        total_additional_depreciation=row["ratio"],
                        target_year=row["year"],
                        target_month=month,
                    )
                )

    return ccc_prehooks_array
