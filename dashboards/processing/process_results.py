import pandas as pd
from pathlib import Path
import os
import re
import datetime as dt


################ Readable Meta Data ################
READABLE_INDUSTRIES = {
    "A01": "Agriculture",
    "A03": "Fishing",
    "B05": "Coal & Gas",
    "B07": "Meatal Ore",
    "B09": "Mining Support",
    "C10T12": "Food",
    "C13T15": "Textiles",
    "C16": "Wood",
    "C17": "Paper",
    "C19": "Petroleum",
    "C20": "Chemicals",
    "C21": "Pharmaceutical",
    "C22": "Plastic",
    "C23": "Minerals",
    "C24": "Metals Basic",
    "C25": "Metals Fab.",
    "C26": "Electronics",
    "C27": "Electricals",
    "C28": "Machinery",
    "C29": "Vehicles",
    "C30": "Transport",
    "C31T33": "Furniture",
    "D": "Electricity",
    "E": "Water & Waste",
    "F": "Construction",
    "G": "Retail",
    "H49": "Transp. Land",
    "H50": "Transp. Water",
    "H51": "Transp. Air",
    "H52": "Warehousing",
    "H53": "Postal",
    "I": "Hospitality",
    "J58T60": "Publishing",
    "J61": "Telecomms",
    "J62": "IT",
    "K": "Finance",
    "L": "Real Estate",
    "M": "Professional",
    "N": "Admin",
    "O": "Public & Defence",
    "P": "Education",
    "Q": "Medicine & Social",
    "R_S": "Entertainment",
}

READABLE_SCENARIOS = {
    "Baseline": "Baseline",
    # Full CB7 scenarios
    "CB7_firms_unsub_hh_unsub": "All - Unsubsidised",
    "CB7_firms_sub_hh_unsub": "All - Firms Subsidised",
    "CB7_firms_unsub_hh_sub": "All - Households Subsidised",
    "CB7_firms_sub_hh_sub": "All - Firms & Households Subsidised",
    # Old names for full CB7 scenarios
    "CB7_firms_unsubsidised_households_unsubsidised": "All - Unsubsidised",
    "CB7_firms_subsidised_households_unsubsidised": "All - Firms Subsidised",
    "CB7_firms_unsubsidised_households_subsidised": "All - Households Subsidised",
    "CB7_firms_subsidised_households_subsidised": "All - Firms & Households Subsidised",
    # Individual Mechanisms
    "firms_CAPEX_sub": "Firms CAPEX - Subsidised",
    "firms_CAPEX_unsub": "Firms CAPEX - Unsubsidised",
    "hh_CAPEX_sub": "Households CAPEX - Subsidised",
    "hh_CAPEX_unsub": "Households CAPEX - Unsubsidised",
    "firms_energy": "Firms Energy",
    "hh_energy": "Households Energy",
    # Pairs of Mechanisms
    "CAPEX_shocks_firms_sub_hh_sub": "Firms & Households CAPEX - Subsidised",
    "CAPEX_shocks_firms_unsub_hh_unsub": "Firms & Households CAPEX - Unsubsidised",
    "energy_shocks": "Firms & Households Energy",
    "firms_shocks_sub": "Firms Energy & CAPEX - Subsidised",
    "firms_shocks_unsub": "Firms Energy & CAPEX - Unsubsidised",
    "hh_shocks_sub": "Households Energy & CAPEX - Subsidised",
    "hh_shocks_unsub": "Households Energy & CAPEX - Unsubsidised",
}

READABLE_VARIABLES = {
    "real_amount_bought_as_capital_goods": "Industry Capital expenditure",
    "demand": "Industry Demand",
    "production": "Industry Production",
    "nominal_amount_sold_in_lcu": "Industry Sales",
    "inflation": "Industry Price Inflation",
    "prices": "Average Industry Price",
    "ind_hh_cons": "Household Industry Consumption",
    "C27_to_D_sales_LCU": "C27 to D Sales",
}

VAR_INFO = {
    # name: (relative_function, prefix, suffix)
    "GDP": ("% change", "£", "B"),
    "Unemployment Rate": ("difference", "", "%"),  # Only Absolute difference
    "Imports": ("% change", "£", "B"),
    "Exports": ("% change", "£", "B"),
    "CPI": ("% change", "", "%"),
    "Sales": ("% change", "£", "B"),
    "Production": ("% change", "£", "B"),
    "Wages": ("% change", "£", "B"),
    "Profits": ("% change", "£", "B"),
    "Capital Bought": ("% change", "£", "B"),
    "Household Consumption": ("% change", "£", "B"),
    "Gross Output": ("% change", "£", "B"),
    "Government Debt": ("% change", "£", "B"),
    "Government Revenue": ("% change", "£", "B"),
    "Government Deficit": ("% change", "£", "B"),
    "Household Income": ("% change", "£", "B"),
    "Household Investment": ("% change", "£", "B"),
    "Household Debt Total": ("% change", "£", "B"),
    "Household Wealth Total": ("% change", "£", "B"),
    "Household Real Assets": ("% change", "£", "B"),
    "Household Savings": ("% change", "£", "B"),
    "Industry Capital expenditure": ("% change", "£", "M"),
    "Industry Demand": ("% change", "£", "B"),
    "Industry Production": ("% change", "£", "B"),
    "Industry Sales": ("% change", "£", "B"),
    "Average Industry Price": ("% change", "£", ""),
    "Industry Price Inflation": ("% change", "", "%"),
    "Household Industry Consumption": ("% change", "£", "B"),
    "C27 to D Sales": ("% change", "£", "M"),
    "Wage Ratio": ("% change", "", "%"),
    "Profit Ratio": ("% change", "", "%"),
    "Real GDP": ("% change", "£", "B"),
    "Debt to GDP": ("difference", "", "%"),
}


def read_all_experiments(raw_results_folder: Path, preprocessed_df: pd.DataFrame | None = None):
    """
    Read all csv files in nested results folder.

        Args:
            results_folder (Path): path to results, must contain raw_results folder of scenario folders with run csvs

        Result:
            all_exps (pd.DataFrame): Combined df with MultiIndex: (Scenario, Seed, Carbon Budget Period, Time)

    """

    dfs = []

    if preprocessed_df is not None:
        dfs.append(preprocessed_df)
        preprocessed_scenarios = list(preprocessed_df.index.unique(level='Scenario'))
    else:
        preprocessed_scenarios = []

    sceanrios_to_process = [s for s in os.listdir(raw_results_folder)
                            if s in READABLE_SCENARIOS and
                            READABLE_SCENARIOS[s] not in preprocessed_scenarios]

    for folder in sceanrios_to_process:
        # File naming pattern with seed number
        pattern = r"(\d+)_combined_data.csv"

        # Extract data from all files in scenario folder
        files = os.listdir(raw_results_folder / folder)
        for file in files:
            # If old naming convention split prefix from standard pattern
            prefix, file = file.rsplit("exp", 1)
            # Match file naming pattern to extract seed number
            m = re.match(pattern, file)
            if m:
                try:
                    # Read csv file with MultiIndex columns (var_level, var_name) and Time index
                    df = pd.read_csv(
                        raw_results_folder / folder / f"{prefix}exp{file}", header=[0, 1], index_col=0, parse_dates=True
                    )
                except Exception as e:
                    raise ValueError(f"{e} - {folder} - {m.group(1)}")

                # Bin Time by year into Carbon Budget Periods
                cb_periods = pd.cut(
                    df.index.year,
                    bins=[0, 2027, 2032, 2037, 2042, 9999],
                    labels=[
                        "Spin-up",  # pre 2028
                        "CB5: 2028 Q1 - 2032 Q4",
                        "CB6: 2033 Q1 - 2037 Q4",
                        "CB7: 2038 Q1 - 2042 Q4",
                        "CB8+",  # post 2042
                    ],
                )

                # Update Index to include Scenario name, Seed number, & CB Period
                df.index = pd.MultiIndex.from_arrays(
                    [[READABLE_SCENARIOS[folder]] * len(df), [int(m.group(1))] * len(df), cb_periods, df.index],
                    names=["Scenario", "Seed", "Carbon Budget Period", "Time"],
                )

                # Update Columns with readable industries and variable names
                df.columns = pd.MultiIndex.from_arrays(
                    [
                        [
                            READABLE_INDUSTRIES[col] if col in READABLE_INDUSTRIES else col
                            for col in df.columns.get_level_values("var_level")
                        ],
                        [
                            READABLE_VARIABLES[col] if col in READABLE_VARIABLES else col
                            for col in df.columns.get_level_values("var_name")
                        ],
                    ],
                    names=["var_level", "var_name"],
                )

                # Check for missing derivative variables
                if ("Global", "Wage Ratio") not in df.columns:
                    # Calculate Wage ratio
                    df.loc[:, ("Global", "Wage Ratio")] = df[("Global", "Wages")] / (
                        df[("Global", "Wages")] + df[("Global", "Profits")]
                    )
                if ("Global", "Profit Ratio") not in df.columns:
                    # Calculate Profit ratio
                    df.loc[:, ("Global", "Profit Ratio")] = df[("Global", "Profits")] / (
                        df[("Global", "Wages")] + df[("Global", "Profits")]
                    )
                if ("Global", "Real GDP") not in df.columns:
                    # Calculate real GDP
                    df.loc[:, ("Global", "Real GDP")] = df[("Global", "GDP")] / df[("Global", "CPI")]
                if ("Global", "Debt to GDP") not in df.columns:
                    # Calculate debt:GDP
                    df.loc[:, ("Global", "Debt to GDP")] = df[("Global", "Government Debt")] / df[("Global", "GDP")]

                # Add processed df to list of all dataframes
                dfs.append(df.apply(pd.to_numeric, errors="coerce").astype(float))

    # Combine all dataframes read from files, using only common columns
    all_exps = pd.concat(dfs, join="inner")

    # Sort df & correct typing
    all_exps.sort_index(inplace=True)

    return all_exps


def run_matching(all_exps: pd.DataFrame, col_mapping: dict, preprocessed_df: pd.DataFrame | None = None):
    """
    Matches Scenario data to Baseline data by seed number for each sceanrio.

    Calculates relative values of all relevant columns using either:
        - rate difference (scenario/baseline - 1)*100
        - absolute difference (scenario-baseline)

        Args:
            all_exps (pd.DataFrame): dataframe with MultiIndex (Scenario, Seed, Carbon Budget Period, Time)
            col_mapping (dict):Dictionary of variable names to function for calculating scenario relative to baseline

        Returns:
            (pd.DataFrame): combined df with MultiIndex (Scenario, Seed, Carbon Budget Period, Time) with all Scenarios (excluding Scenario==Baseline) relative to Baseline
    """

    # Extract scenario names from df
    scenarios = set(all_exps.index.unique(level="Scenario"))

    if "Baseline" not in scenarios:
        raise ValueError(
            "No Basline Scenario found. In order to calculate relative change, please ensure there are results for Baseline scenario."
        )

    # Initialise empty list of relative dfs
    dfs = []

    if preprocessed_df is not None:
        dfs.append(preprocessed_df)
        preprocessed_scenarios = list(preprocessed_df.index.unique(level='Scenario'))
    else: 
        preprocessed_scenarios = []

    scenarios_to_process = list(scenarios - {"Baseline"} - set(preprocessed_scenarios))

    # Filter columns to those of interest
    cols = [col_tuple for col_tuple in all_exps.columns if col_tuple[1] in col_mapping]
    mi_cols = pd.MultiIndex.from_tuples(cols, names=["var_level", "var_name"])

    # Split columns by realtive function
    rate_cols = [c for c in cols if col_mapping[c[1]] == "% change"]
    abs_cols = [c for c in cols if col_mapping[c[1]] == "difference"]


    # For each run match baseline to scenario dfs
    for run in all_exps.index.unique(level="Seed"):

        # Extract data for baseline seed run
        try:
            baseline_df = all_exps.xs(("Baseline", run), level=("Scenario", "Seed"))[cols].copy()
        except Exception as e:
            print(f"Could not extract Baseline run {run}, Error message: {e}")
            continue

        for scenario in scenarios_to_process:

            # Extract data for scenario seed run
            try:
                scenario_df = all_exps.xs((scenario, run), level=("Scenario", "Seed"))[cols].copy()
            except Exception as e:
                print(f"Could not extract {scenario} run {run},Error message: {e}")
                continue

            # Baseline & scenario must have matching indices - Time 2014-2050
            if not baseline_df.index.equals(scenario_df.index):
                raise ValueError(f"Mismatching Indices for scenario {scenario} - run {run}")

            # Initialise empty dataframe with index = Time & cols = [var_level, var_name]
            result_df = pd.DataFrame(index=baseline_df.index, columns=mi_cols)

            # Calculate scenario relative to baseline with rate or absolute calculation for relevant cols
            result_df[rate_cols] = (
                scenario_df[rate_cols] / baseline_df[rate_cols].mask(baseline_df[rate_cols] == 0.0) - 1
            ) * 100

            result_df[abs_cols] = scenario_df[abs_cols] - baseline_df[abs_cols]

            # Reindex with scenario name & seed run
            result_df.index = pd.MultiIndex.from_tuples(
                [(scenario, run, cb, time) for cb, time in result_df.index],
                names=["Scenario", "Seed", "Carbon Budget Period", "Time"],
            )

            # Add relative df for scenario, run to full list
            dfs.append(result_df)

    # Combine list of dfs for all scenarios & seeds
    return pd.concat(dfs)


def process_results(
    results_folder: str,
    col_mapping: dict = None,
    save_processed_csvs: bool = True,
):
    """
    Read all experiments into absolute dataframe, then calculate relative dataframe using seed matching to Baseline. Optionally save outputs to csv

        Args:
            results_path (Path): folder path, must contain raw_results with scenario folders
            col_mapping (dict): maps variable names to function name for relative to baseline calculation
            save_processed_csvs (bool): whether to save outputs to csvs in results_path/processed_results

        Returns:
            abs_df (pd.DataFrame): df of all runs for all scenarios
            rel_df (pd.DataFrame): df of all runs for all scenarios (exc. Baseline) relative to Baseline

    """
    
    results_path = Path(results_folder).resolve()

    abs_csv = results_path / "processed_results" / "raw_all_exps.csv"
    rel_csv = results_path / "processed_results" / "relative_scenario_exps.csv"

    if abs_csv.exists() and rel_csv.exists():
        abs_size = os.path.getsize(abs_csv)
        rel_size = os.path.getsize(rel_csv)

        print(f'Existing processed data found, loading data ...')
        start_time = dt.datetime.now()

        abs_df = (
            pd.read_csv(
                abs_csv,
                header=[0, 1],
                index_col=[0, 1, 2, 3],
                parse_dates=[3],
            )
            .apply(pd.to_numeric, errors="coerce")
            .astype(float)
        )
        end_time = dt.datetime.now()

        print(f'Absolute dataframe (size {abs_size}) loaded in {end_time-start_time}')

        start_time = dt.datetime.now()
        rel_df = (
            pd.read_csv(
                rel_csv,
                header=[0, 1],
                index_col=[0, 1, 2, 3],
                parse_dates=[3],
            )
            .apply(pd.to_numeric, errors="coerce")
            .astype(float)
        )
        end_time = dt.datetime.now()
        print(f'Relative dataframe (size {rel_size}) loaded in {end_time-start_time}')

    else:
        abs_df = None
        rel_df = None
        print('No preprocessed data found, creating data ...')

    # Read all results
    start_time = dt.datetime.now()
    absolute_exps = read_all_experiments(results_path / "raw_results", preprocessed_df=abs_df)
    end_time = dt.datetime.now()
    print(f'Absolute dataframe created in {end_time-start_time}')

    # Calculate scenario results relative to baseline
    if col_mapping is None:
        col_mapping = {k: v[0] for k, v in VAR_INFO.items()}

    start_time = dt.datetime.now()
    relative_exps = run_matching(absolute_exps, col_mapping, preprocessed_df=rel_df)
    end_time = dt.datetime.now()
    print(f'Relative dataframe created in {end_time-start_time}')

    if save_processed_csvs:
        processed_results_path = results_path / "processed_results"
        os.makedirs(processed_results_path, exist_ok=True)

        # Save processed results
        start_time = dt.datetime.now()
        absolute_exps.to_csv(abs_csv)
        end_time = dt.datetime.now()

        abs_size = os.path.getsize(abs_csv)
        print(f'Absolute dataframe (size {abs_size}) written to file in {end_time-start_time}')

        start_time = dt.datetime.now()
        relative_exps.to_csv(rel_csv)
        end_time = dt.datetime.now()

        rel_size = os.path.getsize(rel_csv)
        print(f'Relative dataframe (size {rel_size}) written to file in {end_time-start_time}')

    return (absolute_exps, relative_exps)
