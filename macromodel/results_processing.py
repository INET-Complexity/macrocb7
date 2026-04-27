"""
Reads combined_data.csvs for all experiments, with format:
    Index: Date = datetime64
    Column level 0: var_level = 'Global' | <industry_code>
    Column level 1: var_name

Matches scenarios to baseline experiment by seed number to calculate relative change

Processes Global level data & sector level data seperately
"""

import datetime as dt
import inspect
import os
import re
import sys
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

rate_difference = lambda shock, baseline: (shock / baseline.replace(0.0, np.nan) - 1) * 100
absolute_difference = lambda shock, baseline: shock - baseline

cb_names = lambda date: (
    "Spin-up"
    if (date.year < 2028)
    else (
        "CB5: 2028 Q1 - 2032 Q4"
        if (date.year >= 2028) & (date.year < 2033)
        else (
            "CB6: 2033 Q1 - 2037 Q4"
            if (date.year >= 2033) & (date.year < 2038)
            else "CB7: 2038 Q1 - 2042 Q4" if (date.year >= 2038) & (date.year < 2043) else "CB8+"
        )
    )
)


COL_RELATIVE_FUNCTION_MAPPING = {
    "GDP": rate_difference,
    # 'Employment Rate',
    "Unemployment Rate": absolute_difference,
    # 'Inequality (Gini)',
    "Imports": rate_difference,
    "Exports": rate_difference,
    # 'PPI',
    "CPI": rate_difference,
    # 'CFPI',
    "Sales": rate_difference,
    "Production": rate_difference,
    # 'Taxes Paid on Production',
    # 'Used Input Costs',
    # 'Bought Input Costs',
    # 'Operating Surplus',
    'Wages':rate_difference,
    # 'Inventory Changes',
    "Profits": rate_difference,
    "Capital Bought": rate_difference,
    "Household Consumption": rate_difference,
    # 'Government Consumption',
    # 'Taxes on Products',
    "Gross Output": rate_difference,
    # "Consumption Expansion Loan Debt": rate_difference,
    # 'Mortgage Debt',
    # 'Central Bank Policy Rate',
    "Government Debt": rate_difference,
    "Government Revenue": rate_difference,
    "Government Deficit": rate_difference,
    "Household Income": rate_difference,
    "Household Investment": rate_difference,
    # 'HH Consumption',
    "Household Debt Total": rate_difference,
    "Household Wealth Total": rate_difference,
    # 'HH Wealth: Property',
    "Household Real Assets": rate_difference,
    "Household Savings": rate_difference,
    "real_amount_bought_as_capital_goods": rate_difference,
    "demand": rate_difference,
    "production": rate_difference,
    "nominal_amount_sold_in_lcu": rate_difference,
    "prices": rate_difference,
    "inflation": rate_difference,
    "ind_hh_cons": rate_difference,
    "C27_to_D_sales_LCU": rate_difference,
    "Wage Ratio":absolute_difference,
    "Profit Ratio":absolute_difference,
}


def read_all_experiments(results_folder: Path):
    """
    Read all csv files in nested results folder.

    Args:
        results_folder: str - path to results, must contain scenario folders with run csvs

    Result:
        scenarios: dict[scenario_name: dict[run_number: dataframe]]

    """
    # Find all scenario folders in results folder
    scenario_folders = os.listdir(results_folder)

    # Initialise dictionary of dictionaries
    scenarios = {k: {} for k in scenario_folders}

    for folder in scenario_folders:
        # file naming pattern
        prefix = "Baseline" if folder == "Baseline" else "CB7"
        pattern = rf"{prefix}_exp(\d+)_combined_data.csv"

        # for all files in scenario folder
        files = os.listdir(results_folder / folder)
        for file in files:
            m = re.match(pattern, file)
            if m:
                # extract run number from file and read dataframe
                df = pd.read_csv(
                    results_folder / folder / file, header=[0, 1], index_col=0, parse_dates=True
                )
                df[('Global','Wage Ratio')] = df[('Global','Wages')]/(df[('Global','Wages')]+df[('Global','Profits')])
                df[('Global','Profit Ratio')] = df[('Global','Profits')]/(df[('Global','Wages')]+df[('Global','Profits')])
                scenarios[folder][m.group(1)] = df

    return scenarios


def absolute_runs_by_sceanrio(scenarios: dict[str, dict[int, pd.DataFrame]]):
    """
    For each scenario combines dataframes with new index level = 'Seed'.

    Args:
        scenarios: dict[str, dict[int, pd.DataFrame]] - {scenario_name: {run_number: df}}

    Returns:
        {scenario_name: combined_dfs}
    """
    return {
        scenario: (
            # combine all run dataframes with extra index level = 'Seed'
            pd.concat([*runs.values()], keys=[int(run) for run in runs.keys()], names=["Seed", "Time"]).loc[
                :, pd.IndexSlice[:, list(COL_RELATIVE_FUNCTION_MAPPING.keys())]
            ]  # filter relevant columns by var_name
        )
        for scenario, runs in scenarios.items()
    }


def relative_runs(
    shocks: dict[int, pd.DataFrame], baselines: dict[int, pd.DataFrame], shock_name: str, col_mapping: dict
) -> pd.DataFrame | None:
    """
    For each run match shock df to corresponding baseline df by run_number.
    Filter common runs and columns.
    Indices must match exactly.
    For each variable calculate shock relative to baseline by either % change or absolute difference.

    Combine relative dataframes (all common runs) with new index level = 'Seed'

    Args:
        shocks: dictionary of run_numbers and run dataframes for shock scenario
        baselines: dictionary of run_numbers and run dataframes for baseline scenario
        shock_name: str - shock scenario name for warning messages
        col_mapping: dictionary of var_names to function for calculating shock[variable] relative to baseline[variable]

    Returns:
        combined dataframe of shock realtive to baseline data
    """

    # Find common seed numbers in baseline and shock dicts
    baseline_runs = set(baselines)
    shock_runs = set(shocks)
    for k in sorted(baseline_runs - shock_runs):
        print(
            f"Warning: {shock_name} relative_runs: drop baseline seed exp{k} (no matching shock file)",
            file=sys.stderr,
        )
    for k in sorted(shock_runs - baseline_runs):
        print(
            f"Warning: {shock_name} relative_runs: drop shock seed exp{k} (no matching baseline file)",
            file=sys.stderr,
        )
    ordered_common_runs = sorted(baseline_runs & shock_runs)
    if not ordered_common_runs:
        raise ValueError(f"No common runs between Baseline & {shock_name}")

    relative_shocks = {}

    # For each run number calculate df of shock relative to baseline
    for run in ordered_common_runs:
        # extract dfs for run number
        baseline = baselines[run].apply(pd.to_numeric, errors="coerce").astype(float)
        shock = shocks[run].apply(pd.to_numeric, errors="coerce").astype(float)

        # Must have matching indices - Time 2014-2050
        if not baseline.index.equals(shock.index):
            raise ValueError("Mismatching Indices")

        columns_to_plot = set(col_mapping.keys())
        baseline_cols = set(baseline.columns.get_level_values(level=1))
        shock_cols = set(shock.columns.get_level_values(level=1))

        # Check if baseline and shock dfs contain all variables to plot
        for col in sorted(columns_to_plot - baseline_cols):
            print(
                f"Warning: {shock_name} relative_runs, seed={run}: Column {col} not found in baseline dataframe.",
                file=sys.stderr,
            )
        for col in sorted(columns_to_plot - shock_cols):
            print(
                f"Warning: {shock_name} relative_runs, seed={run}: Column {col} not found in {shock_name} dataframe.",
                file=sys.stderr,
            )

        # convert variable names to (var_level, var_name) tuples for df indexing
        columns_to_plot = [col_tuple for col_tuple in baseline.columns if col_tuple[1] in columns_to_plot]

        # create output df with matching indices
        result_df = pd.DataFrame(index=baseline.index, columns=pd.MultiIndex.from_tuples(columns_to_plot))

        # Calculate shock relative to baseline with specific function for each column var_name
        for c in columns_to_plot:
            result_df[c] = col_mapping[c[1]](shock[c], baseline[c])

        # Save result_df for run number to dict
        relative_shocks[run] = result_df.copy()

    # combine all run relative_shock dataframes with extra index level = 'Seed'
    return pd.concat(
        [*relative_shocks.values()], keys=[int(run) for run in relative_shocks.keys()], names=["Seed", "Time"]
    )


def relative_runs_by_scenario(scenarios):

    if "Baseline" not in scenarios:
        raise ValueError(
            "No Basline Scenario found. In order to calculate relative change, please ensure there are results for Baseline scenario."
        )

    return {
        scenario: relative_runs(runs, scenarios["Baseline"], scenario, COL_RELATIVE_FUNCTION_MAPPING)
        for scenario, runs in scenarios.items()
        if scenario != "Baseline"
    }


def agg_by_cb_periods(df):

    df = df.reset_index()

    df[("Carbon Budget Period", "")] = df[("Time", "")].map(cb_names)  # add new time column

    df.drop(("Time", ""), axis=1, inplace=True)

    df = df.loc[(df[("Carbon Budget Period", "")] != "Spin-up") & (df[("Carbon Budget Period", "")] != "CB8+")]

    df = df.groupby([("Seed", ""), ("Carbon Budget Period", "")]).mean()  # for each run calculate average over each CB

    df.index.names = ["Seed", "Carbon Budget Period"]

    return df
