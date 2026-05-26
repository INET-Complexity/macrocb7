"""
Reads combined_data.csvs for all scenarios and seeds, creating a full df, with format:
    Index level 0: Scenario - readable scenario name
    Index level 1: Seed - integer seed number
    Index level 2: Carbon Budget Period = Spin-up | CB5 ... | CB6 ... | CB7 ... | CB8+
    Index: Date = datetime64
    Column level 0: var_level = 'Global' | <industry_code>
    Column level 1: var_name - readable variable name

Calculates relative dataframe of all scenarios relative to baseline by matching seed numbers and using relative formuls:
    % change: (scenario/baseline - 1)*100
    difference: scenario-baseline

Plots:
    Line plots: for all global variables for all scenarios (colour=agent, linestyle=mechanism)
    Energy Price line plots: for all scenarios (colour=energy, linestyle=mechanism)
    Industry bars: for all industry variables for all scenarios (colour=agent, outline=subsidy, hash=mechanism)
    Comparison bar plots: for all global variables & scenario comparion lists (colour=agent, outline=subsidy, hash=mechanism)

"""

import datetime as dt
import os
import re
import warnings
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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

################ Variable Meta Data and processing ################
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

def var_scale_label(relative, variable):
    rel_eq, unit, scale = VAR_INFO.get(variable, ("", "", ""))

    if relative & (rel_eq=='% change'):
        ylabel = f"{rel_eq} from Baseline"
        return 1, ylabel
    else:
        ylabel = f"{rel_eq} from Baseline ({unit}{scale})" if relative else f"({unit}{scale})"
        scale_factor = 1e-9 if scale=='B' else 1e-6 if scale=='M' else 1
        return scale_factor, ylabel

################ Scenario Comparison Lists ################
full_scenarios = [  # Compare subsidisation of full shock experiments
    "All - Unsubsidised",
    "All - Firms Subsidised",
    "All - Households Subsidised",
    "All - Firms & Households Subsidised",
]
individual_sub = [  # Compare individual mechanisms to full shock (all CAPEX subsidised)
    "All - Firms & Households Subsidised",
    "Firms CAPEX - Subsidised",
    "Firms Energy",
    "Households CAPEX - Subsidised",
    "Households Energy",
]
individual_unsub = [  # Compare individual mechanisms to full shock (all CAPEX unsubsidised)
    "All - Unsubsidised",
    "Firms CAPEX - Unsubsidised",
    "Firms Energy",
    "Households CAPEX - Unsubsidised",
    "Households Energy",
]
pair_sub = [  # Compare pairs of mechanisms to full shock (all CAPEX subsidised)
    "All - Firms & Households Subsidised",
    "Firms & Households CAPEX - Subsidised",
    "Firms & Households Energy",
    "Firms Energy & CAPEX - Subsidised",
    "Households Energy & CAPEX - Subsidised",
]
pair_unsub = [  # Compare pairs of mechanisms to full shock (all CAPEX unsubsidised)
    "All - Unsubsidised",
    "Firms & Households CAPEX - Unsubsidised",
    "Firms & Households Energy",
    "Firms Energy & CAPEX - Unsubsidised",
    "Households Energy & CAPEX - Unsubsidised",
]
energy = [  # Compare individual and combined energy shocks
    "Firms Energy",
    "Households Energy",
    "Firms & Households Energy",
]
CAPEX = [  # Compare individual and combined CAPEX shocks with different subsidies
    "Firms & Households CAPEX - Unsubsidised",
    "Firms & Households CAPEX - Subsidised",
    "Firms CAPEX - Unsubsidised",
    "Firms CAPEX - Subsidised",
    "Households CAPEX - Subsidised",
    "Households CAPEX - Unsubsidised",
]

scenario_comparisons = {
    "CB7 scenarios by subsidy": full_scenarios,
    "Individual mechanisms (fully subsidised)": individual_sub,
    "Individual mechanisms (no subsidies)": individual_unsub,
    "Pairwise comparison of mechanisms (fully subsidised)": pair_sub,
    "Pairwise comparison of mechanisms (no subsidies)": pair_unsub,
    "Comparison of OPEX mechanims": energy,
    "Comparison of CAPEX mechanisms": CAPEX,
}

################ Chart Style by attributes ################
agent_fill_colour = {  #
    "Firms & Households": "#ffac00",
    "Households": "#d59399",
    "Firms": "#b8a0ff",
    "No-one": "darkgrey",
}
sub_reciever_edge_colour = {
    "Firms & Households": "#A0522D",
    "Households": "#C20078",
    "Firms": "#7142ff",
    "No-one": "darkgrey",
}
mechanism_texture = {"CAPEX": "//", "Energy": "\\\\", "Energy & CAPEX": "xx", "No": ""}
mechanism_linestyle = {"CAPEX": "--", "Energy": ":", "Energy & CAPEX": "-", "No": "-"}
subsidy_linewidth = {"Subsidised": 3, "Unsubsidised": 0.2}

line_style_info = lambda d: {
    "color": sub_reciever_edge_colour[d["agent"]] if d["subsisdy"] else agent_fill_colour[d["agent"]], 
    "linestyle": mechanism_linestyle[d["mechanism"]]
}

bar_style_info = lambda d: {
    "facecolor": agent_fill_colour[d["agent"]],
    "hatch": mechanism_texture[d["mechanism"]],
    "edgecolor": sub_reciever_edge_colour[d["subsidy_reciever"]],
    "linewidth": subsidy_linewidth[d["subsidy"]],
}


# Extract style attributes keys from scenario name
def parse_scenario(name: str):
    """
    Splits scenario name into useful information for plot style.
        Args:
            name (str): scenario name
        Returns:
            agent (str): who shock(s) is applied to: Firms | Households | Firms & Households | No-one
            mechanism (str): type of shock(s) applied: CAPEX | Energy | Energy & CAPEX | No
            subsidised (str): if CAPEX is subsidised: Unsubsidised | Subsidised
            sub_reciever (str): who recieves subsidy: Firms | Households | Firms & Households | No-one
    """
    if name == "Baseline":
        return {"agent": "No-one", "mechanism": "No", "subsidy": "Unsubsidised", "subsidy_reciever": "No-one"}
    # Split off subsidy status — only present if ' - ' exists
    if " - " in name:
        left, subsidy_str = name.rsplit(" - ", 1)
        m = re.match(r"^(.*?)\s*(Unsubsidised|Subsidised)", subsidy_str)
        if m:
            sub_reciever, subsidised = m.group(1), m.group(2)
    else:
        left = name
        sub_reciever = "No-one"
        subsidised = "Unsubsidised"  # Energy-only scenarios carry no subsidy

    if left == "All":
        agent, mechanism = "Firms & Households", "Energy & CAPEX"
        if (sub_reciever == "") & (subsidised == "Subsidised"):
            sub_reciever = "Firms & Households"
        elif (sub_reciever == "") & (subsidised == "Unsubsidised"):
            sub_reciever = "No-one"

    else:
        # Match compound type first, then single types — order matters
        m = re.match(r"^(.*?)\s+(Energy & CAPEX|CAPEX|Energy)$", left)
        agent, mechanism = m.group(1), m.group(2)
        if (sub_reciever == "") & (subsidised == "Subsidised"):
            sub_reciever = agent
        elif (sub_reciever == "") & (subsidised == "Unsubsidised"):
            sub_reciever = "No-one"

    return {"agent": agent, "mechanism": mechanism, "subsidy": subsidised, "subsidy_reciever": sub_reciever}


################ Data Processing ################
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
    results_path: Path,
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


################ Plotting ################

################ Individual ################
def plot_line(
    results_path: Path,
    scenarios_data: pd.DataFrame,
    scenario_name: str,
    var_name: str,
    relative: bool = False,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    """
    Produce & Save Line chart of single scenario (absolute/relative to baseline)
        with confidence intervals & descriptive labels & title.

        Args:
            results_path: Path - Path for relevant plot folder
            scenarios_data: dataframe with multiindex (Scenario, Seed, Time) & cols (var_level, var_name)
            scenario_name: str - name for labels/title
            var_name: str - filter data & set labels/title
            relative: bool - whether the data being passed is relative to baseline or absolute
            central_line: str - name of estimator function to use for plotting central line
            confidence_intervals: list of integers used as quantiles for confidence intervals
    """
    
    # Get style info from scenario name
    style_info = line_style_info(parse_scenario(scenario_name))

    # Variable info - scale factor and y axis label
    scale, ylabel = var_scale_label(relative, var_name)

    # Use time not cb period index
    scenarios_data = scenarios_data.droplevel("Carbon Budget Period", axis=0)

    # filter data to relevant scenario, variable & rename (var_level, var_name) = 'variable'
    scenario_data = scenarios_data.xs(scenario_name, level="Scenario")
    scenario_data = scenario_data.loc[:, [("Global", var_name)]]*scale
    scenario_data.columns = pd.Index(["value"])
    scenario_data = scenario_data.reset_index()

    # Reindex & drop differentiating 'Seed' for seaborn estimator func
    seaborn_data = scenario_data.copy().drop("Seed", axis=1)

    if confidence_intervals == None:
        confidence_intervals = [25, 75]

    # define seaborn errorbars method
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    manual_ci = None
    # define optional second set of error bars
    if len(confidence_intervals) == 4:
        # get remaining CI limits
        manual_ci = sorted(confidence_intervals)[1:-1]  # inner two quantiles
        # calculate upper and lower quantiles for manual CIs from raw data
        ci_data = (
            scenario_data.copy()
            .groupby("Time")["value"]
            .agg([(f"q{i}", lambda x, _i=i: x.quantile(_i / 100)) for i in manual_ci])
        )

    fig, ax = plt.subplots(figsize=(12, 5))

    # plot seaborn line with automated estimator & CIs
    g = sns.lineplot(
        data=seaborn_data, x="Time", y="value", errorbar=seaborn_ci, estimator=central_line, ax=ax, **style_info
    )

    # Add optional second set of error_bars
    if manual_ci:
        ax.fill_between(
            ci_data.index,
            ci_data[f"q{manual_ci[0]}"],
            ci_data[f"q{manual_ci[1]}"],
            color=style_info["color"],
            alpha=0.2,
            linewidth=0,
            label=f"{abs(manual_ci[0]-manual_ci[1])}% CI",
            zorder=3,
        )

    if scenario_name != "Baseline":
        # Add Shock start line
        ax.axvline(x=dt.datetime(2025, 1, 1), linestyle="--", color="grey")
        ax.text(
            dt.datetime(2025, 1, 1),
            0.97,
            " CCC shock start",
            color="grey",
            rotation=0,
            va="top",
            ha="left",
            transform=ax.get_xaxis_transform(),
        )

    title = f"{var_name} from Baseline\n{scenario_name}" if relative else f"{var_name}\n{scenario_name}"

    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)), xlabel="Date", ylabel=ylabel, title=title)

    fig.savefig(results_path / f"{var_name}.png")
    plt.close()


def plot_price_lines(
    results_path: Path,
    scenarios_data: pd.DataFrame,
    scenario_name: str,
    relative: bool = False,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    """
    Produce & Save Line chart of single scenario (absolute/relative to baseline)
        with confidence intervals & descriptive labels & title.

    Args:
        results_path: Path - Path for relevant plot folder
        scenarios_data: dataframe with multiindex (Scenario, Seed, Time) & cols (var_level, var_name)
        scenario_name: str - name for labels/title
        relative: bool - whether the data being passed is relative to baseline or absolute
        central_line: str - name of estimator function to use for plotting central line
        confidence_intervals: list of integers used as quantiles for confidence intervals
    """
    # Get style info from scenario name
    style_info = line_style_info(parse_scenario(scenario_name))

    # Variable info - scale factor and y axis label
    scale, ylabel = var_scale_label(relative, "Average Industry Price")

    # Set energy industries order and colours
    energy_industries = ["Coal & Gas", "Petroleum", "Electricity"]
    energy_colours = sns.color_palette(
        ["black", "blue", "green"]  # B05: Coal & Gas  # C19: Petroleum  # D: Electricity
    )

    # Use time not cb period index
    scenarios_data = scenarios_data.droplevel("Carbon Budget Period", axis=0)

    # filter data by scenario & energy prices
    scenario_data = scenarios_data.xs(scenario_name, level="Scenario")
    scenario_data = scenario_data.loc[:, pd.IndexSlice[energy_industries, "Average Industry Price"]]*scale

    # Reformat data wide to long with industry name col
    scenario_data = (
        scenario_data.melt(
            var_name="Industry",
            ignore_index=False,
            col_level=0,
            # Reindex & drop differentiating 'Seed' for seaborn estimator func
        )
        .reset_index()
        .drop("Seed", axis=1)
    )

    if confidence_intervals == None:
        confidence_intervals = [25, 75]

    # define seaborn errorbars method
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    manual_ci = None
    # define optional second set of error bars
    if len(confidence_intervals) == 4:
        # get remaining CI limits
        manual_ci = sorted(confidence_intervals)[1:-1]  # inner two quantiles
        # calculate upper and lower quantiles for manual CIs from raw data
        ci_data = scenario_data.groupby("Time", "Industry")["value"].agg(
            [(f"q{i}", lambda x, _i=i: x.quantile(_i / 100)) for i in manual_ci]
        )

    fig, ax = plt.subplots(figsize=(12, 5))

    # plot seaborn line with automated estimator & CIs
    g = sns.lineplot(
        data=scenario_data,
        x="Time",
        y="value",
        hue="Industry",
        palette=energy_colours,
        linestyle=style_info["linestyle"],
        hue_order=energy_industries,
        errorbar=seaborn_ci,
        estimator=central_line,
        ax=ax,
    )

    # Add optional second set of error_bars
    if manual_ci:
        for i, industry in enumerate(energy_industries):
            ax.fill_between(
                ci_data.index,
                ci_data.loc[ci_data["Industry"] == industry, f"q{manual_ci[0]}"],
                ci_data[ci_data["Industry"] == industry, f"q{manual_ci[1]}"],
                color=energy_colours[i],
                alpha=0.2,
                linewidth=0,
                zorder=3,
            )

    if scenario_name != "Baseline":
        # Add Shock start line
        ax.axvline(x=dt.datetime(2025, 1, 1), linestyle="--", color="grey")
        ax.text(
            dt.datetime(2025, 1, 1),
            0.97,
            " CCC shock start",
            color="grey",
            rotation=0,
            va="top",
            ha="left",
            transform=ax.get_xaxis_transform(),
        )

    ylabel = ylabel.replace("Industry Price", "Energy Prices")

    title = f"Average Energy Prices relative to Baseline\n{scenario_name}" if relative else f"Average Energy Prices\n{scenario_name}"

    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)), xlabel="Date", ylabel=ylabel, title=title)

    fig.savefig(results_path / "Energy_prices.png")
    plt.close()

################ Comparison ################
def plot_comparison_lines(
    results_path: Path,
    scenarios_data: pd.DataFrame,
    comparison_scenarios: str,
    title: str, 
    var_name: str,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    """
    Produce & Save Line chart of single scenario (absolute/relative to baseline)
        with confidence intervals & descriptive labels & title.

        Args:
            results_path: Path - Path for relevant plot folder
            scenarios_data: dataframe with multiindex (Scenario, Seed, Time) & cols (var_level, var_name)
            scenario_names: str - name for labels/title
            var_name: str - filter data & set labels/title
            central_line: str - name of estimator function to use for plotting central line
            confidence_intervals: list of integers used as quantiles for confidence intervals
    """
    
    # Get style info from scenario names
    scenarios_style_info = {s: line_style_info(parse_scenario(s)) for s in comparison_scenarios}
    ordered_colours = [scenarios_style_info[scenario]["color"] for scenario in comparison_scenarios]
    ordered_style = [scenarios_style_info[scenario]["linestyle"] for scenario in comparison_scenarios]

    # Variable info - scale factor and y axis label
    scale, ylabel = var_scale_label(True, var_name)

    # Use time not cb period index
    scenarios_data = scenarios_data.droplevel("Carbon Budget Period", axis=0)

    # filter data to relevant scenario, variable & rename (var_level, var_name) = 'variable'
    scenarios_data = scenarios_data[scenarios_data.index.get_level_values("Scenario").isin(comparison_scenarios)]
    scenarios_data = scenarios_data.loc[:, [("Global", var_name)]]*scale
    scenarios_data.columns = pd.Index(["value"])
    scenarios_data = scenarios_data.reset_index()

    # Reindex & drop differentiating 'Seed' for seaborn estimator func
    seaborn_data = scenarios_data.copy().drop("Seed", axis=1)

    if confidence_intervals == None:
        confidence_intervals = [25, 75]

    # define seaborn errorbars method
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    manual_ci = None
    # define optional second set of error bars
    if len(confidence_intervals) == 4:
        # get remaining CI limits
        manual_ci = sorted(confidence_intervals)[1:-1]  # inner two quantiles
        # calculate upper and lower quantiles for manual CIs from raw data
        ci_data = (
            scenarios_data.copy()
            .groupby(["Scenario", "Time"])["value"]
            .agg([(f"q{i}", lambda x, _i=i: x.quantile(_i / 100)) for i in manual_ci])
        )

    fig, ax = plt.subplots(figsize=(12, 5))

    # plot seaborn line with automated estimator & CIs
    g = sns.lineplot(
        data=seaborn_data, 
        x="Time", 
        y="value", 
        hue="Scenario", 
        palette=sns.color_palette(ordered_colours),
        hue_order=comparison_scenarios,
        style="Scenario", 
        markers=ordered_style,
        style_order=comparison_scenarios,
        errorbar=seaborn_ci, 
        estimator=central_line, 
        ax=ax
    )
    
    # legend_handles = [
    #     mlines.Line2D(**scenarios_style_info[scenario], label=scenario) for scenario in comparison_scenarios
    # ]
    # ax.legend(handles=legend_handles, handlelength=2, handleheight=2)

    # Add optional second set of error_bars
    if manual_ci:
        for scenario in comparison_scenarios:
            sceanrio_cis = ci_data.xs(scenario, level="Scenario")
            ax.fill_between(
                sceanrio_cis.index,
                sceanrio_cis[f"q{manual_ci[0]}"],
                sceanrio_cis[f"q{manual_ci[1]}"],
                color=scenarios_style_info[scenario]["color"],
                alpha=0.2,
                linewidth=0,
                label=f"{abs(manual_ci[0]-manual_ci[1])}% CI",
                zorder=3,
            )

    # Add Shock start line
    ax.axvline(x=dt.datetime(2025, 1, 1), linestyle="--", color="grey")
    ax.text(
        dt.datetime(2025, 1, 1),
        0.97,
        " CCC shock start",
        color="grey",
        rotation=0,
        va="top",
        ha="left",
        transform=ax.get_xaxis_transform(),
    )

    title = f"{var_name} from Baseline\n{title}"

    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)), xlabel="Date", ylabel=ylabel, title=title)

    fig.savefig(results_path / f"{var_name}.png")
    plt.close()


def plot_comparison_price_lines(
    results_path: Path,
    scenarios_data: pd.DataFrame,
    comparison_scenarios: list,
    title: str,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    """
    Produce & Save Line chart of single scenario (absolute/relative to baseline)
        with confidence intervals & descriptive labels & title.

    Args:
        results_path: Path - Path for relevant plot folder
        scenarios_data: dataframe with multiindex (Scenario, Seed, Time) & cols (var_level, var_name)
        scenario_name: str - name for labels/title
        relative: bool - whether the data being passed is relative to baseline or absolute
        central_line: str - name of estimator function to use for plotting central line
        confidence_intervals: list of integers used as quantiles for confidence intervals
    """
    
    # Get style info from scenario names
    scenarios_style_info = {s: line_style_info(parse_scenario(s)) for s in comparison_scenarios}
    linestyles_mapping = {"--":[5,5], ":":[1,2]}

    # Variable info - scale factor and y axis label
    scale, ylabel = var_scale_label(True, "Average Industry Price")

    # Set energy industries order and colours
    energy_industries = {
        "Coal & Gas":"black",
        "Petroleum":"blue",
        "Electricity":"green"}

    # Use time not cb period index
    scenarios_data = scenarios_data.droplevel("Carbon Budget Period", axis=0)

    # filter data by scenario & energy prices
    scenarios_data = scenarios_data[scenarios_data.index.get_level_values("Scenario").isin(comparison_scenarios)]
    scenarios_data = scenarios_data.loc[:, pd.IndexSlice[energy_industries, "Average Industry Price"]]*scale

    # Reformat data wide to long with industry name col
    scenarios_data = (
        scenarios_data.melt(
            var_name="Industry",
            ignore_index=False,
            col_level=0,
            # Reindex & drop differentiating 'Seed' for seaborn estimator func
        )
        .reset_index()
        .groupby(["Scenario", "Industry", "Time"])["value"].median()
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    # plot lines with scenario colour/style and background energy colours
    for scenario in comparison_scenarios:
        for industry in energy_industries.keys():
            data = scenarios_data.xs((scenario, industry), level=["Scenario", "Industry"])
            xs = data.index
            ys = data["value"]
            style = scenarios_style_info[scenario]
            ax.plot(xs, ys,
                    color=style["color"],
                    dashes=linestyles_mapping[style["linestyle"]],
                    gapcolor=energy_industries[industry])
    
    scenario_legend = [
        mlines.Line2D([0],[0],**scenarios_style_info[scenario], label=scenario) for scenario in comparison_scenarios
    ]
    energy_legend = [
        mlines.Line2D([0],[0],color=energy_colour, label=energy_type) for energy_type, energy_colour in energy_industries.items()
    ]
    ax.legend(handles=scenario_legend+energy_legend)


    # Add Shock start line
    ax.axvline(x=dt.datetime(2025, 1, 1), linestyle="--", color="grey")
    ax.text(
        dt.datetime(2025, 1, 1),
        0.97,
        " CCC shock start",
        color="grey",
        rotation=0,
        va="top",
        ha="left",
        transform=ax.get_xaxis_transform(),
    )

    ylabel = ylabel.replace("Industry Price", "Energy Prices")

    title = f"Comparison of Average Energy Prices relative to Baseline" 

    plt.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)), xlabel="Date", ylabel=ylabel, title=title, ax=ax)

    fig.savefig(results_path / "Energy_prices.png")
    plt.close()


def annotate_bars(g, ax, rel, var_name):
    """
    Annotate each bar in a seaborn barplot with a formatted value label.

    Labels are placed above positive bars and below negative bars. Values are
    formatted as percentages for relative data, or scaled with prefix/suffix
    units from VAR_INFO for absolute data.

        Args:
            g: seaborn BarPlot axes object containing bar containers and datavalues
            ax: matplotlib Axes to annotate
            rel (bool): if True, format labels as percentages; otherwise scale using VAR_INFO units
            var_name (str): variable name used to look up prefix, suffix, and scale from VAR_INFO
    """
    rel_eq, unit, scale = VAR_INFO.get(var_name, ("","",""))
    if rel & (rel_eq=='% change'):
        label_func = lambda v: ("%.1f%%" % v)
    else:
        label_func = lambda v: unit + ("%.1f" % v) + scale

    for c in g.containers:
        for i, r in enumerate(c):
            val = c.datavalues[i]
            if np.isnan(val):
                continue
            label = label_func(val)
            y_offset = 5 if val >= 0 else -5
            va = "bottom" if val >= 0 else "top"
            ax.annotate(
                label,
                (r.get_center()[0], 0),
                (0, y_offset),
                textcoords="offset points",
                va=va,
                ha="center",
                fontsize=10,
                color="white",
            )


def plot_cb7_industry_bar(
    results_path,
    scenarios_data: pd.DataFrame,
    scenario_name: str,
    var_name: str,
    relative: bool = True,
    central_line="median",
    confidence_intervals: list | None = None,
    n_industries=10,
):
    """
    Produce & Save bar chart of CB7 period (2038-2042) averages broken down by industry
        for a single variable and scenario, with optional top-N filtering, confidence
        intervals, and descriptive labels & title.

        Args:
            results_path (Path): path for relevant plot folder
            scenarios_data (pd.DataFrame): dataframe with MultiIndex (Scenario, Seed, Carbon Budget Period, Time) & cols (var_level, var_name)
            scenario_name (str): name used for labels/title; controls bar fill/hatch/edge styling via parse_scenario
            var_name (str): variable name to filter and plot (must exist across industry columns)
            relative (bool): whether the data passed is relative to baseline or absolute
            central_line (str): estimator function name for bar height; default 'median'
            confidence_intervals (list | None): two integers used as quantile bounds for error bars; default [25, 75]
            n_industries (int | None): number of top industries (by absolute median CB7 value) to display; None plots all
    """
    # Get style info from scenario name
    style_info = bar_style_info(parse_scenario(scenario_name))
    
    # Variable info - scale factor and y axis label
    scale, ylabel = var_scale_label(relative, var_name)

    # use carbon budget period not time index
    scenarios_data = scenarios_data.droplevel("Time", axis=0)
    # filter by variable name, scenario name, and CB7 period; drop differentiating Seed index
    industry_data = scenarios_data.loc[
        pd.IndexSlice[scenario_name, :, "CB7: 2038 Q1 - 2042 Q4"], pd.IndexSlice[:, var_name]
    ]*scale

    industry_data = industry_data.droplevel("var_name", axis=1).reset_index(drop=True)

    # Reformat data wide to long
    seaborn_data = industry_data.melt(value_vars=industry_data.columns, var_name="Industry", ignore_index=True)

    if confidence_intervals == None:
        confidence_intervals = [25, 75]

    # define seaborn errorbars method
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    fig, ax = plt.subplots(figsize=(12, 5))

    # Calculate order of industries
    ordered_industries = (
        # series of meadian CB7 values indexed by industry code
        industry_data.median(axis=0)
        .abs()
        .sort_values(ascending=False)  # sort by absolute median CB7 values
        .index  # get industry names
    )

    if n_industries:
        # Filter top n industries
        ordered_industries = ordered_industries[:n_industries]
        seaborn_data = seaborn_data.loc[seaborn_data["Industry"].isin(ordered_industries)]

    # Plot seaborn bar chart by industry with confidence intervals q10-q90
    g = sns.barplot(
        seaborn_data,
        x="Industry",
        y="value",
        errorbar=seaborn_ci,
        order=ordered_industries,
        estimator=central_line,
        ax=ax,
        **style_info,
    )

    ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)

    annotate_bars(g, ax, relative, var_name)

    ind_str = "industries" if n_industries is None else f"top {n_industries} industries"
    # Create title
    var_str = f"{var_name} relative to Baseline" if relative else var_name
    title = f"{var_str} breakdown by {ind_str}\n{scenario_name} (2038-2042 average)"

    g.set(xlabel="Industry", ylabel=ylabel, title=title)
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")

    fig.tight_layout()
    fig.savefig(results_path / f"{var_name}.png")
    plt.close()


def plot_comparison_bar(
    results_path: Path,
    scenarios_data: pd.DataFrame,
    var_name: str,
    comparison_scenarios: list,
    title: str,
    central_line="median",
    confidence_intervals: list | None = None,
):
    """
    Plot & save bar chart of all scenarios (relative to baseline) side by side for CB5, CB6, CB7 periods
        with confidence intervals and descriptive labels & title.

        Args:
            results_path (Path): path for relevant plot folder; if None, displays plot interactively
            scenarios_data (pd.DataFrame): dataframe with MultiIndex (Scenario, Seed, Carbon Budget Period, Time) & cols (var_level, var_name)
            var_name (str): variable name to filter and set labels/title
            comparison_scenarios (list): ordered list of scenario names to include and determine bar order
            title (str): human-readable comparison group name used in the chart title and output filename
            central_line (str): estimator function name for bar height; default 'median'
            confidence_intervals (list | None): two integers used as quantile bounds for error bars; default [25, 75]
    """
    scenarios_style_info = {scenario: bar_style_info(parse_scenario(scenario)) for scenario in comparison_scenarios}
    ordered_colours = [scenarios_style_info[scenario]["facecolor"] for scenario in comparison_scenarios]

    matching_style_info = {}
    for style_param in ["edgecolor", "hatch", "linewidth"]:
        styles = [v[style_param] for v in scenarios_style_info.values()]
        if len(set(styles)) == 1:
            matching_style_info[style_param] = styles[0]

    unique_style_params = list({"edgecolor", "hatch", "linewidth"} - {*matching_style_info.keys()})
    
    # Variable info - scale factor and y axis label
    scale, ylabel = var_scale_label(True, var_name)

    # Use carbon budget periods not time index
    scenarios_data = scenarios_data.droplevel("Time", axis=0)
    # filter by relevant scenarios and cb periods
    mask = scenarios_data.index.get_level_values("Scenario").isin(
        comparison_scenarios
    ) & ~scenarios_data.index.get_level_values("Carbon Budget Period").isin(["Spin-up", "CB8+"])
    # filter to variable and rename column as 'value'
    scenarios_data = scenarios_data.loc[mask, [("Global", var_name)]]*scale
    scenarios_data.columns = pd.Index(["value"])

    # Aggregate by CB7 period
    cb_data = scenarios_data.groupby(level=['Seed','Carbon Budget Period']).mean()

    # Reindex & drop differentiating 'Seed' for seaborn estimator func
    seaborn_data = cb_data.reset_index().drop("Seed", axis=1)

    if confidence_intervals == None:
        confidence_intervals = [25, 75]

    # define seaborn errorbars method
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    # Create colour variables from scenario colours

    fig, ax = plt.subplots(figsize=(12, 5))

    # Plot seaborn bar chart by CB Period & scenario with confidence intervals 10-90
    g = sns.barplot(
        seaborn_data,
        x="Carbon Budget Period",
        y="value",
        hue="Scenario",
        hue_order=comparison_scenarios,
        palette=sns.color_palette(ordered_colours),
        errorbar=seaborn_ci,
        estimator=central_line,
        ax=ax,
        legend=False,
        **matching_style_info,
    )

    legend_handles = [
        mpatches.Patch(**scenarios_style_info[scenario], label=scenario) for scenario in comparison_scenarios
    ]
    ax.legend(handles=legend_handles, handlelength=2, handleheight=2)

    ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)

    annotate_bars(g, ax, True, var_name)

    if unique_style_params:
        for container, scenario in zip(g.containers, comparison_scenarios):

            scenario_style = {param: scenarios_style_info[scenario][param] for param in unique_style_params}

            for bar in container:
                bar.set(**scenario_style)

    # Create title from readable strings
    title = f"{var_name} relative to Baseline\{title}"

    g.set(xlabel="Carbon Budget Period", ylabel=ylabel, title=title)

    if results_path is None:
        plt.show()
    else:
        fig.savefig(results_path / f"{var_name.replace(':','_')}.png")
        plt.close()


def produce_scenario_charts(
    data: pd.DataFrame,
    results_folder: Path,
    scenario: str,
    glob_vars: list,
    ind_vars: list,
    relative: bool,
    estimator: str,
    confidence_intervals: list,
):
    """
    Produce and save all charts for a single scenario: global line plots, energy price
        line plot, and industry bar charts. Creates subdirectory structure under
        results_folder/<scenario>/(relative|absolute)/global|industry/.

        Args:
            data (pd.DataFrame): dataframe with MultiIndex (Scenario, Seed, Carbon Budget Period, Time) & cols (var_level, var_name)
            results_folder (Path): root plots folder; subdirectories are created automatically
            scenario (str): scenario name used to filter data and construct output paths
            glob_vars (list): global variable names to produce as line charts
            ind_vars (list): industry variable names to produce as CB7 bar charts
            relative (bool): whether data is relative to baseline or absolute; controls subfolder name and axis labels
            estimator (str): estimator function name for central tendency (e.g. 'median', 'mean')
            confidence_intervals (list): two integers used as quantile bounds for error bars
    """
    folder = results_folder / re.sub("[^a-zA-Z0-9]+", "_", scenario) / ("relative" if relative else "absolute")

    os.makedirs(folder / "global", exist_ok=True)
    os.makedirs(folder / "industry", exist_ok=True)

    # Line Charts
    for var in glob_vars:
        plot_line(
            results_path=folder / "global",
            scenarios_data=data,
            scenario_name=scenario,
            var_name=var,
            relative=relative,
            central_line=estimator,
            confidence_intervals=confidence_intervals,
        )

    # Energy Price Line Chart
    plot_price_lines(
        results_path=folder / "global",
        scenarios_data=data,
        scenario_name=scenario,
        relative=relative,
        central_line=estimator,
        confidence_intervals=confidence_intervals,
    )

    # Industry Bar Charts
    for var in ind_vars:
        plot_cb7_industry_bar(
            results_path=folder / "industry",
            scenarios_data=data,
            scenario_name=scenario,
            var_name=var,
            relative=relative,
            central_line=estimator,
            confidence_intervals=confidence_intervals,
        )


def plot_results(
    results_folder: str,
    variable_mapping: dict = None,
    plot_all_vars: bool = False,
    glob_vars: list = None,
    ind_vars: list = None,
    estimator: str = None,
    confidence_intervals: list = None,
):
    """
    Main entry point: load or generate processed results, then produce all plots for
        all scenarios and comparison groups.

    Loads absolute and relative DataFrames from processed_results/ if present,
    otherwise calls process_results to generate and save them. For each scenario
    produces absolute and (if not Baseline) relative line and industry bar charts.
    For each comparison group in scenario_comparisons produces comparison bar charts
    if all required scenarios are present in the data.

        Args:
            results_folder (str): root results folder; must contain either raw_results/ or processed_results/
            variable_mapping (dict | None): maps variable names to (relative_func, prefix, suffix) tuples; defaults to VAR_INFO
            plot_all_vars (bool): if True, warn about unmapped variables and include them in absolute plots; if False (default), skip unmapped variables entirely
            glob_vars (list | None): global variable names to plot as line charts; defaults to all Global columns in abs_df
            ind_vars (list | None): industry variable names to plot as bar charts; defaults to all non-Global columns in abs_df
            estimator (str | None): estimator function name for central tendency; default 'median'
            confidence_intervals (list | None): two integers used as quantile bounds for error bars; default [25, 75]
    """
    sns.set_style("whitegrid")

    results_folder = Path(results_folder)

    if not results_folder.exists():
        raise FileNotFoundError(f"Could not find results folder: {results_folder}")

    abs_df, rel_df = process_results(results_folder, save_processed_csvs=True)

    plots_folder = results_folder / "plots"
    os.makedirs(plots_folder, exist_ok=True)

    if variable_mapping is None:
        variable_mapping = VAR_INFO
    if glob_vars is None:
        glob_vars = [var_name for var_level, var_name in abs_df.columns if var_level == "Global"]
        unmapped_vars = [var for var in glob_vars if var not in variable_mapping]
        if plot_all_vars:
            warnings.warn(
                f"'{unmapped_vars}' not found in VAR_INFO; producing absolute plot(s) without unit label(s), skipping relative plots."
            )
        else:
            glob_vars = list(set(glob_vars) - set(unmapped_vars))
    if ind_vars is None:
        ind_vars = [var_name for var_level, var_name in abs_df.columns if var_level != "Global"]
        unmapped_vars = [var for var in ind_vars if var not in variable_mapping]
        if plot_all_vars:
            warnings.warn(
                f"'{unmapped_vars}' not found in VAR_INFO; producing absolute plot(s) without unit label(s), skipping relative plots."
            )
        else:
            ind_vars = list(set(ind_vars) - set(unmapped_vars))
    if estimator is None:
        estimator = "median"
    if confidence_intervals is None:
        confidence_intervals = [25, 75]

    all_scenarios = list(abs_df.index.unique(level="Scenario"))

    plotted_scenarios = [s for s in os.listdir(plots_folder) if s!='comparison']

    scenarios_to_plot = [s for s in all_scenarios
                         if  re.sub("[^a-zA-Z0-9]+", "_", s) not in plotted_scenarios]

    for scenario in scenarios_to_plot:
        # Absolute charts
        produce_scenario_charts(
            data=abs_df,
            results_folder=plots_folder,
            scenario=scenario,
            glob_vars=glob_vars,
            ind_vars=ind_vars,
            relative=False,
            estimator=estimator,
            confidence_intervals=confidence_intervals,
        )

        # Relative to Baseline Charts
        if scenario != "Baseline":
            produce_scenario_charts(
                data=rel_df,
                results_folder=plots_folder,
                scenario=scenario,
                glob_vars=glob_vars,
                ind_vars=ind_vars,
                relative=True,
                estimator=estimator,
                confidence_intervals=confidence_intervals,
            )

    
    comparison_plots_folder = plots_folder / 'comparison'
    plotted_comparisons = os.listdir(comparison_plots_folder) if comparison_plots_folder.exists() else []

    comparisons_to_plot = [c for c in scenario_comparisons 
                           if re.sub("[^a-zA-Z0-9]+", "_", c) not in plotted_comparisons]

    # plot comparison bar charts
    for comparison in comparisons_to_plot:
        comparison_list = scenario_comparisons[comparison]
        if all(x in rel_df.index.unique(level="Scenario") for x in comparison_list):
            folder = plots_folder / "comparison" / re.sub("[^a-zA-Z0-9]+", "_", comparison)
            os.makedirs(folder, exist_ok=True)

            for var in glob_vars:
                plot_comparison_bar(
                    results_path=folder,
                    scenarios_data=rel_df,
                    var_name=var,
                    comparison_scenarios=comparison_list,
                    title=comparison,
                    central_line=estimator,
                    confidence_intervals=confidence_intervals,
                )
