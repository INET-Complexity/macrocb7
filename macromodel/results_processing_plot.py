"""
Reads combined_data.csvs for all experiments, with format:
    Index: Date = datetime64
    Column level 0: var_level = 'Global' | <industry_code>
    Column level 1: var_name

Matches scenarios to baseline experiment by seed number to calculate relative change

Processes Global level data & sector level data seperately
"""

import datetime as dt
import os
import re
import warnings
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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
    "Unemployment Rate": ("difference", "", "%"),   # Only Absolute difference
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

relative_description = lambda r,p,s: r if r=='% change' else f'{r} ({p}{s})'

INDUSTRIES = {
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
    # Old names for sull CB7 scenarios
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
    "firms_shocks_sub":"Firms Energy & CAPEX - Subsidised",
    "firms_shocks_unsub":"Firms Energy & CAPEX - Unsubsidised",
    "hh_shocks_sub":"Households Energy & CAPEX - Subsidised",
    "hh_shocks_unsub":"Households Energy & CAPEX - Unsubsidised",
}

full_scenarios = [# Compare subsidisation of full shock experiments
    "All - Unsubsidised",
    "All - Firms Subsidised",
    "All - Households Subsidised",
    "All - Firms & Households Subsidised",
]
individual_sub = [# Compare individual mechanisms to full shock (all CAPEX subsidised)
    "All - Firms & Households Subsidised",
    "Firms CAPEX - Subsidised",
    "Firms Energy",
    "Households CAPEX - Subsidised",
    "Households Energy",
]
individual_unsub = [# Compare individual mechanisms to full shock (all CAPEX unsubsidised)
    "All - Unsubsidised",
    "Firms CAPEX - Unsubsidised",
    "Firms Energy",
    "Households CAPEX - Unsubsidised",
    "Households Energy",
]
pair_sub = [# Compare pairs of mechanisms to full shock (all CAPEX subsidised)
    "All - Firms & Households Subsidised",
    "Firms & Households CAPEX - Subsidised",
    "Firms & Households Energy",
    "Firms Energy & CAPEX - Subsidised",
    "Households Energy & CAPEX - Subsidised", 
]
pair_unsub = [# Compare pairs of mechanisms to full shock (all CAPEX unsubsidised)
    "All - Unsubsidised",
    "Firms & Households CAPEX - Unsubsidised",
    "Firms & Households Energy",
    "Firms Energy & CAPEX - Unsubsidised",
    "Households Energy & CAPEX - Unsubsidised", 
]
energy = [# Compare individual and combined energy shocks
    "Firms Energy",
    "Households Energy",
    "Firms & Households Energy",
]
CAPEX = [# Compare individual and combined CAPEX shocks with different subsidies
    "Firms & Households CAPEX - Unsubsidised",
    "Firms & Households CAPEX - Subsidised",
    "Firms CAPEX - Unsubsidised",
    "Firms CAPEX - Subsidised",
    "Households CAPEX - Subsidised",
    "Households CAPEX - Unsubsidised",
]

scenario_comparisons = {
    'CB7 scenarios by subsidy': full_scenarios,
    'Individual mechanisms (fully subsidised)': individual_sub,
    'Individual mechanisms (no subsidies)': individual_unsub,
    'Pairwise comparison of mechanisms (fully subsidised)': pair_sub,
    'Pairwise comparison of mechanisms (no subsidies)': pair_unsub,
    'Comparison of OPEX mechanims': energy,
    'Comparison of CAPEX mechanisms': CAPEX
}

agent_fill_colour = { # 
    'Firms & Households':'#ffac00',
    'Households':'#d59399',
    'Firms':'#b8a0ff',
    'No-one': 'darkgrey'
}
sub_reciever_edge_colour = {
    'Firms & Households':'#A0522D',
    'Households':'#C20078',
    'Firms':'#7142ff',
    'No-one':'grey'
}
mechanism_texture = {
    'CAPEX':'//',
    'Energy':'\\\\',
    'Energy & CAPEX':'xx',
    'No':''
}
mechanism_linestyle = {
    'CAPEX':'--',
    'Energy':':',
    'Energy & CAPEX':'-',
    'No':'-'
}
subsidy_linewidth = {
    'Subsidised':3,
    'Unsubsidised':0.2
}

line_style_info = lambda d: {'color': agent_fill_colour[d['agent']], 'linestyle':mechanism_linestyle[d['mechanism']]}

bar_style_info = lambda d: {
    'facecolor': agent_fill_colour[d['agent']],
    'hatch':mechanism_texture[d['mechanism']],
    'edgecolor':sub_reciever_edge_colour[d['subsidy_reciever']],
    'linewidth':subsidy_linewidth[d['subsidy']]
    }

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
    if name=='Baseline':
        return {
            'agent':'No-one', 
            'mechanism':'No', 
            'subsidy':'Unsubsidised', 
            'subsidy_reciever':'No-one'
        }
    # Split off subsidy status — only present if ' - ' exists
    if ' - ' in name:
        left, subsidy_str = name.rsplit(' - ', 1)
        m = re.match(r'^(.*?)\s*(Unsubsidised|Subsidised)', subsidy_str)
        if m:
            sub_reciever, subsidised = m.group(1), m.group(2)           
    else:
        left = name
        sub_reciever = 'No-one'
        subsidised = 'Unsubsidised'  # Energy-only scenarios carry no subsidy

    if left == 'All':
        agent, mechanism = 'Firms & Households', 'Energy & CAPEX'
        if (sub_reciever=='') & (subsidised=='Subsidised'):
            sub_reciever='Firms & Households'
        elif (sub_reciever=='') & (subsidised=='Unsubsidised'):
            sub_reciever='No-one'

    else:
        # Match compound type first, then single types — order matters
        m = re.match(r'^(.*?)\s+(Energy & CAPEX|CAPEX|Energy)$', left)
        agent, mechanism = m.group(1), m.group(2)
        if (sub_reciever=='') & (subsidised=='Subsidised'):
            sub_reciever=agent
        elif (sub_reciever=='') & (subsidised=='Unsubsidised'):
            sub_reciever='No-one'


    return {
        'agent': agent, 
        'mechanism': mechanism, 
        'subsidy': subsidised, 
        'subsidy_reciever': sub_reciever}


################ Processing ################
def read_all_experiments(results_folder: Path):
    """
    Read all csv files in nested results folder.

    Args:
        results_folder: Path - path to results, must contain scenario folders with run csvs

    Result:
        all_exps: Combined DataFrame with MultiIndex: (scenario_name, seed_no, datetime)

    """
    # Find all scenario folders in results folder
    scenario_folders = os.listdir(results_folder)

    # Initialise empty list of all dataframes
    dfs = []

    for folder in scenario_folders:
        # File naming pattern with and seed number
        pattern = r"(\d+)_combined_data.csv"

        # Extract data from all files in scenario folder
        files = os.listdir(results_folder / folder)
        for file in files:
            # Match file naming pattern to extract seed number
            prefix, file = file.rsplit('exp', 1)
            m = re.match(pattern, file)
            if m:
                # Read csv file with MultiIndex columns (var_level, var_name) and Time index
                df = pd.read_csv(results_folder / folder / f"{prefix}exp{file}", header=[0, 1], index_col=0, parse_dates=True)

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

                # Update Index to include Scenario name and Seed number
                df.index = pd.MultiIndex.from_arrays(
                    [[READABLE_SCENARIOS[folder]] * len(df), [int(m.group(1))] * len(df), cb_periods, df.index],
                    names=["Scenario", "Seed", "Carbon Budget Period", "Time"],
                )

                var_name_idx = df.columns.names.index("var_name")
                df.columns = df.columns.set_levels(
                    [
                        READABLE_VARIABLES[col] if col in READABLE_VARIABLES else col
                        for col in df.columns.levels[var_name_idx]
                    ],
                    level="var_name",
                )

                if ('Global', 'Wage Ratio') not in df.columns:                
                    # Calculate Wage ratio
                    df.loc[:, ('Global','Wage Ratio')] = df[('Global','Wages')]/(df[('Global','Wages')]+df[('Global','Profits')])
                if ('Global', 'Profit Ratio') not in df.columns:  
                    # Calculate Profit ratio
                    df.loc[:, ('Global','Profit Ratio')] = df[('Global','Profits')]/(df[('Global','Wages')]+df[('Global','Profits')])
                if ('Global', 'Real GDP') not in df.columns:  
                    # Calculate real GDP
                    df.loc[:, ('Global','Real GDP')] = df[('Global','GDP')]/df[('Global','CPI')]
                if ('Global', 'Debt to GDP') not in df.columns:  
                    # Calculate debt:GDP
                    df.loc[:, ('Global','Debt to GDP')] = df[('Global','Government Debt')]/df[('Global','GDP')]
            
                # Add to list of all dataframes
                dfs.append(df)

    # Combine all dataframes read from files, using only common columns
    all_exps = pd.concat(dfs, join="inner")

    # Sort df & correct typing
    all_exps.sort_index(inplace=True)
    all_exps = all_exps.apply(pd.to_numeric, errors="coerce").astype(float)

    return all_exps


def run_matching(all_exps: pd.DataFrame, col_mapping: dict):
    """
    Matches Scenario data to Baseline data by seed number for each sceanrio.
    Calculates relative values of all relevant columns using either:
        - rate difference (scenario/baseline - 1)*100
        - absolute difference (scenario-baseline)

    Args:
        all_exps: pd.DataFrame - dataframe with MultiIndex (Scenario, Seed, Time)
        col_mapping: dict - Dictionary of variable names to function for calculating scenario relative to baseline

    Returns:
        DataFrame with MultiIndex (Scenario, Seed, Time) of all values (excluding Scenario==Baseline) relative to Baseline
    """

    # Extract scenario names from df
    scenarios = set(all_exps.index.get_level_values(level="Scenario").unique())

    if "Baseline" not in scenarios:
        raise ValueError(
            "No Basline Scenario found. In order to calculate relative change, please ensure there are results for Baseline scenario."
        )

    scenarios = list(scenarios-{'Baseline'})

    # Pre-sort df & correct typing
    all_exps.sort_index(inplace=True)
    all_exps = all_exps.apply(pd.to_numeric, errors="coerce").astype(float)

    # Filter columns to those of interest
    cols = [col_tuple for col_tuple in all_exps.columns if col_tuple[1] in col_mapping]
    mi_cols = pd.MultiIndex.from_tuples(cols, names=['var_level','var_name'])

    # Split columns by realtive function
    rate_cols = [c for c in cols if col_mapping[c[1]] == "% change"]
    abs_cols = [c for c in cols if col_mapping[c[1]] == "difference"]

    # Initialise empty list of relative dfs
    dfs = []

    # For each run match baseline to scenario dfs
    for run in all_exps.index.get_level_values(level="Seed").unique():

        # Extract data for baseline seed run
        try:
            baseline_df = all_exps.xs(("Baseline", run), level=("Scenario", "Seed"))[cols].copy()
        except Exception as e:
            print(f"Could not extract Baseline run {run}, Error message: {e}")
            continue

        for scenario in scenarios:

            # Extract data for scenario seed run
            try:
                scenario_df = all_exps.xs((scenario, run), level=("Scenario", "Seed"))[cols].copy()
            except Exception as e:
                print(f"Could not extract {scenario} run {run},Error message: {e}")
                continue

            # Baseline & scenario must have matching indices - Time 2014-2050
            if not baseline_df.index.equals(scenario_df.index):
                raise ValueError("Mismatching Indices")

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

    # Read all results
    absolute_exps = read_all_experiments(results_path / "raw_results")

    # Calculate scenario results relative to baseline
    if col_mapping is None:
        col_mapping = {k: v[0] for k, v in VAR_INFO.items()}
    relative_exps = run_matching(absolute_exps, col_mapping)

    if save_processed_csvs:
        processed_results_path = results_path / "processed_results"
        os.makedirs(processed_results_path, exist_ok=True)
        # Save processed results
        absolute_exps.to_csv(processed_results_path / "raw_all_exps.csv")
        relative_exps.to_csv(processed_results_path / "relative_scenario_exps.csv")

    return (absolute_exps, relative_exps)


################ Plotting ################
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

    # Use time not cb period index
    scenarios_data = scenarios_data.droplevel("Carbon Budget Period", axis=0)

    # filter data to relevant scenario, variable & rename (var_level, var_name) = 'variable'
    scenario_data = scenarios_data.xs(scenario_name, level="Scenario")
    scenario_data = scenario_data.loc[:, [("Global", var_name)]]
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
        data=seaborn_data,
        x="Time",
        y="value",
        errorbar=seaborn_ci,
        estimator=central_line,
        ax=ax,
        **style_info
    )

    # Add optional second set of error_bars
    if manual_ci:
        ax.fill_between(
            ci_data.index,
            ci_data[f"q{manual_ci[0]}"],
            ci_data[f"q{manual_ci[1]}"],
            color=style_info['color'],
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

    info = VAR_INFO.get(var_name, ('','',''))

    if relative:
        y_axis = var_name + f" ({relative_description(*info)} from Baseline)"
        var_str = var_name + " relative to Baseline"
    else:
        y_axis = var_name + f" ({info[1]}{info[2]})"
        var_str = var_name

    title = f"{var_str}\n{scenario_name}"

    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)), xlabel="Date", ylabel=y_axis, title=title)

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

    # Set energy industries order and colours
    energy_industries = ["B05", "C19", "D"]
    energy_colours = sns.color_palette(
        ["black", "blue", "green"]  # B05: Coal & Gas  # C19: Petroleum  # D: Electricity
    )

    # Use time not cb period index
    scenarios_data = scenarios_data.droplevel("Carbon Budget Period", axis=0)

    # filter data by scenario & energy prices
    scenario_data = scenarios_data.xs(scenario_name, level="Scenario")
    scenario_data = scenario_data.loc[:, pd.IndexSlice[energy_industries, "Average Industry Price"]]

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
    # Replace industry codes to readable industry names
    scenario_data["Industry"] = scenario_data["Industry"].replace(INDUSTRIES)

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
        linestyle=style_info['linestyle'],
        hue_order=[INDUSTRIES[sic] for sic in energy_industries],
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

    # Create Labels
    info = VAR_INFO.get('Average Price', ('','',''))

    if relative:
        y_axis = f"Average Energy Prices ({relative_description(*info)} from Baseline)"
        var_str = "Average Energy Prices relative to Baseline"
    else:
        y_axis = f"Average Energy Prices ({info[1]}{info[2]})"
        var_str = "Average Energy Prices"

    title = f"{var_str}\n{scenario_name}"

    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)), xlabel="Date", ylabel=y_axis, title=title)

    fig.savefig(results_path / "Energy_prices.png")
    plt.close()


def annotate_bars(g, ax, rel, var_name):

    if rel:
        scale = 1
        label_func = lambda v: ("%.1f%%" % v)
    else:
        info = VAR_INFO.get(var_name)
        suffix = info[2] if info else ""
        prefix = info[1] if info else ""
        scale = 1e-6 if suffix == "M" else 1e-9 if suffix == "B" else 1
        label_func = lambda v: prefix + ("%.1f" % (v * scale)) + suffix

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

    # Get style info from scenario name
    style_info = bar_style_info(parse_scenario(scenario_name))

    # use carbon budget period not time index
    scenarios_data = scenarios_data.droplevel("Time", axis=0)
    # filter by variable name, scenario name, and CB7 period; drop differentiating Seed index
    industry_data = scenarios_data.loc[
        pd.IndexSlice[scenario_name, :, "CB7: 2038 Q1 - 2042 Q4"], pd.IndexSlice[:, var_name]
    ].reset_index(drop=True)

    industry_data = industry_data.droplevel("var_name", axis=1)

    # Reformat data wide to long
    seaborn_data = industry_data.melt(value_vars=industry_data.columns, var_name="Industry", ignore_index=True)
    seaborn_data["Industry"] = seaborn_data["Industry"].replace(INDUSTRIES)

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
        .index.map(INDUSTRIES)  # get industry names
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
        **style_info
    )

    ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)

    annotate_bars(g, ax, relative, var_name)

    # Create labels
    info = VAR_INFO.get(var_name, ('','',''))

    if relative:
        y_axis = var_name + f" ({relative_description(*info)} from Baseline)"
        var_str = var_name + " relative to Baseline"
    else:
        y_axis = var_name + f" ({info[1]}{info[2]})"
        var_str = var_name

    ind_str = "industries" if n_industries is None else f"top {n_industries} industries"
    # Create title
    title = f"{var_str} breakdown by {ind_str}\n{scenario_name} (2038-2042 average)"

    g.set(xlabel="Industry", ylabel=y_axis, title=title)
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
        with deafult confidence intervals q10-q90 and descriptive labels & title.

    Args:
        results_path: Path - Path for relevant plot folder
        scenarios_data: dataframe with multiindex (Scenario, Seed, Carbon Budget Period, Time) & cols (var_level, var_name)
        var_name: str - filter data & set labels/title
        central_line: str - name of estimator function to use for plotting central line
    """
    scenarios_style_info = {scenario: bar_style_info(parse_scenario(scenario)) for scenario in comparison_scenarios}
    ordered_colours = [scenarios_style_info[scenario]['facecolor'] for scenario in comparison_scenarios]
    
    matching_style_info = {}
    for style_param in ['edgecolor','hatch','linewidth']:
        styles = [v[style_param] for v in scenarios_style_info.values()]
        if len(set(styles))==1:
            matching_style_info[style_param] = styles[0]

    unique_style_params = list({'edgecolor','hatch','linewidth'}-{*matching_style_info.keys()})
    
    # Use carbon budget periods not time index
    scenarios_data = scenarios_data.droplevel("Time", axis=0)
    # filter by relevant scenarios and cb periods
    mask = scenarios_data.index.get_level_values("Scenario").isin(
        comparison_scenarios
    ) & ~scenarios_data.index.get_level_values("Carbon Budget Period").isin(["Spin-up", "CB8+"])
    # filter to variable and rename column as 'value'
    scenarios_data = scenarios_data.loc[mask, [("Global", var_name)]]
    scenarios_data.columns = pd.Index(["value"])

    # Reindex & drop differentiating 'Seed' for seaborn estimator func
    seaborn_data = scenarios_data.reset_index().drop("Seed", axis=1)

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
        **matching_style_info
    )
    
    legend_handles = [
        mpatches.Patch(**scenarios_style_info[scenario], label=scenario)
        for scenario in comparison_scenarios
    ]
    ax.legend(handles=legend_handles,  handlelength=2, handleheight=2)

    ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)

    annotate_bars(g, ax, True, var_name)

    if unique_style_params:
        for container, scenario in zip(g.containers, comparison_scenarios):

            scenario_style = {param: scenarios_style_info[scenario][param] for param in unique_style_params}

            for bar in container:
                bar.set(**scenario_style)


    info = VAR_INFO.get(var_name, ('','',''))

    # Create labels
    y_axis = var_name + f" ({info[0]})"
    var_str = var_name + " relative to Baseline"

    # Create title from readable strings
    title = f"{var_str}\{title}"

    g.set(xlabel="Carbon Budget Period", ylabel=y_axis, title=title)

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
    variable_mapping:dict=None,
    plot_all_vars:bool=False,
    glob_vars: list = None,
    ind_vars: list = None,
    estimator: str = None,
    confidence_intervals: list = None,
):

    sns.set_style("whitegrid")

    results_folder = Path(results_folder)

    if not results_folder.exists():
        raise FileNotFoundError(f"Could not find results folder: {results_folder}")

    if "processed_results" in os.listdir(results_folder):
        abs_df = pd.read_csv(
            results_folder / "processed_results" / "raw_all_exps.csv",
            header=[0, 1],
            index_col=[0, 1, 2, 3],
            parse_dates=[3],
        ).apply(pd.to_numeric, errors="coerce").astype(float)
        rel_df = pd.read_csv(
            results_folder / "processed_results" / "relative_scenario_exps.csv",
            header=[0, 1],
            index_col=[0, 1, 2, 3],
            parse_dates=[3],
        ).apply(pd.to_numeric, errors="coerce").astype(float)
    else:
        abs_df, rel_df = process_results(results_folder, save_processed_csvs=True)

    plots_folder = results_folder / "plots"
    os.makedirs(plots_folder, exist_ok=True)

    if variable_mapping is None:
        variable_mapping = VAR_INFO
    if glob_vars is None:
        glob_vars = [var_name for var_level, var_name in abs_df.columns if var_level == "Global"]
        unmapped_vars = [var for var in glob_vars if var not in variable_mapping]
        if plot_all_vars:
            warnings.warn(f"'{unmapped_vars}' not found in VAR_INFO; producing absolute plot(s) without unit label(s), skipping relative plots.")
        else:
            glob_vars = list(set(glob_vars)-set(unmapped_vars))
    if ind_vars is None:
        ind_vars = [var_name for var_level, var_name in abs_df.columns if var_level != "Global"]
        unmapped_vars = [var for var in ind_vars if var not in variable_mapping]
        if plot_all_vars:
            warnings.warn(f"'{unmapped_vars}' not found in VAR_INFO; producing absolute plot(s) without unit label(s), skipping relative plots.")
        else:
            ind_vars = list(set(ind_vars)-set(unmapped_vars))
    if estimator is None:
        estimator = "median"
    if confidence_intervals is None:
        confidence_intervals = [25, 75]

    all_scenarios = list(abs_df.index.get_level_values(level="Scenario").unique())

    for scenario in all_scenarios:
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

    # plot comparison bar charts
    for title, comparison_list in scenario_comparisons.items():
        if all(x in rel_df.index.get_level_values('Scenario').unique() for x in comparison_list):
            folder = plots_folder / "comparison" / re.sub("[^a-zA-Z0-9]+", "_", title)
            os.makedirs(folder, exist_ok=True)

            for var in glob_vars:
                plot_comparison_bar(
                    results_path=folder,
                    scenarios_data=rel_df,
                    var_name=var,
                    comparison_scenarios=comparison_list,
                    title=title,
                    central_line=estimator,
                    confidence_intervals=confidence_intervals,
                )
