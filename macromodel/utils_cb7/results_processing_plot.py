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
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from macromodel.utils_cb7.custom_shallow_output import REPORTING_VARIABLES

_WORKER_FRAMES: dict | None = None

PLOT_TITLE_SIZE = 16
PLOT_LABEL_SIZE = 13
PLOT_TICK_SIZE = 11
PLOT_ZERO_LINE_WIDTH = 2.0


def _default_max_workers() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def _init_plot_worker(frames: dict) -> None:
    """Configure Agg backend and share precomputed frames once per process."""
    global _WORKER_FRAMES
    matplotlib.use("Agg")
    sns.set_style("whitegrid")
    _WORKER_FRAMES = frames


def _execute_plot_task(task: tuple) -> None:
    """Run one plot task against frames loaded by `_init_plot_worker`."""
    kind = task[0]
    frames = _WORKER_FRAMES
    if kind == "line":
        _, path, frame_key, scenario_name, var_name, relative, confidence_intervals = task
        plot_line(
            results_path=Path(path),
            scenario_data=frames[frame_key],
            scenario_name=scenario_name,
            var_name=var_name,
            relative=relative,
            confidence_intervals=confidence_intervals,
        )
    elif kind == "price":
        _, path, frame_key, scenario_name, relative, confidence_intervals = task
        plot_price_lines(
            results_path=Path(path),
            scenario_data=frames[frame_key],
            scenario_name=scenario_name,
            relative=relative,
            confidence_intervals=confidence_intervals,
        )
    elif kind == "industry_line":
        _, path, frame_key, scenario_name, industry_code, var_name, relative, confidence_intervals = task
        plot_industry_line(
            results_path=Path(path),
            scenario_data=frames[frame_key],
            scenario_name=scenario_name,
            industry_code=industry_code,
            var_name=var_name,
            relative=relative,
            confidence_intervals=confidence_intervals,
        )
    elif kind == "industry_bar":
        _, path, frame_key, scenario_name, var_name, relative, confidence_intervals = task
        plot_cb7_industry_bar(
            results_path=Path(path),
            scenario_data=frames[frame_key],
            scenario_name=scenario_name,
            var_name=var_name,
            relative=relative,
            confidence_intervals=confidence_intervals,
        )
    elif kind == "comparison_bar":
        _, path, frame_key, var_name, confidence_intervals = task
        plot_comparison_bar(
            results_path=Path(path),
            scenarios_data=frames[frame_key],
            var_name=var_name,
            confidence_intervals=confidence_intervals,
        )
    else:
        raise ValueError(f"Unknown plot task kind: {kind!r}")


def _run_plot_tasks(tasks: list[tuple], frames: dict, max_workers: int | None = None) -> None:
    """Execute plot tasks in a process pool (serial when max_workers == 1)."""
    if not tasks:
        return
    workers = _default_max_workers() if max_workers is None else max(1, int(max_workers))
    print(f"Generating {len(tasks)} plots with {workers} worker(s)")
    if workers == 1:
        _init_plot_worker(frames)
        for task in tasks:
            _execute_plot_task(task)
        return
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_plot_worker,
        initargs=(frames,),
    ) as executor:
        futures = [executor.submit(_execute_plot_task, task) for task in tasks]
        for future in as_completed(futures):
            future.result()


rate_difference = lambda shock, baseline: (shock / baseline.replace(0.0, np.nan) - 1) * 100
absolute_difference = lambda shock, baseline: shock - baseline

date_quarter_labels = lambda d: f"{d.year}, Q{(d.month - 1) // 3 + 1}"


def plot_filename(name: str) -> str:
    """Convert a variable name into a safe, readable plot filename."""
    return re.sub(r'[<>:"/\\|?*]+', "_", name).strip(" ._") + ".png"


def save_plot(fig, results_path: Path, name: str) -> None:
    results_path.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_path / plot_filename(name))
    plt.close(fig)


def add_bottom_legend(ax, fig) -> None:
    """Move plotted-series labels into a shared legend below the axes."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    ax.legend_.remove() if ax.legend_ is not None else None
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(4, len(labels)),
        fontsize=PLOT_TICK_SIZE,
        frameon=False,
    )
    fig.subplots_adjust(bottom=0.22)


def style_plot_axes(ax, xlabel: str, ylabel: str, title: str) -> None:
    """Apply shared typography and the zero reference line."""
    ax.axhline(0.0, color="0.4", linewidth=PLOT_ZERO_LINE_WIDTH, zorder=1)
    ax.set(
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
    )
    ax.title.set_fontsize(PLOT_TITLE_SIZE)
    ax.xaxis.label.set_size(PLOT_LABEL_SIZE)
    ax.yaxis.label.set_size(PLOT_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=PLOT_TICK_SIZE)
    ax.tick_params(axis="x", labelrotation=45)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")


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

INDUSTRIES = {
    # OECD 42-sector codes, plus the ONS 104-sector codes. Shared codes keep one name.
    "A01": "Agriculture",
    "A02": "Forestry",
    "A03": "Fishing",
    "B05": "Coal",
    "B06 & B07": "Oil & gas extraction",
    "B07": "Metal ore",
    "B08": "Other mining",
    "B09": "Mining support",
    "C101": "Meat",
    "C102_3": "Fish & fruit",
    "C104": "Vegetable oils",
    "C105": "Dairy",
    "C106": "Grain",
    "C107": "Bakery",
    "C108": "Other food",
    "C109": "Animal feed",
    "C10T12": "Food",
    "C1101T1106 & C12": "Drinks & tobacco",
    "C1107": "Soft drinks",
    "C13": "Textiles",
    "C13T15": "Textiles",
    "C14": "Clothing",
    "C15": "Leather",
    "C16": "Wood",
    "C17": "Paper",
    "C18": "Printing",
    "C19": "Petroleum",
    "C20": "Chemicals",
    "C203": "Paints",
    "C204": "Cleaning products",
    "C205": "Other chemicals",
    "C20A": "Industrial gases",
    "C20B": "Petrochemicals",
    "C20C": "Inorganic chemicals",
    "C21": "Pharmaceutical",
    "C22": "Plastic",
    "C23": "Minerals",
    "C235_6": "Cement",
    "C23OTHER": "Glass & minerals",
    "C24": "Metals basic",
    "C241T243": "Iron & steel",
    "C244_5": "Non-ferrous metals",
    "C25": "Metals fab.",
    "C26": "Electronics",
    "C27": "Electricals",
    "C28": "Machinery",
    "C29": "Vehicles",
    "C30": "Other transport eq.",
    "C301": "Ships",
    "C303": "Aircraft",
    "C30OTHER": "Other transport eq.",
    "C31": "Furniture",
    "C31T33": "Furniture",
    "C32": "Other manufacturing",
    "C3315": "Machinery repair",
    "C3316": "Aircraft & ship repair",
    "C33OTHER": "Other repair",
    "D": "Electricity & gas",
    "D351": "Electricity",
    "D352_3": "Gas",
    "E": "Water & waste",
    "E36": "Water",
    "E37": "Sewerage",
    "E38": "Waste",
    "E39": "Remediation",
    "F": "Construction",
    "F41, F42 & F43": "Construction",
    "G": "Retail",
    "G45": "Motor trade",
    "G46": "Wholesale",
    "G47": "Retail",
    "H49": "Land transport",
    "H491_2": "Rail",
    "H493T495": "Road transport",
    "H50": "Water transport",
    "H51": "Air transport",
    "H52": "Warehousing",
    "H53": "Postal",
    "I": "Hospitality",
    "I55": "Accommodation",
    "I56": "Food service",
    "J58": "Publishing",
    "J58T60": "Publishing",
    "J59 & J60": "Film & broadcasting",
    "J61": "Telecomms",
    "J62": "IT",
    "J63": "Information services",
    "K": "Finance",
    "K64": "Banking",
    "K65.1-2 & K65.3": "Insurance",
    "K66": "Auxiliary finance",
    "L": "Real estate",
    "L68A": "Imputed rent",
    "L68BXL683": "Real estate",
    "L683": "Real estate services",
    "M": "Professional",
    "M691": "Legal",
    "M692": "Accounting",
    "M70": "Head offices",
    "M71": "Architecture & engineering",
    "M72": "R&D",
    "M73": "Advertising",
    "M74": "Other professional",
    "M75": "Veterinary",
    "N": "Admin",
    "N77": "Rental",
    "N78": "Employment services",
    "N79": "Travel",
    "N80": "Security",
    "N81": "Building services",
    "N82": "Office admin",
    "O": "Public admin",
    "O84": "Public admin",
    "P": "Education",
    "P85": "Education",
    "Q": "Health & social",
    "Q86": "Health",
    "Q87 & Q88": "Social care",
    "R_S": "Arts & other services",
    "R90": "Arts",
    "R91": "Libraries & museums",
    "R92": "Gambling",
    "R93": "Sport",
    "S94": "Membership organisations",
    "S95": "Repair of goods",
    "S96": "Personal services",
    "T97": "Households as employers",
}

# Energy price chart. OECD uses D for electricity and gas; ONS splits them.
_ENERGY_PRICE_CODES = ("B05", "C19", "D", "D351", "D352_3")
_ENERGY_PRICE_COLOURS = {
    "B05": "black",
    "C19": "blue",
    "D": "green",
    "D351": "green",
    "D352_3": "purple",
}
_ELECTRICITY_PROFIT_CODES = ("D", "D351")


def _industries_with_variable(frame: pd.DataFrame, variable: str, codes: tuple[str, ...]) -> list[str]:
    """Industry codes from ``codes`` that have ``variable`` in a MultiIndex column."""
    if not isinstance(frame.columns, pd.MultiIndex):
        return []
    present = {industry for industry, name in frame.columns if name == variable}
    return [code for code in codes if code in present]


# The simulation's custom shallow output is the source of truth for global
# variables. These are the additional sector-level columns appended by ccc_mc.
INDUSTRY_OUTPUT_VARIABLES = frozenset(
    {
        "real_amount_bought_as_capital_goods",
        "demand",
        "production",
        "nominal_amount_sold_in_lcu",
        "inflation",
        "prices",
        "ind_hh_cons",
        "profits",
        "C27_to_D351_sales_LCU",
    }
)
CUSTOM_OUTPUT_VARIABLES = frozenset(REPORTING_VARIABLES) | INDUSTRY_OUTPUT_VARIABLES


@dataclass(frozen=True)
class PlotSpec:
    """Formatting and baseline-comparison rules for one plotted variable."""

    prefix: str = ""
    suffix: str = ""
    relative_function: Callable = rate_difference
    relative_label: str = "% change from Baseline"


_MONETARY_PLOT_SPEC = PlotSpec(prefix="£", suffix="B")
_RATE_PLOT_SPEC = PlotSpec(
    prefix="", suffix="%", relative_function=absolute_difference, relative_label="difference from Baseline (pp)"
)
_INDEX_PLOT_SPEC = PlotSpec(
    prefix="",
    suffix="index (base=1)",
    relative_function=absolute_difference,
    relative_label="difference from Baseline (index points)",
)
_FRACTION_PLOT_SPEC = PlotSpec(
    prefix="",
    suffix="fraction",
    relative_function=absolute_difference,
    relative_label="difference from Baseline (fraction)",
)


_PLOT_SPEC_OVERRIDES = {
    # Percentage, rate, and index variables.
    "Unemployment Rate": _RATE_PLOT_SPEC,
    "GDP Growth": _RATE_PLOT_SPEC,
    "CPI": _INDEX_PLOT_SPEC,
    "CPI YoY % change": _RATE_PLOT_SPEC,
    "Government Debt / GDP": _RATE_PLOT_SPEC,
    "Government Debt / GDP_nominal": _RATE_PLOT_SPEC,
    "inflation": _RATE_PLOT_SPEC,
    "CPI Level": _INDEX_PLOT_SPEC,
    "Sector Price Index Electricity": _INDEX_PLOT_SPEC,
    "Sector Price Index Gas": _INDEX_PLOT_SPEC,
    "Sector Price Index Oil": _INDEX_PLOT_SPEC,
    "GDP Deflator": _INDEX_PLOT_SPEC,
    "Retrofitted Housing Proportion": _RATE_PLOT_SPEC,
    "Household Insolvency Rate": _RATE_PLOT_SPEC,
    "Vacancy rate": _RATE_PLOT_SPEC,
    "HM housing vacancy rate": _RATE_PLOT_SPEC,
    "Central Bank Policy Rate": _RATE_PLOT_SPEC,
    "Deficit Risk Premium (pp)": PlotSpec(
        prefix="", suffix="pp", relative_function=absolute_difference, relative_label="difference from Baseline (pp)"
    ),
    "Bank new loans fraction firms": _FRACTION_PLOT_SPEC,
    "Bank new loans fraction households consumption": _FRACTION_PLOT_SPEC,
    "Bank new loans fraction mortgages": _FRACTION_PLOT_SPEC,
    "Firm average work effort": _FRACTION_PLOT_SPEC,
    # Monetary variables.
    "GDP_nominal": _MONETARY_PLOT_SPEC,
    "GDP_real": _MONETARY_PLOT_SPEC,
    "Wages": _MONETARY_PLOT_SPEC,
    "Government Debt_nominal": _MONETARY_PLOT_SPEC,
    "Government Debt_real": _MONETARY_PLOT_SPEC,
    "Government Revenue_nominal": _MONETARY_PLOT_SPEC,
    "Government Revenue_real": _MONETARY_PLOT_SPEC,
    "Government Deficit_nominal": _MONETARY_PLOT_SPEC,
    "Government Deficit_real": _MONETARY_PLOT_SPEC,
    "Taxes Paid on Production": _MONETARY_PLOT_SPEC,
    "Government Consumption": _MONETARY_PLOT_SPEC,
    "Household Income_nominal": _MONETARY_PLOT_SPEC,
    "Household Income_real": _MONETARY_PLOT_SPEC,
    "Household Consumption_nominal": _MONETARY_PLOT_SPEC,
    "Household Consumption_real": _MONETARY_PLOT_SPEC,
    "Household Target Consumption_nominal": _MONETARY_PLOT_SPEC,
    "Household Target Consumption_real": _MONETARY_PLOT_SPEC,
    "Household Realised Consumption_nominal": _MONETARY_PLOT_SPEC,
    "Household Realised Consumption_real": _MONETARY_PLOT_SPEC,
    "Household Investment_nominal": _MONETARY_PLOT_SPEC,
    "Household Investment_real": _MONETARY_PLOT_SPEC,
    "Household Target Investment_nominal": _MONETARY_PLOT_SPEC,
    "Household Target Investment_real": _MONETARY_PLOT_SPEC,
    "Household Realised Investment_nominal": _MONETARY_PLOT_SPEC,
    "Household Realised Investment_real": _MONETARY_PLOT_SPEC,
    "Household Extra Investment_nominal": _MONETARY_PLOT_SPEC,
    "Household Extra Investment_real": _MONETARY_PLOT_SPEC,
    "Household Consumption Electricity_nominal": _MONETARY_PLOT_SPEC,
    "Household Consumption Electricity_real": _MONETARY_PLOT_SPEC,
    "Household Consumption Gas_nominal": _MONETARY_PLOT_SPEC,
    "Household Consumption Gas_real": _MONETARY_PLOT_SPEC,
    "Household Consumption Oil_nominal": _MONETARY_PLOT_SPEC,
    "Household Consumption Oil_real": _MONETARY_PLOT_SPEC,
    "Household Debt Total_nominal": _MONETARY_PLOT_SPEC,
    "Household Debt Total_real": _MONETARY_PLOT_SPEC,
    "Consumption Loan Debt": _MONETARY_PLOT_SPEC,
    "Mortgage Debt": _MONETARY_PLOT_SPEC,
    "Household Wealth Total_nominal": _MONETARY_PLOT_SPEC,
    "Household Wealth Total_real": _MONETARY_PLOT_SPEC,
    "Household Property Wealth_nominal": _MONETARY_PLOT_SPEC,
    "Household Property Wealth_real": _MONETARY_PLOT_SPEC,
    "Household Real Assets_nominal": _MONETARY_PLOT_SPEC,
    "Household Real Assets_real": _MONETARY_PLOT_SPEC,
    "Household Savings_nominal": _MONETARY_PLOT_SPEC,
    "Household Savings_real": _MONETARY_PLOT_SPEC,
    "Bank equity": _MONETARY_PLOT_SPEC,
    "Bank total outstanding loans": _MONETARY_PLOT_SPEC,
    "Firm deposits": _MONETARY_PLOT_SPEC,
    "Target mortgages": _MONETARY_PLOT_SPEC,
    "Received mortgages": _MONETARY_PLOT_SPEC,
    "Imports": _MONETARY_PLOT_SPEC,
    "Exports": _MONETARY_PLOT_SPEC,
    "Sales": _MONETARY_PLOT_SPEC,
    "Gross Output": _MONETARY_PLOT_SPEC,
    "Used Input Costs": _MONETARY_PLOT_SPEC,
    "Bought Input Costs": _MONETARY_PLOT_SPEC,
    "Operating Surplus": _MONETARY_PLOT_SPEC,
    "Profits": _MONETARY_PLOT_SPEC,
    "Capital Bought": _MONETARY_PLOT_SPEC,
    "Firm target production": _MONETARY_PLOT_SPEC,
    "Firm realised production": _MONETARY_PLOT_SPEC,
    "Firm estimated demand": _MONETARY_PLOT_SPEC,
    "Firm realised demand": _MONETARY_PLOT_SPEC,
    # Series whose existing labels use counts or price units rather than £B.
    "C27_to_D351_sales_LCU": PlotSpec(suffix="M"),
    "real_amount_bought_as_capital_goods": PlotSpec(suffix="M"),
    "demand": _MONETARY_PLOT_SPEC,
    "production": _MONETARY_PLOT_SPEC,
    "nominal_amount_sold_in_lcu": _MONETARY_PLOT_SPEC,
    "ind_hh_cons": _MONETARY_PLOT_SPEC,
    "profits": _MONETARY_PLOT_SPEC,
    "prices": _INDEX_PLOT_SPEC,
    "LM desired hires": PlotSpec(prefix="", suffix=""),
    "LM realised hires": PlotSpec(prefix="", suffix=""),
    "LM regular firings": PlotSpec(prefix="", suffix=""),
    "LM total separations": PlotSpec(prefix="", suffix=""),
    "Firm number of employees": PlotSpec(prefix="", suffix=""),
    "Firm desired labour inputs": PlotSpec(prefix="", suffix=""),
    "Firm realised labour inputs": PlotSpec(prefix="", suffix=""),
    "HM houses bought": PlotSpec(prefix="", suffix=""),
    "HM houses newly rented": PlotSpec(prefix="", suffix=""),
    "HM houses rented": PlotSpec(prefix="", suffix=""),
    "HM houses owner-occupied": PlotSpec(prefix="", suffix=""),
    "HM houses unoccupied": PlotSpec(prefix="", suffix=""),
}


def plot_spec(var_name: str) -> PlotSpec:
    """Return plotting metadata, applying the common default when unspecified."""
    return _PLOT_SPEC_OVERRIDES.get(var_name, PlotSpec())


# These mappings remain as compatibility views for callers outside this module.
VAR_PREFIX = {name: plot_spec(name).prefix for name in CUSTOM_OUTPUT_VARIABLES}
VAR_SUFFIX = {name: plot_spec(name).suffix for name in CUSTOM_OUTPUT_VARIABLES}
COL_RELATIVE_FUNCTION_MAPPING = {name: plot_spec(name).relative_function for name in CUSTOM_OUTPUT_VARIABLES}

READABLE_INDUSTRY_VARIABLES = {
    "real_amount_bought_as_capital_goods": "Capital expenditure",
    "demand": "Demand",
    "production": "Production",
    "nominal_amount_sold_in_lcu": "Sales",
    "inflation": "Price Inflation",
    "prices": "Average Price",
    "ind_hh_cons": "Household Consumption",
    "profits": "Profits",
}

READABLE_GLOBAL_VARIABLES = lambda var_name: (
    "C27 to D351 Sales"
    if var_name == "C27_to_D351_sales_LCU"
    else "CPI year-on-year change"
    if var_name == "CPI YoY % change"
    else var_name
)

READABLE_SCENARIOS = {
    "Baseline": "Baseline",
    "CB7_firms_unsub_hh_unsub": "CB7: No Subsidies",
    "CB7_firms_unsub_hh_sub": "CB7: Households Subsidy",
    "CB7_firms_sub_hh_unsub": "CB7: Firms Subsidy",
    "CB7_firms_sub_hh_sub": "CB7: Firms & Households Subsidies",
    "firm_CAPEX_unsub": "Firm CAPEX only: no subsidy",
    "firm_CAPEX_sub": "Firm CAPEX only: with subsidy",
    "firms_CAPEX_unsub": "Firm CAPEX only: no subsidy",
    "firms_CAPEX_sub": "Firm CAPEX only: with subsidy",
    "hh_CAPEX_unsub": "HH CAPEX only: no subsidy",
    "hh_CAPEX_sub": "HH CAPEX only: with subsidy",
    "firms_energy": "Firm energy shock",
    "hh_energy": "Household energy shock",
    "firms_shocks_sub": "Firm shocks: subsidised",
    "firms_shocks_unsub": "Firm shocks: unsubsidised",
    "hh_shocks_sub": "Household shocks: subsidised",
    "hh_shocks_unsub": "Household shocks: unsubsidised",
    "CAPEX_shocks_sub": "CAPEX shocks: subsidised",
    "CAPEX_shocks_unsub": "CAPEX shocks: unsubsidised",
    "CAPEX_shocks_firms_unsub_hh_unsub": "CAPEX shocks: no subsidies",
    "CAPEX_shocks_firms_unsub_hh_sub": "CAPEX shocks: household subsidy",
    "CAPEX_shocks_firms_sub_hh_unsub": "CAPEX shocks: firm subsidy",
    "CAPEX_shocks_firms_sub_hh_sub": "CAPEX shocks: firms & household subsidies",
    "energy_shocks": "Energy shocks",
}


def readable_scenario_name(scenario_name: str) -> str:
    """Return the human-readable scenario label, falling back to the raw name."""
    if scenario_name == "ff_export_phaseout":
        return "Fossil export phase-out"
    phaseout_suffix = "_ff_export_phaseout"
    phaseout = scenario_name.endswith(phaseout_suffix)
    base_name = scenario_name[: -len(phaseout_suffix)] if phaseout else scenario_name
    if base_name in READABLE_SCENARIOS:
        label = READABLE_SCENARIOS[base_name]
    else:
        label = base_name.replace("_", " ").title()
    if phaseout:
        return f"{label}, fossil export phase-out"
    return label


def scenario_colour(scenario_name: str):
    """Return the configured colour, reusing a base scenario colour for variants."""
    readable_name = (
        scenario_name if scenario_name.endswith(", fossil export phase-out") else readable_scenario_name(scenario_name)
    )
    if readable_name in SCENARIO_COLOURS:
        return SCENARIO_COLOURS[readable_name]

    readable_base_name = readable_name.removesuffix(", fossil export phase-out")
    if readable_base_name in SCENARIO_COLOURS:
        return SCENARIO_COLOURS[readable_base_name]

    base_name = scenario_name.removesuffix("_ff_export_phaseout")
    return SCENARIO_COLOURS.get(
        readable_scenario_name(base_name),
        (90 / 250, 90 / 250, 90 / 250),
    )


SCENARIO_COLOURS = {
    "Baseline": (90 / 250, 90 / 250, 90 / 250),  # grey
    "CB7: No Subsidies": (213 / 255, 147 / 255, 153 / 255),  # pink
    "CB7: Firms Subsidy": (113 / 255, 66 / 255, 255 / 255),  # dark purple
    "CB7: Households Subsidy": (184 / 255, 160 / 255, 255 / 255),  # light purple
    "CB7: Firms & Households Subsidies": (255 / 255, 172 / 255, 0 / 255),  # dark yellow
    "Firm CAPEX only: no subsidy": (140 / 255, 140 / 255, 140 / 255),
    "Firm CAPEX only: with subsidy": (113 / 255, 66 / 255, 255 / 255),
    "HH CAPEX only: no subsidy": (160 / 255, 160 / 255, 160 / 255),
    "HH CAPEX only: with subsidy": (184 / 255, 160 / 255, 255 / 255),
    "Firm energy shock": (200 / 255, 100 / 255, 100 / 255),
    "Household energy shock": (140 / 255, 190 / 255, 150 / 255),
    "Firm shocks: subsidised": (222 / 255, 152 / 255, 90 / 255),
    "Firm shocks: unsubsidised": (213 / 255, 147 / 255, 153 / 255),
    "Household shocks: subsidised": (108 / 255, 182 / 255, 255 / 255),
    "Household shocks: unsubsidised": (155 / 255, 120 / 255, 255 / 255),
    "CAPEX shocks: subsidised": (255 / 255, 172 / 255, 0 / 255),
    "CAPEX shocks: unsubsidised": (255 / 255, 206 / 255, 86 / 255),
    "CAPEX shocks: no subsidies": (140 / 255, 140 / 255, 140 / 255),
    "CAPEX shocks: household subsidy": (184 / 255, 160 / 255, 255 / 255),
    "CAPEX shocks: firm subsidy": (113 / 255, 66 / 255, 255 / 255),
    "CAPEX shocks: firms & household subsidies": (255 / 255, 172 / 255, 0 / 255),
    "Energy shocks": (90 / 255, 150 / 255, 90 / 255),
}


def relative_str(var_name):
    return plot_spec(var_name).relative_label


def resolve_results_dirs(results_folder: str | Path):
    """Accept either the project results root or the raw_results directory."""
    results_folder = Path(results_folder)

    if (results_folder / "raw_results").exists():
        return results_folder / "raw_results", results_folder

    if results_folder.name == "raw_results":
        return results_folder, results_folder.parent

    return results_folder, results_folder


def _read_combined_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)


def read_all_experiments(results_folder: Path, max_workers: int | None = None):
    """
    Read all csv files in nested results folder.

    Args:
        results_folder: str - path to results, must contain scenario folders with run csvs
        max_workers: optional thread-pool size for CSV reads

    Result:
        scenarios: dict[scenario_name: dict[run_number: dataframe]]

    """
    results_folder = Path(results_folder)
    scenario_folders = [p.name for p in sorted(results_folder.iterdir()) if p.is_dir()]

    jobs: list[tuple[str, str, Path]] = []
    for folder in scenario_folders:
        folder_path = results_folder / folder
        for file in sorted(folder_path.iterdir()):
            if not file.is_file() or file.suffix.lower() != ".csv":
                continue

            pattern = rf"(?:{re.escape(folder)}_)?exp(\d+)_combined_data\.csv$"
            if folder == "Baseline":
                pattern = r"(?:Baseline_)?exp(\d+)_combined_data\.csv$"

            m = re.match(pattern, file.name)
            if m:
                jobs.append((folder, m.group(1), folder_path / file.name))

    scenarios: dict[str, dict[str, pd.DataFrame]] = {k: {} for k in scenario_folders}
    if not jobs:
        return {}

    workers = _default_max_workers() if max_workers is None else max(1, int(max_workers))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_read_combined_csv, path): (folder, run_id) for folder, run_id, path in jobs}
        for future in as_completed(futures):
            folder, run_id = futures[future]
            scenarios[folder][run_id] = future.result()

    return {k: v for k, v in scenarios.items() if v}


def absolute_runs_by_sceanrio(scenarios: dict[str, dict[int, pd.DataFrame]]):
    """
    For each scenario combines dataframes with new index level = 'Seed'.

    Args:
        scenarios: dict[str, dict[int, pd.DataFrame]] - {scenario_name: {run_number: df}}

    Returns:
        {scenario_name: combined_dfs}
    """
    absolute_scenarios = {}
    for scenario, runs in scenarios.items():
        combined = pd.concat([*runs.values()], keys=[int(run) for run in runs.keys()], names=["Seed", "Time"])
        available = [column for column in combined.columns if column[1] in COL_RELATIVE_FUNCTION_MAPPING]
        if not available:
            raise ValueError(f"No plottable variables found in {scenario} results.")
        missing = sorted(set(COL_RELATIVE_FUNCTION_MAPPING) - {column[1] for column in available})
        if missing:
            print(
                f"Warning: {scenario}: skip variables not present in results: {', '.join(missing)}",
                file=sys.stderr,
            )
        absolute_scenarios[scenario] = combined.loc[:, available]
    return absolute_scenarios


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

        columns_to_plot &= baseline_cols & shock_cols
        if not columns_to_plot:
            raise ValueError(f"No common plottable variables between Baseline and {shock_name}, seed={run}.")

        # Convert variable names to (var_level, var_name) tuples for dataframe indexing.
        columns_to_plot = [
            col_tuple
            for col_tuple in baseline.columns
            if col_tuple[1] in columns_to_plot and col_tuple in shock.columns
        ]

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


def plot_line(
    results_path: Path,
    scenario_data: pd.DataFrame,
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
        scenario_data: dataframe of all runs and all vars
        scenario_name: str - name for labels/title
        var_name: str - filter data & set labels/title
        relative: bool - whether the data being passed is relative to baseline or absolute
        central_line: str - name of estimator function to use for plotting central line
        confidence_intervals: list of integers used as quantiles for confidence intervals
    """

    # filter data to relevant variable & rename (var_level, var_name) = 'variable'
    scenario_data = scenario_data.loc[:, [pd.IndexSlice["Global", var_name]]]
    scenario_data.columns = pd.Index(["value"])
    scenario_data = scenario_data.reset_index()

    # Reindex & drop differentiating 'Seed' for seaborn estimator func
    seaborn_data = scenario_data.copy().drop("Seed", axis=1)

    if confidence_intervals == None:
        confidence_intervals = [10, 90]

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
        color=scenario_colour(scenario_name),
        errorbar=seaborn_ci,
        estimator=central_line,
        label=scenario_name,
        ax=ax,
    )

    # Add optional second set of error_bars
    if manual_ci:
        ax.fill_between(
            ci_data.index,
            ci_data[f"q{manual_ci[0]}"],
            ci_data[f"q{manual_ci[1]}"],
            color=scenario_colour(scenario_name),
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

    # Create Labels
    var_str = READABLE_GLOBAL_VARIABLES(var_name)  # readable variable info

    if relative:
        # add readable description of shock relative to baseline
        rel_str = relative_str(var_name)
        y_axis = var_str + f" ({rel_str})"
        var_str += " relative to Baseline"
    else:
        y_axis = var_str + f" ({VAR_PREFIX[var_name]}{VAR_SUFFIX[var_name]})"

    title = var_str
    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)))
    style_plot_axes(g, "Date", y_axis, title)
    add_bottom_legend(g, fig)

    save_plot(fig, results_path, var_name)


def plot_industry_line(
    results_path: Path,
    scenario_data: pd.DataFrame,
    scenario_name: str,
    industry_code: str,
    var_name: str,
    relative: bool = False,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    """Line chart for one industry-level series (median + CI across seeds)."""
    column = (industry_code, var_name)
    if column not in scenario_data.columns:
        return

    scenario_data = scenario_data.loc[:, [pd.IndexSlice[industry_code, var_name]]]
    scenario_data.columns = pd.Index(["value"])
    scenario_data = scenario_data.reset_index()
    seaborn_data = scenario_data.copy().drop("Seed", axis=1)

    if confidence_intervals is None:
        confidence_intervals = [10, 90]
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    fig, ax = plt.subplots(figsize=(12, 5))
    g = sns.lineplot(
        data=seaborn_data,
        x="Time",
        y="value",
        color=scenario_colour(scenario_name),
        errorbar=seaborn_ci,
        estimator=central_line,
        label=scenario_name,
        ax=ax,
    )

    if scenario_name != "Baseline":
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

    industry_label = INDUSTRIES.get(industry_code, industry_code)
    var_str = f"{READABLE_INDUSTRY_VARIABLES.get(var_name, var_name)} ({industry_label})"
    if relative:
        y_axis = var_str + f" ({relative_str(var_name)})"
        var_str += " relative to Baseline"
    else:
        y_axis = var_str + f" ({VAR_PREFIX[var_name]}{VAR_SUFFIX[var_name]})"

    title = var_str
    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)))
    style_plot_axes(g, "Date", y_axis, title)
    add_bottom_legend(g, fig)
    save_plot(fig, results_path, f"{industry_code}_{var_name}")


def plot_price_lines(
    results_path: Path,
    scenario_data: pd.DataFrame,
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
        scenario_data: dataframe of all runs and all vars
        scenario_name: str - name for labels/title
        relative: bool - whether the data being passed is relative to baseline or absolute
        central_line: str - name of estimator function to use for plotting central line
        confidence_intervals: list of integers used as quantiles for confidence intervals
    """

    # Coal, petroleum, and electricity. ONS also has a separate gas supply column.
    codes = _industries_with_variable(scenario_data, "prices", _ENERGY_PRICE_CODES)
    if not codes:
        return
    labels = [INDUSTRIES.get(code, code) for code in codes]
    scenario_data = scenario_data.loc[:, pd.IndexSlice[codes, "prices"]]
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
    scenario_data["Industry"] = scenario_data["Industry"].replace(INDUSTRIES)

    if confidence_intervals == None:
        confidence_intervals = [10, 90]

    # define seaborn errorbars method
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    manual_ci = None
    # define optional second set of error bars
    if len(confidence_intervals) == 4:
        # get remaining CI limits
        manual_ci = sorted(confidence_intervals)[1:-1]  # inner two quantiles
        # calculate upper and lower quantiles for manual CIs from raw data
        ci_data = scenario_data.groupby(["Time", "Industry"])["value"].agg(
            [(f"q{i}", lambda x, _i=i: x.quantile(_i / 100)) for i in manual_ci]
        )

    fig, ax = plt.subplots(figsize=(12, 5))

    # plot seaborn line with automated estimator & CIs
    g = sns.lineplot(
        data=scenario_data,
        x="Time",
        y="value",
        hue="Industry",
        palette=[_ENERGY_PRICE_COLOURS[code] for code in codes],
        hue_order=labels,
        errorbar=seaborn_ci,
        estimator=central_line,
        ax=ax,
    )
    ax.plot([], [], color="0.35", label=scenario_name)

    # Add optional second set of error_bars
    if manual_ci:
        for code, colour in zip(codes, [_ENERGY_PRICE_COLOURS[code] for code in codes]):
            label = INDUSTRIES.get(code, code)
            industry_ci = ci_data.xs(label, level="Industry")
            ax.fill_between(
                industry_ci.index,
                industry_ci[f"q{manual_ci[0]}"],
                industry_ci[f"q{manual_ci[1]}"],
                color=colour,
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
    var_str = READABLE_INDUSTRY_VARIABLES["prices"]  # readable variable info

    if relative:
        # add readable description of shock relative to baseline
        rel_str = relative_str("prices")
        y_axis = var_str + f" ({rel_str})"
        var_str += " relative to Baseline"
    else:
        y_axis = var_str + f" ({VAR_PREFIX['prices']}{VAR_SUFFIX['prices']})"

    title = var_str
    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)))
    style_plot_axes(g, "Date", y_axis, title)
    add_bottom_legend(g, fig)

    save_plot(fig, results_path, "energy_prices")


def plot_comparison_bar(
    results_path: Path,
    scenarios_data: dict[str, pd.DataFrame],
    var_name: str,
    central_line="median",
    confidence_intervals: list | None = None,
):
    """
    Plot & save bar chart of all scenarios (relative to baseline) side by side for CB5, CB6, CB7 periods
        with deafult confidence intervals q10-q90 and descriptive labels & title.

    Args:
        results_path: Path - Path for relevant plot folder
        scenarios_data: dataframe of all scenarios, all runs and all vars by CB period
        var_name: str - filter data & set labels/title
        central_line: str - name of estimator function to use for plotting central line
    """
    scenario_order = list(scenarios_data.keys())

    # Combine all scenario dataframes into one dataframe with new index level = 'Scenario'
    scenarios_data = pd.concat(
        [*scenarios_data.values()],
        keys=[readable_scenario_name(s) for s in scenario_order],
        names=["Scenario", "Seed", "Carbon Budget Period"],
        # filter data by variable & rename (var_level, var_name)='value'
    ).loc[:, [pd.IndexSlice["Global", var_name]]]
    scenarios_data.columns = pd.Index(["value"])

    # Reindex & drop differentiating 'Seed' for seaborn estimator func
    seaborn_data = scenarios_data.reset_index().drop("Seed", axis=1)

    if confidence_intervals == None:
        confidence_intervals = [10, 90]

    # define seaborn errorbars method
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    scenario_names = [s for s in scenario_order if s != "Baseline"]
    hue_order = [readable_scenario_name(s) for s in scenario_names]
    palette = [scenario_colour(s) for s in scenario_names]

    fig, ax = plt.subplots(figsize=(12, 5))

    # Plot seaborn bar chart by CB Period & scenario with confidence intervals 10-90
    g = sns.barplot(
        seaborn_data,
        x="Carbon Budget Period",
        y="value",
        hue="Scenario",
        hue_order=hue_order,
        palette=palette,
        errorbar=seaborn_ci,
        estimator=central_line,
        ax=ax,
    )

    for c in g.containers:
        for i, r in enumerate(c):
            val = c.datavalues[i]
            if np.isnan(val):
                continue
            label = "%.1f%%" % val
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

    # Create labels
    var_str = READABLE_GLOBAL_VARIABLES(var_name)  # readable variable info
    var_str += " relative to Baseline"
    y_axis = var_str + f" ({relative_str(var_name)})"

    # Create title from readable strings
    title = f"{var_str}\nComparison of Scenarios at each Carbon Budget Period"
    style_plot_axes(g, "Carbon Budget Period", y_axis, title)
    add_bottom_legend(g, fig)

    save_plot(fig, results_path, var_name)


def plot_cb7_industry_bar(
    results_path,
    scenario_data: pd.DataFrame,
    scenario_name: str,
    var_name: str,
    relative: bool = True,
    central_line="median",
    confidence_intervals: list | None = None,
    n_industries=10,
):
    # filter by variable name and CB7
    industry_data = scenario_data.loc[
        pd.IndexSlice[:, "CB7: 2038 Q1 - 2042 Q4"], pd.IndexSlice[:, var_name]
    ].reset_index()

    industry_data.columns = industry_data.columns.droplevel(level=1)

    industry_data.drop("Carbon Budget Period", axis=1, inplace=True)

    # Reformat data wide to long and drop differentiating 'Seed'
    seaborn_data = (
        industry_data.reset_index()
        .melt(id_vars=["Seed"], value_vars=list(set(industry_data.columns) - {"Seed"}), var_name="Industry")
        .reset_index()
        .drop("Seed", axis=1)
    )
    seaborn_data["Industry"] = seaborn_data["Industry"].replace(INDUSTRIES)

    if confidence_intervals == None:
        confidence_intervals = [10, 90]

    # define seaborn errorbars method
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    fig, ax = plt.subplots(figsize=(12, 5))

    # Calculate order of industries
    ordered_industries = (
        industry_data.drop("Seed", axis=1)
        .median(axis=0)  # series of meadian CB7 values indexed by industry code
        .abs()
        .sort_values(ascending=False)  # sort by meadian CB7 values
        .index.map(INDUSTRIES)  # get industry codes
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
        color=scenario_colour(scenario_name),
        errorbar=seaborn_ci,
        order=ordered_industries,
        estimator=central_line,
        ax=ax,
    )

    if relative:
        label_func = lambda v: ("%.1f%%" % v)
    else:
        scale = 1e-6 if VAR_SUFFIX[var_name] == "M" else 1e-9 if VAR_SUFFIX[var_name] == "B" else 1
        label_func = lambda v: VAR_PREFIX[var_name] + ("%.1f" % (v * scale)) + VAR_SUFFIX[var_name]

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

    # Create labels
    var_str = f"{READABLE_INDUSTRY_VARIABLES.get(var_name, var_name)}"  # readable variable info

    if relative:
        # add readable description of shock relative to baseline
        rel_str = relative_str(var_name)
        y_axis = var_str + f" ({rel_str})"
        var_str += " relative to Baseline"
    else:
        y_axis = var_str + f" ({VAR_PREFIX.get(var_name, '')}{VAR_SUFFIX.get(var_name, '')})"

    ind_str = "industries" if n_industries is None else f"top {n_industries} industries"
    # Create title
    title = f"{var_str}\nCB7 period average, across {ind_str}"
    ax.plot([], [], color=scenario_colour(scenario_name), label=scenario_name)
    style_plot_axes(g, "Industry", y_axis, title)
    add_bottom_legend(g, fig)

    fig.tight_layout(rect=(0, 0.22, 1, 1))
    save_plot(fig, results_path, var_name)


def line_plot_tasks(
    scenario_plots_folder: Path,
    frame_key: str,
    scenarios_data: dict[str, pd.DataFrame],
    scenario_name: str,
    relative: bool,
    confidence_intervals: list | None = None,
) -> list[tuple]:
    if scenario_name not in scenarios_data:
        return []
    df = scenarios_data[scenario_name]
    readable = readable_scenario_name(scenario_name)
    path = str(scenario_plots_folder)
    return [
        ("line", path, frame_key, readable, var_name, relative, confidence_intervals)
        for var_level, var_name in df.columns
        if var_level == "Global"
    ]


def industry_bar_plot_tasks(
    scenario_plots_folder: Path,
    frame_key: str,
    scenarios_data: dict[str, pd.DataFrame],
    scenario_name: str,
    relative: bool,
    confidence_intervals: list | None = None,
) -> list[tuple]:
    if scenario_name not in scenarios_data:
        return []
    df = scenarios_data[scenario_name]
    readable = readable_scenario_name(scenario_name)
    path = str(scenario_plots_folder)
    industry_vars = list(
        dict.fromkeys(var_name for var_level, var_name in df.columns if var_level != "Global" and var_name != "prices")
    )
    return [
        ("industry_bar", path, frame_key, readable, var_name, relative, confidence_intervals)
        for var_name in industry_vars
    ]


def all_line_plots(
    scenario_plots_folder: Path,
    scenarios_data: dict[str, pd.DataFrame],
    scenario_name: str,
    relative: bool,
    confidence_intervals: list | None = None,
):
    """Sequential helper kept for callers that plot one scenario at a time."""
    if scenario_name not in scenarios_data:
        return
    df = scenarios_data[scenario_name]
    for var_level, var_name in df.columns:
        if var_level != "Global":
            continue
        plot_line(
            results_path=scenario_plots_folder,
            scenario_data=df,
            scenario_name=readable_scenario_name(scenario_name),
            var_name=var_name,
            relative=relative,
            confidence_intervals=confidence_intervals,
        )


def all_industry_bar_plots(
    scenario_plots_folder: Path,
    scenarios_data: dict[str, pd.DataFrame],
    scenario_name: str,
    relative: bool,
    confidence_intervals: list | None = None,
):
    """Sequential helper kept for callers that plot one scenario at a time."""
    if scenario_name not in scenarios_data:
        return
    df = scenarios_data[scenario_name]
    industry_vars = list(
        dict.fromkeys(var_name for var_level, var_name in df.columns if var_level != "Global" and var_name != "prices")
    )
    for var_name in industry_vars:
        plot_cb7_industry_bar(
            results_path=scenario_plots_folder,
            scenario_data=df,
            scenario_name=readable_scenario_name(scenario_name),
            var_name=var_name,
            relative=relative,
            confidence_intervals=confidence_intervals,
        )


def produce_plots(results_folder: str, max_workers: int | None = None):
    sns.set_style("whitegrid")

    results_folder = Path(results_folder)
    data_folder, plot_root = resolve_results_dirs(results_folder)
    workers = _default_max_workers() if max_workers is None else max(1, int(max_workers))

    if not data_folder.exists():
        raise FileNotFoundError(f"Could not find results folder: {data_folder}")

    scenario_data = read_all_experiments(data_folder, max_workers=workers)
    if not scenario_data:
        raise ValueError(f"No experiment data found in {data_folder}")

    absolute_scenarios = absolute_runs_by_sceanrio(scenario_data)
    relative_scenarios = relative_runs_by_scenario(scenario_data)
    absolute_scenarios_by_period = {s: agg_by_cb_periods(df) for s, df in absolute_scenarios.items()}
    relative_scenarios_by_period = {s: agg_by_cb_periods(df) for s, df in relative_scenarios.items()}

    if not relative_scenarios_by_period:
        raise ValueError(f"No relative scenario data found in {data_folder}")

    frames: dict = {}
    tasks: list[tuple] = []

    for scenario in scenario_data.keys():
        scenario_plots_folder = plot_root / "plots" / scenario

        plot_folders = ["global", "industry"]
        data_folders = ["absolute"]
        if scenario != "Baseline":
            data_folders.append("relative")

        for d, p in product(data_folders, plot_folders):
            os.makedirs(scenario_plots_folder / d / p, exist_ok=True)

        abs_key = ("absolute", scenario)
        if scenario in absolute_scenarios:
            frames[abs_key] = absolute_scenarios[scenario]
            tasks.extend(
                line_plot_tasks(
                    scenario_plots_folder / "absolute" / "global",
                    abs_key,
                    absolute_scenarios,
                    scenario,
                    relative=False,
                )
            )
            tasks.append(
                (
                    "price",
                    str(scenario_plots_folder / "absolute" / "industry"),
                    abs_key,
                    readable_scenario_name(scenario),
                    False,
                    None,
                )
            )
            for code in _industries_with_variable(absolute_scenarios[scenario], "profits", _ELECTRICITY_PROFIT_CODES):
                tasks.append(
                    (
                        "industry_line",
                        str(scenario_plots_folder / "absolute" / "industry"),
                        abs_key,
                        readable_scenario_name(scenario),
                        code,
                        "profits",
                        False,
                        None,
                    )
                )

        abs_period_key = ("absolute_period", scenario)
        if scenario in absolute_scenarios_by_period:
            frames[abs_period_key] = absolute_scenarios_by_period[scenario]
            tasks.extend(
                industry_bar_plot_tasks(
                    scenario_plots_folder / "absolute" / "industry",
                    abs_period_key,
                    absolute_scenarios_by_period,
                    scenario,
                    relative=False,
                )
            )

        if scenario != "Baseline":
            rel_key = ("relative", scenario)
            if scenario in relative_scenarios:
                frames[rel_key] = relative_scenarios[scenario]
                tasks.extend(
                    line_plot_tasks(
                        scenario_plots_folder / "relative" / "global",
                        rel_key,
                        relative_scenarios,
                        scenario,
                        relative=True,
                    )
                )
                tasks.append(
                    (
                        "price",
                        str(scenario_plots_folder / "relative" / "industry"),
                        rel_key,
                        readable_scenario_name(scenario),
                        True,
                        None,
                    )
                )
                for code in _industries_with_variable(
                    relative_scenarios[scenario], "profits", _ELECTRICITY_PROFIT_CODES
                ):
                    tasks.append(
                        (
                            "industry_line",
                            str(scenario_plots_folder / "relative" / "industry"),
                            rel_key,
                            readable_scenario_name(scenario),
                            code,
                            "profits",
                            True,
                            None,
                        )
                    )

            rel_period_key = ("relative_period", scenario)
            if scenario in relative_scenarios_by_period:
                frames[rel_period_key] = relative_scenarios_by_period[scenario]
                tasks.extend(
                    industry_bar_plot_tasks(
                        scenario_plots_folder / "relative" / "industry",
                        rel_period_key,
                        relative_scenarios_by_period,
                        scenario,
                        relative=True,
                    )
                )

    comparison_root = plot_root / "plots" / "scenario_comparison_bars"
    cb7_ff_export_phaseout_root = comparison_root / "CB7_ff_export_phaseout"
    cb7_no_ff_export_phaseout_root = comparison_root / "CB7_no_ff_export_phaseout"
    all_scenarios_root = comparison_root / "all_scenarios"
    os.makedirs(cb7_ff_export_phaseout_root, exist_ok=True)
    os.makedirs(cb7_no_ff_export_phaseout_root, exist_ok=True)
    os.makedirs(all_scenarios_root, exist_ok=True)

    global_cols = [
        var_name
        for var_level, var_name in next(iter(relative_scenarios_by_period.values())).columns
        if var_level == "Global"
    ]

    cb7_ff_export_phaseout_scenarios = {
        scenario: data
        for scenario, data in relative_scenarios_by_period.items()
        if scenario.startswith("CB7") and scenario.endswith("_ff_export_phaseout")
    }
    if cb7_ff_export_phaseout_scenarios:
        frames["comparison_cb7_ff_export_phaseout"] = cb7_ff_export_phaseout_scenarios
        tasks.extend(
            (
                "comparison_bar",
                str(cb7_ff_export_phaseout_root),
                "comparison_cb7_ff_export_phaseout",
                var_name,
                None,
            )
            for var_name in global_cols
        )

    cb7_no_ff_export_phaseout_scenarios = {
        scenario: data
        for scenario, data in relative_scenarios_by_period.items()
        if scenario.startswith("CB7") and not scenario.endswith("_ff_export_phaseout")
    }
    if cb7_no_ff_export_phaseout_scenarios:
        frames["comparison_cb7_no_ff_export_phaseout"] = cb7_no_ff_export_phaseout_scenarios
        tasks.extend(
            (
                "comparison_bar",
                str(cb7_no_ff_export_phaseout_root),
                "comparison_cb7_no_ff_export_phaseout",
                var_name,
                None,
            )
            for var_name in global_cols
        )

    frames["comparison_all"] = relative_scenarios_by_period
    tasks.extend(
        ("comparison_bar", str(all_scenarios_root), "comparison_all", var_name, None) for var_name in global_cols
    )

    _run_plot_tasks(tasks, frames, max_workers=workers)
    print("All plots: Done")


if __name__ == "__main__":
    results_path = sys.argv[1] if len(sys.argv) > 1 else "output/WAS_CB7_v7"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    produce_plots(results_path, max_workers=workers)
