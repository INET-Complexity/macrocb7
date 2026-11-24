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
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from macromodel.utils_cb7.custom_shallow_output import (
    GOVERNMENT_REVENUE_SOURCES,
    REPORTING_VARIABLES,
)

_WORKER_FRAMES: dict | None = None


def _default_max_workers() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def _init_plot_worker(frames: dict) -> None:
    """Configure Agg backend and share precomputed frames once per process."""
    global _WORKER_FRAMES
    matplotlib.use("Agg")
    _editorial_type()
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
    elif kind in ("price", "price_gap"):
        _, path, frame_key, scenario_name, relative, confidence_intervals = task
        plot_price_lines(
            results_path=Path(path),
            scenario_data=frames[frame_key],
            scenario_name=scenario_name,
            relative=relative,
            level_gap=kind == "price_gap",
            confidence_intervals=confidence_intervals,
        )
    elif kind in ("industry_line", "industry_gap_line"):
        _, path, frame_key, scenario_name, industry_code, var_name, relative, confidence_intervals = task
        plot_industry_line(
            results_path=Path(path),
            scenario_data=frames[frame_key],
            scenario_name=scenario_name,
            industry_code=industry_code,
            var_name=var_name,
            relative=relative,
            level_gap=kind == "industry_gap_line",
            confidence_intervals=confidence_intervals,
        )
    elif kind in ("industry_bar", "industry_gap_bar"):
        _, path, frame_key, scenario_name, var_name, relative, confidence_intervals = task
        plot_cb7_industry_bar(
            results_path=Path(path),
            scenario_data=frames[frame_key],
            scenario_name=scenario_name,
            var_name=var_name,
            relative=relative,
            level_gap=kind == "industry_gap_bar",
            confidence_intervals=confidence_intervals,
        )
    elif kind == "overlay_line":
        _, path, baseline_key, scenario_key, scenario_name, var_name, confidence_intervals = task
        plot_overlay_line(
            results_path=Path(path),
            baseline_data=frames[baseline_key],
            scenario_data=frames[scenario_key],
            scenario_name=scenario_name,
            var_name=var_name,
            confidence_intervals=confidence_intervals,
        )
    elif kind == "overlay_industry_line":
        _, path, baseline_key, scenario_key, scenario_name, industry_code, var_name, confidence_intervals = task
        plot_overlay_line(
            results_path=Path(path),
            baseline_data=frames[baseline_key],
            scenario_data=frames[scenario_key],
            scenario_name=scenario_name,
            var_name=var_name,
            industry_code=industry_code,
            confidence_intervals=confidence_intervals,
        )
    elif kind == "overlay_price":
        _, path, baseline_key, scenario_key, scenario_name, confidence_intervals = task
        plot_overlay_price_lines(
            results_path=Path(path),
            baseline_data=frames[baseline_key],
            scenario_data=frames[scenario_key],
            scenario_name=scenario_name,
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
    elif kind == "spending_stack":
        _, path, frame_key, scenario_name = task
        plot_government_spending(
            results_path=Path(path),
            scenario_data=frames[frame_key],
            scenario_name=scenario_name,
        )
    elif kind == "revenue_stack":
        _, path, frame_key, scenario_name = task
        plot_government_revenue(
            results_path=Path(path),
            scenario_data=frames[frame_key],
            scenario_name=scenario_name,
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

# Short ticks, with the quarter range on a second line so it does not collide with the label.
CB_PERIOD_RANGES = {
    "CB5": "2028 Q1–2032 Q4",
    "CB6": "2033 Q1–2037 Q4",
    "CB7": "2038 Q1–2042 Q4",
    "CB8": "2043 Q1–2047 Q4",
}
CB_PERIOD_ORDER = ("CB5", "CB6", "CB7", "CB8")


def plot_filename(name: str) -> str:
    """Convert a variable name into a safe, readable plot filename."""
    return re.sub(r'[<>:"/\\|?*]+', "_", name).strip(" ._") + ".png"


def save_plot(fig, results_path: Path, name: str) -> None:
    results_path.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_path / plot_filename(name))
    plt.close(fig)


def cb_names(date) -> str:
    """Map a quarter to the carbon-budget period used as a bar category."""
    year = date.year
    if year < 2028:
        return "Spin-up"
    if year < 2033:
        return "CB5"
    if year < 2038:
        return "CB6"
    if year < 2043:
        return "CB7"
    if year < 2048:
        return "CB8"
    return "After CB8"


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
# Nominal flows that add up to government spending on the stacked bar.
GOVERNMENT_SPENDING_COMPONENTS = (
    ("Government Consumption", "Consumption"),
    ("Government Social Transfers_nominal", "Social transfers"),
    ("Government Debt Interest_nominal", "Debt interest"),
    ("Government Gilt Redemptions_nominal", "Gilt redemptions"),
)
_SPENDING_COLOURS = {
    "Consumption": "#1f4e79",
    "Social transfers": "#5b8c5a",
    "Debt interest": "#c47b2b",
    "Gilt redemptions": "#8c4a4a",
}
GOVERNMENT_REVENUE_COMPONENTS = tuple((f"{stem}_nominal", label) for _series, stem, label in GOVERNMENT_REVENUE_SOURCES)
_REVENUE_COLOURS = {
    "Taxes on production": "#4c78a8",
    "VAT": "#f58518",
    "Capital formation taxes": "#54a24b",
    "Corporate taxes": "#e45756",
    "Export taxes": "#72b7b2",
    "Income taxes": "#1f4e79",
    "Employee social insurance": "#b279a2",
    "Employer social insurance": "#ff9da6",
    "Social housing rent": "#9d755d",
}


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
        "wage_bill",
        "employment",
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
    """How to scale and name one series.

    ``scale`` converts stored values into ``unit`` for level charts and for
    absolute gaps. Percent changes are already in percent and are not scaled.
    ``relative_unit`` is the y-axis text on a baseline-comparison chart.
    """

    unit: str = "£ billion"
    scale: float = 1e-9
    relative_function: Callable = rate_difference
    relative_unit: str = "%"


# Fractions stored as 0–1. The level is percent; the gap versus baseline is pp.
_FRACTION = PlotSpec(unit="Percent", scale=100.0, relative_function=absolute_difference, relative_unit="pp")
# Already a percent. The baseline gap stays in percentage points.
_PERCENT = PlotSpec(unit="Percent", scale=1.0, relative_function=absolute_difference, relative_unit="pp")
_PP = PlotSpec(unit="pp", scale=1.0, relative_function=absolute_difference, relative_unit="pp")
_INDEX = PlotSpec(unit="Index", scale=1.0, relative_function=absolute_difference, relative_unit="Index points")
_MILLIONS = PlotSpec(unit="£ million", scale=1e-6)

_PLOT_SPEC_OVERRIDES = {
    "Unemployment Rate": _FRACTION,
    "GDP Growth": _FRACTION,
    "Central Bank Policy Rate": _FRACTION,
    "Retrofitted Housing Proportion": _FRACTION,
    "Household Insolvency Rate": _FRACTION,
    "Vacancy rate": _FRACTION,
    "Bank new loans fraction firms": _FRACTION,
    "Bank new loans fraction households consumption": _FRACTION,
    "Bank new loans fraction mortgages": _FRACTION,
    # Stored as a percent. Baseline charts show the percent change in that ratio.
    "Government Debt / GDP": PlotSpec(unit="Percent", scale=1.0, relative_unit="%"),
    "employment": PlotSpec(unit="Employees", scale=1.0),
    "Deficit Risk Premium (pp)": _PP,
    # Coupon or policy-rate payments, stored in £ like the deficit.
    "Government Debt Interest_nominal": PlotSpec(),
    "Government Debt Interest_real": PlotSpec(),
    "Government Social Transfers_nominal": PlotSpec(),
    "Government Social Transfers_real": PlotSpec(),
    "Government Gilt Redemptions_nominal": PlotSpec(),
    "Government Gilt Redemptions_real": PlotSpec(),
    "CPI Level": _INDEX,
    # Already a percent. The baseline gap is percentage points.
    "CPI YoY % change": _PERCENT,
    "Sector Price Index Electricity": _INDEX,
    "Sector Price Index Gas": _INDEX,
    "Sector Price Index Oil": _INDEX,
    "Firm average work effort": _INDEX,
    # Industry column is prices divided by the first period, not a growth rate.
    "inflation": _INDEX,
    "C27_to_D351_sales_LCU": _MILLIONS,
    "real_amount_bought_as_capital_goods": _MILLIONS,
    "prices": PlotSpec(unit="£", scale=1.0),
}


def plot_spec(var_name: str) -> PlotSpec:
    """Return plotting metadata, applying the common default when unspecified."""
    return _PLOT_SPEC_OVERRIDES.get(var_name, PlotSpec())


COL_RELATIVE_FUNCTION_MAPPING = {name: plot_spec(name).relative_function for name in CUSTOM_OUTPUT_VARIABLES}

READABLE_INDUSTRY_VARIABLES = {
    "real_amount_bought_as_capital_goods": "Capital expenditure",
    "demand": "Demand",
    "production": "Production",
    "nominal_amount_sold_in_lcu": "Sales",
    "wage_bill": "Wage bill",
    "employment": "Employment",
    "inflation": "Price index",
    "prices": "Average price",
    "ind_hh_cons": "Household consumption",
    "profits": "Profits",
}

_TRAILING_UNIT = re.compile(r"\s*\([^)]*\)\s*$")


def display_name(var_name: str) -> str:
    """Series title, with nominal/real called out and no unit in the name."""
    if var_name in READABLE_INDUSTRY_VARIABLES:
        return READABLE_INDUSTRY_VARIABLES[var_name]
    if var_name == "C27_to_D351_sales_LCU":
        return "C27 to D351 sales"
    if var_name == "CPI YoY % change":
        return "CPI year-on-year change"
    valuation = ""
    name = var_name
    if name.endswith("_nominal"):
        valuation = "nominal"
        name = name[: -len("_nominal")]
    elif name.endswith("_real"):
        valuation = "real"
        name = name[: -len("_real")]
    name = _TRAILING_UNIT.sub("", name.replace("_", " ")).strip()
    if valuation:
        return f"{name}, {valuation}"
    return name


def axis_unit(var_name: str, relative: bool) -> str:
    """Y-axis text. The series name stays in the title."""
    spec = plot_spec(var_name)
    return spec.relative_unit if relative else spec.unit


def level_gap_unit(var_name: str) -> str:
    """Unit for a scenario-minus-baseline gap in the series' own terms, not percent."""
    spec = plot_spec(var_name)
    if spec.relative_function is absolute_difference:
        return spec.relative_unit
    return spec.unit


def _comparison_title(series: str, heading: str, relative: bool, level_gap: bool) -> str:
    if level_gap:
        return chart_title(f"{series}, difference from baseline", heading, relative=False)
    return chart_title(series, heading, relative)


def chart_title(series: str, heading: str, relative: bool) -> str:
    if relative:
        series = f"{series}, relative to baseline"
    return f"{series}\n{heading}"


def plotted_scale(var_name: str, relative: bool) -> float:
    """Multiplier that puts plotted values into ``axis_unit``."""
    spec = plot_spec(var_name)
    if relative and spec.relative_function is rate_difference:
        return 1.0
    return spec.scale


def _bar_label(var_name: str, value: float, relative: bool, unit: str | None = None) -> str:
    if unit is None:
        unit = axis_unit(var_name, relative)
    if unit in {"Percent", "%"}:
        return f"{value:.1f}%"
    if unit == "pp":
        return f"{value:.1f}"
    if unit == "£ billion":
        return _signed_money(value, "bn")
    if unit == "£ million":
        return _signed_money(value, "m")
    if unit == "£":
        return _signed_money(value, "")
    if unit in {"Index", "Index points"}:
        return f"{value:.2f}"
    return f"{value:.1f}"


def _signed_money(value: float, suffix: str) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}£{abs(value):.1f}{suffix}"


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
    if scenario_name in SCENARIO_COLOURS:
        return SCENARIO_COLOURS[scenario_name]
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


def _numeric_float_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert a result frame to numeric float values."""
    return frame.apply(pd.to_numeric, errors="coerce").astype(float)


def relative_runs(
    shocks: dict[int, pd.DataFrame],
    baselines: dict[int, pd.DataFrame],
    shock_name: str,
    col_mapping: dict,
    *,
    baselines_are_numeric: bool = False,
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

    requested_columns = set(col_mapping)
    columns_by_run = {}
    missing_baseline: dict[str, list] = {}
    missing_shock: dict[str, list] = {}
    for run in ordered_common_runs:
        baseline_columns = set(baselines[run].columns.get_level_values(level=1))
        shock_columns = set(shocks[run].columns.get_level_values(level=1))
        for col in requested_columns - baseline_columns:
            missing_baseline.setdefault(col, []).append(run)
        for col in requested_columns - shock_columns:
            missing_shock.setdefault(col, []).append(run)
        columns_by_run[run] = requested_columns & baseline_columns & shock_columns

    for col, runs in sorted(missing_baseline.items()):
        print(
            f"Warning: {shock_name} relative_runs: Column {col} not found in baseline dataframe "
            f"for {len(runs)} of {len(ordered_common_runs)} common runs.",
            file=sys.stderr,
        )
    for col, runs in sorted(missing_shock.items()):
        print(
            f"Warning: {shock_name} relative_runs: Column {col} not found in {shock_name} dataframe "
            f"for {len(runs)} of {len(ordered_common_runs)} common runs.",
            file=sys.stderr,
        )

    relative_shocks = {}

    # For each run number calculate df of shock relative to baseline
    for run in ordered_common_runs:
        baseline = baselines[run] if baselines_are_numeric else _numeric_float_frame(baselines[run])
        shock = _numeric_float_frame(shocks[run])

        # Must have matching indices - Time 2014-2050
        if not baseline.index.equals(shock.index):
            raise ValueError("Mismatching Indices")

        run_columns = columns_by_run[run]
        if not run_columns:
            raise ValueError(f"No common plottable variables between Baseline and {shock_name}, seed={run}.")

        # Convert variable names to (var_level, var_name) tuples for dataframe indexing.
        columns_to_plot = [
            col_tuple for col_tuple in baseline.columns if col_tuple[1] in run_columns and col_tuple in shock.columns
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


def industry_level_gaps(absolute_scenarios: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Scenario minus baseline for industry columns, in the stored units."""
    if "Baseline" not in absolute_scenarios:
        return {}
    baseline = absolute_scenarios["Baseline"]
    gaps = {}
    for scenario, shock in absolute_scenarios.items():
        if scenario == "Baseline":
            continue
        columns = [column for column in shock.columns if column[0] != "Global" and column in baseline.columns]
        if not columns:
            continue
        common = shock.index.intersection(baseline.index)
        gaps[scenario] = shock.loc[common, columns] - baseline.loc[common, columns]
    return gaps


def relative_runs_by_scenario(scenarios):

    if "Baseline" not in scenarios:
        raise ValueError(
            "No Basline Scenario found. In order to calculate relative change, please ensure there are results for Baseline scenario."
        )

    numeric_baselines = {run: _numeric_float_frame(frame) for run, frame in scenarios["Baseline"].items()}
    relative_scenarios = {}
    for scenario, runs in scenarios.items():
        if scenario == "Baseline":
            continue
        relative_scenarios[scenario] = relative_runs(
            runs,
            numeric_baselines,
            scenario,
            COL_RELATIVE_FUNCTION_MAPPING,
            baselines_are_numeric=True,
        )
    return relative_scenarios


def agg_by_cb_periods(df):

    df = df.reset_index()

    df[("Carbon Budget Period", "")] = df[("Time", "")].map(cb_names)  # add new time column

    df.drop(("Time", ""), axis=1, inplace=True)

    df = df.loc[df[("Carbon Budget Period", "")].isin(CB_PERIOD_ORDER)]

    df = df.groupby([("Seed", ""), ("Carbon Budget Period", "")]).mean()  # for each run calculate average over each CB

    df.index.names = ["Seed", "Carbon Budget Period"]

    return df


# Georgia is a screen serif in the same spirit as a news-chart headline.
CHART_SERIF = ["Georgia", "Palatino Linotype", "Cambria", "Times New Roman", "DejaVu Serif"]
CHART_SANS = ["Calibri", "Carlito", "Segoe UI", "Arial", "DejaVu Sans"]
TITLE_SIZE = 22
SUBTITLE_SIZE = 13
SUBTITLE_GAP = 8
TITLE_SUBTITLE_GAP = 8
AXIS_LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 12
INK = "#222222"
GRID = "#ebebeb"
SPINE = "#333333"


def _editorial_type() -> None:
    """Serif type and a plain white page, shared by the plot workers."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": CHART_SERIF,
            "font.sans-serif": CHART_SANS,
            "axes.unicode_minus": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": False,
        }
    )


def _new_axes():
    """A wide chart with room around the axes for a left-aligned title."""
    _editorial_type()
    fig, ax = plt.subplots(figsize=(12, 7.2), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.45, w_pad=0.4)
    return fig, ax


def _intervals(confidence_intervals: list | None) -> tuple[tuple[int, int], tuple[int, int] | None]:
    limits = sorted(confidence_intervals or [10, 90])
    outer = (limits[0], limits[-1])
    inner = (limits[1], limits[-2]) if len(limits) == 4 else None
    return outer, inner


# Quarter-start dates. 2050 Q2 is 1 April, so this drops 2050 Q2–Q4.
SERIES_END = pd.Timestamp("2050-04-01")
SERIES_XLIM = (dt.datetime(2014, 1, 1), SERIES_END.to_pydatetime())


def _clip_time_series(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep quarters up to and including 2050 Q1."""
    return frame.loc[frame["Time"] < SERIES_END]


def _scale_frame(frame: pd.DataFrame, var_name: str, relative: bool) -> None:
    scale = plotted_scale(var_name, relative)
    if scale != 1.0:
        frame["value"] = frame["value"] * scale


def _format_time_axis(ax) -> None:
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlabel("")


def _mark_shock(ax, scenario_name: str) -> None:
    if scenario_name == "Baseline":
        return
    # Date numbers, not datetime objects: constrained layout cannot transform those.
    shock = mdates.date2num(dt.datetime(2025, 1, 1))
    ax.axvline(shock, linestyle="--", color="0.45", linewidth=0.8, zorder=0)
    ax.annotate(
        "CCC shock",
        xy=(shock, 0.98),
        xytext=(6, 0),
        textcoords="offset points",
        xycoords=("data", "axes fraction"),
        color="0.45",
        va="top",
        ha="left",
        fontsize=9,
    )


def _legend_below(fig, ax) -> None:
    """Centre the legend under the axes.

    An outside figure legend lets the constrained layout keep it clear of the tick labels.
    Blank title swatches from a seaborn hue or style legend are left out.
    """
    if ax.get_legend() is None:
        return
    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()
    entries = [
        (handle, label)
        for handle, label in zip(handles, labels)
        if not (isinstance(handle, Line2D) and handle.get_linewidth() == 0)
    ]
    if not entries:
        return
    handles, labels = zip(*entries)
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=min(3, len(labels)),
        frameon=False,
        prop={"family": "serif", "size": LEGEND_SIZE},
    )


def _finish(fig, ax, results_path: Path, name: str) -> None:
    """Light spines, a horizontal grid, and a large left-aligned serif title."""
    sns.despine(ax=ax)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color(SPINE)
    ax.tick_params(width=0.6, length=4, pad=6, colors=INK, labelsize=TICK_SIZE)
    for axis_label in (ax.xaxis.label, ax.yaxis.label):
        axis_label.set_fontfamily("serif")
        axis_label.set_fontsize(AXIS_LABEL_SIZE)
        axis_label.set_fontweight("bold")
        axis_label.set_color(INK)
    ax.xaxis.labelpad = 12
    ax.yaxis.labelpad = 14
    for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_fontfamily("serif")
        label.set_fontsize(TICK_SIZE)
        label.set_fontweight("normal")
        label.set_color(INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)

    title = ax.get_title(loc="left") or ax.get_title()
    series, _, subtitle = title.partition("\n")
    ax.set_title("")
    title_artist = ax.set_title(
        series,
        loc="left",
        pad=SUBTITLE_SIZE + 10 if subtitle else 20,
        fontsize=TITLE_SIZE,
        fontfamily="serif",
        fontweight="regular",
        color=INK,
    )
    if subtitle:
        subtitle_artist = ax.text(
            0,
            1,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=SUBTITLE_SIZE,
            fontfamily="sans-serif",
            color=INK,
            clip_on=False,
            gid="subtitle",
            in_layout=False,
        )
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    ylabel_box = ax.yaxis.label.get_window_extent(renderer)
    title_box = title_artist.get_window_extent(renderer)
    x = ylabel_box.x0 / fig.bbox.width
    title_artist.set_transform(fig.transFigure)
    title_artist.set_in_layout(False)
    title_artist.set_horizontalalignment("left")
    title_artist.set_verticalalignment("bottom")
    if subtitle:
        subtitle_box = subtitle_artist.get_window_extent(renderer)
        subtitle_y = axes_box.y1 + SUBTITLE_GAP * fig.dpi / 72
        title_y = subtitle_y + subtitle_box.height + TITLE_SUBTITLE_GAP * fig.dpi / 72
        subtitle_artist.set_position((x, subtitle_y / fig.bbox.height))
        subtitle_artist.set_transform(fig.transFigure)
        title_artist.set_position((x, title_y / fig.bbox.height))
    else:
        title_artist.set_position((x, title_box.y0 / fig.bbox.height))
    fig.set_layout_engine(None)
    save_plot(fig, results_path, name)


def _lineplot(ax, data, confidence_intervals, **kwargs):
    """Median line with a light outer band. A darker inner band is drawn by the caller."""
    outer, inner = _intervals(confidence_intervals)
    sns.lineplot(
        data=data,
        linewidth=2,
        errorbar=("pi", outer[1] - outer[0]),
        err_kws={"alpha": 0.12 if inner else 0.2, "linewidth": 0},
        ax=ax,
        **kwargs,
    )
    return inner


def _fill_inner_band(ax, data, inner: tuple[int, int], color) -> None:
    low, high = inner
    quantiles = data.groupby("Time")["value"].quantile([low / 100, high / 100]).unstack()
    ax.fill_between(
        quantiles.index,
        quantiles[low / 100],
        quantiles[high / 100],
        color=color,
        alpha=0.28,
        linewidth=0,
        zorder=2,
    )


def _raise_median(ax) -> None:
    for line in ax.lines:
        line.set_zorder(4)


def _annotate_bar_ends(ax, containers, label_for) -> None:
    labelled = False
    for container in containers:
        if not hasattr(container, "datavalues"):
            continue
        for rect, val in zip(container, container.datavalues):
            if np.isnan(val):
                continue
            above = val >= 0
            ax.annotate(
                label_for(val),
                (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                xytext=(6, 4 if above else -4),
                textcoords="offset points",
                va="bottom" if above else "top",
                ha="left",
                fontsize=9,
                color="0.15",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.9},
            )
            labelled = True
    if not labelled:
        return
    ymin, ymax = ax.get_ylim()
    pad = (ymax - ymin) * 0.1
    ax.set_ylim(ymin - pad, ymax + pad)


def plot_line(
    results_path: Path,
    scenario_data: pd.DataFrame,
    scenario_name: str,
    var_name: str,
    relative: bool = False,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    """Line chart of one global series, median across seeds, with percentile bands."""
    scenario_data = scenario_data.loc[:, [pd.IndexSlice["Global", var_name]]].copy()
    scenario_data.columns = pd.Index(["value"])
    scenario_data = _clip_time_series(scenario_data.reset_index())
    _scale_frame(scenario_data, var_name, relative)
    seaborn_data = scenario_data.drop("Seed", axis=1)

    fig, ax = _new_axes()
    colour = scenario_colour(scenario_name)
    inner = _lineplot(
        ax,
        seaborn_data,
        confidence_intervals,
        x="Time",
        y="value",
        color=colour,
        estimator=central_line,
    )
    if inner:
        _fill_inner_band(ax, scenario_data, inner, colour)
    _raise_median(ax)
    _mark_shock(ax, scenario_name)

    ax.set(
        xlim=SERIES_XLIM,
        ylabel=axis_unit(var_name, relative),
        title=chart_title(display_name(var_name), scenario_name, relative),
    )
    _format_time_axis(ax)
    _finish(fig, ax, results_path, var_name)


def _present_components(frame: pd.DataFrame, components: tuple[tuple[str, str], ...]) -> list[tuple[str, str]]:
    """Layers from ``components`` whose global series are in ``frame``."""
    if not isinstance(frame.columns, pd.MultiIndex):
        return []
    present = {name for level, name in frame.columns if level == "Global"}
    return [item for item in components if item[0] in present]


def _government_spending_components(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """Return the government-spending layers that this frame actually contains."""
    return _present_components(frame, GOVERNMENT_SPENDING_COMPONENTS)


def _government_revenue_components(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """Return the government-revenue layers that this frame actually contains."""
    return _present_components(frame, GOVERNMENT_REVENUE_COMPONENTS)


def _plot_flow_stack(
    results_path: Path,
    scenario_data: pd.DataFrame,
    scenario_name: str,
    components: tuple[tuple[str, str], ...],
    colours: dict[str, str],
    title: str,
    filename: str,
) -> None:
    """Stacked bar of median nominal flows, in £ billion."""
    layers_available = _present_components(scenario_data, components)
    if len(layers_available) < len(components):
        return

    layers = []
    for var_name, label in layers_available:
        median = scenario_data[("Global", var_name)].groupby("Time").median()
        median = median.loc[median.index < SERIES_END] * plotted_scale(var_name, relative=False)
        layers.append((label, median))

    times = layers[0][1].index
    fig, ax = _new_axes()
    bottom = np.zeros(len(times))
    for label, median in layers:
        heights = median.reindex(times).to_numpy(dtype=float)
        ax.bar(times, heights, width=70, bottom=bottom, label=label, color=colours[label])
        bottom = bottom + np.nan_to_num(heights)
    ax.legend()
    _mark_shock(ax, scenario_name)
    _legend_below(fig, ax)
    ax.set(xlim=SERIES_XLIM, ylabel="£ billion", title=chart_title(title, scenario_name, relative=False))
    _format_time_axis(ax)
    _finish(fig, ax, results_path, filename)


def plot_government_spending(
    results_path: Path,
    scenario_data: pd.DataFrame,
    scenario_name: str,
) -> None:
    """Stacked bar of median government spending by source, in £ billion."""
    _plot_flow_stack(
        results_path,
        scenario_data,
        scenario_name,
        GOVERNMENT_SPENDING_COMPONENTS,
        _SPENDING_COLOURS,
        "Government spending, nominal",
        "Government Spending",
    )


def plot_government_revenue(
    results_path: Path,
    scenario_data: pd.DataFrame,
    scenario_name: str,
) -> None:
    """Stacked bar of median government revenue by source, in £ billion."""
    _plot_flow_stack(
        results_path,
        scenario_data,
        scenario_name,
        GOVERNMENT_REVENUE_COMPONENTS,
        _REVENUE_COLOURS,
        "Government revenue, nominal",
        "Government Revenue",
    )


def plot_industry_line(
    results_path: Path,
    scenario_data: pd.DataFrame,
    scenario_name: str,
    industry_code: str,
    var_name: str,
    relative: bool = False,
    level_gap: bool = False,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    """Line chart for one industry-level series (median + CI across seeds)."""
    column = (industry_code, var_name)
    if column not in scenario_data.columns:
        return

    scenario_data = scenario_data.loc[:, [pd.IndexSlice[industry_code, var_name]]].copy()
    scenario_data.columns = pd.Index(["value"])
    scenario_data = _clip_time_series(scenario_data.reset_index())
    _scale_frame(scenario_data, var_name, relative=False if level_gap else relative)
    seaborn_data = scenario_data.drop("Seed", axis=1)

    fig, ax = _new_axes()
    colour = scenario_colour(scenario_name)
    inner = _lineplot(
        ax,
        seaborn_data,
        confidence_intervals,
        x="Time",
        y="value",
        color=colour,
        estimator=central_line,
    )
    if inner:
        _fill_inner_band(ax, scenario_data, inner, colour)
    _raise_median(ax)
    _mark_shock(ax, scenario_name)
    if level_gap:
        ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)

    industry_label = INDUSTRIES.get(industry_code, industry_code)
    ax.set(
        xlim=SERIES_XLIM,
        ylabel=level_gap_unit(var_name) if level_gap else axis_unit(var_name, relative),
        title=_comparison_title(f"{display_name(var_name)}, {industry_label}", scenario_name, relative, level_gap),
    )
    _format_time_axis(ax)
    _finish(fig, ax, results_path, f"{industry_code}_{var_name}")


def plot_price_lines(
    results_path: Path,
    scenario_data: pd.DataFrame,
    scenario_name: str,
    relative: bool = False,
    level_gap: bool = False,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    """Coal, petroleum, electricity, and gas prices on one chart."""
    codes = _industries_with_variable(scenario_data, "prices", _ENERGY_PRICE_CODES)
    if not codes:
        return
    labels = [INDUSTRIES.get(code, code) for code in codes]
    scenario_data = scenario_data.loc[:, pd.IndexSlice[codes, "prices"]].copy()
    scenario_data = (
        scenario_data.melt(var_name="Industry", ignore_index=False, col_level=0).reset_index().drop("Seed", axis=1)
    )
    scenario_data["Industry"] = scenario_data["Industry"].replace(INDUSTRIES)
    scenario_data = _clip_time_series(scenario_data)
    _scale_frame(scenario_data, "prices", relative=False if level_gap else relative)

    fig, ax = _new_axes()
    inner = _lineplot(
        ax,
        scenario_data,
        confidence_intervals,
        x="Time",
        y="value",
        hue="Industry",
        palette=[_ENERGY_PRICE_COLOURS[code] for code in codes],
        hue_order=labels,
        estimator=central_line,
    )
    if inner:
        low, high = (inner[0] / 100, inner[1] / 100)
        quantiles = scenario_data.groupby(["Time", "Industry"])["value"].quantile([low, high]).unstack()
        for code in codes:
            label = INDUSTRIES.get(code, code)
            industry_ci = quantiles.xs(label, level="Industry")
            ax.fill_between(
                industry_ci.index,
                industry_ci[low],
                industry_ci[high],
                color=_ENERGY_PRICE_COLOURS[code],
                alpha=0.28,
                linewidth=0,
                zorder=2,
            )
    _raise_median(ax)
    _mark_shock(ax, scenario_name)
    _legend_below(fig, ax)
    if level_gap:
        ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)

    ax.set(
        xlim=SERIES_XLIM,
        ylabel=level_gap_unit("prices") if level_gap else axis_unit("prices", relative),
        title=_comparison_title(display_name("prices"), scenario_name, relative, level_gap),
    )
    _format_time_axis(ax)
    _finish(fig, ax, results_path, "energy_prices")


def _level_series(
    frame: pd.DataFrame, column: tuple[str, str], scenario_label: str, var_name: str
) -> pd.DataFrame | None:
    """One absolute series, clipped and scaled, tagged with its scenario label."""
    if column not in frame.columns:
        return None
    data = frame.loc[:, [column]].copy()
    data.columns = pd.Index(["value"])
    data = _clip_time_series(data.reset_index())
    _scale_frame(data, var_name, relative=False)
    data["Scenario"] = scenario_label
    return data


def plot_overlay_line(
    results_path: Path,
    baseline_data: pd.DataFrame,
    scenario_data: pd.DataFrame,
    scenario_name: str,
    var_name: str,
    industry_code: str | None = None,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    """Absolute baseline and one scenario on the same axis, each in its own colour."""
    column = ("Global", var_name) if industry_code is None else (industry_code, var_name)
    series = [
        part
        for part in (
            _level_series(baseline_data, column, "Baseline", var_name),
            _level_series(scenario_data, column, scenario_name, var_name),
        )
        if part is not None
    ]
    if len(series) < 2:
        return
    combined = pd.concat(series, ignore_index=True)
    hue_order = ["Baseline", scenario_name]
    palette = [scenario_colour(name) for name in hue_order]

    fig, ax = _new_axes()
    inner = _lineplot(
        ax,
        combined.drop(columns="Seed"),
        confidence_intervals,
        x="Time",
        y="value",
        hue="Scenario",
        hue_order=hue_order,
        palette=palette,
        estimator=central_line,
    )
    if inner:
        for name, colour in zip(hue_order, palette):
            _fill_inner_band(ax, combined.loc[combined["Scenario"] == name], inner, colour)
    _raise_median(ax)
    _mark_shock(ax, scenario_name)
    _legend_below(fig, ax)

    if industry_code is None:
        series_name = display_name(var_name)
        file_name = var_name
    else:
        series_name = f"{display_name(var_name)}, {INDUSTRIES.get(industry_code, industry_code)}"
        file_name = f"{industry_code}_{var_name}"
    ax.set(
        xlim=SERIES_XLIM,
        ylabel=axis_unit(var_name, relative=False),
        title=chart_title(series_name, f"{scenario_name} and baseline", relative=False),
    )
    _format_time_axis(ax)
    _finish(fig, ax, results_path, file_name)


def plot_overlay_price_lines(
    results_path: Path,
    baseline_data: pd.DataFrame,
    scenario_data: pd.DataFrame,
    scenario_name: str,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    """Energy prices for baseline (dashed) and one scenario (solid), coloured by industry."""
    present = set(_industries_with_variable(baseline_data, "prices", _ENERGY_PRICE_CODES)) & set(
        _industries_with_variable(scenario_data, "prices", _ENERGY_PRICE_CODES)
    )
    codes = [code for code in _ENERGY_PRICE_CODES if code in present]
    if not codes:
        return

    def melt_prices(frame: pd.DataFrame, label: str) -> pd.DataFrame:
        data = frame.loc[:, pd.IndexSlice[codes, "prices"]].copy()
        data = data.melt(var_name="Industry", ignore_index=False, col_level=0).reset_index().drop("Seed", axis=1)
        data["Industry"] = data["Industry"].replace(INDUSTRIES)
        data = _clip_time_series(data)
        _scale_frame(data, "prices", relative=False)
        data["Scenario"] = label
        return data

    combined = pd.concat(
        [melt_prices(baseline_data, "Baseline"), melt_prices(scenario_data, scenario_name)],
        ignore_index=True,
    )
    labels = [INDUSTRIES.get(code, code) for code in codes]
    fig, ax = _new_axes()
    _lineplot(
        ax,
        combined,
        confidence_intervals,
        x="Time",
        y="value",
        hue="Industry",
        hue_order=labels,
        style="Scenario",
        style_order=["Baseline", scenario_name],
        dashes={"Baseline": (4, 2), scenario_name: (None, None)},
        palette=[_ENERGY_PRICE_COLOURS[code] for code in codes],
        estimator=central_line,
    )
    _raise_median(ax)
    _mark_shock(ax, scenario_name)
    _legend_below(fig, ax)
    ax.set(
        xlim=SERIES_XLIM,
        ylabel=axis_unit("prices", relative=False),
        title=chart_title(display_name("prices"), f"{scenario_name} and baseline", relative=False),
    )
    _format_time_axis(ax)
    _finish(fig, ax, results_path, "energy_prices")


def plot_comparison_bar(
    results_path: Path,
    scenarios_data: dict[str, pd.DataFrame],
    var_name: str,
    central_line="median",
    confidence_intervals: list | None = None,
):
    """Bar chart of every scenario against baseline, for CB5 through CB8."""
    scenario_order = list(scenarios_data.keys())
    scenarios_data = pd.concat(
        [*scenarios_data.values()],
        keys=[readable_scenario_name(s) for s in scenario_order],
        names=["Scenario", "Seed", "Carbon Budget Period"],
    ).loc[:, [pd.IndexSlice["Global", var_name]]]
    scenarios_data.columns = pd.Index(["value"])
    seaborn_data = scenarios_data.reset_index().drop("Seed", axis=1)
    _scale_frame(seaborn_data, var_name, relative=True)

    outer, _inner = _intervals(confidence_intervals)
    scenario_names = [s for s in scenario_order if s != "Baseline"]
    period_order = [period for period in CB_PERIOD_ORDER if period in set(seaborn_data["Carbon Budget Period"])]

    fig, ax = _new_axes()
    sns.barplot(
        seaborn_data,
        x="Carbon Budget Period",
        y="value",
        hue="Scenario",
        order=period_order,
        hue_order=[readable_scenario_name(s) for s in scenario_names],
        palette=[scenario_colour(s) for s in scenario_names],
        errorbar=("pi", outer[1] - outer[0]),
        estimator=central_line,
        ax=ax,
    )
    for container in ax.containers:
        if not hasattr(container, "datavalues"):
            continue
        for rect, value in zip(container, container.datavalues):
            if np.isnan(value):
                continue
            positive = value >= 0
            ax.annotate(
                _bar_label(var_name, value, relative=True),
                (rect.get_x() + rect.get_width() / 2, 0),
                xytext=(6, 5 if positive else -5),
                textcoords="offset points",
                va="bottom" if positive else "top",
                ha="left",
                fontsize=10,
                color="white",
            )
    ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)
    ax.set_xticks(
        ax.get_xticks(),
        [f"{period}\n{CB_PERIOD_RANGES[period]}" for period in period_order],
    )
    single_scenario = len(scenario_names) == 1
    if single_scenario:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    else:
        _legend_below(fig, ax)
    ax.set(
        xlabel="Carbon budget",
        ylabel=axis_unit(var_name, relative=True),
        title=chart_title(
            display_name(var_name),
            readable_scenario_name(scenario_names[0]) if single_scenario else "Scenarios by carbon budget",
            relative=True,
        ),
    )
    _finish(fig, ax, results_path, var_name)


def plot_cb7_industry_bar(
    results_path,
    scenario_data: pd.DataFrame,
    scenario_name: str,
    var_name: str,
    relative: bool = True,
    level_gap: bool = False,
    central_line="median",
    confidence_intervals: list | None = None,
    n_industries=10,
):
    industry_data = scenario_data.loc[pd.IndexSlice[:, "CB7"], pd.IndexSlice[:, var_name]].reset_index()
    industry_data.columns = industry_data.columns.droplevel(level=1)
    industry_data.drop("Carbon Budget Period", axis=1, inplace=True)

    seaborn_data = (
        industry_data.reset_index()
        .melt(id_vars=["Seed"], value_vars=list(set(industry_data.columns) - {"Seed"}), var_name="Industry")
        .reset_index()
        .drop("Seed", axis=1)
    )
    seaborn_data["Industry"] = seaborn_data["Industry"].replace(INDUSTRIES)
    _scale_frame(seaborn_data, var_name, relative=False if level_gap else relative)

    outer, _inner = _intervals(confidence_intervals)
    ordered_industries = (
        industry_data.drop("Seed", axis=1).median(axis=0).abs().sort_values(ascending=False).index.map(INDUSTRIES)
    )
    if n_industries:
        ordered_industries = ordered_industries[:n_industries]
        seaborn_data = seaborn_data.loc[seaborn_data["Industry"].isin(ordered_industries)]

    fig, ax = _new_axes()
    bars = sns.barplot(
        seaborn_data,
        x="Industry",
        y="value",
        color=scenario_colour(scenario_name),
        errorbar=("pi", outer[1] - outer[0]),
        order=ordered_industries,
        estimator=central_line,
        ax=ax,
    )
    ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)
    unit = level_gap_unit(var_name) if level_gap else axis_unit(var_name, relative)
    _annotate_bar_ends(ax, bars.containers, lambda value: _bar_label(var_name, value, relative, unit))

    ind_str = "all industries" if n_industries is None else f"top {n_industries} industries"
    ax.set(
        xlabel="Industry",
        ylabel=unit,
        title=_comparison_title(
            display_name(var_name), f"CB7 average, {ind_str}, {scenario_name}", relative, level_gap
        ),
    )
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")
    _finish(fig, ax, results_path, var_name)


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
    kind: str = "industry_bar",
) -> list[tuple]:
    if scenario_name not in scenarios_data:
        return []
    df = scenarios_data[scenario_name]
    readable = readable_scenario_name(scenario_name)
    path = str(scenario_plots_folder)
    industry_vars = list(
        dict.fromkeys(var_name for var_level, var_name in df.columns if var_level != "Global" and var_name != "prices")
    )
    return [(kind, path, frame_key, readable, var_name, relative, confidence_intervals) for var_name in industry_vars]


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
    if not relative and len(_government_spending_components(df)) == len(GOVERNMENT_SPENDING_COMPONENTS):
        plot_government_spending(
            results_path=scenario_plots_folder,
            scenario_data=df,
            scenario_name=readable_scenario_name(scenario_name),
        )
    if not relative and len(_government_revenue_components(df)) == len(GOVERNMENT_REVENUE_COMPONENTS):
        plot_government_revenue(
            results_path=scenario_plots_folder,
            scenario_data=df,
            scenario_name=readable_scenario_name(scenario_name),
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
    level_gaps = industry_level_gaps(absolute_scenarios)
    level_gaps_by_period = {s: agg_by_cb_periods(df) for s, df in level_gaps.items()}

    if not relative_scenarios_by_period:
        raise ValueError(f"No relative scenario data found in {data_folder}")

    frames: dict = {}
    tasks: list[tuple] = []

    for scenario in scenario_data.keys():
        scenario_plots_folder = plot_root / "plots" / scenario

        plot_folders = ["global", "industry"]
        data_folders = ["absolute"]
        if scenario != "Baseline":
            data_folders.extend(["relative", "with_baseline"])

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
            if len(_government_spending_components(absolute_scenarios[scenario])) == len(
                GOVERNMENT_SPENDING_COMPONENTS
            ):
                tasks.append(
                    (
                        "spending_stack",
                        str(scenario_plots_folder / "absolute" / "global"),
                        abs_key,
                        readable_scenario_name(scenario),
                    )
                )
            if len(_government_revenue_components(absolute_scenarios[scenario])) == len(GOVERNMENT_REVENUE_COMPONENTS):
                tasks.append(
                    (
                        "revenue_stack",
                        str(scenario_plots_folder / "absolute" / "global"),
                        abs_key,
                        readable_scenario_name(scenario),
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

            gap_dir = scenario_plots_folder / "relative_level" / "industry"
            os.makedirs(gap_dir, exist_ok=True)
            gap_key = ("level_gap", scenario)
            if scenario in level_gaps:
                frames[gap_key] = level_gaps[scenario]
                tasks.append(
                    (
                        "price_gap",
                        str(gap_dir),
                        gap_key,
                        readable_scenario_name(scenario),
                        False,
                        None,
                    )
                )
                for code in _industries_with_variable(level_gaps[scenario], "profits", _ELECTRICITY_PROFIT_CODES):
                    tasks.append(
                        (
                            "industry_gap_line",
                            str(gap_dir),
                            gap_key,
                            readable_scenario_name(scenario),
                            code,
                            "profits",
                            False,
                            None,
                        )
                    )
            gap_period_key = ("level_gap_period", scenario)
            if scenario in level_gaps_by_period:
                frames[gap_period_key] = level_gaps_by_period[scenario]
                tasks.extend(
                    industry_bar_plot_tasks(
                        gap_dir,
                        gap_period_key,
                        level_gaps_by_period,
                        scenario,
                        relative=False,
                        kind="industry_gap_bar",
                    )
                )

    baseline_key = ("absolute", "Baseline")
    if baseline_key in frames:
        for scenario, frame in absolute_scenarios.items():
            scenario_key = ("absolute", scenario)
            if scenario == "Baseline" or scenario_key not in frames:
                continue
            readable = readable_scenario_name(scenario)
            global_dir = plot_root / "plots" / scenario / "with_baseline" / "global"
            industry_dir = plot_root / "plots" / scenario / "with_baseline" / "industry"
            tasks.extend(
                ("overlay_line", str(global_dir), baseline_key, scenario_key, readable, var_name, None)
                for var_level, var_name in frame.columns
                if var_level == "Global" and (var_level, var_name) in frames[baseline_key].columns
            )
            tasks.append(("overlay_price", str(industry_dir), baseline_key, scenario_key, readable, None))
            profit_codes = set(_industries_with_variable(frame, "profits", _ELECTRICITY_PROFIT_CODES)) & set(
                _industries_with_variable(frames[baseline_key], "profits", _ELECTRICITY_PROFIT_CODES)
            )
            tasks.extend(
                (
                    "overlay_industry_line",
                    str(industry_dir),
                    baseline_key,
                    scenario_key,
                    readable,
                    code,
                    "profits",
                    None,
                )
                for code in _ELECTRICITY_PROFIT_CODES
                if code in profit_codes
            )

    comparison_root = plot_root / "plots" / "scenario_comparison_bars"
    cb7_ff_export_phaseout_root = comparison_root / "CB7_ff_export_phaseout"
    cb7_no_ff_export_phaseout_root = comparison_root / "CB7_no_ff_export_phaseout"
    cb7_no_subsidies_root = comparison_root / "CB7_firms_unsub_hh_unsub_vs_baseline"
    all_scenarios_root = comparison_root / "all_scenarios"
    os.makedirs(cb7_ff_export_phaseout_root, exist_ok=True)
    os.makedirs(cb7_no_ff_export_phaseout_root, exist_ok=True)
    os.makedirs(cb7_no_subsidies_root, exist_ok=True)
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

    no_subsidies_scenario = "CB7_firms_unsub_hh_unsub"
    if no_subsidies_scenario in relative_scenarios_by_period:
        frames["comparison_cb7_no_subsidies"] = {
            no_subsidies_scenario: relative_scenarios_by_period[no_subsidies_scenario]
        }
        tasks.extend(
            (
                "comparison_bar",
                str(cb7_no_subsidies_root),
                "comparison_cb7_no_subsidies",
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


_MC_RUN_PATTERN = re.compile(r"GBR_run_(\d+)\.csv$", re.IGNORECASE)


def read_baseline_runs(results_folder: Path, base_year: int = 2019) -> pd.DataFrame:
    """Load flat ``GBR_run_{n}.csv`` files as one baseline frame.

    Each timestep becomes a quarter-end date from ``base_year`` Q1. Columns are
    labelled ``Global`` so the absolute chart code can read them. There is no
    shock scenario in these files.
    """
    runs: dict[int, pd.DataFrame] = {}
    for path in sorted(results_folder.iterdir()):
        if not path.is_file():
            continue
        match = _MC_RUN_PATTERN.match(path.name)
        if not match:
            continue
        frame = pd.read_csv(path, index_col=0).apply(pd.to_numeric, errors="coerce")
        keep = [column for column in frame.columns if column in COL_RELATIVE_FUNCTION_MAPPING]
        frame = frame.loc[:, keep]
        frame.index = pd.date_range(f"{base_year}-03-31", periods=len(frame), freq="QE")
        frame.index.name = "Time"
        frame.columns = pd.MultiIndex.from_product([["Global"], frame.columns])
        runs[int(match.group(1))] = frame
    if not runs:
        raise ValueError(f"No GBR_run_*.csv files found in {results_folder}")

    common = set.intersection(*(set(frame.columns) for frame in runs.values()))
    if not common:
        raise ValueError(f"No plottable variables found in {results_folder}")
    ordered = [column for column in next(iter(runs.values())).columns if column in common]
    return pd.concat(
        [runs[run].loc[:, ordered] for run in sorted(runs)],
        keys=sorted(runs),
        names=["Seed", "Time"],
    )


def produce_baseline_plots(
    results_folder: str | Path,
    max_workers: int | None = None,
    base_year: int = 2019,
) -> None:
    """Absolute charts for a Monte Carlo baseline, with no shock comparison.

    ``produce_plots`` also draws relative changes, carbon-budget bars, and
    scenario overlays. Those need a shock scenario, which these runs do not have.
    """
    sns.set_style("whitegrid")
    results_folder = Path(results_folder)
    if not results_folder.exists():
        raise FileNotFoundError(f"Could not find results folder: {results_folder}")

    combined = read_baseline_runs(results_folder, base_year=base_year)
    plot_dir = results_folder / "plots" / "absolute" / "global"
    plot_dir.mkdir(parents=True, exist_ok=True)
    frame_key = ("absolute", "Baseline")
    frames = {frame_key: combined}
    tasks = line_plot_tasks(plot_dir, frame_key, {"Baseline": combined}, "Baseline", relative=False)
    if len(_government_spending_components(combined)) == len(GOVERNMENT_SPENDING_COMPONENTS):
        tasks.append(("spending_stack", str(plot_dir), frame_key, "Baseline"))
    if len(_government_revenue_components(combined)) == len(GOVERNMENT_REVENUE_COMPONENTS):
        tasks.append(("revenue_stack", str(plot_dir), frame_key, "Baseline"))
    _run_plot_tasks(tasks, frames, max_workers=max_workers)
    print(f"Saved baseline plots to {plot_dir}")


if __name__ == "__main__":
    results_path = sys.argv[1] if len(sys.argv) > 1 else "output/WAS_CB7_v7"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    produce_plots(results_path, max_workers=workers)
