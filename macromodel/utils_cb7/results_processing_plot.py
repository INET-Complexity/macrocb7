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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from macromodel.utils_cb7.custom_shallow_output import REPORTING_VARIABLES

_WORKER_FRAMES: dict | None = None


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

VAR_PREFIX = {
    "GDP": "£",
    "Real GDP": "£",
    "GDP_nominal": "£",
    "GDP_real": "£",
    # 'Employment Rate',
    "Unemployment Rate": "",
    # 'Inequality (Gini)',
    "Imports": "£",
    "Exports": "£",
    # 'PPI',
    "CPI": "",
    # 'CFPI',
    "Sales": "£",
    "Production": "£",
    # 'Taxes Paid on Production',
    # 'Used Input Costs',
    # 'Bought Input Costs',
    # 'Operating Surplus',
    # 'Wages',
    # 'Inventory Changes',
    "Profits": "£",
    "Capital Bought": "£",
    # "Household Consumption": "£",
    # 'Government Consumption',
    # 'Taxes on Products',
    "Gross Output": "£",
    # "Consumption Expansion Loan Debt": "£",
    # 'Mortgage Debt',
    # 'Central Bank Policy Rate',
    "Government Debt": "£",
    "Government Debt / GDP": "",
    "Government Debt_nominal": "£",
    "Government Debt_real": "£",
    "Government Debt / GDP_nominal": "",
    "Government Revenue": "£",
    "Government Deficit": "£",
    "Government Revenue_nominal": "£",
    "Government Revenue_real": "£",
    "Government Deficit_nominal": "£",
    "Government Deficit_real": "£",
    "Household Income": "£",
    "Household Income_nominal": "£",
    "Household Income_real": "£",
    "Household Consumption_nominal": "£",
    "Household Consumption_real": "£",
    "Household Target Consumption_nominal": "£",
    "Household Target Consumption_real": "£",
    "Household Realised Consumption_nominal": "£",
    "Household Realised Consumption_real": "£",
    # "Household Investment": "£",
    "Household Investment_nominal": "£",
    "Household Investment_real": "£",
    "Household Target Investment_nominal": "£",
    "Household Target Investment_real": "£",
    "Household Realised Investment_nominal": "£",
    "Household Realised Investment_real": "£",
    "Household Extra Investment_nominal": "£",
    "Household Extra Investment_real": "£",
    # 'HH Consumption',
    "Household Debt Total": "£",
    "Household Debt Total_nominal": "£",
    "Household Debt Total_real": "£",
    "Household Wealth Total": "£",
    "Household Wealth Total_nominal": "£",
    "Household Wealth Total_real": "£",
    # 'HH Wealth: Property',
    "Household Real Assets": "£",
    "Household Real Assets_nominal": "£",
    "Household Real Assets_real": "£",
    "Household Savings": "£",
    "Household Savings_nominal": "£",
    "Household Savings_real": "£",
    "C27_to_D_sales_LCU": "£",
    "real_amount_bought_as_capital_goods": "£",
    "demand": "£",
    "production": "£",
    "nominal_amount_sold_in_lcu": "£",
    "inflation": "",
    "prices": "£",
    "ind_hh_cons": "£",
    "profits": "£",
    # --- Newly observed household-output variables (kept commented out for now) ---
    # "Bank equity": "£",
    # "Bank total outstanding loans": "£",
    # "Bank new loans fraction firms": "%",
    # "Bank new loans fraction households consumption": "%",
    # "Bank new loans fraction mortgages": "%",
    # "Debt": "£",
    # "mortgage debt": "£",
    # "consumption loan debt": "£",
    # "Target mortgages": "£",
    # "Received mortgages": "£",
    "Target consumption loans": "£",
    "Received consumption loans": "£",
    "Household Target Consumption": "£",
    "Household Realised Consumption": "£",
    "Household Target Investment": "£",
    "Household Realised Investment": "£",
    # "Household Extra Investment": "£",
    "Household Consumption D": "£",
    "Household Consumption D_nominal": "£",
    "Household Consumption D_real": "£",
    "Household Consumption B05": "£",
    "Household Consumption B05_nominal": "£",
    "Household Consumption B05_real": "£",
    "Household Property Wealth_nominal": "£",
    "Household Property Wealth_real": "£",
    "CPI Level": "",
    "HPI Level": "",
    "Sector Price Index D": "",
    "Sector Price Index B05": "",
    "HH Investment Price Index": "",
    "GDP Deflator": "",
    "Retrofitted Housing Proportion": "",
    "Household Insolvency Rate": "",
    "Retrofitted Housing Proportion": "%",
    # "Household Property Wealth": "£",
    # --- Labour / housing extras from plot_mc_baseline EXTRA_PLOT_UNITS ---
    "LM desired hires": "",
    "LM realised hires": "",
    "LM regular firings": "",
    "LM total separations": "",
    "Firm number of employees": "",
    "Firm desired labour inputs": "",
    "Firm realised labour inputs": "",
    "Vacancy rate": "",
    "HM houses bought": "",
    "HM houses newly rented": "",
    "HM houses rented": "",
    "HM houses owner-occupied": "",
    "HM houses unoccupied": "",
    "HM housing vacancy rate": "",
    "HM total property value": "£",
    "HPI inflation": "",
    "HM total rent paid": "£",
    "HM total imputed rent": "£",
    "HM total rental income": "£",
    "HM household main residence wealth": "£",
    "HM household other property wealth": "£",
    "HM target mortgages": "£",
    "HM received mortgages": "£",
}

VAR_SUFFIX = {
    "GDP": "B",
    "Real GDP": "B",
    "GDP_nominal": "B",
    "GDP_real": "B",
    # 'Employment Rate',
    "Unemployment Rate": "",
    # 'Inequality (Gini)',
    "Imports": "B",
    "Exports": "B",
    # 'PPI',
    "CPI": "%",
    # 'CFPI',
    "Sales": "B",
    "Production": "B",
    # 'Taxes Paid on Production',
    # 'Used Input Costs',
    # 'Bought Input Costs',
    # 'Operating Surplus',
    # 'Wages',
    # 'Inventory Changes',
    "Profits": "B",
    "Capital Bought": "B",
    # "Household Consumption": "B",
    # 'Government Consumption',
    # 'Taxes on Products',
    "Gross Output": "B",
    # "Consumption Expansion Loan Debt": "£",
    # 'Mortgage Debt',
    # 'Central Bank Policy Rate',
    "Government Debt": "B",
    "Government Debt / GDP": "%",
    "Government Debt_nominal": "B",
    "Government Debt_real": "B",
    "Government Debt / GDP_nominal": "%",
    "Government Revenue": "B",
    "Government Deficit": "B",
    "Government Revenue_nominal": "B",
    "Government Revenue_real": "B",
    "Government Deficit_nominal": "B",
    "Government Deficit_real": "B",
    "Household Income": "B",
    "Household Income_nominal": "B",
    "Household Income_real": "B",
    "Household Consumption_nominal": "B",
    "Household Consumption_real": "B",
    "Household Target Consumption_nominal": "B",
    "Household Target Consumption_real": "B",
    "Household Realised Consumption_nominal": "B",
    "Household Realised Consumption_real": "B",
    # "Household Investment": "B",
    "Household Investment_nominal": "B",
    "Household Investment_real": "B",
    "Household Target Investment_nominal": "B",
    "Household Target Investment_real": "B",
    "Household Realised Investment_nominal": "B",
    "Household Realised Investment_real": "B",
    "Household Extra Investment_nominal": "B",
    "Household Extra Investment_real": "B",
    # 'HH Consumption',
    "Household Debt Total": "B",
    "Household Debt Total_nominal": "B",
    "Household Debt Total_real": "B",
    "Household Wealth Total": "B",
    "Household Wealth Total_nominal": "B",
    "Household Wealth Total_real": "B",
    # 'HH Wealth: Property',
    "Household Real Assets": "B",
    "Household Real Assets_nominal": "B",
    "Household Real Assets_real": "B",
    "Household Savings": "B",
    "Household Savings_nominal": "B",
    "Household Savings_real": "B",
    "C27_to_D_sales_LCU": "M",
    "real_amount_bought_as_capital_goods": "M",
    "demand": "B",
    "production": "B",
    "nominal_amount_sold_in_lcu": "B",
    "inflation": "%",
    "prices": "",
    "ind_hh_cons": "B",
    "profits": "B",
    # --- Newly observed household-output variables (kept commented out for now) ---
    # "Bank equity": "£",
    # "Bank total outstanding loans": "B",
    # "Bank new loans fraction firms": "%",
    # "Bank new loans fraction households consumption": "%",
    # "Bank new loans fraction mortgages": "%",
    # "Debt": "B",
    # "mortgage debt": "B",
    # "consumption loan debt": "B",
    # "Target mortgages": "B",
    # "Received mortgages": "B",
    "Target consumption loans": "B",
    "Received consumption loans": "B",
    "Household Target Consumption": "B",
    "Household Realised Consumption": "B",
    "Household Target Investment": "B",
    "Household Realised Investment": "B",
    # "Household Extra Investment": "B",
    "Household Consumption D": "B",
    "Household Consumption D_nominal": "B",
    "Household Consumption D_real": "B",
    "Household Consumption B05": "B",
    "Household Consumption B05_nominal": "B",
    "Household Consumption B05_real": "B",
    "Household Property Wealth_nominal": "B",
    "Household Property Wealth_real": "B",
    "CPI Level": "%",
    "HPI Level": "%",
    "Sector Price Index D": "%",
    "Sector Price Index B05": "%",
    "HH Investment Price Index": "%",
    "GDP Deflator": "%",
    "Retrofitted Housing Proportion": "%",
    "Household Insolvency Rate": "%",
    "Retrofitted Housing Proportion": "%",
    # "Household Property Wealth": "B",
    # --- Labour / housing extras from plot_mc_baseline EXTRA_PLOT_UNITS ---
    "LM desired hires": "",
    "LM realised hires": "",
    "LM regular firings": "",
    "LM total separations": "",
    "Firm number of employees": "",
    "Firm desired labour inputs": "",
    "Firm realised labour inputs": "",
    "Vacancy rate": "",
    "HM houses bought": "",
    "HM houses newly rented": "",
    "HM houses rented": "",
    "HM houses owner-occupied": "",
    "HM houses unoccupied": "",
    "HM housing vacancy rate": "",
    "HM total property value": "B",
    "HPI inflation": "",
    "HM total rent paid": "B",
    "HM total imputed rent": "B",
    "HM total rental income": "B",
    "HM household main residence wealth": "B",
    "HM household other property wealth": "B",
    "HM target mortgages": "B",
    "HM received mortgages": "B",
}

COL_RELATIVE_FUNCTION_MAPPING = {
    "GDP": rate_difference,
    "Real GDP": rate_difference,
    "GDP_nominal": rate_difference,
    "GDP_real": rate_difference,
    # 'Employment Rate',
    "Unemployment Rate": absolute_difference,
    # 'Inequality (Gini)',
    "Imports": rate_difference,
    "Exports": rate_difference,
    # 'PPI',
    "CPI": absolute_difference,
    # 'CFPI',
    "Sales": rate_difference,
    "Production": rate_difference,
    # 'Taxes Paid on Production',
    # 'Used Input Costs',
    # 'Bought Input Costs',
    # 'Operating Surplus',
    # 'Wages',
    # 'Inventory Changes',
    "Profits": rate_difference,
    "Capital Bought": rate_difference,
    # "Household Consumption": rate_difference,
    # 'Government Consumption',
    # 'Taxes on Products',
    "Gross Output": rate_difference,
    # "Consumption Expansion Loan Debt": rate_difference,
    # 'Mortgage Debt',
    # 'Central Bank Policy Rate',
    "Government Debt": rate_difference,
    "Government Debt / GDP": rate_difference,
    "Government Debt_nominal": rate_difference,
    "Government Debt_real": rate_difference,
    "Government Debt / GDP_nominal": absolute_difference,
    "Government Revenue": rate_difference,
    "Government Deficit": rate_difference,
    "Government Revenue_nominal": rate_difference,
    "Government Revenue_real": rate_difference,
    "Government Deficit_nominal": rate_difference,
    "Government Deficit_real": rate_difference,
    "Household Income": rate_difference,
    "Household Income_nominal": rate_difference,
    "Household Income_real": rate_difference,
    "Household Consumption_nominal": rate_difference,
    "Household Consumption_real": rate_difference,
    "Household Target Consumption_nominal": rate_difference,
    "Household Target Consumption_real": rate_difference,
    "Household Realised Consumption_nominal": rate_difference,
    "Household Realised Consumption_real": rate_difference,
    # "Household Investment": rate_difference,
    "Household Investment_nominal": rate_difference,
    "Household Investment_real": rate_difference,
    "Household Target Investment_nominal": rate_difference,
    "Household Target Investment_real": rate_difference,
    "Household Realised Investment_nominal": rate_difference,
    "Household Realised Investment_real": rate_difference,
    "Household Extra Investment_nominal": rate_difference,
    "Household Extra Investment_real": rate_difference,
    # 'HH Consumption',
    "Household Debt Total": rate_difference,
    "Household Debt Total_nominal": rate_difference,
    "Household Debt Total_real": rate_difference,
    "Household Wealth Total": rate_difference,
    "Household Wealth Total_nominal": rate_difference,
    "Household Wealth Total_real": rate_difference,
    # 'HH Wealth: Property',
    "Household Real Assets": rate_difference,
    "Household Real Assets_nominal": rate_difference,
    "Household Real Assets_real": rate_difference,
    "Household Savings": rate_difference,
    "Household Savings_nominal": rate_difference,
    "Household Savings_real": rate_difference,
    "real_amount_bought_as_capital_goods": rate_difference,
    "demand": rate_difference,
    "production": rate_difference,
    "nominal_amount_sold_in_lcu": rate_difference,
    "prices": rate_difference,
    "inflation": absolute_difference,
    "ind_hh_cons": rate_difference,
    "profits": rate_difference,
    "C27_to_D_sales_LCU": rate_difference,
    # --- Newly observed household-output variables (kept commented out for now) ---
    # "Bank equity": rate_difference,
    # "Bank total outstanding loans": rate_difference,
    # "Bank new loans fraction firms": absolute_difference,
    # "Bank new loans fraction households consumption": absolute_difference,
    # "Bank new loans fraction mortgages": absolute_difference,
    # "Debt": rate_difference,
    # "mortgage debt": rate_difference,
    # "consumption loan debt": rate_difference,
    # "Target mortgages": rate_difference,
    # "Received mortgages": rate_difference,
    "Target consumption loans": rate_difference,
    "Received consumption loans": rate_difference,
    "Household Target Consumption": rate_difference,
    "Household Realised Consumption": rate_difference,
    "Household Target Investment": rate_difference,
    "Household Realised Investment": rate_difference,
    # "Household Extra Investment": rate_difference,
    "Household Consumption D": rate_difference,
    "Household Consumption D_nominal": rate_difference,
    "Household Consumption D_real": rate_difference,
    "Household Consumption B05": rate_difference,
    "Household Consumption B05_nominal": rate_difference,
    "Household Consumption B05_real": rate_difference,
    "Household Property Wealth_nominal": rate_difference,
    "Household Property Wealth_real": rate_difference,
    "CPI Level": absolute_difference,
    "HPI Level": absolute_difference,
    "Sector Price Index D": absolute_difference,
    "Sector Price Index B05": absolute_difference,
    "HH Investment Price Index": absolute_difference,
    "GDP Deflator": absolute_difference,
    "Retrofitted Housing Proportion": absolute_difference,
    "Household Insolvency Rate": absolute_difference,
    # "Household Property Wealth": rate_difference,
    # --- Labour / housing extras from plot_mc_baseline EXTRA_PLOT_UNITS ---
    "LM desired hires": absolute_difference,
    "LM realised hires": absolute_difference,
    "LM regular firings": absolute_difference,
    "LM total separations": absolute_difference,
    "Firm number of employees": absolute_difference,
    "Firm desired labour inputs": absolute_difference,
    "Firm realised labour inputs": absolute_difference,
    "Vacancy rate": absolute_difference,
    "HM houses bought": absolute_difference,
    "HM houses newly rented": absolute_difference,
    "HM houses rented": absolute_difference,
    "HM houses owner-occupied": absolute_difference,
    "HM houses unoccupied": absolute_difference,
    "HM housing vacancy rate": absolute_difference,
    "HM total property value": rate_difference,
    "HPI inflation": absolute_difference,
    "HM total rent paid": rate_difference,
    "HM total imputed rent": rate_difference,
    "HM total rental income": rate_difference,
    "HM household main residence wealth": rate_difference,
    "HM household other property wealth": rate_difference,
    "HM target mortgages": rate_difference,
    "HM received mortgages": rate_difference,
}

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
        "C27_to_D_sales_LCU",
    }
)
# Shallow / labour / housing defaults also written by custom_shallow_output(include_defaults=True).
# Mirrors inet-macro-dev/plot_mc_baseline.py EXTRA_PLOT_UNITS (HPI Level already in REPORTING).
EXTRA_PLOT_VARIABLES = frozenset(
    {
        "Unemployment Rate",
        "Imports",
        "Exports",
        "CPI",
        "Sales",
        "Production",
        "Profits",
        "Capital Bought",
        "Gross Output",
        "LM desired hires",
        "LM realised hires",
        "LM regular firings",
        "LM total separations",
        "Firm number of employees",
        "Firm desired labour inputs",
        "Firm realised labour inputs",
        "Vacancy rate",
        "HM houses bought",
        "HM houses newly rented",
        "HM houses rented",
        "HM houses owner-occupied",
        "HM houses unoccupied",
        "HM housing vacancy rate",
        "HM total property value",
        "HPI inflation",
        "HM total rent paid",
        "HM total imputed rent",
        "HM total rental income",
        "HM household main residence wealth",
        "HM household other property wealth",
        "HM target mortgages",
        "HM received mortgages",
    }
)
CUSTOM_OUTPUT_VARIABLES = frozenset(REPORTING_VARIABLES) | INDUSTRY_OUTPUT_VARIABLES | EXTRA_PLOT_VARIABLES
COL_RELATIVE_FUNCTION_MAPPING = {
    name: function for name, function in COL_RELATIVE_FUNCTION_MAPPING.items() if name in CUSTOM_OUTPUT_VARIABLES
}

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

READABLE_GLOBAL_VARIABLES = lambda var_name: var_name if var_name != "C27_to_D_sales_LCU" else "C27 to D Sales"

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
    if scenario_name in READABLE_SCENARIOS:
        return READABLE_SCENARIOS[scenario_name]
    return scenario_name.replace("_", " ").title()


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
    agg_func = inspect.getsource(COL_RELATIVE_FUNCTION_MAPPING[var_name])
    rel_str = (
        f"difference from Baseline ({VAR_PREFIX[var_name]}{VAR_SUFFIX[var_name]})"
        if agg_func.startswith("absolute")
        else "% change from Baseline"
    )
    return rel_str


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


def add_debt_to_gdp(scenarios: dict[str, dict[str, pd.DataFrame]]):
    """Add the debt-to-GDP ratio when it was not included in the report."""
    for runs in scenarios.values():
        for df in runs.values():
            ratio_column = ("Global", "Government Debt / GDP")
            if ratio_column in df.columns:
                continue

            debt_column = next(
                (
                    column
                    for column in [
                        ("Global", "Government Debt"),
                        ("Global", "Government Debt_nominal"),
                    ]
                    if column in df.columns
                ),
                None,
            )
            gdp_column = next(
                (column for column in [("Global", "GDP"), ("Global", "GDP_nominal")] if column in df.columns),
                None,
            )
            if debt_column is None or gdp_column is None:
                missing = [
                    name
                    for column, name in [
                        (debt_column, "Government Debt[_nominal]"),
                        (gdp_column, "GDP[_nominal]"),
                    ]
                    if column is None
                ]
                raise ValueError(f"Cannot calculate Government Debt / GDP; missing columns: {', '.join(missing)}")

            debt = pd.to_numeric(df[debt_column], errors="coerce")
            gdp = pd.to_numeric(df[gdp_column], errors="coerce").replace(0.0, np.nan)
            df[ratio_column] = debt.div(gdp).mul(100)

    return scenarios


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
        color=SCENARIO_COLOURS[scenario_name],
        errorbar=seaborn_ci,
        estimator=central_line,
        ax=ax,
    )

    # Add optional second set of error_bars
    if manual_ci:
        ax.fill_between(
            ci_data.index,
            ci_data[f"q{manual_ci[0]}"],
            ci_data[f"q{manual_ci[1]}"],
            color=SCENARIO_COLOURS[scenario_name],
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

    title = f"{var_str}\n{scenario_name}"

    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)), xlabel="Date", ylabel=y_axis, title=title)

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
        confidence_intervals = [25, 75]
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    fig, ax = plt.subplots(figsize=(12, 5))
    g = sns.lineplot(
        data=seaborn_data,
        x="Time",
        y="value",
        color=SCENARIO_COLOURS[scenario_name],
        errorbar=seaborn_ci,
        estimator=central_line,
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

    title = f"{var_str}\n{scenario_name}"
    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)), xlabel="Date", ylabel=y_axis, title=title)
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

    # filter data to prices for industryies: C19, B05, D and convert to long format
    scenario_data = scenario_data.loc[:, pd.IndexSlice[["C19", "B05", "D"], "prices"]]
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
        palette=sns.color_palette(["black", "blue", "green"]),
        hue_order=["Coal & Gas", "Petroleum", "Electricity"],
        errorbar=seaborn_ci,
        estimator=central_line,
        ax=ax,
    )

    # Add optional second set of error_bars
    if manual_ci:
        for i, industry in enumerate(["B05", "C19", "D"]):
            ax.fill_between(
                ci_data.index,
                ci_data.loc[ci_data["Industry"] == industry, f"q{manual_ci[0]}"],
                ci_data[ci_data["Industry"] == industry, f"q{manual_ci[1]}"],
                color=sns.color_palette(["blue", "black", "green"])[i],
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

    title = f"{var_str}\n{scenario_name}"

    g.set(xlim=(dt.datetime(2014, 1, 1), dt.datetime(2051, 1, 1)), xlabel="Date", ylabel=y_axis, title=title)

    save_plot(fig, results_path, "B05_C19_D_prices")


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
        keys=[READABLE_SCENARIOS[s] for s in scenario_order],
        names=["Scenario", "Seed", "Carbon Budget Period"],
        # filter data by variable & rename (var_level, var_name)='value'
    ).loc[:, [pd.IndexSlice["Global", var_name]]]
    scenarios_data.columns = pd.Index(["value"])

    # Reindex & drop differentiating 'Seed' for seaborn estimator func
    seaborn_data = scenarios_data.reset_index().drop("Seed", axis=1)

    if confidence_intervals == None:
        confidence_intervals = [25, 75]

    # define seaborn errorbars method
    seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))

    scenario_names = [s for s in scenario_order if s != "Baseline"]
    hue_order = [READABLE_SCENARIOS[s] for s in scenario_names]
    palette = sns.color_palette([SCENARIO_COLOURS[scenario] for scenario in hue_order])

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

    ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)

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

    g.set(xlabel="Carbon Budget Period", ylabel=y_axis, title=title)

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
        confidence_intervals = [25, 75]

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
        color=SCENARIO_COLOURS[scenario_name],
        errorbar=seaborn_ci,
        order=ordered_industries,
        estimator=central_line,
        ax=ax,
    )

    ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)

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
    title = f"{var_str}\nCB7 period average, across {ind_str} for {scenario_name}"

    g.set(xlabel="Industry", ylabel=y_axis, title=title)
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")

    fig.tight_layout()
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
    readable = READABLE_SCENARIOS[scenario_name]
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
    readable = READABLE_SCENARIOS[scenario_name]
    path = str(scenario_plots_folder)
    industry_vars = list(
        dict.fromkeys(
            var_name for var_level, var_name in df.columns if var_level != "Global" and var_name != "prices"
        )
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
            scenario_name=READABLE_SCENARIOS[scenario_name],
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
        dict.fromkeys(
            var_name for var_level, var_name in df.columns if var_level != "Global" and var_name != "prices"
        )
    )
    for var_name in industry_vars:
        plot_cb7_industry_bar(
            results_path=scenario_plots_folder,
            scenario_data=df,
            scenario_name=READABLE_SCENARIOS[scenario_name],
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

    scenario_data = add_debt_to_gdp(scenario_data)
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
            if ("D", "profits") in absolute_scenarios[scenario].columns:
                tasks.append(
                    (
                        "industry_line",
                        str(scenario_plots_folder / "absolute" / "industry"),
                        abs_key,
                        readable_scenario_name(scenario),
                        "D",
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
                if ("D", "profits") in relative_scenarios[scenario].columns:
                    tasks.append(
                        (
                            "industry_line",
                            str(scenario_plots_folder / "relative" / "industry"),
                            rel_key,
                            readable_scenario_name(scenario),
                            "D",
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
    cb7_only_root = comparison_root / "cb7_only"
    all_scenarios_root = comparison_root / "all_scenarios"
    os.makedirs(cb7_only_root, exist_ok=True)
    os.makedirs(all_scenarios_root, exist_ok=True)

    global_cols = [var_name for var_level, var_name in next(iter(relative_scenarios_by_period.values())).columns if var_level == "Global"]

    cb7_only_scenarios = {
        scenario: data
        for scenario, data in relative_scenarios_by_period.items()
        if scenario.startswith("Baseline") or scenario.startswith("CB7")
    }
    if cb7_only_scenarios:
        frames["comparison_cb7"] = cb7_only_scenarios
        tasks.extend(
            ("comparison_bar", str(cb7_only_root), "comparison_cb7", var_name, None) for var_name in global_cols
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
