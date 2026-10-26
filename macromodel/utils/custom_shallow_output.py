# Shallow output updater (Reviewed and Improved):
from typing import Callable, Dict, Tuple, Union

import numpy as np
import pandas as pd

from macromodel.simulation import Simulation

# from pathlib import Path

# def _r_gdp(c): return c.economy.gdp_output()
# def _r_unemployment_rate(c): return c.economy.unemployment_rate()
# def _r_imports(c): return c.economy.total_imports()
# def _r_exports(c): return c.economy.total_exports()
# def _r_ppi(c): return c.economy.total_ppi_inflation()
# def _r_cpi(c): return c.economy.total_cpi_inflation()
# def _r_cfpi(c): return c.economy.total_cfpi_inflation()

# def _r_firms_production(c): return c.firms.total_production()
# def _r_firms_profits(c): return c.firms.total_profits()


def _r_gov_debt(c):
    return c.central_government.ts.get_aggregate("debt")


def _r_real_gdp(c):
    """Return GDP deflated by the CPI level."""
    gdp = np.asarray(c.economy.gdp_output(), dtype=float)
    cpi = np.asarray(c.economy.ts.get_aggregate("cpi"), dtype=float)
    return np.divide(gdp, cpi, out=np.full_like(gdp, np.nan), where=cpi != 0)


def _r_gov_debt_to_gdp(c):
    """Return government debt as a percentage of nominal GDP."""
    debt = np.asarray(_r_gov_debt(c), dtype=float)
    gdp = np.asarray(c.economy.gdp_output(), dtype=float)
    return np.divide(debt * 100, gdp, out=np.full_like(debt, np.nan), where=gdp != 0)


def _r_gov_revenue(c):
    return c.central_government.ts.get_aggregate("revenue")


def _r_gov_deficit(c):
    return c.central_government.ts.get_aggregate("deficit")


def _r_hh_income(c):
    return c.households.ts.get_aggregate("income")


def _r_hh_investment(c):
    return c.households.ts.get_aggregate("investment")


def _r_hh_consumption(c):
    return c.households.ts.get_aggregate("consumption")


def _r_hh_debt_total(c):
    return c.households.ts.get_aggregate("debt")


def _r_hh_wealth_total(c):
    return c.households.ts.get_aggregate("net_wealth")


def _r_hh_wealth_property(c):
    return [
        sum(x)
        for x in zip(
            c.households.ts.get_aggregate("wealth_main_residence"),
            c.households.ts.get_aggregate("wealth_other_properties"),
        )
    ]


def _r_hh_wealth_investment(c):
    return c.households.ts.get_aggregate("wealth_other_real_assets")


def _r_hh_wealth_savings(c):
    return c.households.ts.get_aggregate("wealth_deposits")


def _r_hh_insolvency_rate(c):
    return c.economy.ts.get_aggregate("household_insolvency_rate")


def _r_retrofitted_housing_proportion(c):
    """Share of houses marked retrofitted at each timestep.

    Reconstructs history from ``retrofitted_at`` (timestep of retrofit; -1 if
    already retrofitted at initialisation).
    """
    n_steps = len(c.households.ts.historic("consumption"))
    properties = c.housing_market.states["properties"]
    if "retrofitted_at" in properties.columns:
        retrofitted_at = properties["retrofitted_at"].to_numpy(dtype=int)
        if len(retrofitted_at) == 0:
            return np.zeros(n_steps)
        return np.array([(retrofitted_at < t).mean() for t in range(n_steps)])
    if "retrofitted" in properties.columns:
        return np.full(n_steps, float(properties["retrofitted"].astype(bool).mean()))
    return np.zeros(n_steps)


def _r_hh_target_consumption(c):
    return c.households.ts.get_aggregate("target_consumption")


def _r_hh_realised_consumption(c):
    return c.households.ts.get_aggregate("consumption")


def _r_hh_target_investment(c):
    return c.households.ts.get_aggregate("target_investment")


def _r_hh_realised_investment(c):
    return c.households.ts.get_aggregate("investment")


def _r_hh_extra_investment(c):
    return c.households.ts.get_aggregate("extra_investment")


def _r_hh_industry_consumption(c, industry_code: str):
    historic = c.households.ts.historic("industry_consumption")
    industries = list(c.firms.industries)
    if industry_code not in industries:
        return np.full(len(historic), np.nan)
    idx = industries.index(industry_code)
    return np.array([np.asarray(vals)[idx] for vals in historic])


def _r_hh_consumption_d(c):
    return _r_hh_industry_consumption(c, "D")


def _r_hh_consumption_b05(c):
    return _r_hh_industry_consumption(c, "B05")


REPORTING_VARIABLES = {
    # "GDP": _r_gdp,
    # "Unemployment Rate": _r_unemployment_rate,
    # "Imports": _r_imports,
    # "Exports": _r_exports,
    # "PPI": _r_ppi,
    # "CPI": _r_cpi,
    # "CFPI": _r_cfpi,
    # "Firms Production": _r_firms_production,
    # "Firms Profits": _r_firms_profits,
    "Government Debt": _r_gov_debt,
    "Real GDP": _r_real_gdp,
    "Government Debt / GDP": _r_gov_debt_to_gdp,
    "Government Revenue": _r_gov_revenue,
    "Government Deficit": _r_gov_deficit,
    "Household Income": _r_hh_income,
    "Household Investment": _r_hh_investment,
    "Household Consumption": _r_hh_consumption,
    "Household Target Consumption": _r_hh_target_consumption,
    "Household Realised Consumption": _r_hh_realised_consumption,
    "Household Target Investment": _r_hh_target_investment,
    "Household Realised Investment": _r_hh_realised_investment,
    "Household Extra Investment": _r_hh_extra_investment,
    "Household Consumption D": _r_hh_consumption_d,
    "Household Consumption B05": _r_hh_consumption_b05,
    "Retrofitted Housing Proportion": _r_retrofitted_housing_proportion,
    "Household Debt Total": _r_hh_debt_total,
    "Household Wealth Total": _r_hh_wealth_total,
    "Household Property Wealth": _r_hh_wealth_property,
    "Household Real Assets": _r_hh_wealth_investment,
    "Household Savings": _r_hh_wealth_savings,
    "Household Insolvency Rate": _r_hh_insolvency_rate,
}


def custom_shallow_output(
    simulation: Simulation,
    country_code,
    variables: Dict[str, Union[Tuple[str, str], Callable]] = REPORTING_VARIABLES,
    # file_path: str,
    include_defaults: bool = True,
):
    """
    Create and save a shallow output csv with custom variables.

    Arguments:
        - simulation: model simulation object to save outputs of
        - variables: Dictionary of variables in one of two formats:
            * {column_name: (agent_name, attribute_name)} for timeseries aggregates
              Example: {"Household Real Assets": ("households", "wealth_real_assets")}
            * {column_name: callable_function} for method calls or custom calculations
              Example: {"Production": lambda country: country.firms.total_production()}
        - file_path: where to save shallow output csv (directory path)
        - include_defaults: Boolean, whether to include variables from default shallow output dictionary

    Creates a dataframe of specified model outputs and saves to csv.

    Examples:
        # Timeseries aggregates:
        variables = {
            "Household Real Assets": ("households", "wealth_real_assets"),
            "Household Financial Wealth": ("households", "wealth_financial_assets"),
            "Household Bankruptcy Rate": ("economy", "household_insolvency_rate"),
            "Bank Consumption Loans": ("banks", "total_consumption_loans_to_households"),
        }

        # Or mix with method calls:
        variables = {
            "Production": lambda c: c.firms.total_production(),
            "Household Real Assets": ("households", "wealth_real_assets"),
        }
    """
    # Convert file_path to Path object for better handling
    # save_dir = Path(file_path)
    # save_dir.mkdir(parents=True, exist_ok=True)

    country = simulation.countries[country_code]  # Fixed: was simulation.country

    if include_defaults:
        shallow_df = simulation.get_country_shallow_output(country_code)
        debt_df = simulation.get_country_debt_debug_output(country_code)
        production_df = simulation.get_country_production_debug_output(country_code)
        labour_df = simulation.get_country_labour_debug_output(country_code)
        shallow_df = pd.concat([shallow_df, debt_df, production_df, labour_df], axis=1)
    else:
        shallow_df = pd.DataFrame()

    for key, value in variables.items():
        try:
            if callable(value):
                # If it's a callable, call it with the country object
                shallow_df[key] = value(country)
            elif isinstance(value, tuple) and len(value) == 2:
                # If it's a tuple, assume (agent_name, attribute_name) format
                agent_name, attribute_name = value
                agent_obj = getattr(country, agent_name)

                # Check if agent has ts (timeseries) attribute
                if hasattr(agent_obj, "ts"):
                    shallow_df[key] = agent_obj.ts.get_aggregate(attribute_name)
                else:
                    # If no ts attribute, try direct attribute access
                    shallow_df[key] = getattr(agent_obj, attribute_name)
            else:
                raise ValueError(
                    f"Variable '{key}' has invalid format. "
                    "Must be either (agent_name, attribute_name) tuple or callable."
                )
        except AttributeError as e:
            raise AttributeError(
                f"Error accessing variable '{key}': {e}. "
                f"Check that '{value[0] if isinstance(value, tuple) else 'agent'}' exists on country object."
            ) from e
        except Exception as e:
            raise RuntimeError(f"Error processing variable '{key}': {e}") from e

    return shallow_df
    # Save to CSV
    # output_file = save_dir / f"{country_name}_shallow_output.csv"
    # shallow_df.to_csv(output_file, index=False)
    # print(f"Saved shallow output for {country_name} to {output_file}")
