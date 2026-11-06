# Shallow output updater (Reviewed and Improved):
from typing import Callable, Dict, Tuple, Union

import numpy as np
import pandas as pd

from macromodel.simulation import Simulation


def _safe_div(num, den):
    """Elementwise num/den with NaN where den == 0."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den != 0)


def _deflate(series, index):
    """Deflate a nominal series by a price index."""
    return _safe_div(series, index)


def _cpi(c):
    return np.asarray(c.economy.ts.get_aggregate("cpi"), dtype=float)


def _hpi(c):
    return np.asarray(c.economy.ts.get_aggregate("hpi"), dtype=float)


def _sector_price_index(c, industry_code: str):
    """Sector good_prices rebased to 1 at t0. NaN if industry missing."""
    gp = np.asarray(c.economy.ts.historic("good_prices"), dtype=float)
    industries = list(c.firms.industries)
    if industry_code not in industries:
        return np.full(len(gp), np.nan)
    prices = gp[:, industries.index(industry_code)]
    return _safe_div(prices, prices[0] if len(prices) else np.nan)


def _hh_investment_price_index(c):
    """Laspeyres HH investment price index from good_prices @ investment_weights."""
    gp = np.asarray(c.economy.ts.historic("good_prices"), dtype=float)
    weights = np.asarray(c.households.investment_weights, dtype=float).ravel()
    total = weights.sum()
    if total > 0:
        weights = weights / total
    levels = gp @ weights
    return _safe_div(levels, levels[0] if len(levels) else np.nan)


def _extra_investment_price_index(c):
    """Paasche-style index from extra_investment industry mix; else HH investment PI."""
    historic = c.households.ts.historic("extra_investment")
    gp = np.asarray(c.economy.ts.historic("good_prices"), dtype=float)
    hh_inv_pi = _hh_investment_price_index(c)
    out = np.empty(len(historic), dtype=float)
    for t, mat in enumerate(historic):
        arr = np.asarray(mat, dtype=float)
        industry_spend = arr.sum(axis=0) if arr.ndim > 1 else arr
        total = float(np.asarray(industry_spend).sum())
        if total <= 0 or t >= len(gp):
            out[t] = hh_inv_pi[t] if t < len(hh_inv_pi) else np.nan
            continue
        w = industry_spend / total
        level_t = float(np.dot(gp[t], w))
        level_0 = float(np.dot(gp[0], w))
        out[t] = level_t / level_0 if level_0 != 0 else np.nan
    return out


def _gdp_deflator(c):
    return _safe_div(_r_gdp_nominal(c), _r_gdp_real(c))


# --- Nominal getters ---


def _r_gdp_nominal(c):
    return np.asarray(c.economy.gdp_output(), dtype=float)


def _r_gov_debt(c):
    return c.central_government.ts.get_aggregate("debt")


def _r_gov_debt_to_gdp_nominal(c):
    """Government debt as a percentage of nominal GDP."""
    return _safe_div(np.asarray(_r_gov_debt(c), dtype=float) * 100.0, _r_gdp_nominal(c))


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
    return np.asarray(c.households.ts.get_aggregate("wealth_main_residence"), dtype=float) + np.asarray(
        c.households.ts.get_aggregate("wealth_other_properties"), dtype=float
    )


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


# ONS electricity is D351; the OECD list keeps electricity and gas together as D.
_ELECTRICITY_CODES = ("D351", "D")
_GAS_CODES = ("D352_3",)
_OIL_CODES = ("C19",)


def _present_industry(c, codes: tuple[str, ...]) -> str | None:
    industries = c.firms.industries
    return next((code for code in codes if code in industries), None)


def _r_hh_fuel_consumption(c, codes: tuple[str, ...]):
    code = _present_industry(c, codes)
    if code is None:
        return np.full(len(c.households.ts.historic("industry_consumption")), np.nan)
    return _r_hh_industry_consumption(c, code)


def _fuel_price_index(c, codes: tuple[str, ...]):
    code = _present_industry(c, codes)
    if code is None:
        return np.full(len(c.economy.ts.historic("good_prices")), np.nan)
    return _sector_price_index(c, code)


# --- Real getters ---


def _r_gdp_real(c):
    """Output-side double deflation at base-period sector good_prices; taxes/rent via CPI."""
    production = np.asarray(c.firms.ts.historic("production"), dtype=float)
    used_ii = np.asarray(c.firms.ts.historic("used_intermediate_inputs"), dtype=float)
    good_prices = np.asarray(c.economy.ts.historic("good_prices"), dtype=float)
    industries = np.asarray(c.firms.states["Industry"], dtype=int)
    p0 = good_prices[0]
    base_output_prices = p0[industries]
    real_gross_output = (production * base_output_prices[np.newaxis, :]).sum(axis=1)
    if used_ii.ndim == 3:
        real_ii = (used_ii * p0[np.newaxis, np.newaxis, :]).sum(axis=(1, 2))
    else:
        real_ii = np.full(len(production), np.nan)
    cpi = _cpi(c)
    taxes_production = np.asarray(c.economy.ts.get_aggregate("total_taxes_on_production"), dtype=float)
    taxes_products = np.asarray(c.economy.ts.get_aggregate("total_taxes_less_subsidies_on_products"), dtype=float)
    rent_paid = np.asarray(c.economy.ts.get_aggregate("total_real_rent_paid"), dtype=float)
    rent_imputed = np.asarray(c.economy.ts.get_aggregate("total_imp_rent_paid"), dtype=float)
    return (
        real_gross_output
        - real_ii
        - _deflate(taxes_production, cpi)
        + _deflate(taxes_products, cpi)
        + _deflate(rent_paid, cpi)
        + _deflate(rent_imputed, cpi)
    )


def _r_gov_debt_real(c):
    return _deflate(_r_gov_debt(c), _cpi(c))


def _r_gov_revenue_real(c):
    return _deflate(_r_gov_revenue(c), _cpi(c))


def _r_gov_deficit_real(c):
    return _deflate(_r_gov_deficit(c), _cpi(c))


def _r_hh_income_real(c):
    return _deflate(_r_hh_income(c), _cpi(c))


def _r_hh_consumption_real(c):
    return _deflate(_r_hh_consumption(c), _cpi(c))


def _r_hh_target_consumption_real(c):
    return _deflate(_r_hh_target_consumption(c), _cpi(c))


def _r_hh_realised_consumption_real(c):
    return _deflate(_r_hh_realised_consumption(c), _cpi(c))


def _r_hh_investment_real(c):
    return _deflate(_r_hh_investment(c), _hh_investment_price_index(c))


def _r_hh_target_investment_real(c):
    return _deflate(_r_hh_target_investment(c), _hh_investment_price_index(c))


def _r_hh_realised_investment_real(c):
    return _deflate(_r_hh_realised_investment(c), _hh_investment_price_index(c))


def _r_hh_extra_investment_real(c):
    return _deflate(_r_hh_extra_investment(c), _extra_investment_price_index(c))


def _r_hh_fuel_consumption_real(c, codes: tuple[str, ...]):
    return _deflate(_r_hh_fuel_consumption(c, codes), _fuel_price_index(c, codes))


def _r_hh_debt_total_real(c):
    return _deflate(_r_hh_debt_total(c), _cpi(c))


def _r_hh_wealth_total_real(c):
    return _deflate(_r_hh_wealth_total(c), _cpi(c))


def _r_hh_wealth_property_real(c):
    return _deflate(_r_hh_wealth_property(c), _hpi(c))


def _r_hh_wealth_investment_real(c):
    return _deflate(_r_hh_wealth_investment(c), _hh_investment_price_index(c))


def _r_hh_wealth_savings_real(c):
    return _deflate(_r_hh_wealth_savings(c), _cpi(c))


def profits_by_industry(country) -> pd.DataFrame:
    """Sum firm ``profits`` by industry over time (columns = industry codes)."""
    firms = country.firms
    profits = np.asarray(firms.ts.historic("profits"), dtype=float)
    if profits.ndim != 2:
        raise ValueError(f"Expected 2D firm profits timeseries, got shape {profits.shape}")
    industry_labels = [firms.industries[i] for i in firms.states["Industry"]]
    return pd.DataFrame(profits, columns=pd.Index(industry_labels, name="Industry")).T.groupby(level=0).sum().T


REPORTING_VARIABLES = {
    # Price / deflator indices (unsuffixed)
    "CPI Level": _cpi,
    "HPI Level": _hpi,
    "Sector Price Index Electricity": lambda c: _fuel_price_index(c, _ELECTRICITY_CODES),
    "Sector Price Index Gas": lambda c: _fuel_price_index(c, _GAS_CODES),
    "Sector Price Index Oil": lambda c: _fuel_price_index(c, _OIL_CODES),
    "HH Investment Price Index": _hh_investment_price_index,
    "GDP Deflator": _gdp_deflator,
    # GDP
    "GDP_nominal": _r_gdp_nominal,
    "GDP_real": _r_gdp_real,
    # Government
    "Government Debt_nominal": _r_gov_debt,
    "Government Debt_real": _r_gov_debt_real,
    "Government Debt / GDP_nominal": _r_gov_debt_to_gdp_nominal,
    "Government Revenue_nominal": _r_gov_revenue,
    "Government Revenue_real": _r_gov_revenue_real,
    "Government Deficit_nominal": _r_gov_deficit,
    "Government Deficit_real": _r_gov_deficit_real,
    # Household flows
    "Household Income_nominal": _r_hh_income,
    "Household Income_real": _r_hh_income_real,
    "Household Consumption_nominal": _r_hh_consumption,
    "Household Consumption_real": _r_hh_consumption_real,
    "Household Target Consumption_nominal": _r_hh_target_consumption,
    "Household Target Consumption_real": _r_hh_target_consumption_real,
    "Household Realised Consumption_nominal": _r_hh_realised_consumption,
    "Household Realised Consumption_real": _r_hh_realised_consumption_real,
    "Household Investment_nominal": _r_hh_investment,
    "Household Investment_real": _r_hh_investment_real,
    "Household Target Investment_nominal": _r_hh_target_investment,
    "Household Target Investment_real": _r_hh_target_investment_real,
    "Household Realised Investment_nominal": _r_hh_realised_investment,
    "Household Realised Investment_real": _r_hh_realised_investment_real,
    "Household Extra Investment_nominal": _r_hh_extra_investment,
    "Household Extra Investment_real": _r_hh_extra_investment_real,
    "Household Consumption Electricity_nominal": lambda c: _r_hh_fuel_consumption(c, _ELECTRICITY_CODES),
    "Household Consumption Electricity_real": lambda c: _r_hh_fuel_consumption_real(c, _ELECTRICITY_CODES),
    "Household Consumption Gas_nominal": lambda c: _r_hh_fuel_consumption(c, _GAS_CODES),
    "Household Consumption Gas_real": lambda c: _r_hh_fuel_consumption_real(c, _GAS_CODES),
    "Household Consumption Oil_nominal": lambda c: _r_hh_fuel_consumption(c, _OIL_CODES),
    "Household Consumption Oil_real": lambda c: _r_hh_fuel_consumption_real(c, _OIL_CODES),
    # Household stocks
    "Household Debt Total_nominal": _r_hh_debt_total,
    "Household Debt Total_real": _r_hh_debt_total_real,
    "Household Wealth Total_nominal": _r_hh_wealth_total,
    "Household Wealth Total_real": _r_hh_wealth_total_real,
    "Household Property Wealth_nominal": _r_hh_wealth_property,
    "Household Property Wealth_real": _r_hh_wealth_property_real,
    "Household Real Assets_nominal": _r_hh_wealth_investment,
    "Household Real Assets_real": _r_hh_wealth_investment_real,
    "Household Savings_nominal": _r_hh_wealth_savings,
    "Household Savings_real": _r_hh_wealth_savings_real,
    # Rates / shares (unsuffixed)
    "Retrofitted Housing Proportion": _r_retrofitted_housing_proportion,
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
              Example: {"Household Real Assets_nominal": ("households", "wealth_other_real_assets")}
            * {column_name: callable_function} for method calls or custom calculations
              Example: {"Production": lambda country: country.firms.total_production()}
        - file_path: where to save shallow output csv (directory path)
        - include_defaults: Boolean, whether to include variables from default shallow output dictionary

    Creates a dataframe of specified model outputs and saves to csv.

    Money stocks/flows use ``_nominal`` / ``_real`` suffixes. Rates and price
    indices are unsuffixed.
    """
    country = simulation.countries[country_code]

    if include_defaults:
        shallow_df = simulation.get_country_shallow_output(country_code)
        debt_df = simulation.get_country_debt_debug_output(country_code)
        housing_df = simulation.get_country_housing_debug_output(country_code)
        production_df = simulation.get_country_production_debug_output(country_code)
        labour_df = simulation.get_country_labour_debug_output(country_code)
        shallow_df = pd.concat([shallow_df, debt_df, production_df, labour_df, housing_df], axis=1)
    else:
        shallow_df = pd.DataFrame()

    for key, value in variables.items():
        try:
            if callable(value):
                shallow_df[key] = value(country)
            elif isinstance(value, tuple) and len(value) == 2:
                agent_name, attribute_name = value
                agent_obj = getattr(country, agent_name)

                if hasattr(agent_obj, "ts"):
                    shallow_df[key] = agent_obj.ts.get_aggregate(attribute_name)
                else:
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
