"""

Track where the domestic production of selected industries is sold to:
firms (capital or intermediate inputs), households, the government, or abroad (exports)?

"""

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# Use the fossil fuel industries B05 and C19 as default industries
DEFAULT_INDUSTRIES = ("B05", "C19")

_CHANNELS = (
    "production",
    "inventory_change",
    "sold",
    "sold_to_domestic",
    "households",
    "government",
    "firms_intermediate",
    "firms_capital",
    "exports",
    "accounted",
    "residual",
)


def _as_float_array(historic) -> np.ndarray:
    return np.asarray(historic, dtype=float)


# Sum across individual agents
def _sum_buyers_from_source(agent, source_country: str, industry_idx: int, n_timesteps: int) -> np.ndarray:
    key = f"real_amount_bought_from_{source_country}"
    if key not in agent.ts.get_keys():
        return np.full(n_timesteps, np.nan)
    arr = _as_float_array(agent.ts.historic(key))
    if arr.ndim != 3 or arr.shape[2] <= industry_idx:
        return np.full(n_timesteps, np.nan)
    series = np.nansum(arr[:, :, industry_idx], axis=1)
    return _align_length(series, n_timesteps)


def _align_length(series: np.ndarray, n_timesteps: int) -> np.ndarray:
    out = np.full(n_timesteps, np.nan)
    n = min(len(series), n_timesteps)
    out[:n] = series[:n]
    return out


# Sum across firms in an industry
def _sum_firms_in_industry(arr: np.ndarray, firm_industry: np.ndarray, industry_idx: int, n_timesteps: int) \
        -> np.ndarray:
    if arr.ndim != 2:
        return np.full(n_timesteps, np.nan)
    mask = firm_industry == industry_idx
    series = np.nansum(arr[:, mask], axis=1)
    return _align_length(series, n_timesteps)


# Distinguish between intermediate inputs and capital goods bought domestically
def _firm_domestic_ii_and_k(
    firms,
    source_country: str,
    industry_idx: int,
    n_timesteps: int,
) -> tuple[np.ndarray, np.ndarray]:
    from_key = f"real_amount_bought_from_{source_country}"
    missing = np.full(n_timesteps, np.nan)
    needed = (
        from_key,
        "real_amount_bought_as_intermediate_inputs",
        "real_amount_bought_as_capital_goods",
    )
    if any(key not in firms.ts.get_keys() for key in needed):
        return missing.copy(), missing.copy()

    from_dom = _as_float_array(firms.ts.historic(from_key))
    ii = _as_float_array(firms.ts.historic("real_amount_bought_as_intermediate_inputs"))
    cap = _as_float_array(firms.ts.historic("real_amount_bought_as_capital_goods"))
    if from_dom.ndim != 3 or ii.ndim != 3 or cap.ndim != 3:
        return missing.copy(), missing.copy()

    n = min(from_dom.shape[0], ii.shape[0], cap.shape[0], n_timesteps)
    from_i = from_dom[:n, :, industry_idx]
    ii_i = ii[:n, :, industry_idx]
    cap_i = cap[:n, :, industry_idx]
    total = ii_i + cap_i
    share_ii = np.divide(ii_i, total, out=np.zeros_like(ii_i), where=total > 0)
    ii_dom = np.nansum(from_i * share_ii, axis=1)
    cap_dom = np.nansum(from_i * (1.0 - share_ii), axis=1)
    return _align_length(ii_dom, n_timesteps), _align_length(cap_dom, n_timesteps)


# Define the tracking function
def extract_domestic_production_destination(
    simulation,
    country_name: str,
    industries: Sequence[str] = DEFAULT_INDUSTRIES,
    output_path: Optional[Path | str] = None,
) -> pd.DataFrame:
    """Track where domestic production of selected industries is sold to.

    Args:
        simulation: Completed (or initialised) Simulation.
        country_name: Producing country (e.g. ``"GBR"``).
        industries: Seller industry codes to report. Defaults to B05 and C19.
        output_path: Optional CSV path.

    Returns:
        DataFrame indexed by Time, columns MultiIndex (industry, channel).
        Quantities are real (physical) units. ``residual`` is domestic sales
        plus exports minus accounted buyer destinations.
    """
    if country_name not in simulation.countries:
        available = list(simulation.countries.keys())
        raise ValueError(f"Country '{country_name}' not found. Available: {available}")

    country = simulation.countries[country_name]
    firms = country.firms
    industry_names = list(firms.industries)
    firm_industry = firms.states["Industry"]
    production = _as_float_array(firms.ts.historic("production"))
    n_timesteps = production.shape[0]

    row_name = getattr(simulation.rest_of_the_world, "country_name", "ROW")
    sold_to_export_key = f"real_amount_sold_to_{row_name}"
    sold_to_dom_key = f"real_amount_sold_to_{country_name}"

    frames: dict[tuple[str, str], np.ndarray] = {}
    missing = [code for code in industries if code not in industry_names]
    if missing:
        raise ValueError(
            f"Requested industries {missing} are not in country '{country_name}'. "
            f"Available: {industry_names}"
        )

    for code in industries:
        idx = industry_names.index(code)

        production_i = _sum_firms_in_industry(production, firm_industry, idx, n_timesteps)

        sold = _as_float_array(firms.ts.historic("real_amount_sold"))
        sold_i = _sum_firms_in_industry(sold, firm_industry, idx, n_timesteps)

        inventory = _as_float_array(firms.ts.historic("inventory"))
        inventory_i = _sum_firms_in_industry(inventory, firm_industry, idx, n_timesteps)
        inventory_change = np.zeros(n_timesteps)
        if n_timesteps > 1:
            inventory_change[1:] = np.diff(inventory_i)

        sold_to_dom = np.full(n_timesteps, np.nan)
        if sold_to_dom_key in firms.ts.get_keys():
            sold_to_dom = _sum_firms_in_industry(
                _as_float_array(firms.ts.historic(sold_to_dom_key)),
                firm_industry,
                idx,
                n_timesteps,
            )

        exports_sold = np.full(n_timesteps, np.nan)
        if sold_to_export_key in firms.ts.get_keys():
            exports_sold = _sum_firms_in_industry(
                _as_float_array(firms.ts.historic(sold_to_export_key)),
                firm_industry,
                idx,
                n_timesteps,
            )

        households = _sum_buyers_from_source(country.households, country_name, idx, n_timesteps)
        government = _sum_buyers_from_source(country.government_entities, country_name, idx, n_timesteps)
        firms_ii, firms_k = _firm_domestic_ii_and_k(firms, country_name, idx, n_timesteps)

        exports_bought = _sum_buyers_from_source(
            simulation.rest_of_the_world, country_name, idx, n_timesteps
        )
        exports = np.where(np.isnan(exports_bought), exports_sold, exports_bought)

        accounted = households + government + firms_ii + firms_k + exports
        residual = sold_i - accounted

        frames[(code, "production")] = production_i
        frames[(code, "inventory_change")] = inventory_change
        frames[(code, "sold")] = sold_i
        frames[(code, "sold_to_domestic")] = sold_to_dom
        frames[(code, "households")] = households
        frames[(code, "government")] = government
        frames[(code, "firms_intermediate")] = firms_ii
        frames[(code, "firms_capital")] = firms_k
        frames[(code, "exports")] = exports
        frames[(code, "accounted")] = accounted
        frames[(code, "residual")] = residual

    df = pd.DataFrame(frames, index=pd.Index(range(n_timesteps), name="Time"))
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["industry", "channel"])
    df = df.reindex(
        columns=pd.MultiIndex.from_product(
            [list(industries), list(_CHANNELS)],
            names=["industry", "channel"],
        )
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path)

    return df
