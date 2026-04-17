"""Firms energy transition pre-hook.

This pre-hook applies an adjustment to intermediate input coefficients
for selected energy inputs for selected target industries.

"""

import logging
from pathlib import Path
from typing import Callable, Union

import numpy as np
import pandas as pd

from macromodel.simulation import Simulation


def create_firms_energy_transition_hook(
    country_code: str,
    csv_path: Union[str, Path],
    target_industries_electricity: list[str],
    target_industries_oil: list[str] | None = None,
    target_industries_gas: list[str] | None = None,
    electricity_sector_code: str = "D",
    oil_sector_codes: tuple[str, ...] = ("C19",),
    gas_sector_code: str = "B05",
) -> Callable[[Simulation, int, int, int], None]:
    """Create the firms energy transition pre-hook.

    Args:
        country_code: Country code (e.g. "GBR").
        csv_path: Path to a CSV with per-industry multipliers (applied by buyer industry_code):
            ["industry_code", "year", "electricity_multiplier", "oil_multiplier", "gas_multiplier"]
        target_industries_electricity: List of industry codes to apply the electricity multiplier to
            (e.g. ["C25", "C26", "C27"]).
        target_industries_oil: List of industry codes to apply the oil multiplier to.
        target_industries_gas: List of industry codes to apply the gas multiplier to.
        electricity_sector_code: Industry code representing electricity inputs. Defaults to "D".
        oil_sector_codes: Industry codes representing oil-related inputs. Defaults to ("C19",).
        gas_sector_code: Industry code representing gas inputs. Defaults to "B05".
    """
    # Read in the csv file.
    path = Path(csv_path)
    df = pd.read_csv(path)
    required = ["industry_code", "year", "electricity_multiplier", "oil_multiplier", "gas_multiplier"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Firms energy transition hook: CSV file missing required columns "
            f"{missing}. Found columns: {list(df.columns)}"
        )

    # Per-industry: industry_code -> (year -> multiplier)
    elec_mult_by_industry: dict[str, dict[int, float]] = {}
    oil_mult_by_industry: dict[str, dict[int, float]] = {}
    gas_mult_by_industry: dict[str, dict[int, float]] = {}

    df_sorted = df.sort_values(["industry_code", "year"])
    for industry_code, grp in df_sorted.groupby("industry_code", sort=False):
        ind = str(industry_code)
        year_to_elec: dict[int, float] = {}
        year_to_oil: dict[int, float] = {}
        year_to_gas: dict[int, float] = {}

        for _, row in grp.iterrows():
            y = int(row["year"])
            elec = float(row["electricity_multiplier"])
            oil = float(row["oil_multiplier"])
            gas = float(row["gas_multiplier"])

            if elec == 0.0:
                elec = 0.0001
            if oil == 0.0:
                oil = 0.0001
            if gas == 0.0:
                gas = 0.0001

            year_to_elec[y] = elec
            year_to_oil[y] = oil
            year_to_gas[y] = gas

        elec_mult_by_industry[ind] = year_to_elec
        oil_mult_by_industry[ind] = year_to_oil
        gas_mult_by_industry[ind] = year_to_gas

    def _make_yearly_matrix(mapping: dict[str, dict[int, float]]) -> tuple[pd.DataFrame, int | None, int | None]:
        """
        Build a (year x industry_code) matrix of multipliers.

        Uses a dense year index so we can index by `year` like other CCC hooks and
        ensure yearly values apply at *each timestep* within that year.
        """
        if not mapping:
            empty = pd.DataFrame(dtype=float)
            return empty, None, None

        wide = pd.DataFrame.from_dict(mapping, orient="columns").sort_index()
        if wide.empty:
            return wide, None, None

        min_year = int(wide.index.min())
        max_year = int(wide.index.max())
        years_full = pd.Index(np.arange(min_year, max_year + 1, dtype=int), name="year")
        wide = wide.reindex(years_full).ffill()
        return wide, min_year, max_year

    elec_yearly, elec_min_year, elec_max_year = _make_yearly_matrix(elec_mult_by_industry)
    oil_yearly, oil_min_year, oil_max_year = _make_yearly_matrix(oil_mult_by_industry)
    gas_yearly, gas_min_year, gas_max_year = _make_yearly_matrix(gas_mult_by_industry)

    def _row_for_year(yearly: pd.DataFrame, *, year_int: int, min_year: int | None, max_year: int | None) -> pd.Series:
        if yearly.empty or min_year is None or max_year is None:
            return pd.Series(dtype=float)
        if year_int < min_year:
            return pd.Series(1.0, index=yearly.columns, dtype=float)
        if year_int > max_year:
            return yearly.iloc[-1]
        return yearly.loc[year_int]

    def firms_energy_transition_hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        country = simulation.countries[country_code]
        firms = country.firms
        industries = firms.industries

        resolved_elec_targets = target_industries_electricity
        resolved_oil_targets = target_industries_oil if target_industries_oil is not None else []
        resolved_gas_targets = target_industries_gas if target_industries_gas is not None else []

        # Define the electricity, oil, and gas producers
        electricity_idx = industries.index(electricity_sector_code) if electricity_sector_code in industries else None
        oil_input_indices = [industries.index(c) for c in oil_sector_codes if c in industries]
        gas_input_idx = industries.index(gas_sector_code) if gas_sector_code in industries else None

        # Define the electricity, oil, and gas buyers
        elec_target_indices = [industries.index(c) for c in resolved_elec_targets if c in industries]
        oil_target_indices = [industries.index(c) for c in resolved_oil_targets if c in industries]
        gas_target_indices = [industries.index(c) for c in resolved_gas_targets if c in industries]
        if not elec_target_indices and not oil_target_indices and not gas_target_indices:
            return

        firm_industry_idx = firms.states["Industry"]
        if elec_target_indices:
            elec_target_firms_mask = np.isin(
                firm_industry_idx, np.array(elec_target_indices, dtype=firm_industry_idx.dtype)
            )
        else:
            elec_target_firms_mask = np.zeros_like(firm_industry_idx, dtype=bool)

        if oil_target_indices:
            oil_target_firms_mask = np.isin(
                firm_industry_idx, np.array(oil_target_indices, dtype=firm_industry_idx.dtype)
            )
        else:
            oil_target_firms_mask = np.zeros_like(firm_industry_idx, dtype=bool)

        if gas_target_indices:
            gas_target_firms_mask = np.isin(
                firm_industry_idx, np.array(gas_target_indices, dtype=firm_industry_idx.dtype)
            )
        else:
            gas_target_firms_mask = np.zeros_like(firm_industry_idx, dtype=bool)

        if (
            not np.any(elec_target_firms_mask)
            and not np.any(oil_target_firms_mask)
            and not np.any(gas_target_firms_mask)
        ):
            return

        n_firms = len(firm_industry_idx)
        n_industries = len(industries)

        intervention = firms.states.get("intermediate_tech_intervention_multipliers")
        # Ensure the intervention multipliers matrix exists in a correct shape.
        if intervention is None or intervention.shape != (n_firms, n_industries):
            intervention = np.ones((n_firms, n_industries), dtype=float)
            firms.states["intermediate_tech_intervention_multipliers"] = intervention
        elif not np.issubdtype(intervention.dtype, np.floating):
            intervention = intervention.astype(float, copy=False)
            firms.states["intermediate_tech_intervention_multipliers"] = intervention

        year_int = int(year)
        # Per-industry: apply multiplier by buyer industry_code at *each timestep*.
        if electricity_idx is not None and np.any(elec_target_firms_mask):
            row = _row_for_year(elec_yearly, year_int=year_int, min_year=elec_min_year, max_year=elec_max_year)
            vec = row.reindex(industries).to_numpy(dtype=float)
            if resolved_elec_targets:
                target_mask = np.isin(np.array(industries, dtype=object), np.array(resolved_elec_targets, dtype=object))
                vec = np.where(target_mask, vec, 1.0)
            intervention[:, electricity_idx] = vec[firm_industry_idx]

        if oil_input_indices and np.any(oil_target_firms_mask):
            row = _row_for_year(oil_yearly, year_int=year_int, min_year=oil_min_year, max_year=oil_max_year)
            vec = row.reindex(industries).to_numpy(dtype=float)
            if resolved_oil_targets:
                target_mask = np.isin(np.array(industries, dtype=object), np.array(resolved_oil_targets, dtype=object))
                vec = np.where(target_mask, vec, 1.0)
            for idx in oil_input_indices:
                intervention[:, idx] = vec[firm_industry_idx]

        if gas_input_idx is not None and np.any(gas_target_firms_mask):
            row = _row_for_year(gas_yearly, year_int=year_int, min_year=gas_min_year, max_year=gas_max_year)
            vec = row.reindex(industries).to_numpy(dtype=float)
            if resolved_gas_targets:
                target_mask = np.isin(np.array(industries, dtype=object), np.array(resolved_gas_targets, dtype=object))
                vec = np.where(target_mask, vec, 1.0)
            intervention[:, gas_input_idx] = vec[firm_industry_idx]

    return firms_energy_transition_hook
