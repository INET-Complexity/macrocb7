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

    # If the simulation year isn't explicitly present in the CSV, this hook should no-op.
    years_in_csv: set[int] = {int(y) for y in df["year"].dropna().unique()}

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

    def _make_yearly_matrix(mapping: dict[str, dict[int, float]]) -> pd.DataFrame:
        """Build a (year x industry_code) matrix of multipliers, indexed by year."""
        if not mapping:
            return pd.DataFrame(dtype=float)
        wide = pd.DataFrame.from_dict(mapping, orient="columns")
        if wide.empty:
            return wide
        wide.index = wide.index.astype(int)
        wide.index.name = "year"
        return wide.sort_index()

    elec_yearly = _make_yearly_matrix(elec_mult_by_industry)
    oil_yearly = _make_yearly_matrix(oil_mult_by_industry)
    gas_yearly = _make_yearly_matrix(gas_mult_by_industry)

    def _vector_for_year(yearly: pd.DataFrame, *, year_int: int, industries_list: list[str]) -> np.ndarray:
        """Get a multiplier vector for a specific intervention year.

        This hook only applies during intervention years (explicitly listed in the CSV),
        so this function assumes the year exists; missing values default to 1.0.
        """
        if yearly.empty:
            return np.ones(len(industries_list), dtype=float)
        row = yearly.loc[year_int]
        return row.reindex(industries_list).fillna(1.0).to_numpy(dtype=float)

    def firms_energy_transition_hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        country = simulation.countries[country_code]
        firms = country.firms
        industries = firms.industries

        # The simulation typically advances quarterly (months 1, 4, 7, 10).
        # We update intervention matrices only on quarter starts.
        month_int = int(month)
        if month_int not in (1, 4, 7, 10):
            return

        resolved_elec_targets = target_industries_electricity
        resolved_oil_targets = target_industries_oil if target_industries_oil is not None else []
        resolved_gas_targets = target_industries_gas if target_industries_gas is not None else []

        year_int = int(year)
        planning_year_int = year_int + 1 if month_int == 10 else year_int

        # Define the electricity, oil, and gas producers
        electricity_idx = industries.index(electricity_sector_code) if electricity_sector_code in industries else None
        oil_input_indices = [industries.index(c) for c in oil_sector_codes if c in industries]
        gas_input_idx = industries.index(gas_sector_code) if gas_sector_code in industries else None

        touched_input_indices: list[int] = []
        if electricity_idx is not None:
            touched_input_indices.append(electricity_idx)
        if oil_input_indices:
            touched_input_indices.extend(oil_input_indices)
        if gas_input_idx is not None:
            touched_input_indices.append(gas_input_idx)

        # Define the electricity, oil, and gas buyers
        elec_target_indices = [industries.index(c) for c in resolved_elec_targets if c in industries]
        oil_target_indices = [industries.index(c) for c in resolved_oil_targets if c in industries]
        gas_target_indices = [industries.index(c) for c in resolved_gas_targets if c in industries]
        if not elec_target_indices and not oil_target_indices and not gas_target_indices:
            return

        n_firms = len(firms.states["Industry"])
        n_industries = len(industries)
        firm_industry_idx = firms.states["Industry"]

        def _ensure_matrix(state_key: str) -> np.ndarray:
            mat = firms.states.get(state_key)
            if mat is None or mat.shape != (n_firms, n_industries):
                mat = np.ones((n_firms, n_industries), dtype=float)
                firms.states[state_key] = mat
            elif not np.issubdtype(mat.dtype, np.floating):
                mat = mat.astype(float, copy=False)
                firms.states[state_key] = mat
            return mat

        def _apply_for_year(mat: np.ndarray, apply_year: int) -> None:
            # Start from neutral on the energy columns we own each call.
            for idx in touched_input_indices:
                mat[:, idx] = 1.0

            if apply_year not in years_in_csv:
                return

            # Masks: which firms are in target buyer industries?
            elec_target_firms_mask = (
                np.isin(firm_industry_idx, np.array(elec_target_indices, dtype=firm_industry_idx.dtype))
                if elec_target_indices
                else np.zeros_like(firm_industry_idx, dtype=bool)
            )
            oil_target_firms_mask = (
                np.isin(firm_industry_idx, np.array(oil_target_indices, dtype=firm_industry_idx.dtype))
                if oil_target_indices
                else np.zeros_like(firm_industry_idx, dtype=bool)
            )
            gas_target_firms_mask = (
                np.isin(firm_industry_idx, np.array(gas_target_indices, dtype=firm_industry_idx.dtype))
                if gas_target_indices
                else np.zeros_like(firm_industry_idx, dtype=bool)
            )

            if (
                not np.any(elec_target_firms_mask)
                and not np.any(oil_target_firms_mask)
                and not np.any(gas_target_firms_mask)
            ):
                return

            if electricity_idx is not None and np.any(elec_target_firms_mask):
                vec = _vector_for_year(elec_yearly, year_int=apply_year, industries_list=industries)
                if resolved_elec_targets:
                    target_mask = np.isin(
                        np.array(industries, dtype=object), np.array(resolved_elec_targets, dtype=object)
                    )
                    vec = np.where(target_mask, vec, 1.0)
                mat[:, electricity_idx] = vec[firm_industry_idx]

            if oil_input_indices and np.any(oil_target_firms_mask):
                vec = _vector_for_year(oil_yearly, year_int=apply_year, industries_list=industries)
                if resolved_oil_targets:
                    target_mask = np.isin(
                        np.array(industries, dtype=object), np.array(resolved_oil_targets, dtype=object)
                    )
                    vec = np.where(target_mask, vec, 1.0)
                for idx in oil_input_indices:
                    mat[:, idx] = vec[firm_industry_idx]

            if gas_input_idx is not None and np.any(gas_target_firms_mask):
                vec = _vector_for_year(gas_yearly, year_int=apply_year, industries_list=industries)
                if resolved_gas_targets:
                    target_mask = np.isin(
                        np.array(industries, dtype=object), np.array(resolved_gas_targets, dtype=object)
                    )
                    vec = np.where(target_mask, vec, 1.0)
                mat[:, gas_input_idx] = vec[firm_industry_idx]

        # "Current" intervention layer: used for current-period feasibility/production.
        current_mat = _ensure_matrix("intermediate_tech_intervention_multipliers")
        _apply_for_year(current_mat, year_int)

        # "Planning" intervention layer: used to plan intermediate input purchases.
        # At Q4 (month 10) we look ahead one year so firms can adjust stocks in advance.
        planning_mat = _ensure_matrix("intermediate_tech_intervention_multipliers_planning")
        _apply_for_year(planning_mat, planning_year_int)

    return firms_energy_transition_hook
