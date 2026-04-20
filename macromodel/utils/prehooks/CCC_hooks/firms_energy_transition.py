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
        #
        # Empirically, changing intermediate coefficients right at Q1 can create a one-quarter
        # "stock adjustment" dip that shows up in Q2 (because intermediate input stocks were
        # accumulated under the previous coefficients). To avoid this artifact, we preload
        # next year's intervention multipliers at Q4 (month 10), so firms have one quarter
        # to adjust stocks before the year starts.
        #
        # - At Q1 (month 1): apply the current year's schedule (covers simulation start).
        # - At Q4 (month 10): apply the *next* year's schedule (preload).
        # - Otherwise: no-op.
        month_int = int(month)
        year_int = int(year)
        if month_int == 10:
            effective_year = year_int + 1
        elif month_int == 1:
            effective_year = year_int
        else:
            return

        resolved_elec_targets = target_industries_electricity
        resolved_oil_targets = target_industries_oil if target_industries_oil is not None else []
        resolved_gas_targets = target_industries_gas if target_industries_gas is not None else []

        year_int = effective_year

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

        intervention = firms.states.get("intermediate_tech_intervention_multipliers")
        n_firms = len(firms.states["Industry"])
        n_industries = len(industries)
        # Ensure the intervention multipliers matrix exists in a correct shape.
        if intervention is None or intervention.shape != (n_firms, n_industries):
            intervention = np.ones((n_firms, n_industries), dtype=float)
            firms.states["intermediate_tech_intervention_multipliers"] = intervention
        elif not np.issubdtype(intervention.dtype, np.floating):
            intervention = intervention.astype(float, copy=False)
            firms.states["intermediate_tech_intervention_multipliers"] = intervention

        # Outside intervention years: explicitly neutralize the energy columns we own,
        # so multipliers from a previous intervention year can't leak forward.
        if year_int not in years_in_csv:
            for idx in touched_input_indices:
                intervention[:, idx] = 1.0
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

        # Intervention year: start from neutral on the energy columns we own each call,
        # then layer in the intended multipliers. This prevents stale quarter-to-quarter values.
        # Additionally, rescale *current intermediate input stocks* to avoid a one-quarter
        # "adjustment dip" when coefficients change discretely. Coefficients enter the
        # limiting-input calculation multiplicatively, so we keep stock × multiplier
        # approximately invariant at the moment of the policy change:
        #
        #   stock_new * mult_new = stock_old * mult_old  =>  stock_new = stock_old * (mult_old / mult_new)
        #
        # This avoids creating an artificial within-year seasonal pattern purely from
        # the timing of the hook, while still changing the effective coefficients for
        # subsequent targeting and buying decisions.
        current_stock = firms.ts.current("intermediate_inputs_stock")
        for idx in touched_input_indices:
            old_mult = intervention[:, idx].copy()
            intervention[:, idx] = 1.0
            # Apply the neutralisation consistently to stocks too (no change implied).
            # (old_mult / 1.0) leaves stock unchanged.
            if current_stock is not None:
                current_stock[:, idx] *= old_mult  # old_mult / 1.0

        # Apply multipliers during intervention years (explicitly present in CSV).
        if electricity_idx is not None and np.any(elec_target_firms_mask):
            vec = _vector_for_year(elec_yearly, year_int=year_int, industries_list=industries)
            if resolved_elec_targets:
                target_mask = np.isin(np.array(industries, dtype=object), np.array(resolved_elec_targets, dtype=object))
                vec = np.where(target_mask, vec, 1.0)
            new_mult = vec[firm_industry_idx]
            if current_stock is not None:
                current_stock[:, electricity_idx] /= new_mult
            intervention[:, electricity_idx] = new_mult

        if oil_input_indices and np.any(oil_target_firms_mask):
            vec = _vector_for_year(oil_yearly, year_int=year_int, industries_list=industries)
            if resolved_oil_targets:
                target_mask = np.isin(np.array(industries, dtype=object), np.array(resolved_oil_targets, dtype=object))
                vec = np.where(target_mask, vec, 1.0)
            for idx in oil_input_indices:
                new_mult = vec[firm_industry_idx]
                if current_stock is not None:
                    current_stock[:, idx] /= new_mult
                intervention[:, idx] = new_mult

        if gas_input_idx is not None and np.any(gas_target_firms_mask):
            vec = _vector_for_year(gas_yearly, year_int=year_int, industries_list=industries)
            if resolved_gas_targets:
                target_mask = np.isin(np.array(industries, dtype=object), np.array(resolved_gas_targets, dtype=object))
                vec = np.where(target_mask, vec, 1.0)
            new_mult = vec[firm_industry_idx]
            if current_stock is not None:
                current_stock[:, gas_input_idx] /= new_mult
            intervention[:, gas_input_idx] = new_mult

    return firms_energy_transition_hook
