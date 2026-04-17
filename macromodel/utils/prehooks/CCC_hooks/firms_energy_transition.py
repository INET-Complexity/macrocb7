"""Firms energy transition pre-hook.

This pre-hook applies an adjustment to intermediate input coefficients
for selected energy inputs for selected target industries.

Key design:
Create a firm state variable (`intermediate_tech_intervention_multipliers`) that is applied in
addition to any baseline intermediate multipliers (i.e. do not override endogenous productivity
improvements).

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

    # Create a helper function to deal with negative and NaN multiplier values.
    def _def_multiplier(value: float, *, previous: float | None) -> tuple[float, bool]:
        """
        Resolve a multiplier value.

        If the provided value is NaN or non-positive, carry forward the previous timestep's
        multiplier (when available). If no previous multiplier exists, default to 1.0.

        Returns:
            (resolved_value, was_value_valid)
        """
        if not np.isfinite(value) or value <= 0.0:
            return (1.0 if previous is None else float(previous), False)
        return (float(value), True)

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

        prev_elec: float | None = None
        prev_oil: float | None = None
        prev_gas: float | None = None

        for _, row in grp.iterrows():
            y = int(row["year"])
            elec_raw = float(row["electricity_multiplier"])
            oil_raw = float(row["oil_multiplier"])
            gas_raw = float(row["gas_multiplier"])

            elec_val, elec_ok = _def_multiplier(elec_raw, previous=prev_elec)
            oil_val, oil_ok = _def_multiplier(oil_raw, previous=prev_oil)
            gas_val, gas_ok = _def_multiplier(gas_raw, previous=prev_gas)

            year_to_elec[y] = elec_val
            year_to_oil[y] = oil_val
            year_to_gas[y] = gas_val

            if elec_ok:
                prev_elec = elec_val
            if oil_ok:
                prev_oil = oil_val
            if gas_ok:
                prev_gas = gas_val

        elec_mult_by_industry[ind] = year_to_elec
        oil_mult_by_industry[ind] = year_to_oil
        gas_mult_by_industry[ind] = year_to_gas

    def _desired_multiplier(mapping: dict[str, dict[int, float]], *, buyer_industry_code: str, year_int: int) -> float:
        return float(mapping.get(buyer_industry_code, {}).get(year_int, 1.0))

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
        # Per-industry: apply multiplier by buyer industry_code, defaulting to 1.0 when missing.
        if electricity_idx is not None and np.any(elec_target_firms_mask):
            intervention[:, electricity_idx] = 1.0
            for buyer_code in resolved_elec_targets:
                if buyer_code not in industries:
                    continue
                buyer_idx = industries.index(buyer_code)
                buyer_mask = firm_industry_idx == buyer_idx
                if not np.any(buyer_mask):
                    continue
                desired_electricity = _desired_multiplier(
                    elec_mult_by_industry, buyer_industry_code=buyer_code, year_int=year_int
                )
                intervention[buyer_mask, electricity_idx] *= desired_electricity

        if oil_input_indices and np.any(oil_target_firms_mask):
            for idx in oil_input_indices:
                intervention[:, idx] = 1.0
                for buyer_code in resolved_oil_targets:
                    if buyer_code not in industries:
                        continue
                    buyer_idx = industries.index(buyer_code)
                    buyer_mask = firm_industry_idx == buyer_idx
                    if not np.any(buyer_mask):
                        continue
                    desired_oil = _desired_multiplier(
                        oil_mult_by_industry, buyer_industry_code=buyer_code, year_int=year_int
                    )
                    intervention[buyer_mask, idx] *= desired_oil

        if gas_input_idx is not None and np.any(gas_target_firms_mask):
            intervention[:, gas_input_idx] = 1.0
            for buyer_code in resolved_gas_targets:
                if buyer_code not in industries:
                    continue
                buyer_idx = industries.index(buyer_code)
                buyer_mask = firm_industry_idx == buyer_idx
                if not np.any(buyer_mask):
                    continue
                desired_gas = _desired_multiplier(
                    gas_mult_by_industry, buyer_industry_code=buyer_code, year_int=year_int
                )
                intervention[buyer_mask, gas_input_idx] *= desired_gas

    return firms_energy_transition_hook
