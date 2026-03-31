"""Firms energy transition pre-hook.

This pre-hook applies a **temporary** intervention-period adjustment to intermediate
input coefficients for selected energy inputs for selected target industries.

Key design:
- It does **not** mutate `firms.states["intermediate_tech_multipliers"]` (which may encode
  persistent technical progress).
- Instead, it writes a separate multiplicative layer
  `firms.states["intermediate_tech_intervention_multipliers"]` that is applied in addition
  to any baseline intermediate multipliers.

Intervention period definition:
- A year is considered an intervention year iff it appears in the CSV schedule.

Behavior:
- If current year is an intervention year: set intervention multipliers for the relevant
  target firms and input sectors to the schedule factors for that year.
- If not an intervention year: set those intervention multipliers to 1.0.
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
    target_industries: list[str],
    target_industries_oil: list[str],
    electricity_sector_code: str = "D",
    oil_sector_codes: tuple[str, str] = ("C19", "B05"),
) -> Callable[[Simulation, int, int, int], None]:
    """Create the firms energy transition pre-hook.

    Args:
        country_code: Country code present in the simulation (e.g. "GBR").
        csv_path: Path to a CSV with columns ["year", "electricity_multiplier", "oil_multiplier"].
            Years present in the CSV define the intervention period.
        target_industries: List of industry codes to apply the electricity multiplier to
            (e.g. ["C25", "C26", "C27"]).
        target_industries_oil: List of industry codes to apply the oil multiplier to.
        electricity_sector_code: Industry code representing electricity inputs. Defaults to "D".
        oil_sector_codes: Industry codes representing oil-related inputs to scale for the oil intervention.
            Defaults to ("C19", "B05") and multiplies purchases from both sectors.
    """
    path = Path(csv_path)
    df = pd.read_csv(path)
    required = ["year", "electricity_multiplier", "oil_multiplier"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Firms energy transition hook: CSV file missing required columns "
            f"{missing}. Found columns: {list(df.columns)}"
        )

    year_to_electricity_multiplier: dict[int, float] = {}
    year_to_oil_multiplier: dict[int, float] = {}
    for _, row in df.iterrows():
        y = int(row["year"])
        elec = float(row["electricity_multiplier"])
        oil = float(row["oil_multiplier"])
        if not np.isfinite(elec) or elec <= 0.0:
            raise ValueError(
                "Firms energy transition hook: electricity_multiplier must be a finite positive number. "
                f"Got {elec} for year {y}."
            )
        if not np.isfinite(oil) or oil <= 0.0:
            raise ValueError(
                "Firms energy transition hook: oil_multiplier must be a finite positive number. "
                f"Got {oil} for year {y}."
            )
        year_to_electricity_multiplier[y] = elec
        year_to_oil_multiplier[y] = oil

    def firms_energy_transition_hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        country = simulation.countries[country_code]
        firms = country.firms
        industries = firms.industries

        electricity_idx = industries.index(electricity_sector_code) if electricity_sector_code in industries else None
        oil_input_indices = [industries.index(c) for c in oil_sector_codes if c in industries]

        elec_target_indices = [industries.index(c) for c in target_industries if c in industries]
        oil_target_indices = [industries.index(c) for c in target_industries_oil if c in industries]
        if not elec_target_indices and not oil_target_indices:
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

        if not np.any(elec_target_firms_mask) and not np.any(oil_target_firms_mask):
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

        # Apply current timestep's intervention factor only if we're in an intervention year.
        year_int = int(year)
        is_intervention_year = year_int in year_to_electricity_multiplier
        desired_electricity = 1.0
        desired_oil = 1.0
        if is_intervention_year:
            desired_electricity = float(year_to_electricity_multiplier[year_int])
            desired_oil = float(year_to_oil_multiplier[year_int])

        # Reset and apply electricity intervention layer each step.
        if electricity_idx is not None and np.any(elec_target_firms_mask):
            intervention[:, electricity_idx] = 1.0
            if is_intervention_year:
                intervention[elec_target_firms_mask, electricity_idx] = desired_electricity

        # Reset and apply oil intervention layer each step for each oil input sector.
        if oil_input_indices and np.any(oil_target_firms_mask):
            for idx in oil_input_indices:
                intervention[:, idx] = 1.0
                if is_intervention_year:
                    intervention[oil_target_firms_mask, idx] = desired_oil

    return firms_energy_transition_hook

