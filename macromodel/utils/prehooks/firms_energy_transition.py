"""Firms energy transition pre-hook.

This pre-hook applies a **temporary** intervention-period adjustment to intermediate
input coefficients for electricity inputs (sector "D") for a set of target industries.

Key design:
- It does **not** mutate `firms.states["intermediate_tech_multipliers"]` (which may encode
  persistent technical progress).
- Instead, it writes a separate multiplicative layer
  `firms.states["intermediate_tech_intervention_multipliers"]` that is applied in addition
  to any baseline intermediate multipliers.

Intervention period definition:
- A year is considered an intervention year iff it appears in the CSV schedule.

Behavior:
- If current year is an intervention year: for firms in target industries, set the
  electricity-input intervention multiplier to the schedule factor for that year.
- If not an intervention year: set the electricity-input intervention multiplier to 1.0.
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
    electricity_sector_code: str = "D",
) -> Callable[[Simulation, int, int, int], None]:
    """Create the firms energy transition pre-hook.

    Args:
        country_code: Country code present in the simulation (e.g. "FRA").
        csv_path: Path to a CSV with columns ["year", "electricity_multiplier"]. Years present
            in the CSV define the intervention period.
        target_industries: List of industry codes to apply the multiplier to
            (e.g. ["C25", "C26", "C27"]).
        electricity_sector_code: Industry code representing electricity inputs. Defaults to "D".
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Firms energy transition hook: CSV file not found: {path}")

    df = pd.read_csv(path)
    required = ["year", "electricity_multiplier"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Firms energy transition hook: CSV file missing required columns "
            f"{missing}. Found columns: {list(df.columns)}"
        )

    year_to_multiplier: dict[int, float] = {}
    for _, row in df.iterrows():
        y = int(row["year"])
        m = float(row["electricity_multiplier"])
        if not np.isfinite(m) or m <= 0.0:
            raise ValueError(
                "Firms energy transition hook: electricity_multiplier must be a finite positive number. "
                f"Got {m} for year {y}."
            )
        year_to_multiplier[y] = m

    logging.info(
        "Firms energy transition hook: Loaded %s intervention-year multipliers from %s",
        len(year_to_multiplier),
        path,
    )

    def firms_energy_transition_hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        if country_code not in simulation.countries:
            logging.warning(
                "Firms energy transition hook: Country '%s' not found. Available: %s",
                country_code,
                list(simulation.countries.keys()),
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms
        industries = firms.industries

        if electricity_sector_code not in industries:
            logging.warning(
                "Firms energy transition hook: Electricity sector '%s' not found. Available: %s",
                electricity_sector_code,
                industries,
            )
            return

        missing_targets = [c for c in target_industries if c not in industries]
        if missing_targets:
            logging.warning(
                "Firms energy transition hook: Some target industries not found: %s. Available: %s",
                missing_targets,
                industries,
            )

        electricity_idx = industries.index(electricity_sector_code)
        target_indices = [industries.index(c) for c in target_industries if c in industries]
        if not target_indices:
            return

        firm_industry_idx = firms.states["Industry"]
        target_firms_mask = np.isin(firm_industry_idx, np.array(target_indices, dtype=firm_industry_idx.dtype))
        if not np.any(target_firms_mask):
            return

        n_firms = len(firm_industry_idx)
        n_industries = len(industries)

        intervention = firms.states.get("intermediate_tech_intervention_multipliers")
        # Ensure the intervention multipliers matrix exists and is float with correct shape.
        if intervention is None or intervention.shape != (n_firms, n_industries):
            intervention = np.ones((n_firms, n_industries), dtype=float)
            firms.states["intermediate_tech_intervention_multipliers"] = intervention
        elif not np.issubdtype(intervention.dtype, np.floating):
            intervention = intervention.astype(float, copy=False)
            firms.states["intermediate_tech_intervention_multipliers"] = intervention

        # Apply current timestep's intervention factor only if we're in an intervention year.
        year_int = int(year)
        is_intervention_year = year_int in year_to_multiplier
        desired = 1.0
        if is_intervention_year:
            desired = float(year_to_multiplier[year_int])

        # Reset the electricity intervention layer each step to avoid persistence/compounding.
        intervention[:, electricity_idx] = 1.0
        if is_intervention_year:
            intervention[target_firms_mask, electricity_idx] = desired

    return firms_energy_transition_hook

