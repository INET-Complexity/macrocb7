"""Firms energy transition pre-hook.

This pre-hook reads a yearly schedule of electricity multipliers and applies them
to the intermediate input technical coefficients for a set of target industries,
specifically for the electricity sector "D", *in addition to* any existing
`intermediate_tech_multipliers`.

Safe-to-call-every-quarter property:
The hook tracks the last electricity factor applied per firm and only applies the
ratio needed to reach the desired factor at the current timestep (no compounding).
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
    applied_factor_state_key: str = "firms_energy_transition_applied_electricity_factor",
) -> Callable[[Simulation, int, int, int], None]:
    """Create the firms energy transition pre-hook.

    Args:
        country_code: Country code present in the simulation (e.g. "FRA").
        csv_path: Path to a CSV with columns ["year", "electricity_multiplier"].
        target_industries: List of industry codes to apply the multiplier to
            (e.g. ["C25", "C26", "C27"]).
        electricity_sector_code: Industry code representing electricity inputs. Defaults to "D".
        applied_factor_state_key: Internal key used to store the last-applied electricity
            factor per firm.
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
        year_to_multiplier[y] = m

    logging.info(
        "Firms energy transition hook: Loaded %s yearly multipliers from %s",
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

        desired_multiplier_for_year = float(year_to_multiplier.get(int(year), 1.0))

        firm_industry_idx = firms.states["Industry"]
        target_firms_mask = np.isin(firm_industry_idx, np.array(target_indices, dtype=firm_industry_idx.dtype))
        if not np.any(target_firms_mask):
            return

        n_firms = len(firm_industry_idx)
        n_industries = len(industries)

        multipliers = firms.states.get("intermediate_tech_multipliers")
        if multipliers is None or multipliers.shape != (n_firms, n_industries):
            multipliers = np.ones((n_firms, n_industries), dtype=float)
            firms.states["intermediate_tech_multipliers"] = multipliers
        elif not np.issubdtype(multipliers.dtype, np.floating):
            multipliers = multipliers.astype(float, copy=False)
            firms.states["intermediate_tech_multipliers"] = multipliers

        applied_factor = firms.states.get(applied_factor_state_key)
        if applied_factor is None or np.shape(applied_factor) != (n_firms,):
            applied_factor = np.ones((n_firms,), dtype=float)
            firms.states[applied_factor_state_key] = applied_factor
        elif not np.issubdtype(np.asarray(applied_factor).dtype, np.floating):
            applied_factor = np.asarray(applied_factor, dtype=float)
            firms.states[applied_factor_state_key] = applied_factor

        desired_factor = np.ones((n_firms,), dtype=float)
        desired_factor[target_firms_mask] = desired_multiplier_for_year

        safe_prev = np.where(applied_factor == 0.0, 1.0, applied_factor)
        ratio = desired_factor / safe_prev

        multipliers[:, electricity_idx] *= ratio
        applied_factor[:] = desired_factor

    return firms_energy_transition_hook

