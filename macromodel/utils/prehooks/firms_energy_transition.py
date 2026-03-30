"""Firms energy transition pre-hook.

This pre-hook applies a **temporary** intervention-period adjustment to intermediate
input technical multipliers for electricity inputs (sector "D") for a set of target
industries.

Intervention period definition:
- A year is considered an intervention year iff it appears in the CSV schedule.

Behavior:
- If current year is an intervention year: for firms in target industries, multiply
  the electricity-input multiplier by the schedule factor for that year.
- If not an intervention year: do not modify technical coefficients.

No-compounding / no-persistence property:
The hook stores only the *last applied intervention factor* per firm so it can undo
the previous timestep's effect before (re-)applying the current timestep's factor.
This ensures the applied multiplier always derives from the original at the start
of the timestep.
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

    # Closure state: store last-applied factor per firm so we can undo it on the next call.
    # This avoids persisting any bookkeeping in `firms.states` while still preventing compounding.
    last_applied_factor: np.ndarray | None = None

    def firms_energy_transition_hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        nonlocal last_applied_factor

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

        multipliers = firms.states.get("intermediate_tech_multipliers")
        # Check if intermediate technical multipliers exist.
        if multipliers is None or multipliers.shape != (n_firms, n_industries):
            # If not, set them to 1.0.
            multipliers = np.ones((n_firms, n_industries), dtype=float)
            firms.states["intermediate_tech_multipliers"] = multipliers
        # Check if intermediate technical multipliers are of type float.
        elif not np.issubdtype(multipliers.dtype, np.floating):
            # If not, convert them to float.
            multipliers = multipliers.astype(float, copy=False)
            firms.states["intermediate_tech_multipliers"] = multipliers

        if last_applied_factor is None or np.shape(last_applied_factor) != (n_firms,):
            last_applied_factor = np.ones((n_firms,), dtype=float)
        elif not np.issubdtype(np.asarray(last_applied_factor).dtype, np.floating):
            last_applied_factor = np.asarray(last_applied_factor, dtype=float)

        # Undo previous timestep's extra factor so we start from the original multiplier.
        safe_prev = np.where(last_applied_factor == 0.0, 1.0, last_applied_factor)
        multipliers[:, electricity_idx] /= safe_prev

        # Apply current timestep's intervention factor only if we're in an intervention year.
        year_int = int(year)
        is_intervention_year = year_int in year_to_multiplier
        desired = np.ones((n_firms,), dtype=float)
        if is_intervention_year:
            desired[target_firms_mask] = float(year_to_multiplier[year_int])

        multipliers[:, electricity_idx] *= desired
        last_applied_factor[:] = desired

    return firms_energy_transition_hook

