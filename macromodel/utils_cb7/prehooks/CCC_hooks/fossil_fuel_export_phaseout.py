"""Linear phase-out of domestic fossil-fuel exports.

Rest-of-the-world purchases of the fossil-fuel industries are the domestic
country's exports. This pre-hook scales the industry baseline of that demand
from 1 in 2025 Q1 to 0 in 2050 Q4. Other industries keep their baseline.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

from macromodel.simulation import Simulation

# Same fossil-fuel industries as the other CCC hooks: gas/coal and oil.
FOSSIL_FUEL_INDUSTRIES = ("B05", "C19")
START_YEAR = 2025
END_YEAR = 2050


def fossil_export_factor(
    year: int,
    month: int,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
) -> float:
    """Linear weight from 1 at the start quarter to 0 at the end quarter.

    The path is flat at 1 before ``start_year`` Q1 and flat at 0 from
    ``end_year`` Q4 onward. Intermediate quarters step down evenly, matching
    the quarterly CCC runs from 2025 through 2050.
    """
    start_index = start_year * 4
    end_index = end_year * 4 + 3  # Q4
    quarter = (int(month) - 1) // 3
    index = int(year) * 4 + quarter
    if index <= start_index:
        return 1.0
    if index >= end_index:
        return 0.0
    return 1.0 - (index - start_index) / (end_index - start_index)


def create_fossil_fuel_export_phaseout_hook(
    country_code: str,
    industry_codes: tuple[str, ...] = FOSSIL_FUEL_INDUSTRIES,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
) -> Callable[[Simulation, int, int, int], None]:
    """Create a pre-hook that phases fossil-fuel exports down to zero.

    The hook rewrites the initial rest-of-the-world import targets for the
    fossil-fuel industries. Those targets are domestic exports: the default
    ROW import setter scales each industry from its own initial target, so
    cutting these entries reduces fossil-fuel exports and leaves other
    industries at their baseline.

    Args:
        country_code: Country whose industry list identifies fossil fuels.
        industry_codes: Industry codes treated as fossil-fuel exports.
        start_year: First year of the linear decline. Exports are unchanged
            in Q1 of this year.
        end_year: Year in whose Q4 exports reach zero.
    """
    baseline: list[np.ndarray | None] = [None]
    industry_indices: list[int | None] = []
    resolved = [False]

    def fossil_fuel_export_phaseout_hook(simulation: Simulation, _t: int, year: int, month: int) -> None:
        if country_code not in simulation.countries:
            logging.warning(
                "Fossil fuel export phase-out: country '%s' not found. Available: %s",
                country_code,
                list(simulation.countries.keys()),
            )
            return

        row = simulation.rest_of_the_world
        imports_key = "desired_imports_in_lcu"
        if imports_key not in row.ts.dicts or not row.ts.dicts[imports_key]:
            logging.warning("Fossil fuel export phase-out: ROW has no '%s' series.", imports_key)
            return

        industries = list(simulation.countries[country_code].firms.industries)
        current = np.asarray(row.ts.dicts[imports_key][0], dtype=float)
        if baseline[0] is None:
            baseline[0] = np.array(current, dtype=float, copy=True)

        if not resolved[0]:
            missing = [code for code in industry_codes if code not in industries]
            if missing:
                logging.warning(
                    "Fossil fuel export phase-out: industries %s not in country '%s'. Available: %s",
                    missing,
                    country_code,
                    industries,
                )
            industry_indices.clear()
            for code in industry_codes:
                if code not in industries:
                    industry_indices.append(None)
                    continue
                idx = industries.index(code)
                if idx >= baseline[0].shape[0]:
                    logging.warning(
                        "Fossil fuel export phase-out: industry '%s' index %d is outside the ROW import vector.",
                        code,
                        idx,
                    )
                    industry_indices.append(None)
                else:
                    industry_indices.append(idx)
            resolved[0] = True

        factor = fossil_export_factor(year, month, start_year=start_year, end_year=end_year)
        scaled = baseline[0].copy()
        for idx in industry_indices:
            if idx is not None:
                scaled[idx] *= factor
        # Replace the initial target. Do not mutate it: a zero-growth ROW
        # appends that same array onto the history.
        row.ts.dicts[imports_key][0] = scaled

    return fossil_fuel_export_phaseout_hook
