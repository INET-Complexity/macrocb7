"""
Pre-hook to run a shock to intermediate inputs by the firms.

Supports one-hit (full shock at target timestep) or gradual (shock spread
linearly over spread_quarters). Model time is in quarters (months 1, 4, 7, 10).
"""

import logging
from typing import Callable

from macromodel.simulation import Simulation


# TODO: remove - unneccesssary if t is include as argument to prehooks
def _quarters_since(start_year: int, start_month: int, year: int, month: int) -> int:
    """Quarters elapsed from (start_year, start_month) to (year, month)."""
    return (year - start_year) * 4 + (month - 1) // 3 - (start_month - 1) // 3


def create_firms_intermediate_inputs_shock_hook(
    country_code: str,
    target_year: int,
    target_month: int,
    up_firms_codes: list[str],
    down_firms_codes: list[str],
    up_shock_percentages: list[float],
    down_shock_percentages: list[float],
    spread_quarters: int | None = None,
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook that runs a shock to intermediate inputs by the firms.

    If spread_quarters is None, the full shock is applied at (target_year, target_month).
    If spread_quarters is a positive int, the shock is applied gradually over that many
    quarters starting at (target_year, target_month): each quarter applies a linear
    slice so the full shock is in place after spread_quarters quarters.

    Args:
        spread_quarters: Number of quarters over which to spread the shock, or None for one-hit.
    """

    baseline: dict[str, list] = {}

    def firms_intermediate_inputs_shock_hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        if country_code not in simulation.countries:
            logging.warning(
                f"Firm intermediate input productivity hook: Country '{country_code}' not found. "
                f"Available: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms
        industries = firms.industries

        if not all(code in industries for code in up_firms_codes + down_firms_codes):
            logging.warning(f"Firms intermediate inputs shock: industries not found. Available: {industries}")
            return

        up_indices = [industries.index(c) for c in up_firms_codes]
        down_indices = [industries.index(c) for c in down_firms_codes]
        matrix = firms.base_intermediate_inputs_productivity_matrix

        if spread_quarters is None:
            if year != target_year or month != target_month:
                return
            for idx, shock_pct in zip(up_indices, up_shock_percentages):
                current = matrix[idx, :].copy()
                matrix[idx, :] += current * shock_pct
            for idx, shock_pct in zip(down_indices, down_shock_percentages):
                current = matrix[idx, :].copy()
                matrix[idx, :] -= current * shock_pct
            return

        # TODO: replace q=t
        q = _quarters_since(target_year, target_month, year, month)
        if q < 0:
            return
        if q >= spread_quarters:
            return

        if country_code not in baseline:
            baseline[country_code] = [matrix[i, :].copy() for i in up_indices + down_indices]
        base_rows = baseline[country_code]
        progress = (q + 1) / spread_quarters

        for k, (idx, shock_pct) in enumerate(zip(up_indices, up_shock_percentages)):
            matrix[idx, :] = base_rows[k] * (1.0 + progress * shock_pct)
        offset = len(up_indices)
        for k, (idx, shock_pct) in enumerate(zip(down_indices, down_shock_percentages)):
            matrix[idx, :] = base_rows[offset + k] * (1.0 - progress * shock_pct)

    return firms_intermediate_inputs_shock_hook
