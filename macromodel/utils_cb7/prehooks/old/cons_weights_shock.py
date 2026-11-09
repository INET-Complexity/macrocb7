"""Consumption weights shock pre-hook.

Applies an exogenous shock to household consumption weights (one-hit or
gradual over spread_quarters). Model time is in quarters (months 1, 4, 7, 10).
"""

import logging
from typing import Callable

import numpy as np

from macromodel.simulation import Simulation


# TODO: remove - unneccesssary if t is include as argument to prehooks
def _quarters_since(start_year: int, start_month: int, year: int, month: int) -> int:
    """Quarters elapsed from (start_year, start_month) to (year, month)."""
    return (year - start_year) * 4 + (month - 1) // 3 - (start_month - 1) // 3


def create_cons_weights_shock_hook(
    country_codes: str | list[str],
    industry_up_list: list[str],
    industry_down_list: list[str],
    up_magnitude: float,
    down_magnitude: float,
    target_year: int,
    target_month: int,
    spread_quarters: int | None = None,
) -> Callable[[Simulation, int, int, int], None]:
    """Create a pre-hook that applies a shock to consumption weights by industry.

    If spread_quarters is None, the full shock is applied at (target_year, target_month).
    If spread_quarters is a positive int, the shock is applied gradually over that many
    quarters: weights are scaled linearly so the full (1 ± magnitude) is in place after
    spread_quarters quarters. Weights are renormalised each quarter.

    Args:
        spread_quarters: Number of quarters over which to spread the shock, or None for one-hit.
    """

    codes = [country_codes] if isinstance(country_codes, str) else list(country_codes)
    applied = [False]
    baseline: dict[str, np.ndarray] = {}

    def cons_weights_shock_hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        if spread_quarters is None:
            if applied[0] or year != target_year or month != target_month:
                return

        available = list(simulation.countries.keys())
        shocked = []

        for country_code in codes:
            if country_code not in simulation.countries:
                logging.warning(
                    f"Consumption weights shock: Country '{country_code}' not found. Available: {available}"
                )
                continue

            country = simulation.countries[country_code]
            firms = country.firms
            industries = list(firms.industries)
            households = country.households

            def indices_for_codes(codelist: list[str]) -> list[int]:
                out = []
                for code in codelist:
                    if code not in industries:
                        logging.warning(
                            f"Consumption weights shock: Industry '{code}' not in '{country_code}'. "
                            f"Available: {industries}"
                        )
                        continue
                    out.append(industries.index(code))
                return out

            up_indices = indices_for_codes(industry_up_list)
            down_indices = indices_for_codes(industry_down_list)
            if not up_indices and not down_indices:
                continue

            if spread_quarters is None:
                weights = np.asarray(households.consumption_weights, dtype=float).copy()
                _apply_shock(weights, up_indices, down_indices, 1.0 + up_magnitude, 1.0 - down_magnitude)
            else:
                q = _quarters_since(target_year, target_month, year, month)
                # TODO: change q=t
                if q < 0 or q >= spread_quarters:
                    continue
                progress = (q + 1) / spread_quarters
                up_scale = 1.0 + progress * up_magnitude
                down_scale = 1.0 - progress * down_magnitude
                if country_code not in baseline:
                    baseline[country_code] = np.asarray(households.consumption_weights, dtype=float).copy()
                weights = baseline[country_code].copy()
                _apply_shock(weights, up_indices, down_indices, up_scale, down_scale)

            if weights.ndim == 1:
                total = weights.sum()
                if total > 0:
                    households.consumption_weights = weights / total
            else:
                row_sums = weights.sum(axis=1, keepdims=True)
                np.place(row_sums, row_sums <= 0, 1.0)
                households.consumption_weights = weights / row_sums

            shocked.append(country_code)

        if spread_quarters is None and shocked:
            applied[0] = True
        if shocked:
            logging.info(
                f"Consumption weights shock applied at {year}-{month} for {shocked}: "
                f"up_magnitude={up_magnitude}, down_magnitude={down_magnitude}"
            )

    def _apply_shock(
        weights: np.ndarray,
        up_indices: list[int],
        down_indices: list[int],
        up_scale: float,
        down_scale: float,
    ) -> None:
        if weights.ndim == 1:
            for i in up_indices:
                weights[i] *= up_scale
            for i in down_indices:
                weights[i] *= down_scale
        else:
            for i in up_indices:
                weights[:, i] *= up_scale
            for i in down_indices:
                weights[:, i] *= down_scale

    return cons_weights_shock_hook
