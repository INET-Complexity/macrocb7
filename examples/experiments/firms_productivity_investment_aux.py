"""
Alternative productivity-investment accounting using **industry** good prices.

Core :class:`~macromodel.agents.firms.firms.Firms` uses firm time-series
``price`` (previous period when available). For experiments or calibration where
replacement cost should align with ``economy.ts.current("good_prices")`` (same
axis as ``update_total_newly_bought_costs`` / capital input industries), call
these helpers **after** capital purchase costs are known — e.g. instead of
``firms.execute_productivity_investment()`` in a custom step::

    from examples.experiments.firms_productivity_investment_aux import (
        execute_productivity_investment_with_good_prices,
    )

    execute_productivity_investment_with_good_prices(
        country.firms,
        country.economy.ts.current("good_prices"),
    )

Do not mix both in one period: either use the built-in method or the auxiliary,
not both, or ``executed_productivity_investment`` will be double-appended.

**Runtime patch (macromodel unchanged):** if stock ``Firms.compute_productivity_investment`` omits the
``current_good_prices`` parameter while the body still references it, call
:func:`apply_firms_productivity_investment_method_patch` once before ``Simulation.run`` (see
``run_simulation.py``, ``macrocalib.sampler``, or tests ``conftest``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from macromodel.agents.firms.firms import Firms

_PATCH_APPLIED = False


def apply_firms_productivity_investment_method_patch() -> None:
    """
    Replace ``Firms.compute_productivity_investment`` with a version that accepts optional
    ``current_good_prices`` (same behaviour as :func:`compute_productivity_investment_with_good_prices`).

    Idempotent. Safe to call from entry points outside ``macromodel/`` when upstream
    ``execute_productivity_investment(..., current_good_prices=...)`` would otherwise raise
    ``TypeError``.
    """
    global _PATCH_APPLIED
    if _PATCH_APPLIED:
        return
    from macromodel.agents.firms.firms import Firms

    def compute_productivity_investment(self, current_good_prices=None):  # type: ignore[no-untyped-def]
        return compute_productivity_investment_with_good_prices(self, current_good_prices)

    Firms.compute_productivity_investment = compute_productivity_investment  # type: ignore[method-assign]
    _PATCH_APPLIED = True


def compute_productivity_investment_with_good_prices(
    firms: Firms,
    current_good_prices: np.ndarray | None = None,
) -> np.ndarray:
    """
    Net capital investment above depreciation replacement (per firm), using industry prices.

    Parameters
    ----------
    firms
        Firms agent with ``production``, ``total_capital_inputs_bought_costs``, etc.
    current_good_prices
        Industry-level prices for capital goods (length = number of capital input industries).
        If ``None``, uses ``firms.average_initial_price``.
    """
    production = firms.ts.current("production")
    depreciation_matrix = firms.base_capital_inputs_depreciation_matrix[:, firms.states["Industry"]].T
    replacement_needs = production[:, None] * depreciation_matrix

    if current_good_prices is None:
        goods_prices = np.asarray(firms.average_initial_price, dtype=float).ravel()
    else:
        goods_prices = np.asarray(current_good_prices, dtype=float).ravel()

    if goods_prices.size != replacement_needs.shape[1]:
        raise ValueError(
            "compute_productivity_investment_with_good_prices: len(good_prices) must match "
            "capital input industries "
            f"({goods_prices.size} != {replacement_needs.shape[1]}). "
            "Pass economy industry good_prices, not per-firm output prices."
        )
    total_replacement_cost = (replacement_needs * goods_prices).sum(axis=1)
    total_investment = firms.ts.current("total_capital_inputs_bought_costs")
    return np.maximum(0, total_investment - total_replacement_cost)


def execute_productivity_investment_with_good_prices(
    firms: Firms,
    current_good_prices: np.ndarray,
) -> None:
    """Append ``executed_productivity_investment`` using :func:`compute_productivity_investment_with_good_prices`."""
    executed = compute_productivity_investment_with_good_prices(
        firms, current_good_prices=current_good_prices
    )
    firms.ts.executed_productivity_investment.append(executed)
