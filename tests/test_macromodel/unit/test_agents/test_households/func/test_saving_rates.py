"""Pareto saving-rate setter uses the initial income-and-wealth model."""

import numpy as np
import pytest

from macro_data.processing.synthetic_population.pareto_saving_rate import (
    income_wealth_rank,
    pareto_saving_rates,
)
from macromodel.agents.households.func.saving_rates import ParetoSavingRatesSetter


def _rates(setter, income, wealth, alpha):
    return setter.get_saving_rates(
        n_households=len(income),
        average_saving_rate=0.2,
        current_independents=np.zeros((len(income), 2)),
        initial_independents=np.zeros((len(income), 2)),
        model=None,
        income=income,
        wealth=wealth,
        pareto_alpha=alpha,
    )


def test_pareto_setter_matches_initial_model():
    income = np.array([10.0, 20.0, 40.0, 80.0])
    wealth = np.array([1.0, 5.0, 10.0, 50.0])
    alpha = 3.0
    setter = ParetoSavingRatesSetter(independents=["Income", "Debt"])

    got = _rates(setter, income, wealth, alpha)

    expected = pareto_saving_rates(income_wealth_rank(income, wealth), alpha)
    assert got == pytest.approx(expected)
    assert got[0] == pytest.approx(0.0)
    assert got.min() >= 0.0
    assert got.max() <= 1.0


def test_pareto_setter_reranks_when_income_changes():
    wealth = np.array([1.0, 5.0, 10.0, 50.0])
    setter = ParetoSavingRatesSetter(independents=["Income", "Debt"])

    initial = _rates(setter, np.array([10.0, 20.0, 40.0, 80.0]), wealth, alpha=3.0)
    updated = _rates(setter, np.array([1_000.0, 20.0, 40.0, 80.0]), wealth, alpha=3.0)

    assert initial[0] == pytest.approx(0.0)
    assert updated[0] > initial[0]
    assert updated.min() == pytest.approx(0.0)
