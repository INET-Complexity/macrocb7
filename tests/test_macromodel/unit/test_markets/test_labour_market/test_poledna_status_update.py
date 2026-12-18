"""Characterisation of the activity-status update at the end of PolednaLabourMarketClearer.clear.

Rule: an individual whose status is EMPLOYED and who has no firm (firm ID < 0) after
firing and hiring becomes UNEMPLOYED. Every other individual without a firm keeps
its status (UNEMPLOYED, NOT_ECONOMICALLY_ACTIVE, FIRM_INVESTOR, BANK_INVESTOR).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from macromodel.agents.individuals.individual_properties import ActivityStatus
from macromodel.markets.labour_market.func.clearing import PolednaLabourMarketClearer


class _DummyTS:
    def __init__(self, values):
        self._values = values

    def current(self, name):
        return self._values[name]


def _clearer() -> PolednaLabourMarketClearer:
    # firing_speed=1 removes exactly one of the two workers of firm 0; hiring_speed=0 hires nobody.
    return PolednaLabourMarketClearer(
        hiring_speed=0.0,
        firing_speed=1.0,
        random_firing_probability=0.0,
        sorted_firing=False,
        optimised_hiring=True,
        allow_switching_industries=True,
        consider_reservation_wages=False,
        firing_cost_fraction=0.0,
        hiring_cost_fraction=0.0,
        individuals_quitting=False,
        individuals_quitting_temperature=0.0,
        compare_with_normalised_inputs=False,
        round_target_employment=False,
    )


def _agents(third_status: ActivityStatus, third_firm: int = -1):
    """Two workers of firm 0 (labour input 2, desired 1) and one individual without a firm (ID third_firm < 0)."""
    firms = SimpleNamespace(
        ts=_DummyTS(
            {
                "labour_inputs": np.array([2.0]),
                "desired_labour_inputs": np.array([1.0]),
                "n_firms": 1,
            }
        ),
        states={
            "Employments": [[0, 1]],
            "Industry": np.array([0]),
            "Labour Productivity by Industry": np.array([1.0]),
        },
    )
    households = SimpleNamespace(ts=_DummyTS({"wealth": np.array([1.0, 1.0, 1.0])}))
    individuals = SimpleNamespace(
        ts=_DummyTS(
            {
                "labour_inputs": np.array([1.0, 1.0, 0.0]),
                "employee_income": np.array([1.0, 1.0, 0.0]),
                "reservation_wages": np.zeros(3),
            }
        ),
        states={
            "Activity Status": np.array([ActivityStatus.EMPLOYED, ActivityStatus.EMPLOYED, third_status], dtype=object),
            "Employment Industry": np.array([0, 0, 0]),
            "Corresponding Firm ID": np.array([0, 0, third_firm]),
            "Corresponding Household ID": np.array([0, 1, 2]),
            "Offered Wage of Accepted Job": np.zeros(3),
        },
    )
    return firms, households, individuals


def test_fired_worker_becomes_unemployed():
    firms, households, individuals = _agents(ActivityStatus.UNEMPLOYED)

    _clearer().clear(firms=firms, households=households, individuals=individuals)

    status = individuals.states["Activity Status"]
    firm = individuals.states["Corresponding Firm ID"]
    assert sorted(firm[:2].tolist()) == [-1, 0]
    fired, kept = (0, 1) if firm[0] == -1 else (1, 0)
    assert status[fired] == ActivityStatus.UNEMPLOYED
    assert status[kept] == ActivityStatus.EMPLOYED


@pytest.mark.parametrize(
    "status_without_firm",
    [
        ActivityStatus.UNEMPLOYED,
        ActivityStatus.NOT_ECONOMICALLY_ACTIVE,
        ActivityStatus.FIRM_INVESTOR,
        ActivityStatus.BANK_INVESTOR,
    ],
)
def test_individual_without_firm_keeps_non_employed_status(status_without_firm):
    firms, households, individuals = _agents(status_without_firm)

    _clearer().clear(firms=firms, households=households, individuals=individuals)

    assert individuals.states["Corresponding Firm ID"][2] == -1
    assert individuals.states["Activity Status"][2] == status_without_firm


@pytest.mark.parametrize("third_firm", [-1, -2])
def test_employed_without_firm_at_entry_becomes_unemployed(third_firm):
    # The state is built directly, so a firm ID of -2 reaches the clearer unchanged.
    firms, households, individuals = _agents(ActivityStatus.EMPLOYED, third_firm)

    _clearer().clear(firms=firms, households=households, individuals=individuals)

    assert individuals.states["Activity Status"][2] == ActivityStatus.UNEMPLOYED
