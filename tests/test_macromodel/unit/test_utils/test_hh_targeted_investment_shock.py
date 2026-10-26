"""Unit tests for targeted household retrofit investment prehook."""

from __future__ import annotations

import numpy as np
import pandas as pd

from macromodel.utils.prehooks.CCC_hooks.hh_targeted_investment_shock import (
    create_targeted_hh_inv_prehook,
)


class _FakeTS:
    def __init__(self, n_households: int, n_industries: int):
        self.n_households = [n_households]
        self.wealth_deposits = [np.zeros(n_households)]
        self._good_prices = np.ones(n_industries)
        self._debt = [0.0]

    def current(self, key: str):
        if key == "good_prices":
            return self._good_prices
        raise KeyError(key)

    def initial(self, key: str):
        if key == "good_prices":
            return self._good_prices
        raise KeyError(key)


class _FakeHouseholds:
    def __init__(self, n_households: int, n_industries: int):
        self.ts = _FakeTS(n_households, n_industries)
        self.states = {}


class _FakeFirms:
    def __init__(self, industries: list[str]):
        self.industries = industries
        self.n_industries = len(industries)


class _FakeEconomy:
    def __init__(self, n_industries: int):
        self.ts = _FakeTS(1, n_industries)


class _FakeCentralGovernment:
    def __init__(self):
        self.ts = _FakeTS(1, 1)
        self.ts.debt = [0.0]


class _FakeConsumptionFunctions:
    def compute_target_consumption(self, *args, **kwargs):
        return np.zeros(1)


class _FakeGovernmentEntities:
    def __init__(self):
        self.states = {}
        self.functions = {"consumption": _FakeConsumptionFunctions()}


class _FakeHousingMarket:
    def __init__(self, properties: pd.DataFrame):
        self.states = {"properties": properties}


class _FakeCountry:
    def __init__(self, households, firms, economy, housing_market, central_government):
        self.households = households
        self.firms = firms
        self.economy = economy
        self.housing_market = housing_market
        self.central_government = central_government
        self.government_entities = _FakeGovernmentEntities()


class _FakeSimulation:
    def __init__(self, country):
        self.countries = {"GBR": country}


def _build_simulation(n_houses: int = 10, n_households: int = 10, already_retrofitted: int = 2):
    industries = ["F", "C23"]
    n_industries = len(industries)
    retrofitted = np.zeros(n_houses, dtype=bool)
    retrofitted[:already_retrofitted] = True
    properties = pd.DataFrame(
        {
            "Corresponding Owner Household ID": np.arange(n_houses) % n_households,
            "Corresponding Inhabitant Household ID": np.arange(n_houses) % n_households,
            "retrofitted": retrofitted,
        },
        index=np.arange(n_houses),
    )
    country = _FakeCountry(
        households=_FakeHouseholds(n_households, n_industries),
        firms=_FakeFirms(industries),
        economy=_FakeEconomy(n_industries),
        housing_market=_FakeHousingMarket(properties),
        central_government=_FakeCentralGovernment(),
    )
    return _FakeSimulation(country), properties, industries


def test_targeted_hh_inv_selects_pending_houses_and_marks_retrofitted():
    np.random.seed(0)
    simulation, properties, industries = _build_simulation()
    n_pending_before = int((~properties["retrofitted"]).sum())

    # Two years, equal CAPEX so per-house cost uses total / initial pending.
    yearly_ccc = pd.DataFrame(
        {
            "year": [2025, 2025, 2026, 2026],
            "industry_code": ["F", "C23", "F", "C23"],
            "extra_capex_pounds": [400.0, 400.0, 400.0, 400.0],
        }
    )
    # total = 1600, pending = 8 => per_house = 200
    # quarterly nominal in 2025 = 800/4 = 200 => 1 house

    hook = create_targeted_hh_inv_prehook("GBR", subsidy=True, yearly_CCC_data=yearly_ccc)
    hook(simulation, t=0, year=2025, month=1)

    country = simulation.countries["GBR"]
    n_pending_after = int((~properties["retrofitted"]).sum())
    assert n_pending_after == n_pending_before - 1

    extra = country.households.states["extra_investment"]
    assert extra.shape == (10, 2)
    assert np.isclose(extra.sum(), 200.0)  # 800/4 with price ratio 1
    assert np.isclose(country.households.ts.wealth_deposits[-1].sum(), 200.0)
    assert np.isclose(country.central_government.ts.debt[-1], 200.0)


def test_targeted_hh_inv_zero_when_year_missing():
    simulation, properties, _ = _build_simulation()
    yearly_ccc = pd.DataFrame(
        {
            "year": [2025],
            "industry_code": ["F"],
            "extra_capex_pounds": [100.0],
        }
    )
    hook = create_targeted_hh_inv_prehook("GBR", subsidy=False, yearly_CCC_data=yearly_ccc)
    hook(simulation, t=0, year=2030, month=1)

    extra = simulation.countries["GBR"].households.states["extra_investment"]
    assert np.all(extra == 0)
    assert int(properties["retrofitted"].sum()) == 2


def test_targeted_hh_inv_zero_cost_still_marks_retrofitted():
    """hh_energy-only mode: pace retrofits from CCC schedule without charging CAPEX."""
    np.random.seed(0)
    simulation, properties, _ = _build_simulation()
    n_pending_before = int((~properties["retrofitted"]).sum())

    yearly_ccc = pd.DataFrame(
        {
            "year": [2025, 2025, 2026, 2026],
            "industry_code": ["F", "C23", "F", "C23"],
            "extra_capex_pounds": [400.0, 400.0, 400.0, 400.0],
        }
    )
    # Same schedule as costed test: 1 house retrofitted in 2025Q1.

    hook = create_targeted_hh_inv_prehook(
        "GBR", subsidy=True, yearly_CCC_data=yearly_ccc, apply_costs=False
    )
    hook(simulation, t=0, year=2025, month=1)

    country = simulation.countries["GBR"]
    n_pending_after = int((~properties["retrofitted"]).sum())
    assert n_pending_after == n_pending_before - 1
    assert np.all(country.households.states["extra_investment"] == 0)
    assert np.all(country.households.ts.wealth_deposits[-1] == 0)
    assert country.central_government.ts.debt[-1] == 0.0
