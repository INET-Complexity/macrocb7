"""Unit tests for CCC household energy consumption weights prehook."""

from __future__ import annotations

import numpy as np
import pandas as pd

from macromodel.utils_cb7.prehooks.CCC_hooks.hh_ccc_consumption_weights_shock import (
    create_hh_consumption_weights_prehook,
)

ENERGY_MULTIPLIERS = {"D": 1.5, "B05": 0.1}


class _FakeTS:
    def __init__(self, n_households: int):
        self.n_households = [n_households]


class _FakeHouseholds:
    def __init__(self, n_households: int, n_industries: int):
        self.ts = _FakeTS(n_households)
        self.states = {}
        self.consumption_weights = np.full(n_industries, 0.1)


class _FakeFirms:
    def __init__(self, industries: list[str]):
        self.industries = industries
        self.n_industries = len(industries)


class _FakeHousingMarket:
    def __init__(self, properties: pd.DataFrame):
        self.states = {"properties": properties}


class _FakeCountry:
    def __init__(self, households, firms, housing_market):
        self.households = households
        self.firms = firms
        self.housing_market = housing_market


class _FakeSimulation:
    def __init__(self, country):
        self.countries = {"GBR": country}


def _build(n_houses=6, n_households=6):
    industries = ["D", "B05", "C19", "F"]
    properties = pd.DataFrame(
        {
            "Corresponding Owner Household ID": np.arange(n_houses),
            "Corresponding Inhabitant Household ID": np.arange(n_houses),
            "retrofitted": np.zeros(n_houses, dtype=bool),
            "retrofitted_at": np.full(n_houses, np.iinfo(np.int32).max),
        },
        index=np.arange(n_houses),
    )
    country = _FakeCountry(
        households=_FakeHouseholds(n_households, len(industries)),
        firms=_FakeFirms(industries),
        housing_market=_FakeHousingMarket(properties),
    )
    return _FakeSimulation(country), properties, industries


def test_energy_change_lags_one_step_and_uses_fixed_multipliers():
    simulation, properties, industries = _build()
    hook = create_hh_consumption_weights_prehook("GBR", energy_multipliers=ENERGY_MULTIPLIERS)

    properties.loc[[0, 1], "retrofitted"] = True
    properties.loc[[0, 1], "retrofitted_at"] = 5

    hook(simulation, t=5, year=2025, month=1)
    scale = simulation.countries["GBR"].households.states["retrofit_energy_scale"]
    assert np.allclose(scale, 1.0)

    hook(simulation, t=6, year=2025, month=4)
    scale = simulation.countries["GBR"].households.states["retrofit_energy_scale"]
    d_idx = industries.index("D")
    b_idx = industries.index("B05")
    c_idx = industries.index("C19")
    f_idx = industries.index("F")

    assert np.isclose(scale[0, d_idx], ENERGY_MULTIPLIERS["D"])
    assert np.isclose(scale[1, d_idx], ENERGY_MULTIPLIERS["D"])
    assert np.isclose(scale[0, b_idx], ENERGY_MULTIPLIERS["B05"])
    assert np.isclose(scale[1, b_idx], ENERGY_MULTIPLIERS["B05"])
    assert np.isclose(scale[0, c_idx], ENERGY_MULTIPLIERS["B05"])
    assert np.isclose(scale[1, c_idx], ENERGY_MULTIPLIERS["B05"])
    assert np.isclose(scale[0, f_idx], 1.0)
    assert np.allclose(scale[0], scale[1])
    assert np.allclose(scale[2:], 1.0)


def test_custom_energy_multipliers():
    simulation, properties, industries = _build()
    properties.loc[0, "retrofitted"] = True
    properties.loc[0, "retrofitted_at"] = -1

    hook = create_hh_consumption_weights_prehook(
        "GBR", energy_multipliers={"D": 1.2, "B05": 0.5, "C19": 0.9}
    )
    hook(simulation, t=0, year=2025, month=1)

    scale = simulation.countries["GBR"].households.states["retrofit_energy_scale"]
    assert np.isclose(scale[0, industries.index("D")], 1.2)
    assert np.isclose(scale[0, industries.index("B05")], 0.5)
    assert np.isclose(scale[0, industries.index("C19")], 0.5)
    assert np.allclose(scale[1:], 1.0)
