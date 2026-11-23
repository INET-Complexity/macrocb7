"""Output-weighted firm CAPEX splits for multi-code CCC labels."""

import numpy as np
import pandas as pd
import pytest

from macromodel.utils_cb7.CCC_data_pipeline import (
    CHEMICALS,
    CONSTRUCTION,
    FOOD_AND_DRINK,
    process_ccc,
)
from macromodel.utils_cb7.prehooks.CCC_hooks.firm_capex_shock import (
    apply_output_weighted_capex,
    create_firm_capex_shock_hook,
)

ANNUALISED = "Cost: additional capital expenditure annualised (adjusted)"
UNADJUSTED = "Cost: additional capital expenditure (unadjusted)"
SCALE = 1_000_000


def test_apply_output_weighted_capex_uses_initial_output_shares():
    schedule = {
        (2025, "C101"): 40.0,
        (2025, "C102_3"): 40.0,
        (2026, "C101"): 20.0,
        (2026, "C102_3"): 20.0,
        (2025, "C20A"): 100.0,
        (2025, CONSTRUCTION): 142.0,
        (2025, "C28"): 58.0,
    }
    groups = pd.DataFrame(
        [
            {"group": "Food and drink", "industry_code": "C101", "year": 2025, "extra_capex_pounds": 40.0},
            {"group": "Food and drink", "industry_code": "C102_3", "year": 2025, "extra_capex_pounds": 40.0},
            {"group": "Food and drink", "industry_code": "C101", "year": 2026, "extra_capex_pounds": 20.0},
            {"group": "Food and drink", "industry_code": "C102_3", "year": 2026, "extra_capex_pounds": 20.0},
            {"group": "Chemicals", "industry_code": "C20A", "year": 2025, "extra_capex_pounds": 20.0},
            {"group": "Chemicals", "industry_code": "C203", "year": 2025, "extra_capex_pounds": 20.0},
        ]
    )
    industries = {"C101", "C102_3", "C20A", CONSTRUCTION, "C28"}
    output = {"C101": 30.0, "C102_3": 10.0, "C20A": 5.0, CONSTRUCTION: 100.0, "C28": 50.0}

    shares = apply_output_weighted_capex(schedule, groups, output, industries)

    assert shares["Food and drink"] == {"C101": 0.75, "C102_3": 0.25}
    assert schedule[(2025, "C101")] == pytest.approx(60.0)
    assert schedule[(2025, "C102_3")] == pytest.approx(20.0)
    assert schedule[(2026, "C101")] == pytest.approx(30.0)
    assert schedule[(2026, "C102_3")] == pytest.approx(10.0)
    # C203 is outside the model, so its slice is folded onto C20A. The other 80 on C20A stays.
    assert schedule[(2025, "C20A")] == pytest.approx(120.0)
    # Construction and machinery are not reweighted.
    assert schedule[(2025, CONSTRUCTION)] == pytest.approx(142.0)
    assert schedule[(2025, "C28")] == pytest.approx(58.0)


def test_apply_output_weighted_capex_uses_equal_shares_when_output_is_zero():
    schedule = {(2025, "C101"): 40.0, (2025, "C102_3"): 40.0}
    groups = pd.DataFrame(
        [
            {"group": "Food and drink", "industry_code": "C101", "year": 2025, "extra_capex_pounds": 40.0},
            {"group": "Food and drink", "industry_code": "C102_3", "year": 2025, "extra_capex_pounds": 40.0},
        ]
    )

    shares = apply_output_weighted_capex(schedule, groups, {"C101": 0.0, "C102_3": 0.0}, {"C101", "C102_3"})

    assert shares["Food and drink"] == {"C101": 0.5, "C102_3": 0.5}
    assert schedule[(2025, "C101")] == pytest.approx(40.0)
    assert schedule[(2025, "C102_3")] == pytest.approx(40.0)


class _Series:
    def __init__(self, initial_production, current_production, prices):
        self._initial_production = initial_production
        self._current_production = current_production
        self._prices = prices

    def initial(self, key):
        if key == "production":
            return self._initial_production
        raise KeyError(key)

    def current(self, key):
        if key == "production":
            return self._current_production
        if key == "good_prices":
            return self._prices
        raise KeyError(key)


class _Firms:
    def __init__(self, initial_production):
        self.industries = ["C101", "C102_3"]
        self.states = {"Industry": np.array([0, 1])}
        self.ts = _Series(initial_production, np.array([1.0, 1.0]), np.ones(2))
        self.base_capital_inputs_productivity_matrix = np.ones((2, 2))


class _Country:
    def __init__(self, firms):
        self.firms = firms
        self.economy = type("Economy", (), {"ts": _Series(None, None, np.ones(2))})()


class _Simulation:
    def __init__(self, firms):
        self.countries = {"GBR": _Country(firms)}


def test_capex_hook_freezes_output_shares_for_the_whole_run():
    firms = _Firms(np.array([30.0, 10.0]))
    schedule = pd.DataFrame(
        {
            "industry_code": ["C101", "C102_3"],
            "year": [2025, 2025],
            "extra_capex_pounds": [40.0, 40.0],
        }
    )
    groups = pd.DataFrame(
        {
            "group": ["Food and drink", "Food and drink"],
            "industry_code": ["C101", "C102_3"],
            "year": [2025, 2025],
            "extra_capex_pounds": [40.0, 40.0],
        }
    )
    hook = create_firm_capex_shock_hook("GBR", schedule, subsidised=False, output_weighted_capex=groups)
    simulation = _Simulation(firms)

    hook(simulation, 0, 2025, 1)
    first = firms.states["additional_capital_depreciation"].sum(axis=1).copy()

    firms.ts._initial_production[:] = np.array([10.0, 30.0])
    hook(simulation, 1, 2025, 4)
    second = firms.states["additional_capital_depreciation"].sum(axis=1)

    # 80 split 3:1, then divided across the four quarters. Prices are 1, so units equal pounds.
    assert first == pytest.approx(np.array([15.0, 5.0]))
    assert second == pytest.approx(first)


def _write_ccc_fixture(tmp_path):
    sector = pd.DataFrame(
        [
            ("Industry", 2025, ANNUALISED, 100.0),
            ("Fuel supply", 2025, ANNUALISED, 20.0),
            ("Land use", 2025, ANNUALISED, 10.0),
            ("Non-residential buildings", 2025, ANNUALISED, 80.0),
            ("Engineered removals", 2025, ANNUALISED, 100.0),
            ("F-gases", 2025, ANNUALISED, 30.0),
        ],
        columns=["sector", "year", "variable", "value"],
    )
    sector["scenario"] = "Balanced Pathway"
    subsector_rows = [
        ("Industry", "Food and drink", 2025, UNADJUSTED, 50.0),
        ("Industry", "Chemicals", 2025, UNADJUSTED, 50.0),
        ("Fuel supply", "Low-carbon hydrogen supply", 2025, UNADJUSTED, 10.0),
        ("Fuel supply", "Fossil fuel supply", 2025, UNADJUSTED, 10.0),
        ("Land use", "Forestry", 2025, UNADJUSTED, 10.0),
    ]
    subsector = pd.DataFrame(subsector_rows, columns=["sector", "subsector", "year", "variable", "value"])
    subsector["scenario"] = "Balanced Pathway"
    sector_path = tmp_path / "CCC_sector.csv"
    subsector_path = tmp_path / "CCC_subsector.csv"
    sector.to_csv(sector_path, index=False)
    subsector.to_csv(subsector_path, index=False)
    return sector_path, subsector_path


def test_process_ccc_records_output_weighted_slices_without_moving_other_capex(tmp_path):
    sector_path, subsector_path = _write_ccc_fixture(tmp_path)
    data = process_ccc(
        firms_CAPEX=True,
        firms_energy=False,
        hh_CAPEX=False,
        hh_energy=False,
        sector_path=sector_path,
        subsector_path=subsector_path,
    )
    capex = data["firms_CAPEX"].set_index("industry_code")["extra_capex_pounds"]
    groups = data["firms_CAPEX_output_groups"]

    food = groups.loc[groups["group"] == "Food and drink"]
    chemicals = groups.loc[groups["group"] == "Chemicals"]

    assert set(food["industry_code"]) == set(FOOD_AND_DRINK)
    assert set(chemicals["industry_code"]) == set(CHEMICALS)
    assert food["extra_capex_pounds"].sum() == pytest.approx(50 * SCALE)
    assert chemicals["extra_capex_pounds"].sum() == pytest.approx(50 * SCALE)
    assert "Non-residential buildings" not in set(groups["group"])
    # Hydrogen and F-gases stay on C20A; only the chemicals slice is marked for reweighting.
    assert chemicals.loc[chemicals["industry_code"] == "C20A", "extra_capex_pounds"].iloc[0] == pytest.approx(
        (50 / 6) * SCALE
    )
    assert capex["C20A"] == pytest.approx((30 + 50 / 6 + 10) * SCALE)
    # Non-residential buildings stays entirely on construction, plus the engineered-removals share.
    assert capex[CONSTRUCTION] == pytest.approx(122 * SCALE)
    assert capex["C28"] == pytest.approx(58 * SCALE)
    assert "Other industry" not in set(groups["group"])
