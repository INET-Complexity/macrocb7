"""Unit tests for the CCC fossil-fuel export phase-out."""

from __future__ import annotations

import numpy as np

from macromodel.utils_cb7.ccc_mc import ccc_hooks
from macromodel.utils_cb7.prehooks.CCC_hooks.fossil_fuel_export_phaseout import (
    create_fossil_fuel_export_phaseout_hook,
    fossil_export_factor,
)
from macromodel.utils_cb7.results_processing_plot import readable_scenario_name


def test_factor_is_one_through_2025_q1_and_zero_at_2050_q4():
    assert fossil_export_factor(2024, 10) == 1.0
    assert fossil_export_factor(2025, 1) == 1.0
    assert fossil_export_factor(2050, 10) == 0.0
    assert fossil_export_factor(2051, 1) == 0.0


def test_factor_declines_linearly_by_quarter():
    start = fossil_export_factor(2025, 1)
    one_quarter_later = fossil_export_factor(2025, 4)
    # 2025 Q1 -> 2050 Q4 is 103 quarter steps.
    assert one_quarter_later == start - 1.0 / 103.0
    assert fossil_export_factor(2037, 7) == 1.0 - 50.0 / 103.0
    assert fossil_export_factor(2025, 4) > fossil_export_factor(2037, 7) > fossil_export_factor(2050, 7)


class _FakeTS:
    def __init__(self, imports: np.ndarray):
        self.dicts = {"desired_imports_in_lcu": [imports]}


class _FakeRow:
    def __init__(self, imports: np.ndarray):
        self.ts = _FakeTS(imports)


class _FakeFirms:
    def __init__(self, industries: list[str]):
        self.industries = industries


class _FakeCountry:
    def __init__(self, industries: list[str]):
        self.firms = _FakeFirms(industries)


class _FakeSimulation:
    def __init__(self, imports: np.ndarray, industries: list[str]):
        self.countries = {"GBR": _FakeCountry(industries)}
        self.rest_of_the_world = _FakeRow(imports)


def test_hook_scales_only_fossil_fuel_exports_and_does_not_compound():
    industries = ["A01", "B05", "C19", "D"]
    baseline = np.array([10.0, 20.0, 30.0, 40.0])
    simulation = _FakeSimulation(baseline.copy(), industries)
    hook = create_fossil_fuel_export_phaseout_hook("GBR")

    hook(simulation, 0, 2025, 1)
    np.testing.assert_allclose(simulation.rest_of_the_world.ts.dicts["desired_imports_in_lcu"][0], baseline)

    hook(simulation, 1, 2050, 10)
    phased_out = simulation.rest_of_the_world.ts.dicts["desired_imports_in_lcu"][0]
    np.testing.assert_allclose(phased_out, [10.0, 0.0, 0.0, 40.0])

    # A later quarter must scale the original baseline, not the already phased-out targets.
    hook(simulation, 2, 2025, 4)
    expected = baseline.copy()
    expected[[1, 2]] *= 1.0 - 1.0 / 103.0
    np.testing.assert_allclose(simulation.rest_of_the_world.ts.dicts["desired_imports_in_lcu"][0], expected)
    np.testing.assert_allclose(phased_out, [10.0, 0.0, 0.0, 40.0])


def test_ccc_hooks_adds_phaseout_only_when_requested(monkeypatch):
    monkeypatch.setattr("macromodel.utils_cb7.ccc_mc.process_ccc", lambda **kwargs: {})
    common = dict(
        ccc_data_path="unused",
        firms_CAPEX=False,
        firms_subsidy=False,
        firms_energy=False,
        hh_CAPEX=False,
        hh_subsidy=False,
        hh_energy=False,
    )
    assert ccc_hooks(**common, fossil_fuel_export_phaseout=False) == []
    hooks = ccc_hooks(**common, fossil_fuel_export_phaseout=True)
    assert len(hooks) == 1
    assert hooks[0].__name__ == "fossil_fuel_export_phaseout_hook"


def test_readable_scenario_name_marks_phaseout_runs():
    assert readable_scenario_name("ff_export_phaseout") == "Fossil export phase-out"
    assert readable_scenario_name("CB7_firms_unsub_hh_unsub_ff_export_phaseout") == (
        "CB7: No Subsidies, fossil export phase-out"
    )
    assert readable_scenario_name("Baseline") == "Baseline"
