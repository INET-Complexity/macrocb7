import numpy as np

from macromodel.agents.firms.func.labour_productivity import (
    CapitalDeepeningLabourProductivitySetter,
    ExogenousLabourProductivitySetter,
)
from macromodel.configurations.firms_configuration import FirmsFunctions, LabourProductivity
from macromodel.util.function_mapping import functions_from_model


def test_exogenous_labour_productivity_increases_factor_by_one_percent():
    setter = ExogenousLabourProductivitySetter()
    industry_productivity = np.array([0.8, 1.0, 1.2])

    result = setter.compute_labour_productivity_factor(
        current_target_production=np.array([10.0, 20.0, 30.0]),
        current_limiting_intermediate_inputs=np.array([10.0, 20.0, 30.0]),
        current_limiting_capital_inputs=np.array([10.0, 20.0, 30.0]),
        labour_inputs_from_employees=np.array([1.0, 2.0, 3.0]),
        industry_labour_productivity_by_firm=industry_productivity,
    )

    assert np.allclose(result, 1.01)
    assert result.shape == industry_productivity.shape


def test_exogenous_labour_productivity_supports_custom_growth_rate():
    setter = ExogenousLabourProductivitySetter(growth_rate=0.02)

    result = setter.compute_labour_productivity_factor(
        current_target_production=np.array([10.0]),
        current_limiting_intermediate_inputs=np.array([10.0]),
        current_limiting_capital_inputs=np.array([10.0]),
        labour_inputs_from_employees=np.array([1.0]),
        industry_labour_productivity_by_firm=np.array([1.0]),
    )

    assert np.allclose(result, [1.02])


def test_exogenous_labour_productivity_compounds_from_previous_factor():
    setter = ExogenousLabourProductivitySetter()

    result = setter.compute_labour_productivity_factor(
        current_target_production=np.array([10.0]),
        current_limiting_intermediate_inputs=np.array([10.0]),
        current_limiting_capital_inputs=np.array([10.0]),
        labour_inputs_from_employees=np.array([1.0]),
        industry_labour_productivity_by_firm=np.array([1.0]),
        previous_labour_productivity_factor=np.array([1.01]),
    )

    assert np.allclose(result, [1.0201])


def _capital_deepening_productivity(elasticity: float = 0.3) -> CapitalDeepeningLabourProductivitySetter:
    return CapitalDeepeningLabourProductivitySetter(
        max_increase_in_work_effort=1.5,
        consider_intermediate_inputs=0.0,
        consider_capital_inputs=0.0,
        work_effort_increase_speed=1.0,
        elasticity=elasticity,
    )


def _productivity(setter, current_capital, initial_capital):
    # Labour capacity matches the target, so the work-effort factor is 1.
    return setter.compute_labour_productivity_factor(
        current_target_production=np.array([10.0]),
        current_limiting_intermediate_inputs=np.array([10.0]),
        current_limiting_capital_inputs=np.array([10.0]),
        labour_inputs_from_employees=np.array([10.0]),
        industry_labour_productivity_by_firm=np.array([1.0]),
        current_capital_stock=np.asarray(current_capital, dtype=float),
        initial_capital_stock=np.asarray(initial_capital, dtype=float),
    )


def test_capital_deepening_productivity_resolves_with_default_elasticity():
    functions = functions_from_model(
        FirmsFunctions(labour_productivity=LabourProductivity(name="CapitalDeepeningLabourProductivitySetter")),
        "macromodel.agents.firms",
    )
    setter = functions["labour_productivity"]
    assert isinstance(setter, CapitalDeepeningLabourProductivitySetter)
    assert setter.elasticity == 0.3


def test_doubling_capital_doubles_output_per_worker_at_unit_elasticity():
    setter = _capital_deepening_productivity(elasticity=1.0)
    result = _productivity(setter, np.array([200.0]), np.array([100.0]))
    assert result[0] == 2.0


def test_replacement_does_not_change_labour_productivity():
    setter = _capital_deepening_productivity(elasticity=1.0)
    replaced = _productivity(setter, np.array([100.0]), np.array([100.0]))
    below_initial = _productivity(setter, np.array([40.0]), np.array([100.0]))
    assert replaced[0] == 1.0
    assert below_initial[0] == 1.0


def test_default_elasticity_scales_productivity_with_extra_capital():
    setter = _capital_deepening_productivity()
    result = _productivity(setter, np.array([200.0]), np.array([100.0]))
    np.testing.assert_allclose(result, [2.0**0.3])

