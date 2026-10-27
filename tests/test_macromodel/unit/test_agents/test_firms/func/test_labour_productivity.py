import numpy as np

from macromodel.agents.firms.func.labour_productivity import (
    ExogenousLabourProductivitySetter,
)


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
