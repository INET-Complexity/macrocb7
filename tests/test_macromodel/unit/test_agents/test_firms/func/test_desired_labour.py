import warnings

import numpy as np

from macromodel.agents.firms.func.desired_labour import (
    CapitalDeepeningDesiredLabourSetter,
    DefaultDesiredLabourSetter,
)
from macromodel.configurations.firms_configuration import DesiredLabour, FirmsFunctions
from macromodel.util.function_mapping import functions_from_model


class TestDesiredLabourSetter:
    def test__compute_desired_labour(self):
        assert np.allclose(
            DefaultDesiredLabourSetter(
                consider_intermediate_inputs=False,
                consider_capital_inputs=False,
            ).compute_desired_labour(
                current_target_production=np.array([1.0, 2.0]),
                current_limiting_intermediate_inputs=np.array([1.0, 2.0]),
                current_limiting_capital_inputs=np.array([1.0, 2.0]),
            ),
            np.array([1.0, 2.0]),
        )

    def test_zero_weight_ignores_non_finite_capital_limit(self):
        setter = DefaultDesiredLabourSetter(
            consider_intermediate_inputs=0.0,
            consider_capital_inputs=0.0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = setter.compute_desired_labour(
                current_target_production=np.array([10.0, 20.0]),
                current_limiting_intermediate_inputs=np.array([np.inf, 1.0]),
                current_limiting_capital_inputs=np.array([np.inf, np.nan]),
            )
        np.testing.assert_allclose(result, [10.0, 20.0])

    def test_finite_capital_shortfall_still_reduces_labour_demand(self):
        result = DefaultDesiredLabourSetter(
            consider_intermediate_inputs=0.0,
            consider_capital_inputs=0.5,
        ).compute_desired_labour(
            current_target_production=np.array([10.0]),
            current_limiting_intermediate_inputs=np.array([np.inf]),
            current_limiting_capital_inputs=np.array([6.0]),
        )
        # Halfway from 10 toward the capital limit of 6.
        assert result[0] == 8.0


def _capital_deepening_setter(elasticity: float = 0.3) -> CapitalDeepeningDesiredLabourSetter:
    return CapitalDeepeningDesiredLabourSetter(
        consider_intermediate_inputs=0.0,
        consider_capital_inputs=0.0,
        elasticity=elasticity,
    )


def _desired(setter, target, current_capital, initial_capital):
    zeros = np.zeros_like(target, dtype=float)
    return setter.compute_desired_labour(
        current_target_production=np.asarray(target, dtype=float),
        current_limiting_intermediate_inputs=zeros,
        current_limiting_capital_inputs=zeros,
        current_capital_stock=np.asarray(current_capital, dtype=float),
        initial_capital_stock=np.asarray(initial_capital, dtype=float),
    )


def test_capital_deepening_desired_labour_resolves_with_default_elasticity():
    functions = functions_from_model(
        FirmsFunctions(desired_labour=DesiredLabour(name="CapitalDeepeningDesiredLabourSetter")),
        "macromodel.agents.firms",
    )
    setter = functions["desired_labour"]
    assert isinstance(setter, CapitalDeepeningDesiredLabourSetter)
    assert setter.elasticity == 0.3


def test_doubling_capital_halves_labour_requirements_at_unit_elasticity():
    setter = _capital_deepening_setter(elasticity=1.0)
    result = _desired(setter, np.array([100.0, 80.0]), np.array([200.0, 50.0]), np.array([100.0, 100.0]))
    # First firm doubled its stock. Second firm is below the initial stock.
    np.testing.assert_allclose(result, np.array([50.0, 80.0]))


def test_replacement_and_default_elasticity_scale_only_extra_capital():
    setter = _capital_deepening_setter()
    result = _desired(setter, np.array([100.0, 100.0]), np.array([100.0, 200.0]), np.array([100.0, 100.0]))
    np.testing.assert_allclose(result, np.array([100.0, 100.0 / 2.0**0.3]))


def test_zero_elasticity_leaves_labour_demand_unchanged():
    setter = _capital_deepening_setter(elasticity=0.0)
    result = _desired(setter, np.array([100.0]), np.array([500.0]), np.array([100.0]))
    assert result[0] == 100.0

