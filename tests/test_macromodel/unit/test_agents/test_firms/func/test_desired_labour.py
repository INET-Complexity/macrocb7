import warnings

import numpy as np

from macromodel.agents.firms.func.desired_labour import DefaultDesiredLabourSetter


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
