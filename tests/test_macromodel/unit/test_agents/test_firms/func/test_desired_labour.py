import numpy as np

from macromodel.agents.firms.func.desired_labour import DefaultDesiredLabourSetter, capital_labour_saving_factor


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


def test_capital_growth_reduces_labour_need_and_a_smaller_stock_does_not_raise_it():
    prices = np.array([2.0, 1.0])
    initial = np.array([[1.0, 1.0], [4.0, 0.0]])
    current = np.array([[2.0, 2.0], [1.0, 0.0]])

    assert np.allclose(
        capital_labour_saving_factor(current, initial, prices, elasticity=1.0),
        np.array([2.0, 1.0]),
    )
    assert np.allclose(
        capital_labour_saving_factor(current, initial, prices, elasticity=0.0),
        np.array([1.0, 1.0]),
    )
