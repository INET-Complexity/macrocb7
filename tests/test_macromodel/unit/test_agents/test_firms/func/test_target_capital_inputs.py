import numpy as np

from macromodel.agents.firms.func.target_capital_inputs import (
    CapacityExpansionTargetCapitalInputsSetter,
)
from macromodel.configurations.firms_configuration import (
    FirmsFunctions,
    TargetCapitalInputs,
)
from macromodel.util.function_mapping import functions_from_model


def test_capacity_expansion_resolves_via_functions_from_model():
    functions = functions_from_model(
        FirmsFunctions(target_capital_inputs=TargetCapitalInputs(name="CapacityExpansionTargetCapitalInputsSetter")),
        "macromodel.agents.firms",
    )
    assert isinstance(functions["target_capital_inputs"], CapacityExpansionTargetCapitalInputsSetter)


def test_capacity_expansion_adds_a_share_of_the_capital_gap():
    setter = CapacityExpansionTargetCapitalInputsSetter(
        target_capital_inputs_fraction=0.0, credit_gap_fraction=0.0, capacity_adjustment_speed=0.5
    )
    depreciation = np.array([[0.1, 0.0], [0.1, 0.0]])
    initial_stock = np.array([[10.0, 0.0], [10.0, 0.0]])
    current_stock = np.array([[10.0, 0.0], [30.0, 0.0]])
    target = setter.compute_unconstrained_target_capital_inputs(
        current_target_production=np.array([20.0, 10.0]),
        capital_inputs_depreciation_matrix=depreciation,
        prev_capital_inputs_stock=current_stock,
        initial_capital_inputs_stock=initial_stock,
        prev_production=np.array([10.0, 10.0]),
        initial_production=np.array([10.0, 10.0]),
        previous_good_prices=np.ones(2),
        substitution_bundle_matrix=np.eye(2),
    )
    # Firm 0 doubles its target: replacement 2 plus half of the 10-unit shortfall.
    # Firm 1 holds 20 units too many and only replaces what it uses.
    np.testing.assert_allclose(target, [[7.0, 0.0], [1.0, 0.0]])
