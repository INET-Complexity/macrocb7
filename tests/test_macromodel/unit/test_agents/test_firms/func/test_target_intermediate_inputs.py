import numpy as np

from macromodel.agents.firms.func.target_intermediate_inputs import (
    ProductionTargetIntermediateInputsSetter,
)
from macromodel.configurations.firms_configuration import (
    FirmsFunctions,
    TargetIntermediateInputs,
)
from macromodel.util.function_mapping import functions_from_model


def test_production_target_intermediate_inputs_resolve_via_functions_from_model():
    functions = functions_from_model(
        FirmsFunctions(
            target_intermediate_inputs=TargetIntermediateInputs(name="ProductionTargetIntermediateInputsSetter")
        ),
        "macromodel.agents.firms",
    )
    assert isinstance(functions["target_intermediate_inputs"], ProductionTargetIntermediateInputsSetter)


def test_intermediate_purchases_follow_the_production_target():
    setter = ProductionTargetIntermediateInputsSetter(
        target_intermediate_inputs_fraction=1.0,
        credit_gap_fraction=1.0,
    )
    # A large existing stock and a positive fraction must not reduce the purchase.
    result = setter.compute_unconstrained_target_intermediate_inputs(
        current_target_production=np.array([10.0, 20.0]),
        intermediate_inputs_productivity_matrix=np.array([[2.0, np.inf], [4.0, 0.0]]),
        prev_intermediate_inputs_stock=np.array([[100.0, 100.0], [100.0, 100.0]]),
        initial_intermediate_inputs_stock=np.array([[1.0, 1.0], [1.0, 1.0]]),
        prev_production=np.array([1.0, 1.0]),
        initial_production=np.array([1.0, 1.0]),
        previous_good_prices=np.ones(2),
        substitution_bundle_matrix=np.eye(2),
    )
    np.testing.assert_allclose(result, [[5.0, 0.0], [5.0, 0.0]])
