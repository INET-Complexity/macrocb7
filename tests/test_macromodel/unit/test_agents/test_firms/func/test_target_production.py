import numpy as np

from macromodel.agents.firms.func.target_production import (
    CapitalAdjustedTargetProductionSetter,
    DemandWeightedTargetProductionSetter,
    GrowthSeekingTargetProductionSetter,
)
from macromodel.configurations.firms_configuration import (
    FirmsFunctions,
    TargetProduction,
)
from macromodel.util.function_mapping import functions_from_model


def test_growth_seeking_target_production_resolves_via_functions_from_model():
    functions = functions_from_model(
        FirmsFunctions(target_production=TargetProduction(name="GrowthSeekingTargetProductionSetter")),
        "macromodel.agents.firms",
    )
    assert isinstance(functions["target_production"], GrowthSeekingTargetProductionSetter)


def test_capital_adjusted_target_production_resolves_via_functions_from_model():
    functions = functions_from_model(
        FirmsFunctions(target_production=TargetProduction(name="CapitalAdjustedTargetProductionSetter")),
        "macromodel.agents.firms",
    )
    assert isinstance(functions["target_production"], CapitalAdjustedTargetProductionSetter)


def test_growth_seeking_caps_production_when_demand_is_already_met():
    setter = GrowthSeekingTargetProductionSetter(
        existing_inventory_fraction=0.0,
        target_inventory_to_production_fraction=0.0,
        financial_constrains_fraction=0.0,
        maximum_debt_to_equity_ratio=2.0,
        intermediate_inputs_target_considers_labour_inputs=0.0,
        intermediate_inputs_target_considers_intermediate_inputs=0.0,
        intermediate_inputs_target_considers_capital_inputs=0.0,
        capital_inputs_target_considers_labour_inputs=0.0,
        capital_inputs_target_considers_intermediate_inputs=0.0,
        capital_inputs_target_considers_capital_inputs=0.0,
        growth_rate=0.05,
        demand_tolerance=0.05,
        weight_B=0.7,
        adjustment_speed=0.5,
    )
    zeros = np.zeros(1)
    result = setter.compute_target_production(
        current_estimated_demand=np.array([150.0]),
        initial_inventory=zeros,
        previous_inventory=zeros,
        previous_production=np.array([100.0]),
        current_target_production=np.array([100.0]),
        current_limiting_intermediate_inputs=zeros,
        current_limiting_capital_inputs=zeros,
        current_firm_equity=zeros,
        current_firm_debt=zeros,
        previous_loans_applied_for=zeros,
        current_firm_deposits=zeros,
        interest_on_overdraft_rates=zeros,
        interest_paid_on_loans=zeros,
        previous_demand=np.array([100.0]),
    )
    # Unmet demand is zero, so the default target of 150 is capped at previous production.
    assert result[0] == 100.0


def _demand_weighted_setter() -> DemandWeightedTargetProductionSetter:
    return DemandWeightedTargetProductionSetter(
        existing_inventory_fraction=0.0,
        target_inventory_to_production_fraction=0.0,
        financial_constrains_fraction=0.0,
        maximum_debt_to_equity_ratio=2.0,
        intermediate_inputs_target_considers_labour_inputs=0.0,
        intermediate_inputs_target_considers_intermediate_inputs=0.0,
        intermediate_inputs_target_considers_capital_inputs=0.0,
        capital_inputs_target_considers_labour_inputs=0.0,
        capital_inputs_target_considers_intermediate_inputs=0.0,
        capital_inputs_target_considers_capital_inputs=0.0,
        growth_rate=0.05,
        demand_tolerance=0.05,
    )


def _target(setter, previous_target, previous_demand, estimated_demand=None):
    shape = np.shape(previous_demand)
    zeros = np.zeros(shape)
    if estimated_demand is None:
        estimated_demand = previous_demand
    return setter.compute_target_production(
        current_estimated_demand=np.asarray(estimated_demand, dtype=float),
        initial_inventory=zeros,
        previous_inventory=zeros,
        previous_production=zeros,
        current_target_production=np.asarray(previous_target, dtype=float),
        current_limiting_intermediate_inputs=zeros,
        current_limiting_capital_inputs=zeros,
        current_firm_equity=zeros,
        current_firm_debt=zeros,
        previous_loans_applied_for=zeros,
        current_firm_deposits=zeros,
        interest_on_overdraft_rates=zeros,
        interest_paid_on_loans=zeros,
        previous_demand=np.asarray(previous_demand, dtype=float),
    )


def test_target_is_a_weighted_average_of_previous_target_and_previous_demand():
    setter = _demand_weighted_setter()
    result = _target(
        setter,
        previous_target=np.array([100.0]),
        previous_demand=np.array([150.0]),
    )
    # Default weight_B is 0.7: 0.3 * 100 + 0.7 * 150 = 135.
    assert result[0] == 135.0


def _planning_setter(adjustment_speed: float = 0.2) -> CapitalAdjustedTargetProductionSetter:
    return CapitalAdjustedTargetProductionSetter(
        existing_inventory_fraction=0.0,
        target_inventory_to_production_fraction=0.0,
        financial_constrains_fraction=0.0,
        maximum_debt_to_equity_ratio=2.0,
        intermediate_inputs_target_considers_labour_inputs=0.2,
        intermediate_inputs_target_considers_intermediate_inputs=0.2,
        intermediate_inputs_target_considers_capital_inputs=0.2,
        capital_inputs_target_considers_labour_inputs=0.2,
        capital_inputs_target_considers_intermediate_inputs=0.2,
        capital_inputs_target_considers_capital_inputs=0.2,
        adjustment_speed=adjustment_speed,
    )


def _planning_target(setter, headline, labour, intermediate, capital):
    return setter.compute_input_planning_target(
        current_target_production=np.asarray(headline, dtype=float),
        current_limiting_labour_inputs=np.asarray(labour, dtype=float),
        current_limiting_intermediate_inputs=np.asarray(intermediate, dtype=float),
        current_limiting_capital_inputs=np.asarray(capital, dtype=float),
    )


def test_planning_target_moves_only_toward_capital_capacity():
    setter = _planning_setter(adjustment_speed=0.2)
    # Labour at 70 and intermediates at 40 are both below the headline.
    # Only capital binds: 100 + 0.2 * (60 - 100) = 92.
    result = _planning_target(setter, headline=[100.0], labour=[70.0], intermediate=[40.0], capital=[60.0])
    assert result[0] == 92.0


def test_planning_target_ignores_labour_and_intermediate_shortfalls():
    setter = _planning_setter(adjustment_speed=0.2)
    result = _planning_target(setter, headline=[100.0], labour=[10.0], intermediate=[10.0], capital=[150.0])
    assert result[0] == 100.0


def test_planning_target_is_unchanged_when_capital_can_support_the_headline():
    setter = _planning_setter(adjustment_speed=0.2)
    result = _planning_target(setter, headline=[50.0], labour=[10.0], intermediate=[10.0], capital=[70.0])
    assert result[0] == 50.0


def test_planning_target_ignores_non_finite_capital_capacity():
    setter = _planning_setter(adjustment_speed=0.2)
    result = _planning_target(setter, headline=[100.0], labour=[10.0], intermediate=[10.0], capital=[np.nan])
    assert result[0] == 100.0


def test_intermediate_target_uses_the_capital_adjusted_production_target():
    setter = _planning_setter(adjustment_speed=0.2)
    result = setter.compute_constrained_intermediate_inputs_target_production(
        previous_production=np.array([80.0]),
        current_target_production=np.array([100.0]),
        current_limiting_labour_inputs=np.array([10.0]),
        current_limiting_intermediate_inputs=np.array([40.0]),
        current_limiting_capital_inputs=np.array([60.0]),
        current_firm_equity=np.array([0.0]),
        current_firm_debt=np.array([0.0]),
        previous_loans_applied_for=np.array([0.0]),
    )
    # Only capital binds: 100 + 0.2 * (60 - 100) = 92. The lower intermediate
    # capacity does not pull the target any further.
    assert result[0] == 92.0


def test_missing_previous_target_uses_previous_demand():
    setter = _demand_weighted_setter()
    result = _target(
        setter,
        previous_target=np.array([np.nan]),
        previous_demand=np.array([80.0]),
    )
    assert result[0] == 80.0
