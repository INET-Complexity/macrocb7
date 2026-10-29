import numpy as np

from macromodel.agents.firms.func.target_production import (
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


def _growth_seeking_setter() -> GrowthSeekingTargetProductionSetter:
    return GrowthSeekingTargetProductionSetter(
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
    setter = _growth_seeking_setter()
    result = _target(
        setter,
        previous_target=np.array([100.0]),
        previous_demand=np.array([150.0]),
    )
    # Default beta is 0.8: 0.2 * 100 + 0.8 * 150 = 140.
    assert result[0] == 140.0


def test_missing_previous_target_uses_previous_demand():
    setter = _growth_seeking_setter()
    result = _target(
        setter,
        previous_target=np.array([np.nan]),
        previous_demand=np.array([80.0]),
    )
    assert result[0] == 80.0
