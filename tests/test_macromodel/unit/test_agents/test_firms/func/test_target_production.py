import numpy as np

from macromodel.agents.firms.func.target_production import (
    CapitalAwareDemandTargetProductionSetter,
    GrowthSeekingTargetProductionSetter,
    WeightedAverageTargetProductionSetter,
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


def _target(setter, previous_production, previous_demand, estimated_demand):
    shape = np.shape(previous_production)
    zeros = np.zeros(shape)
    return setter.compute_target_production(
        current_estimated_demand=np.asarray(estimated_demand, dtype=float),
        initial_inventory=zeros,
        previous_inventory=zeros,
        previous_production=np.asarray(previous_production, dtype=float),
        current_target_production=zeros,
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


def test_production_rises_only_when_unmet_demand_exceeds_tolerance():
    setter = _growth_seeking_setter()
    previous_production = np.array([100.0, 100.0, 100.0, 100.0])
    # 6% unmet, exactly 5%, 4% unmet, and demand below production.
    previous_demand = np.array([106.0, 105.0, 104.0, 90.0])
    estimated_demand = np.array([100.0, 110.0, 108.0, 120.0])

    result = _target(setter, previous_production, previous_demand, estimated_demand)

    assert result[0] == 105.0
    assert result[1] == 100.0
    assert result[2] == 100.0
    assert result[3] == 100.0


def test_large_unmet_demand_keeps_a_higher_demand_based_target():
    setter = _growth_seeking_setter()

    result = _target(
        setter,
        previous_production=np.array([100.0]),
        previous_demand=np.array([120.0]),
        estimated_demand=np.array([130.0]),
    )

    assert result[0] == 130.0


def _weighted_average_setter(weight: float = 0.7) -> WeightedAverageTargetProductionSetter:
    return WeightedAverageTargetProductionSetter(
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
        weight=weight,
    )


def test_weighted_average_target_production_resolves_via_functions_from_model():
    functions = functions_from_model(
        FirmsFunctions(target_production=TargetProduction(name="WeightedAverageTargetProductionSetter")),
        "macromodel.agents.firms",
    )
    setter = functions["target_production"]
    assert isinstance(setter, WeightedAverageTargetProductionSetter)
    assert setter.weight == 0.7


def _weighted_target(setter, previous_target, previous_demand):
    shape = np.shape(previous_target)
    zeros = np.zeros(shape)
    return setter.compute_target_production(
        current_estimated_demand=np.zeros(shape),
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


def test_weighted_average_blends_last_target_and_last_demand():
    setter = _weighted_average_setter()
    result = _weighted_target(
        setter,
        previous_target=np.array([100.0, 200.0]),
        previous_demand=np.array([140.0, 100.0]),
    )

    # 0.7 * last quarter's target + 0.3 * last quarter's demand
    np.testing.assert_allclose(result, np.array([112.0, 170.0]))


def test_weighted_average_weight_selects_the_target_share():
    setter = _weighted_average_setter(weight=0.0)
    result = _weighted_target(
        setter,
        previous_target=np.array([100.0]),
        previous_demand=np.array([140.0]),
    )

    assert result[0] == 140.0


def test_weighted_average_uses_demand_when_last_target_is_missing():
    setter = _weighted_average_setter()
    result = _weighted_target(
        setter,
        previous_target=np.array([np.nan]),
        previous_demand=np.array([80.0]),
    )

    assert result[0] == 80.0


def _capital_aware_setter() -> CapitalAwareDemandTargetProductionSetter:
    return CapitalAwareDemandTargetProductionSetter(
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
        weight=0.7,
        adjustment_speed=0.5,
    )


def _capital_aware_target(setter, previous_target, previous_demand, supportable):
    shape = np.shape(previous_target)
    zeros = np.zeros(shape)
    return setter.compute_target_production(
        current_estimated_demand=np.zeros(shape),
        initial_inventory=zeros,
        previous_inventory=zeros,
        previous_production=zeros,
        current_target_production=np.asarray(previous_target, dtype=float),
        current_limiting_intermediate_inputs=np.zeros(shape),
        current_limiting_capital_inputs=np.asarray(supportable, dtype=float),
        current_firm_equity=zeros,
        current_firm_debt=zeros,
        previous_loans_applied_for=zeros,
        current_firm_deposits=zeros,
        interest_on_overdraft_rates=zeros,
        interest_paid_on_loans=zeros,
        previous_demand=np.asarray(previous_demand, dtype=float),
    )


def test_capital_aware_demand_target_resolves_with_defaults():
    functions = functions_from_model(
        FirmsFunctions(target_production=TargetProduction(name="CapitalAwareDemandTargetProductionSetter")),
        "macromodel.agents.firms",
    )
    setter = functions["target_production"]
    assert isinstance(setter, CapitalAwareDemandTargetProductionSetter)
    assert setter.weight == 0.7
    assert setter.adjustment_speed == 0.5


def test_capital_shortfall_moves_the_headline_halfway_toward_supportable_output():
    setter = _capital_aware_setter()
    result = _capital_aware_target(
        setter,
        previous_target=np.array([100.0, 200.0]),
        previous_demand=np.array([140.0, 100.0]),
        supportable=np.array([80.0, 300.0]),
    )
    # Headlines are 112 and 170. Only the first stock cannot support its headline.
    np.testing.assert_allclose(result, np.array([96.0, 170.0]))


def test_labour_and_intermediate_shortfalls_do_not_reduce_the_updated_target():
    setter = _capital_aware_setter()
    target = np.array([96.0, 170.0])
    zeros = np.zeros(2)
    for method in (
        setter.compute_constrained_intermediate_inputs_target_production,
        setter.compute_constrained_capital_inputs_target_production,
    ):
        result = method(
            previous_production=zeros,
            current_target_production=target,
            current_limiting_labour_inputs=np.array([1.0, 1.0]),
            current_limiting_intermediate_inputs=np.array([1.0, 1.0]),
            current_limiting_capital_inputs=np.array([1.0, 1.0]),
            current_firm_equity=zeros,
            current_firm_debt=zeros,
            previous_loans_applied_for=zeros,
        )
        np.testing.assert_allclose(result, target)
