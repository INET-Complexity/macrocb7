import numpy as np

from macromodel.agents.firms.func.target_capital_inputs import (
    CapacityExpansionTargetCapitalInputsSetter,
    StockReplacementTargetCapitalInputsSetter,
)
from macromodel.configurations.firms_configuration import (
    FirmsFunctions,
    TargetCapitalInputs,
)
from macromodel.util.function_mapping import functions_from_model


def _setter(
    adjustment_speed: float = 0.0,
    spare_capacity_fraction: float = 0.0,
) -> StockReplacementTargetCapitalInputsSetter:
    return StockReplacementTargetCapitalInputsSetter(
        target_capital_inputs_fraction=0.0,
        credit_gap_fraction=0.0,
        adjustment_speed=adjustment_speed,
        spare_capacity_fraction=spare_capacity_fraction,
    )


def _purchase(setter, target_production, productivity, stock, depreciation):
    n_firms = target_production.shape[0]
    n_goods = productivity.shape[1]
    zeros_goods = np.zeros((n_firms, n_goods))
    return setter.compute_unconstrained_target_capital_inputs(
        current_target_production=target_production,
        capital_inputs_depreciation_matrix=zeros_goods,
        prev_capital_inputs_stock=stock,
        initial_capital_inputs_stock=stock,
        prev_production=target_production,
        initial_production=target_production,
        previous_good_prices=np.ones(n_goods),
        substitution_bundle_matrix=np.eye(n_goods),
        capital_inputs_productivity_matrix=productivity,
        capital_depreciated_this_period=depreciation,
    )


def test_purchase_is_replacement_plus_expansion():
    """Required stock is target / productivity. The order fills the gap left after depreciation."""
    setter = _setter()
    # Productivity 4 and 2 => one unit of output needs 0.25 and 0.5 of each good.
    # Target 100 => required stock [25, 50].
    # Depreciation [2, 5] leaves stock [18, 45]. Purchases [7, 5] = depreciation + expansion.
    purchase = _purchase(
        setter,
        target_production=np.array([100.0]),
        productivity=np.array([[4.0, 2.0]]),
        stock=np.array([[20.0, 50.0]]),
        depreciation=np.array([[2.0, 5.0]]),
    )
    np.testing.assert_allclose(purchase, np.array([[7.0, 5.0]]))


def test_no_purchase_when_depreciated_stock_still_covers_the_target():
    setter = _setter()
    purchase = _purchase(
        setter,
        target_production=np.array([40.0]),
        productivity=np.array([[4.0]]),
        stock=np.array([[30.0]]),
        depreciation=np.array([[4.0]]),
    )
    # Required stock is 10. Stock after depreciation is 26, so nothing is ordered.
    np.testing.assert_allclose(purchase, np.array([[0.0]]))


def test_depreciation_above_the_stock_is_not_bought_back_beyond_the_required_stock():
    setter = _setter()
    purchase = _purchase(
        setter,
        target_production=np.array([40.0]),
        productivity=np.array([[4.0]]),
        stock=np.array([[3.0]]),
        depreciation=np.array([[5.0]]),
    )
    # Remaining stock is 0. The firm buys the required stock of 10, not the depreciation of 5.
    np.testing.assert_allclose(purchase, np.array([[10.0]]))


def test_purchase_uses_the_supplied_planning_target():
    """The capital-capacity blend is applied before this setter. A target of 100 is ordered in full."""
    setter = _setter(adjustment_speed=0.2)
    purchase = _purchase(
        setter,
        target_production=np.array([100.0]),
        productivity=np.array([[1.0]]),
        stock=np.array([[60.0]]),
        depreciation=np.array([[0.0]]),
    )
    np.testing.assert_allclose(purchase, np.array([[40.0]]))


def test_adjustment_speed_leaves_the_target_unchanged_when_stock_can_support_it():
    setter = _setter(adjustment_speed=0.2)
    purchase = _purchase(
        setter,
        target_production=np.array([50.0]),
        productivity=np.array([[1.0]]),
        stock=np.array([[80.0]]),
        depreciation=np.array([[0.0]]),
    )
    np.testing.assert_allclose(purchase, np.array([[0.0]]))


def test_spare_capacity_raises_the_stock_required_for_the_planning_target():
    """20 percent spare capacity means the target uses 80 percent of the stock."""
    setter = _setter(spare_capacity_fraction=0.2)
    purchase = _purchase(
        setter,
        target_production=np.array([100.0]),
        productivity=np.array([[4.0]]),
        stock=np.array([[25.0]]),
        depreciation=np.array([[0.0]]),
    )
    # Minimum stock for 100 units is 25. With 20 percent idle, required stock is 31.25.
    np.testing.assert_allclose(purchase, np.array([[6.25]]))


def test_infinite_productivity_requires_no_capital():
    setter = _setter()
    purchase = _purchase(
        setter,
        target_production=np.array([100.0]),
        productivity=np.array([[np.inf]]),
        stock=np.array([[5.0]]),
        depreciation=np.array([[1.0]]),
    )
    np.testing.assert_allclose(purchase, np.array([[0.0]]))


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
