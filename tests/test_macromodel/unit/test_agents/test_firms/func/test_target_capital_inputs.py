import numpy as np

from macromodel.agents.firms.func.target_capital_inputs import FinancialTargetCapitalInputsSetter


def _setter() -> FinancialTargetCapitalInputsSetter:
    return FinancialTargetCapitalInputsSetter(
        target_capital_inputs_fraction=0.0,
        credit_gap_fraction=0.0,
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
