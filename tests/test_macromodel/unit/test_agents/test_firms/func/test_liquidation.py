import numpy as np

from macromodel.agents.firms.func.liquidation import (
    creditor_losses,
    inventory_recovery,
    liquidate_capital,
    recently_restructured,
    restructuring_fractions,
    sector_demand_consistently_falling,
)


def test_overdraft_is_paid_before_loans():
    unpaid_overdraft, unpaid_loans = creditor_losses(
        cash=50.0,
        overdraft=40.0,
        loan_principal_by_bank=np.array([30.0, 10.0]),
    )

    assert unpaid_overdraft == 0.0
    # 10 of cash remains for 40 of loans, so three quarters is unpaid.
    assert np.allclose(unpaid_loans, [22.5, 7.5])


def test_loans_are_unpaid_when_the_overdraft_absorbs_the_cash():
    unpaid_overdraft, unpaid_loans = creditor_losses(
        cash=20.0,
        overdraft=40.0,
        loan_principal_by_bank=np.array([25.0, 15.0]),
    )

    assert unpaid_overdraft == 20.0
    assert np.allclose(unpaid_loans, [25.0, 15.0])


def test_positive_deposits_reduce_the_loan_loss():
    unpaid_overdraft, unpaid_loans = creditor_losses(
        cash=25.0,
        overdraft=0.0,
        loan_principal_by_bank=np.array([30.0, 10.0]),
    )

    assert unpaid_overdraft == 0.0
    assert np.allclose(unpaid_loans, [11.25, 3.75])


def test_a_firm_restructured_within_two_years_cannot_borrow():
    history = [np.array([0.0, 0.0, 1.0])]
    history.extend(np.zeros(3) for _ in range(7))
    history.append(np.array([1.0, 0.0, 0.0]))

    barred = recently_restructured(history, n_firms=3)

    # Firm 0 failed in the latest quarter. Firm 2 failed nine quarters ago.
    assert barred.tolist() == [True, False, False]


def test_no_insolvency_history_bars_nobody():
    assert recently_restructured([], n_firms=4).tolist() == [False, False, False, False]


def test_inventory_recovery_is_eighty_percent_of_market_value():
    assert inventory_recovery(100.0) == 80.0
    assert inventory_recovery(0.0) == 0.0
    assert inventory_recovery(-10.0) == 0.0


def test_no_cash_writes_off_the_whole_claim():
    unpaid_overdraft, unpaid_loans = creditor_losses(
        cash=0.0,
        overdraft=40.0,
        loan_principal_by_bank=np.array([30.0, 10.0]),
    )

    assert unpaid_overdraft == 40.0
    assert np.allclose(unpaid_loans, [30.0, 10.0])


def _demand_history(sector_paths: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """One firm per industry, with the given sector demand in each quarter."""
    n_quarters, n_industries = sector_paths.shape
    industries = np.arange(n_industries)
    history = [sector_paths[quarter].astype(float) for quarter in range(n_quarters)]
    return history, industries


def test_two_years_of_falling_sector_demand_liquidates_thirty_percent_of_capital():
    # Eight quarters, each strictly below the last. Industry 1 is flat.
    falling = np.arange(8.0, 0.0, -1.0)
    stable = np.full(8, 5.0)
    history, industries = _demand_history(np.column_stack([falling, stable]))

    declining = sector_demand_consistently_falling(history, industries, n_industries=2)

    assert declining.tolist() == [True, False]
    assert restructuring_fractions(True) == (0.05, 0.30)
    assert restructuring_fractions(False) == (0.05, 0.0)


def test_a_single_rise_means_demand_has_not_been_consistently_falling():
    path = np.array([8.0, 7.0, 6.0, 6.5, 5.0, 4.0, 3.0, 2.0])
    history, industries = _demand_history(path.reshape(-1, 1))

    declining = sector_demand_consistently_falling(history, industries, n_industries=1)

    assert declining.tolist() == [False]


def test_growing_demand_does_not_liquidate_capital():
    path = np.arange(1.0, 9.0)
    history, industries = _demand_history(path.reshape(-1, 1))

    declining = sector_demand_consistently_falling(history, industries, n_industries=1)

    assert declining.tolist() == [False]
    assert restructuring_fractions(False) == (0.05, 0.0)


def test_less_than_two_years_of_history_does_not_liquidate_capital():
    history, industries = _demand_history(np.array([[8.0], [7.0], [6.0], [5.0]]))

    declining = sector_demand_consistently_falling(history, industries, n_industries=1)

    assert declining.tolist() == [False]


def test_sector_demand_sums_the_firms_in_that_industry():
    # Two firms in industry 0. Their combined demand falls every quarter.
    history = [
        np.array([5.0, 4.0]),
        np.array([4.0, 4.0]),
        np.array([3.5, 3.5]),
        np.array([3.0, 3.0]),
        np.array([2.5, 2.5]),
        np.array([2.0, 2.0]),
        np.array([1.5, 1.5]),
        np.array([1.0, 1.0]),
    ]
    industries = np.array([0, 0])

    declining = sector_demand_consistently_falling(history, industries, n_industries=1)

    assert declining.tolist() == [True]


def test_capital_liquidation_leaves_other_stocks_and_firms_unchanged():
    capital = np.array([[10.0, 6.0], [3.0, 3.0]])

    liquidate_capital(capital, firm_id=0, fraction=0.25)

    assert np.allclose(capital[0], [7.5, 4.5])
    assert np.allclose(capital[1], [3.0, 3.0])


def test_zero_capital_fraction_does_not_change_the_stock():
    capital = np.array([[10.0, 0.0], [3.0, 3.0]])
    original = capital.copy()

    liquidate_capital(capital, firm_id=0, fraction=0.0)

    assert np.allclose(capital, original)
