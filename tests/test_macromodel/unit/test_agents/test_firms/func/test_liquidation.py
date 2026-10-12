import numpy as np

from macromodel.agents.firms.func.liquidation import creditor_losses, haircut_real_assets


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


def test_restructuring_writes_off_the_whole_claim():
    unpaid_overdraft, unpaid_loans = creditor_losses(
        cash=0.0,
        overdraft=40.0,
        loan_principal_by_bank=np.array([30.0, 10.0]),
    )

    assert unpaid_overdraft == 40.0
    assert np.allclose(unpaid_loans, [30.0, 10.0])


def test_haircut_scraps_a_fraction_and_leaves_other_firms_unchanged():
    inventory = np.array([4.0, 8.0])
    intermediate = np.array([[2.0, 4.0], [1.0, 1.0]])
    capital = np.array([[10.0, 0.0], [3.0, 3.0]])

    haircut_real_assets(
        firm_ids=np.array([0]),
        severity=0.5,
        inventory=inventory,
        intermediate_stock=intermediate,
        capital_stock=capital,
    )

    assert inventory[0] == 2.0
    assert np.allclose(intermediate[0], [1.0, 2.0])
    assert np.allclose(capital[0], [5.0, 0.0])
    assert inventory[1] == 8.0
    assert np.allclose(intermediate[1], [1.0, 1.0])
    assert np.allclose(capital[1], [3.0, 3.0])


def test_zero_severity_does_not_change_stocks():
    inventory = np.array([4.0, 8.0])
    intermediate = np.array([[2.0, 4.0], [1.0, 1.0]])
    capital = np.array([[10.0, 0.0], [3.0, 3.0]])
    original = (inventory.copy(), intermediate.copy(), capital.copy())

    haircut_real_assets(
        firm_ids=np.array([0, 1]),
        severity=0.0,
        inventory=inventory,
        intermediate_stock=intermediate,
        capital_stock=capital,
    )

    assert np.allclose(inventory, original[0])
    assert np.allclose(intermediate, original[1])
    assert np.allclose(capital, original[2])
