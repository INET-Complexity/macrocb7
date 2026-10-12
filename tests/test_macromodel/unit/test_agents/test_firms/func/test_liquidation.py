import numpy as np

from macromodel.agents.firms.func.liquidation import creditor_losses, sell_firm_assets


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


def test_sale_transfers_goods_buyers_can_pay_for_and_scraps_the_rest():
    deposits = np.array([-5.0, 10.0, 30.0])
    inventory = np.array([4.0, 1.0, 0.0])
    firm_prices = np.array([2.0, 2.0, 3.0])
    good_prices = np.array([2.0, 5.0])
    intermediate = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ]
    )
    capital = np.array(
        [
            [0.0, 2.0],
            [1.0, 0.0],
            [0.0, 0.0],
        ]
    )
    # Seller is firm 0, industry 0. Sale value = 4*2 + 1*2 + 2*5 = 20.
    # Buyers have 40 of deposits, so the whole estate sells.
    cash = sell_firm_assets(
        firm_id=0,
        firm_industry=0,
        industries=np.array([0, 0, 1]),
        deposits=deposits,
        inventory=inventory,
        firm_prices=firm_prices,
        good_prices=good_prices,
        intermediate_stock=intermediate,
        capital_stock=capital,
        can_buy=np.array([False, True, True]),
    )

    assert cash == 20.0
    assert deposits[0] == -5.0
    assert np.allclose(deposits[1:], [5.0, 15.0])
    assert inventory[0] == 0.0
    assert np.allclose(intermediate[0], 0.0)
    assert np.allclose(capital[0], 0.0)
    # Firm 1 produces the same good, so its share of the finished goods stays inventory.
    # Firm 2 does not, so that share is delivered as an intermediate input, on top of
    # its share of the seller's intermediate stock.
    assert inventory[1] == 2.0
    assert inventory[2] == 0.0
    assert np.isclose(intermediate[2, 0], 3.75)
    assert np.isclose(intermediate[:, 0].sum() + inventory.sum(), 6.0)
    assert np.isclose(intermediate[:, 1].sum(), 1.0)
    assert np.allclose(capital.sum(axis=0), [1.0, 2.0])


def test_sale_is_capped_by_buyer_deposits():
    deposits = np.array([-2.0, 4.0])
    inventory = np.array([10.0, 0.0])
    firm_prices = np.array([1.0, 1.0])
    good_prices = np.array([1.0])
    intermediate = np.zeros((2, 1))
    capital = np.zeros((2, 1))

    cash = sell_firm_assets(
        firm_id=0,
        firm_industry=0,
        industries=np.array([0, 0]),
        deposits=deposits,
        inventory=inventory,
        firm_prices=firm_prices,
        good_prices=good_prices,
        intermediate_stock=intermediate,
        capital_stock=capital,
        can_buy=np.array([False, True]),
    )

    assert cash == 4.0
    assert deposits[1] == 0.0
    assert inventory[0] == 0.0
    assert inventory[1] == 4.0
