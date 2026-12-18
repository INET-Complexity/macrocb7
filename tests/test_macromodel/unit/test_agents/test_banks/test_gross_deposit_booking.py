"""The bank books each depositor's balance gross: deposits and overdrafts are never netted.

``deposits_from_*`` sums the positive balances and ``overdrafts_to_*`` the negative ones, per bank
and sector. The central-bank balance (``deposits``) stays equal to the old net formula.
"""

import numpy as np

from macromodel.agents.banks.banks import Banks
from macromodel.timeseries import TimeSeries


def make_banks(n_banks: int, equity, loans, cb_balance) -> Banks:
    zeros = np.zeros(n_banks)
    banks = object.__new__(Banks)
    banks.ts = TimeSeries(
        n_banks=n_banks,
        equity=np.asarray(equity, dtype=float),
        total_outstanding_loans=np.asarray(loans, dtype=float),
        deposits=np.asarray(cb_balance, dtype=float),
        deposits_from_firms=zeros.copy(),
        total_deposits_from_firms=[0.0],
        deposits_from_households=zeros.copy(),
        total_deposits_from_households=[0.0],
        overdrafts_to_firms=zeros.copy(),
        total_overdrafts_to_firms=[0.0],
        overdrafts_to_households=zeros.copy(),
        total_overdrafts_to_households=[0.0],
    )
    return banks


# Two banks, each with overdrawn and positive depositors in both sectors.
HOUSEHOLD_BANK = np.array([0, 0, 0, 1, 1, 1])
HOUSEHOLD_BALANCES = np.array([120.0, -30.0, -5.0, 40.0, -70.0, 10.0])
FIRM_BANK = np.array([0, 0, 1, 1])
FIRM_BALANCES = np.array([25.0, -3.0, -8.0, 12.0])


def book_mixed_signs() -> Banks:
    banks = make_banks(2, equity=[50.0, 60.0], loans=[100.0, 30.0], cb_balance=[10.0, -5.0])
    banks.update_deposits(
        current_firm_deposits=FIRM_BALANCES,
        current_household_deposits=HOUSEHOLD_BALANCES,
        firm_corresponding_bank=FIRM_BANK,
        households_corresponding_bank=HOUSEHOLD_BANK,
    )
    return banks


def test__deposits_and_overdrafts_are_booked_gross_by_bank_and_sector():
    banks = book_mixed_signs()
    current = banks.ts.current
    np.testing.assert_array_equal(current("deposits_from_households"), [120.0, 50.0])
    np.testing.assert_array_equal(current("overdrafts_to_households"), [35.0, 70.0])
    np.testing.assert_array_equal(current("deposits_from_firms"), [25.0, 12.0])
    np.testing.assert_array_equal(current("overdrafts_to_firms"), [3.0, 8.0])
    assert current("total_deposits_from_households") == [170.0]
    assert current("total_overdrafts_to_households") == [105.0]
    assert current("total_deposits_from_firms") == [37.0]
    assert current("total_overdrafts_to_firms") == [11.0]
    # Netting would have shown bank 1 households at -20 and hidden both their deposits and overdrafts.


def test__central_bank_balance_equals_the_net_formula():
    banks = book_mixed_signs()
    net_firms = np.bincount(FIRM_BANK, weights=FIRM_BALANCES, minlength=2)
    net_households = np.bincount(HOUSEHOLD_BANK, weights=HOUSEHOLD_BALANCES, minlength=2)
    net_formula = net_firms + net_households + banks.ts.current("equity") - banks.ts.current("total_outstanding_loans")
    # D+ + E - L - O = D_net + E - L. These values are exact in floating point.
    np.testing.assert_array_equal(banks.compute_deposits(), net_formula)
    # Bank 0: 145 + 50 - 100 - 38 = 57; bank 1: 62 + 60 - 30 - 78 = 14.
    np.testing.assert_array_equal(banks.compute_deposits(), [57.0, 14.0])


def test__without_overdrafts_the_booking_is_bitwise_the_net_booking():
    rng = np.random.default_rng(0)
    firm_balances = rng.uniform(0.0, 1e9, size=400)
    household_balances = rng.uniform(0.0, 1e7, size=3000)
    household_balances[:50] = 0.0
    firm_bank = rng.integers(0, 3, size=400)
    household_bank = rng.integers(0, 3, size=3000)
    banks = make_banks(3, equity=[5e9, 6e9, 7e9], loans=[3e11, 2e11, 1e11], cb_balance=np.zeros(3))
    banks.update_deposits(
        current_firm_deposits=firm_balances,
        current_household_deposits=household_balances,
        firm_corresponding_bank=firm_bank,
        households_corresponding_bank=household_bank,
    )
    net_firms = np.bincount(firm_bank, weights=firm_balances, minlength=3)
    net_households = np.bincount(household_bank, weights=household_balances, minlength=3)
    np.testing.assert_array_equal(banks.ts.current("deposits_from_firms"), net_firms)
    np.testing.assert_array_equal(banks.ts.current("deposits_from_households"), net_households)
    np.testing.assert_array_equal(banks.ts.current("overdrafts_to_firms"), np.zeros(3))
    np.testing.assert_array_equal(banks.ts.current("overdrafts_to_households"), np.zeros(3))
    old_central_bank_balance = (
        net_firms + net_households + banks.ts.current("equity") - banks.ts.current("total_outstanding_loans")
    )
    np.testing.assert_array_equal(banks.compute_deposits(), old_central_bank_balance)


def test__market_share_counts_deposits_and_overdrafts_gross():
    banks = book_mixed_signs()
    # Bank 0: loans 100 + deposits 145 + overdrafts 38 = 283; bank 1: 30 + 62 + 78 = 170.
    np.testing.assert_allclose(banks.compute_market_share(), [283.0 / 453.0, 170.0 / 453.0], rtol=1e-15)


def test__liability_counts_gross_deposits():
    banks = book_mixed_signs()
    # Equity + gross deposits + a negative central-bank balance (bank 1: -5).
    np.testing.assert_array_equal(banks.compute_liability(), [50.0 + 145.0, 60.0 + 62.0 + 5.0])


def test__opening_bank_series_are_gross(test_banks, test_firms, test_households):
    # t0 bank deposits are the data sums of depositors' balances; they are gross when no balance is negative.
    firm_balances = np.asarray(test_firms.ts.current("deposits"), dtype=float)
    household_balances = np.asarray(test_households.ts.current("wealth_deposits"), dtype=float)
    assert np.all(firm_balances >= 0.0) and np.all(household_balances >= 0.0)
    n_banks = test_banks.ts.current("n_banks")
    np.testing.assert_array_equal(test_banks.ts.current("overdrafts_to_firms"), np.zeros(n_banks))
    np.testing.assert_array_equal(test_banks.ts.current("overdrafts_to_households"), np.zeros(n_banks))
    np.testing.assert_allclose(
        test_banks.ts.current("deposits_from_firms"),
        np.bincount(test_firms.states["Corresponding Bank ID"], weights=firm_balances, minlength=n_banks),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        test_banks.ts.current("deposits_from_households"),
        np.bincount(test_households.states["Corresponding Bank ID"], weights=household_balances, minlength=n_banks),
        rtol=1e-12,
    )
