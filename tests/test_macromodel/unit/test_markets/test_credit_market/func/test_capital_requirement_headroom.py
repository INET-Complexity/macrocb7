"""Credit headroom from the capital requirement counts overdrafts as exposure.

Headroom = equity / CAR - (loans + household overdrafts + firm overdrafts) - new credit. Without
overdrafts it equals the old headroom, equity / CAR - loans - new credit.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from macromodel.markets.credit_market.func.clearing import (
    PolednaCreditMarketClearer,
    WaterBucketCreditMarketClearer,
)
from macromodel.markets.credit_market.types_of_loans import LoanTypes
from macromodel.timeseries import TimeSeries

CLEARER_ARGUMENTS = dict(
    allow_short_term_firm_loans=True,
    allow_household_loans=True,
    firms_max_number_of_banks_visiting=3,
    households_max_number_of_banks_visiting=3,
    consider_loan_type_fractions=False,
    credit_supply_temperature=1.0,
    interest_rates_selection_temperature=1.0,
    creditor_selection_is_deterministic=True,
    creditor_minimum_fill=False,
    debtor_minimum_fill=False,
)

BANK_PARAMETERS = SimpleNamespace(
    capital_adequacy_ratio=0.1,
    short_term_firm_loan_maturity=4,
    long_term_firm_loan_maturity=20,
    household_consumption_loan_maturity=12,
    mortgage_maturity=100,
    firm_loans_debt_to_equity_ratio=10.0,
    firm_loans_return_on_equity_ratio=0.1,
    firm_loans_return_on_assets_ratio=0.0,
    household_consumption_loans_loan_to_income_ratio=1.0,
    mortgage_loan_to_income_ratio=1.0,
    mortgage_loan_to_value_ratio=0.8,
)


def make_banks(equity, loans, household_overdrafts, firm_overdrafts):
    n_banks = len(equity)
    rates = np.full(n_banks, 0.01)
    return SimpleNamespace(
        parameters=BANK_PARAMETERS,
        ts=TimeSeries(
            n_banks=n_banks,
            equity=np.asarray(equity, dtype=float),
            total_outstanding_loans=np.asarray(loans, dtype=float),
            overdrafts_to_households=np.asarray(household_overdrafts, dtype=float),
            overdrafts_to_firms=np.asarray(firm_overdrafts, dtype=float),
            interest_rates_on_short_term_firm_loans=rates,
            interest_rates_on_long_term_firm_loans=rates,
            interest_rates_on_household_consumption_loans=rates,
            interest_rates_on_mortgages=rates,
        ),
    )


def make_firms(target_short_term_credit):
    target = np.asarray(target_short_term_credit, dtype=float)
    zeros = np.zeros(target.size)
    return SimpleNamespace(
        ts=TimeSeries(
            n_firms=target.size,
            target_short_term_credit=target,
            target_long_term_credit=zeros.copy(),
            capital_inputs_stock_value=np.full(target.size, 1e9),
            expected_capital_inputs_stock_value=np.full(target.size, 1e9),
            debt=zeros.copy(),
            deposits=zeros.copy(),
            expected_profits=zeros.copy(),
        )
    )


def make_households(n_households):
    zeros = np.zeros(n_households)
    return SimpleNamespace(
        ts=TimeSeries(
            n_households=n_households,
            target_consumption_loans=zeros.copy(),
            target_mortgage=zeros.copy(),
            income=zeros.copy(),
            consumption_loan_debt=zeros.copy(),
            debt=zeros.copy(),
            wealth_financial_assets=zeros.copy(),
        )
    )


def water_bucket_headroom(banks):
    """CAR headroom at the start of clearing and the supply offered for each loan type (no demand)."""
    clearer = WaterBucketCreditMarketClearer(**CLEARER_ARGUMENTS)
    clearer.clear(
        banks=banks,
        firms=make_firms([0.0, 0.0]),
        households=make_households(2),
        current_npl_firm_loans=0.0,
        current_npl_hh_cons_loans=0.0,
        current_npl_mortgages=0.0,
    )
    diagnostics = clearer._last_diagnostics
    supply = {
        name: diagnostics[name]["available_supply"]
        for name in ("firms_short_term", "firms_long_term", "households_consumption", "mortgages")
    }
    return diagnostics["total_max_capital_adequacy_headroom"], supply


def test__water_bucket_headroom_equals_the_old_formula_without_overdrafts():
    equity, loans = np.array([10.0, 20.0]), np.array([60.0, 100.0])
    banks = make_banks(equity, loans, [0.0, 0.0], [0.0, 0.0])
    headroom, supply = water_bucket_headroom(banks)
    old_headroom = float(np.maximum(0.0, equity / 0.1 - loans - np.zeros(2)).sum())
    assert headroom == old_headroom == 140.0
    assert set(supply.values()) == {old_headroom}


def test__water_bucket_headroom_is_lower_by_the_overdrafts():
    # The numbers of INET-Complexity/INET-consumption 90757349 (test_credit_supply_caps_ts).
    banks = make_banks([10.0, 20.0], [60.0, 100.0], [25.0, 0.0], [5.0, 50.0])
    headroom, supply = water_bucket_headroom(banks)
    # Bank 0: 100 - (60 + 25 + 5) = 10; bank 1: 200 - (100 + 0 + 50) = 50. Before: 40 and 100.
    assert headroom == 60.0
    assert set(supply.values()) == {60.0}


def test__water_bucket_headroom_is_floored_at_zero():
    banks = make_banks([10.0, 20.0], [60.0, 100.0], [50.0, 0.0], [0.0, 50.0])
    headroom, supply = water_bucket_headroom(banks)
    assert headroom == 50.0
    assert set(supply.values()) == {50.0}


@pytest.mark.parametrize(
    "household_overdrafts, firm_overdrafts, expected",
    [
        # 100 - (1 - 1/4) * 60 = 55: the old amortised form.
        ([0.0], [0.0], 55.0),
        # 100 - (60 + 20 + 5) + 60 / 4 = 30: only the loans amortise, not the overdrafts (36.25 if they did).
        ([20.0], [5.0], 30.0),
    ],
)
def test__poledna_headroom_amortises_loans_but_not_overdrafts(household_overdrafts, firm_overdrafts, expected):
    np.random.seed(0)
    banks = make_banks([10.0], [60.0], household_overdrafts, firm_overdrafts)
    new_loans = PolednaCreditMarketClearer(**CLEARER_ARGUMENTS).clear_firm_loans(
        banks=banks,
        firms=make_firms([1e6]),
        loan_type=LoanTypes.FIRM_SHORT_TERM_LOAN,
        new_credit_by_bank=np.zeros(1),
        new_credit_by_firm=np.zeros(1),
    )
    # One firm with unlimited demand and no risk limit borrows exactly the bank's headroom.
    assert new_loans["loan_value"].tolist() == [expected]
