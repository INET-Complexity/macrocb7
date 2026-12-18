"""Overdrafts count as capital-requirement exposure, with weight one, like loans.

``capital_requirement_exposure`` = loans + household overdrafts + firm overdrafts. It replaces the
loans in the bank insolvency test. Without overdrafts it equals the loans exactly.
"""

from types import SimpleNamespace

import numpy as np

from macromodel.agents.banks.banks import Banks
from macromodel.agents.banks.func.capital_requirement import (
    capital_requirement_exposure,
)
from macromodel.agents.banks.func.demography import DefaultBankDemography
from macromodel.timeseries import TimeSeries


def make_banks(equity, loans, household_overdrafts, firm_overdrafts, cb_balance) -> Banks:
    banks = object.__new__(Banks)
    banks.ts = TimeSeries(
        n_banks=len(equity),
        equity=np.asarray(equity, dtype=float),
        total_outstanding_loans=np.asarray(loans, dtype=float),
        overdrafts_to_households=np.asarray(household_overdrafts, dtype=float),
        overdrafts_to_firms=np.asarray(firm_overdrafts, dtype=float),
        deposits=np.asarray(cb_balance, dtype=float),
    )
    banks.functions = {"demography": DefaultBankDemography(solvency_ratio=0.05)}
    banks.states = {"is_insolvent": np.zeros(len(equity), dtype=bool)}
    return banks


def test__exposure_equals_loans_without_overdrafts():
    rng = np.random.default_rng(0)
    loans = rng.uniform(0.0, 1e12, size=5)
    banks = make_banks(np.ones(5), loans, np.zeros(5), np.zeros(5), np.zeros(5))
    np.testing.assert_array_equal(capital_requirement_exposure(banks), loans)


def test__exposure_includes_household_and_firm_overdrafts():
    banks = make_banks([1.0, 1.0], [100.0, 40.0], [30.0, 0.0], [20.0, 7.0], [0.0, 0.0])
    np.testing.assert_array_equal(capital_requirement_exposure(banks), [150.0, 47.0])
    # Loans stay loans only: the overdrafts are a separate exposure.
    np.testing.assert_array_equal(banks.ts.current("total_outstanding_loans"), [100.0, 40.0])


def test__insolvency_test_uses_the_exposure():
    # Equity 6 covers 5% of the loans (5) but not of loans plus overdrafts (7.5).
    banks = make_banks([6.0, 6.0], [100.0, 100.0], [30.0, 0.0], [20.0, 0.0], [0.0, 0.0])
    removed = []
    banks.handle_insolvency(credit_market=SimpleNamespace(remove_loans_by_bank=removed.append))
    assert removed == [0]
    np.testing.assert_array_equal(banks.states["is_insolvent"], [True, False])


def test__insolvency_test_is_unchanged_without_overdrafts():
    banks = make_banks([6.0, 4.0], [100.0, 100.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0])
    removed = []
    banks.handle_insolvency(credit_market=SimpleNamespace(remove_loans_by_bank=removed.append))
    # Bank 0: 6 / 100 = 6% is solvent; bank 1: 4 / 100 = 4% is not, as with loans alone.
    assert removed == [1]


def test__overdrafts_are_capital_requirement_exposure_and_count_in_insolvency(test_banks):
    # Ported from INET-Complexity/INET-consumption 90757349 (macrocb7's demography has no reserve weight).
    n_banks = test_banks.ts.current("n_banks")
    loans, household_overdrafts, firm_overdrafts = (
        np.full(n_banks, 100.0),
        np.full(n_banks, 30.0),
        np.full(n_banks, 20.0),
    )
    test_banks.ts.override_current("total_outstanding_loans", loans)
    test_banks.ts.override_current("overdrafts_to_households", household_overdrafts)
    test_banks.ts.override_current("overdrafts_to_firms", firm_overdrafts)
    np.testing.assert_array_equal(capital_requirement_exposure(test_banks), np.full(n_banks, 150.0))
    np.testing.assert_array_equal(test_banks.ts.current("total_outstanding_loans"), loans)

    test_banks.functions["demography"] = DefaultBankDemography(solvency_ratio=0.05)
    test_banks.ts.override_current("equity", np.full(n_banks, 6.0))
    test_banks.ts.override_current("deposits", np.zeros(n_banks))
    test_banks.states["is_insolvent"] = np.zeros(n_banks, dtype=bool)
    removed = []
    test_banks.handle_insolvency(credit_market=SimpleNamespace(remove_loans_by_bank=removed.append))
    assert removed == list(range(n_banks))
