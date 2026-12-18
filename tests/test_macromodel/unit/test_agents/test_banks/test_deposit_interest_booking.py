"""The bank books exactly the deposit and overdraft interest its depositors settle.

Each test runs ``Country.process_credit_market_clearing`` (where firms and households
settle interest on their own deposit balance) on minimal agents with no loans, after
the bank's deposit snapshot of the previous period (``update_deposits``), and then
computes the bank's net interest on deposits as ``update_realised_metrics`` does.
"""

import numpy as np

from macromodel.agents.banks.banks import Banks
from macromodel.agents.firms import Firms
from macromodel.agents.households.households import Households
from macromodel.country.country import Country
from macromodel.timeseries import TimeSeries

POLICY_RATE = 0.02


class NoLoansCreditMarket:
    """Credit market without loans, so that only deposit interest flows."""

    def __init__(self, n_banks: int, n_firms: int, n_households: int):
        self.n_banks, self.n_firms, self.n_households = n_banks, n_firms, n_households

    def pay_firm_installments(self):
        return np.zeros(self.n_firms)

    def pay_household_installments(self):
        return np.zeros(self.n_households)

    def remove_repaid_loans(self):
        pass

    def compute_aggregates(self):
        pass

    def compute_outstanding_short_term_loans_by_firm(self):
        return np.zeros(self.n_firms)

    def compute_outstanding_long_term_loans_by_firm(self):
        return np.zeros(self.n_firms)

    def compute_interest_paid_by_firm(self):
        return np.zeros(self.n_firms)

    def compute_outstanding_consumption_loans_by_household(self):
        return np.zeros(self.n_households)

    def compute_outstanding_mortgages_by_household(self):
        return np.zeros(self.n_households)

    def compute_interest_paid_by_household(self):
        return np.zeros(self.n_households)

    def compute_interest_received_by_bank(self):
        return np.zeros(self.n_banks)


def make_country(firm_balances, firm_bank, household_balances, household_bank, deposit_rates, overdraft_rates):
    firm_balances = np.asarray(firm_balances, dtype=float)
    household_balances = np.asarray(household_balances, dtype=float)
    firm_bank = np.asarray(firm_bank, dtype=int)
    household_bank = np.asarray(household_bank, dtype=int)
    n_banks, n_firms, n_households = len(deposit_rates), len(firm_balances), len(household_balances)
    zeros_banks = np.zeros(n_banks)

    banks = object.__new__(Banks)
    banks.ts = TimeSeries(
        n_banks=n_banks,
        deposits=zeros_banks.copy(),
        deposits_from_firms=zeros_banks.copy(),
        total_deposits_from_firms=[0.0],
        deposits_from_households=zeros_banks.copy(),
        total_deposits_from_households=[0.0],
        overdrafts_to_firms=zeros_banks.copy(),
        total_overdrafts_to_firms=[0.0],
        overdrafts_to_households=zeros_banks.copy(),
        total_overdrafts_to_households=[0.0],
        interest_received_on_loans=zeros_banks.copy(),
        interest_rate_on_firm_deposits=np.asarray(deposit_rates, dtype=float),
        overdraft_rate_on_firm_deposits=np.asarray(overdraft_rates, dtype=float),
        interest_rate_on_household_deposits=np.asarray(deposit_rates, dtype=float),
        overdraft_rate_on_household_deposits=np.asarray(overdraft_rates, dtype=float),
        household_overdraft_interest_received=zeros_banks.copy(),
        household_deposit_interest_paid=zeros_banks.copy(),
        firm_overdraft_interest_received=zeros_banks.copy(),
        firm_deposit_interest_paid=zeros_banks.copy(),
    )
    # The bank's deposit snapshot, taken at the end of the previous period.
    banks.update_deposits(
        current_firm_deposits=firm_balances,
        current_household_deposits=household_balances,
        firm_corresponding_bank=firm_bank,
        households_corresponding_bank=household_bank,
    )

    firms = object.__new__(Firms)
    firms.states = {"Corresponding Bank ID": firm_bank}
    firms.ts = TimeSeries(
        deposits=firm_balances.copy(),
        **{
            name: np.zeros(n_firms)
            for name in (
                "debt_installments",
                "short_term_loan_debt",
                "long_term_loan_debt",
                "debt",
                "interest_paid_on_loans",
                "interest_paid_on_deposits",
                "interest_paid",
            )
        },
        total_debt_installments=[0.0],
    )

    households = object.__new__(Households)
    households.states = {"Corresponding Bank ID": household_bank}
    households.ts = TimeSeries(
        wealth_deposits=household_balances.copy(),
        **{
            name: np.zeros(n_households)
            for name in (
                "debt_installments",
                "consumption_loan_debt",
                "mortgage_debt",
                "debt",
                "interest_paid_on_loans",
                "interest_paid_on_deposits",
                "interest_paid",
            )
        },
        total_debt_installments=[0.0],
        total_consumption_loan_debt=[0.0],
        total_mortgage_debt=[0.0],
        debt_histogram=np.zeros((2, 40)),
    )

    country = object.__new__(Country)
    country.scale = 1
    country.banks, country.firms, country.households = banks, firms, households
    country.credit_market = NoLoansCreditMarket(n_banks, n_firms, n_households)
    return country


def settle_and_book(country: Country) -> tuple[np.ndarray, np.ndarray]:
    """Run the agents' settlement and return (agent-side, bank-side) net interest by bank.

    Both are in the bank's favour: interest the depositors pay on overdrafts less
    interest they receive on deposits. The bank's policy-rate term is removed
    (its central-bank balance is zero in these tests).
    """
    country.process_credit_market_clearing()
    banks, firms, households = country.banks, country.firms, country.households
    n_banks = banks.ts.current("n_banks")
    agent_side = np.bincount(
        firms.states["Corresponding Bank ID"], weights=firms.ts.current("interest_paid_on_deposits"), minlength=n_banks
    ) + np.bincount(
        households.states["Corresponding Bank ID"],
        weights=households.ts.current("interest_paid_on_deposits"),
        minlength=n_banks,
    )
    bank_side = banks.compute_interest_received_on_deposits(central_bank_policy_rate=POLICY_RATE)
    return agent_side, bank_side


def old_netted_bank_interest(banks: Banks) -> np.ndarray:
    """The bank's interest on deposits as booked before this fix: on the net balance per bank and sector.

    The bank books deposits and overdrafts gross; their difference is the net balance the old formula used.
    """
    current = banks.ts.current
    net_firms = current("deposits_from_firms") - current("overdrafts_to_firms")
    net_households = current("deposits_from_households") - current("overdrafts_to_households")
    return (
        current("overdraft_rate_on_firm_deposits") * np.maximum(0, -net_firms)
        + current("overdraft_rate_on_household_deposits") * np.maximum(0, -net_households)
    ) - (
        current("interest_rate_on_firm_deposits") * np.maximum(0, net_firms)
        + current("interest_rate_on_household_deposits") * np.maximum(0, net_households)
    )


def test__bank_books_agents_net_interest_with_mixed_signs():
    # T1: one bank, firms +100 and -40, households +100 and -40, r_d = 1%, r_o = 5%.
    country = make_country([100.0, -40.0], [0, 0], [100.0, -40.0], [0, 0], [0.01], [0.05])
    agent_side, bank_side = settle_and_book(country)
    assert agent_side.sum() == 2.0
    assert bank_side.sum() == agent_side.sum()
    assert old_netted_bank_interest(country.banks).sum() == -1.2


def test__bank_books_agents_net_interest_when_sector_is_net_overdrawn():
    # T2: firms +30 and -100 at one bank; households hold nothing.
    country = make_country([30.0, -100.0], [0, 0], [0.0], [0], [0.01], [0.05])
    agent_side, bank_side = settle_and_book(country)
    assert agent_side.sum() == 4.7
    assert bank_side.sum() == agent_side.sum()
    assert old_netted_bank_interest(country.banks).sum() == 3.5


def test__booking_is_unchanged_when_no_balance_is_negative():
    # T3: with no overdraft the per-agent booking equals the old netted booking.
    # Old: rate * sum(balances); new: sum(rate * balance). Summation order differs, hence 1e-12 relative.
    rng = np.random.default_rng(0)
    firm_balances = rng.uniform(0.0, 1e6, size=50)
    household_balances = rng.uniform(0.0, 1e5, size=200)
    firm_bank = rng.integers(0, 3, size=50)
    household_bank = rng.integers(0, 3, size=200)
    country = make_country(
        firm_balances, firm_bank, household_balances, household_bank, [0.01, 0.015, 0.02], [0.05, 0.06, 0.07]
    )
    agent_side, bank_side = settle_and_book(country)
    np.testing.assert_allclose(bank_side, old_netted_bank_interest(country.banks), rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(bank_side, agent_side, rtol=1e-12, atol=0.0)


def test__interest_is_attributed_to_each_agents_own_bank():
    # T4: bank 0 (r_d 1%, r_o 5%), bank 1 (r_d 2%, r_o 8%).
    # Bank 0: pays 1.0 to the firm (+100), receives 2.0 from the household (-40): net +1.0.
    # Bank 1: receives 3.2 from the firm (-40), pays 2.0 to the household (+100): net +1.2.
    country = make_country([100.0, -40.0], [0, 1], [-40.0, 100.0], [0, 1], [0.01, 0.02], [0.05, 0.08])
    agent_side, bank_side = settle_and_book(country)
    np.testing.assert_allclose(bank_side, [1.0, 1.2], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(bank_side, agent_side, rtol=1e-12, atol=0.0)
    banks = country.banks
    np.testing.assert_allclose(banks.ts.current("firm_deposit_interest_paid"), [1.0, 0.0], rtol=1e-12)
    np.testing.assert_allclose(banks.ts.current("firm_overdraft_interest_received"), [0.0, 3.2], rtol=1e-12)
    np.testing.assert_allclose(banks.ts.current("household_deposit_interest_paid"), [0.0, 2.0], rtol=1e-12)
    np.testing.assert_allclose(banks.ts.current("household_overdraft_interest_received"), [2.0, 0.0], rtol=1e-12)


def test__bank_books_interest_on_balances_changed_after_its_snapshot():
    # A prehook (e.g. a capex subsidy) credits agents after the bank's end-of-period snapshot.
    country = make_country([100.0], [0], [100.0], [0], [0.01], [0.05])
    country.firms.ts.dicts["deposits"][-1] = np.array([300.0])
    country.households.ts.dicts["wealth_deposits"][-1] = np.array([250.0])
    agent_side, bank_side = settle_and_book(country)
    assert agent_side.sum() == -5.5
    assert bank_side.sum() == agent_side.sum()


def test__interest_components_match_interest_paid_on_deposits():
    country = make_country(
        [100.0, -40.0, 0.0], [0, 1, 0], [-5.0, 7.0, 0.0, -1e-9], [1, 0, 0, 1], [0.01, 0.02], [0.05, 0.08]
    )
    rates = country.banks.ts.current
    for agents, kind in ((country.firms, "firm"), (country.households, "household")):
        kwargs = {
            f"bank_interest_rate_on_{kind}_deposits": rates(f"interest_rate_on_{kind}_deposits"),
            f"bank_overdraft_rate_on_{kind}_deposits": rates(f"overdraft_rate_on_{kind}_deposits"),
        }
        deposit_interest, overdraft_interest = agents.compute_deposit_interest_components(**kwargs)
        assert np.all(deposit_interest >= 0.0) and np.all(overdraft_interest >= 0.0)
        np.testing.assert_array_equal(
            overdraft_interest - deposit_interest, agents.compute_interest_paid_on_deposits(**kwargs)
        )
