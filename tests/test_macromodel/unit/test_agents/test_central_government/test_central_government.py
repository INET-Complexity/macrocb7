import numpy as np
import pandas as pd
import pytest

from macromodel.agents.individuals.individual_properties import ActivityStatus


class TestCentralGovernment:
    def test__create(self, test_central_government):
        assert test_central_government.country_name == "FRA"

    def test__central_government_states(self, test_central_government):
        assert test_central_government is not None
        for state in [
            "Value-added Tax",
            "Export Tax",
            "Employer Social Insurance Tax",
            "Employee Social Insurance Tax",
            "Profit Tax",
            "Income Tax",
            "Taxes Less Subsidies Rates",
        ]:
            assert state in test_central_government.states.keys()

    def test__central_government_ts(self, test_central_government):
        for ts_key in [
            "unemployment_benefits_by_individual",
            "total_other_benefits",
            "total_gilts_coupons_paid",
            "total_gilts_redemptions",
            "debt_interest_payments",
            "total_social_transfers",
            "deficit_risk_premium_pct",
        ]:
            assert ts_key in test_central_government.ts.get_keys()

    @pytest.fixture
    def sample_gilts_in_issue(self):
        return pd.DataFrame(
            {
                "name": ["Gilt A", "Gilt B", "Gilt C"],
                "coupon_q1q3": [1, 0, 1],
                "coupon_q2q4": [0, 1, 0],
                "coupon_due": [10.0, 20.0, 30.0],
                "amount_in_issue": [100.0, 200.0, 300.0],
                "maturity_year": [2019, 2019, 2020],
                "maturity_quarter": [1, 1, 2],
            }
        )

    def test__make_coupon_payments(self, test_central_government, sample_gilts_in_issue):
        test_central_government.gilts_in_issue = sample_gilts_in_issue.copy()

        q1_total = test_central_government.make_coupon_payments(quarter=1)
        assert q1_total == pytest.approx(40.0)
        assert test_central_government.ts.current("total_gilts_coupons_paid")[0] == pytest.approx(40.0)

        q2_total = test_central_government.make_coupon_payments(quarter=2)
        assert q2_total == pytest.approx(20.0)
        assert test_central_government.ts.current("total_gilts_coupons_paid")[0] == pytest.approx(20.0)

    def test__make_redemptions(self, test_central_government, sample_gilts_in_issue):
        test_central_government.gilts_in_issue = sample_gilts_in_issue.copy()

        total = test_central_government.make_redemptions(year=2019, quarter=1)
        assert total == pytest.approx(300.0)
        assert len(test_central_government.gilts_in_issue) == 1
        assert test_central_government.gilts_in_issue.iloc[0]["name"] == "Gilt C"
        assert test_central_government.ts.current("total_gilts_redemptions")[0] == pytest.approx(300.0)

    def test__compute_deficit_includes_gilt_cash_flows(self, test_central_government, sample_gilts_in_issue):
        test_central_government.gilts_in_issue = sample_gilts_in_issue.copy()
        deficit_kwargs = {
            "current_ind_activity": np.array([]),
            "current_household_social_transfers": np.array([]),
            "current_government_nominal_amount_spent": np.array([]),
            "government_interest_rates": 0.01,
        }

        deficit_before = test_central_government.compute_deficit(**deficit_kwargs)[0]
        test_central_government.make_coupon_payments(quarter=1)
        test_central_government.make_redemptions(year=2019, quarter=1)
        deficit_after = test_central_government.compute_deficit(**deficit_kwargs)[0]

        assert deficit_after - deficit_before == pytest.approx(340.0)

    def test__debt_interest_payments_are_coupons_when_gilts_are_tracked(
        self, test_central_government, sample_gilts_in_issue
    ):
        test_central_government.gilts_in_issue = sample_gilts_in_issue.copy()
        test_central_government.make_coupon_payments(quarter=1)
        test_central_government.make_redemptions(year=2019, quarter=1)

        test_central_government.compute_deficit(
            current_ind_activity=np.array([]),
            current_household_social_transfers=np.array([]),
            current_government_nominal_amount_spent=np.array([]),
            government_interest_rates=0.05,
        )

        assert test_central_government.ts.current("debt_interest_payments")[0] == pytest.approx(40.0)

    def test__debt_interest_payments_are_policy_rate_on_debt_without_gilts(self, test_central_government):
        test_central_government.gilts_in_issue = None
        test_central_government.ts.dicts["debt"] = [np.array([1000.0])]

        test_central_government.compute_deficit(
            current_ind_activity=np.array([]),
            current_household_social_transfers=np.array([]),
            current_government_nominal_amount_spent=np.array([]),
            government_interest_rates=0.02,
        )

        assert test_central_government.ts.current("debt_interest_payments")[0] == pytest.approx(20.0)

    def test__social_transfers_are_benefits_paid(self, test_central_government):
        test_central_government.gilts_in_issue = None
        test_central_government.ts.dicts["debt"] = [np.array([1000.0])]
        test_central_government.ts.dicts["unemployment_benefits_by_individual"] = [np.array([10.0])]

        test_central_government.compute_deficit(
            current_ind_activity=np.array([ActivityStatus.EMPLOYED, ActivityStatus.UNEMPLOYED]),
            current_household_social_transfers=np.array([5.0, 7.0]),
            current_government_nominal_amount_spent=np.array([]),
            government_interest_rates=0.02,
        )

        assert test_central_government.ts.current("total_social_transfers")[0] == pytest.approx(22.0)

    def test__opening_flows_can_be_aggregated(self, test_central_government):
        transfers = test_central_government.ts.get_aggregate("total_social_transfers")
        interest = test_central_government.ts.get_aggregate("debt_interest_payments")

        assert transfers.shape == (1,)
        assert np.isfinite(transfers[0])
        assert interest.shape == (1,)
        assert np.isfinite(interest[0])

    def test__target_maturity_mix_returns_empty_without_gilts(self, test_central_government):
        assert test_central_government.target_maturity_mix(deficit=100.0, year=2019, quarter=1) == {}

    def test__target_maturity_mix_returns_empty_for_non_positive_cash(self, test_central_government):
        test_central_government.target_maturity_weights = {5: 1.0}
        test_central_government.gilts_in_issue = pd.DataFrame(
            {
                "amount_in_issue": [100.0],
                "maturity_year": [2020],
                "maturity_quarter": [2],
            }
        )
        assert test_central_government.target_maturity_mix(deficit=0.0, year=2019, quarter=1) == {}

    def test__target_maturity_mix_issuance_fills_underweight_bucket(self, test_central_government):
        test_central_government.target_maturity_weights = {0: 0.5, 5: 0.5}
        test_central_government.gilts_in_issue = pd.DataFrame(
            {
                "amount_in_issue": [300.0],
                "maturity_year": [2020],
                "maturity_quarter": [2],
            }
        )

        issuance = test_central_government.target_maturity_mix(
            deficit=100.0,
            year=2019,
            quarter=1,
        )

        assert issuance == {0: pytest.approx(100.0)}
        assert sum(issuance.values()) == pytest.approx(100.0)

    def test__target_maturity_mix_falls_back_to_target_weights(self, test_central_government):
        test_central_government.target_maturity_weights = {5: 1.0}
        test_central_government.gilts_in_issue = pd.DataFrame(
            {
                "amount_in_issue": [300.0],
                "maturity_year": [2020],
                "maturity_quarter": [2],
            }
        )

        issuance = test_central_government.target_maturity_mix(
            deficit=100.0,
            year=2019,
            quarter=1,
        )

        assert issuance == {5: pytest.approx(100.0)}

    def test__forecast_gilt_prices(self, test_central_government):
        test_central_government.gilts_in_issue = pd.DataFrame(
            {
                "interest_rate": [1.0, 2.0],
                "amount_in_issue": [100.0, 100.0],
                "maturity_year": [2024, 2029],
                "maturity_quarter": [1, 1],
            }
        )

        prices = test_central_government.forecast_gilt_prices(
            maturities={20: 50.0, 40: 50.0},
            policy_rate=0.01,
            year=2019,
            quarter=1,
        )

        assert set(prices) == {20, 40}
        assert all(price > 0 for price in prices.values())

    def test__forecast_gilt_prices_returns_empty_without_gilts(self, test_central_government):
        assert (
            test_central_government.forecast_gilt_prices(
                maturities={8: 10.0},
                policy_rate=0.02,
                year=2019,
                quarter=1,
            )
            == {}
        )

    def test__issue_gilts(self, test_central_government):
        test_central_government.gilts_in_issue = pd.DataFrame(
            {
                "name": ["Existing Gilt 2029"],
                "interest_rate": [2.0],
                "coupon_q1q3": [1],
                "coupon_q2q4": [0],
                "maturity_year": [2029],
                "maturity_quarter": [1],
                "quarters_til_maturity": [40],
                "amount_in_issue": [100.0],
                "coupon_due": [1.0],
            }
        )
        test_central_government.ts.dicts["debt"] = [np.array([1000.0])]

        realised_prices = test_central_government.issue_gilts(
            issuance_mix={20: 50.0},
            policy_rate=0.01,
            year=2019,
            quarter=1,
            deficit=10.0,
        )

        assert len(test_central_government.gilts_in_issue) == 2
        assert 20 in realised_prices
        scale = test_central_government.functions["gilt_pricing"].deficit_risk_premium_scale
        assert test_central_government.ts.current("deficit_risk_premium_pct")[0] == pytest.approx(scale * 10.0 / 1000.0)
        new_gilt = test_central_government.gilts_in_issue.iloc[-1]
        assert new_gilt["interest_rate"] % 0.25 == pytest.approx(0.0)
        assert new_gilt["amount_in_issue"] * realised_prices[20] / 100 == pytest.approx(50.0)

    @pytest.fixture
    def sample_index_linked_gilts(self):
        return pd.DataFrame(
            {
                "name": ["ILG 2019", "ILG 2020"],
                "gilt_type": ["index-linked", "index-linked"],
                "coupon_q1q3": [0, 1],
                "coupon_q2q4": [1, 0],
                "coupon_due": [10.0, 20.0],
                "amount_in_issue": [100.0, 200.0],
                "index_ratio": [1.1, 1.2],
                "uplifted_amount": [110.0, 240.0],
                "maturity_year": [2019, 2020],
                "maturity_quarter": [1, 1],
            }
        )

    def test__revalue_ilg(self, test_central_government, sample_index_linked_gilts):
        test_central_government.gilts_in_issue = sample_index_linked_gilts.copy()
        test_central_government.revalue_ilg(rpi_inflation=0.02)

        revalued = test_central_government.gilts_in_issue
        assert revalued.loc[0, "index_ratio"] == pytest.approx(1.1 * 1.02)
        assert revalued.loc[0, "uplifted_amount"] == pytest.approx(110.0 * 1.02)
        assert revalued.loc[1, "index_ratio"] == pytest.approx(1.2 * 1.02)
        assert revalued.loc[1, "uplifted_amount"] == pytest.approx(240.0 * 1.02)

    def test__make_coupon_payments_scales_index_linked_by_index_ratio(
        self, test_central_government, sample_index_linked_gilts
    ):
        test_central_government.gilts_in_issue = sample_index_linked_gilts.copy()
        total = test_central_government.make_coupon_payments(quarter=2)
        assert total == pytest.approx(10.0 * 1.1)

    def test__make_redemptions_uses_uplifted_amount_for_index_linked(
        self, test_central_government, sample_index_linked_gilts
    ):
        test_central_government.gilts_in_issue = sample_index_linked_gilts.copy()
        total = test_central_government.make_redemptions(year=2019, quarter=1)
        assert total == pytest.approx(110.0)
        assert len(test_central_government.gilts_in_issue) == 1

    def test__compute_debt_from_gilts_total(self, test_central_government):
        test_central_government.gilts_in_issue = pd.DataFrame(
            {
                "gilt_type": ["conventional", "index-linked"],
                "amount_in_issue": [100.0, 200.0],
                "uplifted_amount": [np.nan, 240.0],
            }
        )
        test_central_government.ts.deficit.append([50.0])

        debt = test_central_government.compute_debt()

        assert debt[0] == pytest.approx(340.0)
        assert debt[0] != pytest.approx(test_central_government.ts.current("debt")[0] + 50.0)

    def test__distribute_unemployment_benefits_to_individuals(self, test_central_government):
        benefits = test_central_government.ts.current("unemployment_benefits_by_individual")
        assert np.allclose(
            test_central_government.distribute_unemployment_benefits_to_individuals(
                current_individual_activity_status=np.array([ActivityStatus.EMPLOYED, ActivityStatus.UNEMPLOYED]),
            ),
            np.array([0.0, benefits[0]]),
        )

    # def test__compute_taxes_revenue_deficit_debt(self, test_central_government):
    #     test_central_government.compute_taxes(
    #         current_ind_employee_income=np.array([50.0, 100.0]),
    #         current_total_rent_paid=np.array([10.0, 30.0]),
    #         current_income_financial_assets=np.array([5.0, 5.0]),
    #         current_ind_activity=np.array([ActivityStatus.EMPLOYED, ActivityStatus.UNEMPLOYED]),
    #         current_ind_realised_cons=np.array([50.0, 100.0]),
    #         current_bank_profits=np.array([10.0]),
    #         current_firm_production=np.array([200.0]),
    #         current_firm_price=np.array([1.0]),
    #         current_firm_profits=np.array([20.0]),
    #         current_firm_industries=np.array([0]),
    #         current_household_new_real_wealth=np.array([15.0]),
    #         taxes_less_subsidies_rates=np.array([0.2]),
    #         current_total_exports=100.0,
    #     )
    #     test_central_government.ts["debt"] = np.array([50.0])
    #     test_central_government.ts["revenue"] = np.array([40.0])
    #     # assert test_central_government.compute_revenue(household_rent_paid_to_government=100.0) == pytest.approx(
    #     #     226.37, abs=1e-1
    #     # )
