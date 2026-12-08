import pandas as pd
import pytest

from macromodel.agents.central_government.func.gilt_pricing import (
    PolicyRatePlusRiskPremium,
    deficit_risk_premium_pct,
    forecast_prices_by_maturity,
    gilt_clean_price,
    issue_gilts_to_stock,
    nearest_quarter_coupon_pct,
    realised_prices_by_maturity,
)

PREMIA = {"default_term_premium_per_year": 0.001, "deficit_risk_premium_scale": 7.0}


class TestGiltPricing:
    def test_gilt_clean_price_is_par_when_coupon_equals_yield(self):
        price = gilt_clean_price(coupon_pct=2.0, yield_pct=2.0, quarters_til_maturity=40)
        assert price == pytest.approx(100.0)

    def test_gilt_clean_price_is_below_par_when_coupon_is_below_yield(self):
        price = gilt_clean_price(coupon_pct=1.5, yield_pct=2.0, quarters_til_maturity=40)
        assert price < 100.0

    def test_nearest_quarter_coupon_rounds_to_quarter_point(self):
        assert nearest_quarter_coupon_pct(1.73) == pytest.approx(1.75)
        assert nearest_quarter_coupon_pct(1.62) == pytest.approx(1.5)

    def test_deficit_risk_premium_scales_with_deficit_to_debt(self):
        assert deficit_risk_premium_pct(deficit=10.0, debt=1000.0, scale=7.0) == pytest.approx(0.07)
        assert deficit_risk_premium_pct(deficit=20.0, debt=1000.0, scale=7.0) == pytest.approx(0.14)
        assert deficit_risk_premium_pct(deficit=-5.0, debt=1000.0, scale=7.0) == pytest.approx(-0.035)

    def test_forecast_prices_by_maturity(self):
        gilts = pd.DataFrame(
            {
                "interest_rate": [1.0, 2.0],
                "amount_in_issue": [100.0, 100.0],
                "maturity_year": [2024, 2029],
                "maturity_quarter": [1, 1],
            }
        )

        prices = forecast_prices_by_maturity(
            maturities={20: 50.0, 40: 50.0},
            gilts=gilts,
            policy_rate=0.01,
            year=2019,
            quarter=1,
            default_term_premium_per_year=PREMIA["default_term_premium_per_year"],
        )

        assert set(prices) == {20, 40}
        assert all(price > 0 for price in prices.values())
        assert prices[40] <= prices[20]

    def test_realised_prices_are_not_above_forecast_with_positive_deficit(self):
        gilts = pd.DataFrame(
            {
                "interest_rate": [1.0, 2.0],
                "amount_in_issue": [100.0, 100.0],
                "maturity_year": [2024, 2029],
                "maturity_quarter": [1, 1],
            }
        )
        maturities = {20: 50.0}

        forecast_prices = forecast_prices_by_maturity(
            maturities=maturities,
            gilts=gilts,
            policy_rate=0.01,
            year=2019,
            quarter=1,
            default_term_premium_per_year=PREMIA["default_term_premium_per_year"],
        )
        realised_prices = realised_prices_by_maturity(
            maturities=maturities,
            gilts=gilts,
            policy_rate=0.01,
            year=2019,
            quarter=1,
            deficit=20.0,
            debt=1000.0,
            **PREMIA,
        )

        assert realised_prices[20] <= forecast_prices[20]

    def test_issue_gilts_to_stock_adds_rows_and_raises_cash(self):
        gilts = pd.DataFrame(
            {
                "name": ["Existing Gilt 2024"],
                "interest_rate": [2.0],
                "coupon_q1q3": [1],
                "coupon_q2q4": [0],
                "maturity_year": [2024],
                "maturity_quarter": [1],
                "quarters_til_maturity": [20],
                "amount_in_issue": [100.0],
                "coupon_due": [1.0],
            }
        )

        updated_gilts, realised_prices = issue_gilts_to_stock(
            gilts=gilts,
            issuance_mix={20: 50.0},
            policy_rate=0.01,
            year=2019,
            quarter=1,
            deficit=10.0,
            debt=1000.0,
            **PREMIA,
        )

        assert len(updated_gilts) == 2
        new_gilt = updated_gilts.iloc[-1]
        assert new_gilt["interest_rate"] % 0.25 == pytest.approx(0.0)
        cash_raised = new_gilt["amount_in_issue"] * realised_prices[20] / 100
        assert cash_raised == pytest.approx(50.0)

    def test_policy_rate_plus_risk_premium_issues_at_policy_rate_coupon(self):
        model = PolicyRatePlusRiskPremium(deficit_risk_premium_scale=7.0)
        gilts = pd.DataFrame({"name": ["Existing Gilt 2024"], "amount_in_issue": [100.0]})

        assert model.forecast_prices_by_maturity({4: 1.0, 200: 1.0}, gilts, 0.02, 2019, 1) == pytest.approx(
            {4: 100.0, 200: 100.0}
        )
        updated_gilts, realised_prices = model.issue_gilts_to_stock(
            gilts, {200: 50.0}, policy_rate=0.02, year=2019, quarter=1, deficit=20.0, debt=1000.0
        )
        new_gilt = updated_gilts.iloc[-1]
        assert new_gilt["interest_rate"] == pytest.approx(2.0)
        assert realised_prices[200] == pytest.approx(gilt_clean_price(2.0, 2.14, 200))
        assert new_gilt["amount_in_issue"] * realised_prices[200] / 100 == pytest.approx(50.0)
