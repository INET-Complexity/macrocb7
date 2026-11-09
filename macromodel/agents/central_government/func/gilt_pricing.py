"""Gilt auction price forecasting and issuance for UK central government debt management."""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


def estimate_term_premium_per_year(
    gilts: pd.DataFrame, policy_rate: float, default_term_premium_per_year: float
) -> float:
    """Estimate the average annual term premium over the policy rate from the gilt stock.

    Falls back to ``default_term_premium_per_year`` when no gilt has a positive maturity.
    """
    years = gilts["quarters_til_maturity"] / 4
    positive_maturity = years > 0
    if not positive_maturity.any():
        return default_term_premium_per_year

    spread_per_year = (gilts.loc[positive_maturity, "interest_rate"] / 100 - policy_rate) / years[positive_maturity]
    return float(
        np.average(
            spread_per_year,
            weights=gilts.loc[positive_maturity, "amount_in_issue"],
        )
    )


def forecast_gilt_yield_pct(
    policy_rate: float,
    quarters_til_maturity: int,
    term_premium_per_year: float,
) -> float:
    """Return the forecast annual gilt yield in percent."""
    years = quarters_til_maturity / 4
    return (policy_rate + term_premium_per_year * years) * 100


def nearest_quarter_coupon_pct(rate_pct: float) -> float:
    """Round a gilt coupon to the nearest 0.25%."""
    return float(np.round(rate_pct * 4) / 4)


def deficit_risk_premium_pct(deficit: float, debt: float, scale: float) -> float:
    """Return the auction risk premium in percentage points from the fiscal position.

    Computed as ``scale * deficit / debt``. With a scale of 7, a quarterly deficit of 1%
    of debt adds 0.07pp to the realised yield and a 2% deficit-to-debt ratio adds 0.14pp.
    """
    reference_stock = max(debt, 1.0)
    return scale * (deficit / reference_stock)


def gilt_clean_price(coupon_pct: float, yield_pct: float, quarters_til_maturity: int) -> float:
    """Return the clean auction price per £100 nominal for a conventional gilt."""
    n_periods = max(int(quarters_til_maturity // 2), 1)
    coupon_per_period = coupon_pct / 100 / 2
    yield_per_period = yield_pct / 100 / 2

    if yield_per_period <= 0:
        return 100.0 + 100 * coupon_per_period * n_periods

    discount_factor = (1 + yield_per_period) ** (-n_periods)
    coupon_annuity = (coupon_per_period / yield_per_period) * (1 - discount_factor)
    return 100 * (coupon_annuity + discount_factor)


def gilt_price_at_maturity(
    quarters_til_maturity: int,
    policy_rate: float,
    term_premium_per_year: float,
    risk_premium_pct: float = 0.0,
) -> tuple[float, float, float]:
    """Return coupon, realised yield, and clean price for one maturity bucket."""
    forecast_yield_pct = forecast_gilt_yield_pct(policy_rate, quarters_til_maturity, term_premium_per_year)
    coupon_pct = nearest_quarter_coupon_pct(forecast_yield_pct)
    realised_yield_pct = forecast_yield_pct + risk_premium_pct
    price = gilt_clean_price(coupon_pct, realised_yield_pct, quarters_til_maturity)
    return coupon_pct, realised_yield_pct, price


def _gilts_with_current_maturity(gilts: pd.DataFrame, year: int, quarter: int) -> pd.DataFrame:
    gilts_with_maturity = gilts.copy()
    gilts_with_maturity["quarters_til_maturity"] = (gilts_with_maturity["maturity_year"] - year) * 4 + (
        gilts_with_maturity["maturity_quarter"] - quarter
    )
    return gilts_with_maturity


def forecast_prices_by_maturity(
    maturities: dict[int, float],
    gilts: pd.DataFrame,
    policy_rate: float,
    year: int,
    quarter: int,
    default_term_premium_per_year: float,
) -> dict[int, float]:
    """Forecast clean auction prices for issuance at each requested maturity bucket."""
    if not maturities:
        return {}

    gilts_with_maturity = _gilts_with_current_maturity(gilts, year, quarter)
    term_premium_per_year = estimate_term_premium_per_year(
        gilts_with_maturity, policy_rate, default_term_premium_per_year
    )

    prices = {}
    for quarters_til_maturity in maturities:
        _, _, price = gilt_price_at_maturity(
            quarters_til_maturity,
            policy_rate,
            term_premium_per_year,
        )
        prices[quarters_til_maturity] = price

    return prices


def realised_prices_by_maturity(
    maturities: dict[int, float],
    gilts: pd.DataFrame,
    policy_rate: float,
    year: int,
    quarter: int,
    deficit: float,
    debt: float,
    default_term_premium_per_year: float,
    deficit_risk_premium_scale: float,
) -> dict[int, float]:
    """Return realised clean auction prices including a deficit-based risk premium."""
    if not maturities:
        return {}

    gilts_with_maturity = _gilts_with_current_maturity(gilts, year, quarter)
    term_premium_per_year = estimate_term_premium_per_year(
        gilts_with_maturity, policy_rate, default_term_premium_per_year
    )
    risk_premium_pct = deficit_risk_premium_pct(deficit, debt, deficit_risk_premium_scale)

    prices = {}
    for quarters_til_maturity in maturities:
        _, _, price = gilt_price_at_maturity(
            quarters_til_maturity,
            policy_rate,
            term_premium_per_year,
            risk_premium_pct=risk_premium_pct,
        )
        prices[quarters_til_maturity] = price

    return prices


def maturity_from_quarters(year: int, quarter: int, quarters_til_maturity: int) -> tuple[int, int]:
    """Convert a remaining-maturity bucket to a calendar maturity year and quarter."""
    maturity_index = year * 4 + (quarter - 1) + quarters_til_maturity
    return maturity_index // 4, maturity_index % 4 + 1


def _coupon_flags_for_maturity_quarter(maturity_quarter: int) -> tuple[int, int]:
    if maturity_quarter in (1, 3):
        return 1, 0
    return 0, 1


def build_new_gilt_row(
    coupon_pct: float,
    amount_in_issue: float,
    maturity_year: int,
    maturity_quarter: int,
    quarters_til_maturity: int,
) -> dict[str, float | int | str]:
    """Build one processed gilt row for ``gilts_in_issue``."""
    coupon_q1q3, coupon_q2q4 = _coupon_flags_for_maturity_quarter(maturity_quarter)
    return {
        "name": f"{coupon_pct:g}% Treasury Gilt {maturity_year}",
        "interest_rate": coupon_pct,
        "coupon_q1q3": coupon_q1q3,
        "coupon_q2q4": coupon_q2q4,
        "maturity_year": maturity_year,
        "maturity_quarter": maturity_quarter,
        "quarters_til_maturity": quarters_til_maturity,
        "amount_in_issue": amount_in_issue,
        "coupon_due": 0.5 * (coupon_pct / 100) * amount_in_issue,
    }


def issue_gilts_to_stock(
    gilts: pd.DataFrame,
    issuance_mix: dict[int, float],
    policy_rate: float,
    year: int,
    quarter: int,
    deficit: float,
    debt: float,
    default_term_premium_per_year: float,
    deficit_risk_premium_scale: float,
) -> tuple[pd.DataFrame, dict[int, float]]:
    """Issue new gilts and return the updated stock plus realised prices by maturity."""
    if not issuance_mix:
        return gilts, {}

    gilts_with_maturity = _gilts_with_current_maturity(gilts, year, quarter)
    term_premium_per_year = estimate_term_premium_per_year(
        gilts_with_maturity, policy_rate, default_term_premium_per_year
    )
    risk_premium_pct = deficit_risk_premium_pct(deficit, debt, deficit_risk_premium_scale)
    return issue_gilts_at_premia(
        gilts, issuance_mix, policy_rate, year, quarter, term_premium_per_year, risk_premium_pct
    )


def issue_gilts_at_premia(
    gilts: pd.DataFrame,
    issuance_mix: dict[int, float],
    policy_rate: float,
    year: int,
    quarter: int,
    term_premium_per_year: float,
    risk_premium_pct: float,
) -> tuple[pd.DataFrame, dict[int, float]]:
    """Issue new gilts at given term and risk premia; return the updated stock and realised prices."""
    new_rows = []
    realised_prices = {}
    for quarters_til_maturity, cash_target in issuance_mix.items():
        if cash_target <= 0:
            continue

        coupon_pct, _, price = gilt_price_at_maturity(
            quarters_til_maturity,
            policy_rate,
            term_premium_per_year,
            risk_premium_pct=risk_premium_pct,
        )
        realised_prices[quarters_til_maturity] = price
        nominal_issued = cash_target / (price / 100)
        maturity_year, maturity_quarter = maturity_from_quarters(year, quarter, quarters_til_maturity)
        new_rows.append(
            build_new_gilt_row(
                coupon_pct=coupon_pct,
                amount_in_issue=nominal_issued,
                maturity_year=maturity_year,
                maturity_quarter=maturity_quarter,
                quarters_til_maturity=quarters_til_maturity,
            )
        )

    if not new_rows:
        return gilts, {}

    updated_gilts = pd.concat([gilts, pd.DataFrame(new_rows)], ignore_index=True)
    return updated_gilts, realised_prices


class GiltPricingModel(ABC):
    """Abstract base class for UK gilt auction price forecasting and issuance."""

    @abstractmethod
    def forecast_prices_by_maturity(
        self,
        maturities: dict[int, float],
        gilts: pd.DataFrame,
        policy_rate: float,
        year: int,
        quarter: int,
    ) -> dict[int, float]:
        """Forecast clean auction prices for issuance at each requested maturity bucket."""
        pass

    @abstractmethod
    def issue_gilts_to_stock(
        self,
        gilts: pd.DataFrame,
        issuance_mix: dict[int, float],
        policy_rate: float,
        year: int,
        quarter: int,
        deficit: float,
        debt: float,
    ) -> tuple[pd.DataFrame, dict[int, float]]:
        """Issue new gilts and return the updated stock plus realised prices by maturity."""
        pass

    @abstractmethod
    def deficit_risk_premium_pct(self, deficit: float, debt: float) -> float:
        """Return the auction risk premium in percentage points from the fiscal position."""
        pass


class ScalarPremia(GiltPricingModel):
    """Gilt pricing from a single stock-implied term premium per year of maturity.

    Forecast yields are ``policy_rate + term_premium_per_year * years``. Realised
    auction yields add a deficit-based risk premium on top.

    Args:
        default_term_premium_per_year: Term premium used when no gilt in issue has a
            positive maturity.
        deficit_risk_premium_scale: Percentage points of risk premium per unit of the
            quarterly deficit-to-debt ratio.
    """

    def __init__(self, default_term_premium_per_year: float, deficit_risk_premium_scale: float) -> None:
        self.default_term_premium_per_year = default_term_premium_per_year
        self.deficit_risk_premium_scale = deficit_risk_premium_scale

    def deficit_risk_premium_pct(self, deficit: float, debt: float) -> float:
        return deficit_risk_premium_pct(deficit, debt, self.deficit_risk_premium_scale)

    def forecast_prices_by_maturity(
        self,
        maturities: dict[int, float],
        gilts: pd.DataFrame,
        policy_rate: float,
        year: int,
        quarter: int,
    ) -> dict[int, float]:
        return forecast_prices_by_maturity(
            maturities=maturities,
            gilts=gilts,
            policy_rate=policy_rate,
            year=year,
            quarter=quarter,
            default_term_premium_per_year=self.default_term_premium_per_year,
        )

    def issue_gilts_to_stock(
        self,
        gilts: pd.DataFrame,
        issuance_mix: dict[int, float],
        policy_rate: float,
        year: int,
        quarter: int,
        deficit: float,
        debt: float,
    ) -> tuple[pd.DataFrame, dict[int, float]]:
        return issue_gilts_to_stock(
            gilts=gilts,
            issuance_mix=issuance_mix,
            policy_rate=policy_rate,
            year=year,
            quarter=quarter,
            deficit=deficit,
            debt=debt,
            default_term_premium_per_year=self.default_term_premium_per_year,
            deficit_risk_premium_scale=self.deficit_risk_premium_scale,
        )


class PolicyRatePlusRiskPremium(GiltPricingModel):
    """Gilt pricing with a flat yield curve at the policy rate.

    New gilts carry a coupon at the policy rate (rounded to the nearest 0.25%) at every
    maturity, and realised auction yields add the deficit-based risk premium on top.

    Args:
        deficit_risk_premium_scale: Percentage points of risk premium per unit of the
            quarterly deficit-to-debt ratio.
    """

    def __init__(self, deficit_risk_premium_scale: float) -> None:
        self.deficit_risk_premium_scale = deficit_risk_premium_scale

    def deficit_risk_premium_pct(self, deficit: float, debt: float) -> float:
        return deficit_risk_premium_pct(deficit, debt, self.deficit_risk_premium_scale)

    def forecast_prices_by_maturity(
        self,
        maturities: dict[int, float],
        gilts: pd.DataFrame,
        policy_rate: float,
        year: int,
        quarter: int,
    ) -> dict[int, float]:
        return {maturity: gilt_price_at_maturity(maturity, policy_rate, 0.0)[2] for maturity in maturities}

    def issue_gilts_to_stock(
        self,
        gilts: pd.DataFrame,
        issuance_mix: dict[int, float],
        policy_rate: float,
        year: int,
        quarter: int,
        deficit: float,
        debt: float,
    ) -> tuple[pd.DataFrame, dict[int, float]]:
        risk_premium_pct = self.deficit_risk_premium_pct(deficit, debt)
        return issue_gilts_at_premia(gilts, issuance_mix, policy_rate, year, quarter, 0.0, risk_premium_pct)
