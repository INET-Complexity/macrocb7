"""Central Government agent implementation for macroeconomic modeling.

This module implements the central government agent, which manages:
- Tax collection and administration
- Social benefits distribution
- Fiscal policy implementation
- Government debt management

The central government plays a crucial role in:
- Revenue generation through various tax instruments
- Social welfare through benefits and transfers
- Economic stabilization through fiscal policy
- Public finance management
"""

from typing import Any, Optional

import h5py
import numpy as np
import pandas as pd

from macro_data import SyntheticCentralGovernment
from macro_data.processing import TaxData
from macro_data.processing.synthetic_central_government.default_synthetic_central_government import (
    compute_maturity_weights,
    total_gilts_in_issue,
)
from macromodel.agents.agent import Agent
from macromodel.agents.central_government.central_government_ts import (
    create_central_government_timeseries,
)
from macromodel.agents.individuals.individual_properties import ActivityStatus
from macromodel.configurations import CentralGovernmentConfiguration
from macromodel.timeseries import TimeSeries
from macromodel.util.function_mapping import functions_from_model, update_functions

INDEX_LINKED_GILT_TYPE = "index-linked"


def _index_linked_mask(gilts: pd.DataFrame) -> pd.Series:
    return gilts["gilt_type"] == INDEX_LINKED_GILT_TYPE


def _coupon_payments_due(gilts: pd.DataFrame, paying: pd.Series) -> float:
    payments = gilts.loc[paying, "coupon_due"].astype(float).copy()
    if "gilt_type" in gilts.columns and "index_ratio" in gilts.columns:
        index_linked = paying & _index_linked_mask(gilts)
        payments.loc[index_linked] *= gilts.loc[index_linked, "index_ratio"].astype(float)
    return float(payments.sum())


def _redemption_amount_due(gilts: pd.DataFrame, maturing: pd.Series) -> float:
    amounts = gilts.loc[maturing, "amount_in_issue"].astype(float).copy()
    if "gilt_type" in gilts.columns and "uplifted_amount" in gilts.columns:
        index_linked = maturing & _index_linked_mask(gilts)
        amounts.loc[index_linked] = gilts.loc[index_linked, "uplifted_amount"].astype(float)
    return float(amounts.sum())


class CentralGovernment(Agent):
    """Central Government agent responsible for fiscal policy and social benefits.

    This class implements government fiscal operations including:
    - Tax collection (VAT, income, corporate, etc.)
    - Social benefit distribution (unemployment, other transfers)
    - Public finance management (revenue, deficit, debt)

    The agent manages multiple tax instruments:
    - Value-added Tax (VAT)
    - Income Tax
    - Corporate Tax
    - Social Insurance Contributions
    - Export and Capital Formation Taxes

    Attributes:
        functions (dict[str, Any]): Mapping of function names to implementations
        states (dict[str, float | np.ndarray]): Current state variables including
            tax rates and benefit models
        ts (TimeSeries): Time series data for government variables
        gilts_in_issue (Optional[pd.DataFrame]): Processed UK gilts in issue (GBR only)
        target_maturity_weights (Optional[dict[int, float]]): Target gilt stock mix by quarters to maturity
    """

    def __init__(
        self,
        country_name: str,
        all_country_names: list[str],
        n_industries: int,
        functions: dict[str, Any],
        ts: TimeSeries,
        states: dict[str, float | np.ndarray | list[np.ndarray]],
        gilts_in_issue: Optional[pd.DataFrame] = None,
        target_maturity_weights: Optional[dict[int, float]] = None,
    ):
        """Initialize the Central Government agent.

        Args:
            country_name (str): Name of the country this government represents
            all_country_names (list[str]): List of all countries in the model
            n_industries (int): Number of industries in the economy
            functions (dict[str, Any]): Function implementations for government operations
            ts (TimeSeries): Time series data for tracking variables
            states (dict[str, float | np.ndarray]): State variables including tax rates
        """
        super().__init__(
            country_name,
            all_country_names,
            n_industries,
            0,
            0,
            ts,
            states,
        )
        self.functions = functions
        self.gilts_in_issue = gilts_in_issue.copy() if gilts_in_issue is not None else None
        self.initial_gilts_in_issue = self.gilts_in_issue.copy() if self.gilts_in_issue is not None else None
        self.target_maturity_weights = dict(target_maturity_weights) if target_maturity_weights is not None else None
        self.initial_target_maturity_weights = (
            dict(self.target_maturity_weights) if self.target_maturity_weights is not None else None
        )

    @classmethod
    def from_pickled_agent(
        cls,
        synthetic_central_government: SyntheticCentralGovernment,
        configuration: CentralGovernmentConfiguration,
        n_industries: int,
        country_name: str,
        all_country_names: list[str],
        tax_data: TaxData,
        number_of_unemployed_individuals: int,
        taxes_net_subsidies: np.ndarray,
    ):
        """Create a Central Government instance from pickled data.

        Initializes the government with:
        - Tax rates from historical data
        - Benefit models from synthetic data
        - Configuration parameters
        - Country-specific settings

        Args:
            synthetic_central_government (SyntheticCentralGovernment): Synthetic data
            configuration (CentralGovernmentConfiguration): Configuration parameters
            n_industries (int): Number of industries
            country_name (str): Country name
            all_country_names (list[str]): All country names
            tax_data (TaxData): Historical tax rate data
            number_of_unemployed_individuals (int): Count of unemployed
            taxes_net_subsidies (np.ndarray): Net tax rates by sector

        Returns:
            CentralGovernment: Initialized government agent
        """
        functions = functions_from_model(model=configuration.functions, loc="macromodel.agents.central_government")

        states = {
            "Value-added Tax": tax_data.value_added_tax,
            "Export Tax": tax_data.export_tax,
            "Employer Social Insurance Tax": tax_data.employer_social_insurance_tax,
            "Employee Social Insurance Tax": tax_data.employee_social_insurance_tax,
            "Profit Tax": tax_data.profit_tax,
            "Income Tax": tax_data.income_tax,
            "Capital Formation Tax": tax_data.capital_formation_tax,
            "Taxes Less Subsidies Rates": taxes_net_subsidies,
            "unemployment_benefits_model": synthetic_central_government.unemployment_benefits_model,
            "other_benefits_model": synthetic_central_government.other_benefits_model,
        }

        data = (synthetic_central_government.central_gov_data.astype(float)).rename_axis("Central Government ID")

        ts = create_central_government_timeseries(
            data=data,
            number_of_unemployed_individuals=number_of_unemployed_individuals,
        )

        gilts_in_issue = (
            synthetic_central_government.gilts_in_issue.copy()
            if synthetic_central_government.gilts_in_issue is not None
            else None
        )
        target_maturity_weights = (
            dict(synthetic_central_government.maturity_weights)
            if synthetic_central_government.maturity_weights is not None
            else None
        )
        if gilts_in_issue is not None and not gilts_in_issue.empty:
            ts.dicts["debt"] = [np.array([total_gilts_in_issue(gilts_in_issue)])]

        return cls(
            country_name,
            all_country_names,
            n_industries,
            functions,
            ts,
            states,
            gilts_in_issue=gilts_in_issue,
            target_maturity_weights=target_maturity_weights,
        )

    def reset(self, configuration: CentralGovernmentConfiguration):
        """Reset the government agent to initial state.

        Resets all state variables and updates function implementations
        based on the provided configuration.

        Args:
            configuration (CentralGovernmentConfiguration): New configuration
                parameters for the reset state
        """
        self.gen_reset()
        if self.initial_gilts_in_issue is not None:
            self.gilts_in_issue = self.initial_gilts_in_issue.copy()
        if self.initial_target_maturity_weights is not None:
            self.target_maturity_weights = dict(self.initial_target_maturity_weights)
        update_functions(
            model=configuration.functions, loc="macromodel.agents.central_government", functions=self.functions
        )

    def update_benefits(
        self,
        historic_ppi_inflation: list[np.ndarray],
        exogenous_ppi_inflation: np.ndarray,
        current_estimated_ppi_inflation: float,
        current_unemployment_rate: float,
        current_estimated_growth: float,
    ) -> None:
        """Update social benefit levels based on economic conditions.

        Adjusts both unemployment benefits and other social transfers
        considering:
        - Historical and expected inflation
        - Current unemployment rate
        - Economic growth estimates

        Args:
            historic_ppi_inflation (list[np.ndarray]): Past inflation rates
            exogenous_ppi_inflation (np.ndarray): External inflation factors
            current_estimated_ppi_inflation (float): Current inflation estimate
            current_unemployment_rate (float): Current unemployment rate
            current_estimated_growth (float): Estimated economic growth
        """
        all_ppi_inflation = np.concatenate(
            (
                exogenous_ppi_inflation,
                np.array(historic_ppi_inflation).flatten(),
                [current_estimated_ppi_inflation],
            )
        )

        # Unemployment benefits
        self.ts.unemployment_benefits_by_individual.append(
            [
                self.functions["social_benefits"].compute_unemployment_benefits(
                    prev_unemployment_benefits=self.ts.current("unemployment_benefits_by_individual")[0],
                    historic_ppi_inflation=all_ppi_inflation,
                    current_estimated_growth=current_estimated_growth,
                    current_unemployment_rate=current_unemployment_rate,
                    model=self.states["unemployment_benefits_model"],
                )
            ]
        )

        # Regular social transfers to households
        self.ts.total_other_benefits.append(
            [
                self.functions["social_benefits"].compute_regular_transfer_to_households(
                    prev_regular_transfer_to_households=self.ts.current("total_other_benefits")[0],
                    historic_ppi_inflation=all_ppi_inflation,
                    current_estimated_growth=current_estimated_growth,
                    current_unemployment_rate=current_unemployment_rate,
                    model=self.states["other_benefits_model"],
                )
            ]
        )

    def distribute_unemployment_benefits_to_individuals(
        self,
        current_individual_activity_status: np.ndarray,
    ) -> np.ndarray:
        """Distribute unemployment benefits to eligible individuals.

        Allocates unemployment benefits to individuals based on their
        current activity status (employed vs. unemployed).

        Args:
            current_individual_activity_status (np.ndarray): Activity status
                for each individual

        Returns:
            np.ndarray: Unemployment benefits by individual (zero for employed)
        """
        unemployment_benefits = np.zeros(current_individual_activity_status.shape)
        unemployment_benefits[current_individual_activity_status == ActivityStatus.UNEMPLOYED] = self.ts.current(
            "unemployment_benefits_by_individual"
        )[0]
        return unemployment_benefits.astype(float)

    def compute_taxes(
        self,
        current_ind_employee_income: np.ndarray,
        current_total_rent_paid: float,
        current_income_financial_assets: np.ndarray,
        current_ind_activity: np.ndarray,
        current_ind_realised_cons: np.ndarray,
        current_bank_profits: np.ndarray,
        current_firm_production: np.ndarray,
        current_firm_price: np.ndarray,
        current_firm_profits: np.ndarray,
        current_firm_industries: np.ndarray,
        current_household_new_real_wealth: np.ndarray,
        taxes_less_subsidies_rates: np.ndarray,
        current_total_exports: float,
    ) -> None:
        """Calculate all tax revenues for the current period.

        Computes revenues from multiple tax sources:
        - Production and VAT
        - Income and corporate taxes
        - Social insurance contributions
        - Capital formation and export taxes

        Args:
            current_ind_employee_income (np.ndarray): Employee incomes
            current_total_rent_paid (float): Total rent payments
            current_income_financial_assets (np.ndarray): Financial income
            current_ind_activity (np.ndarray): Individual activity status
            current_ind_realised_cons (np.ndarray): Consumption levels
            current_bank_profits (np.ndarray): Bank profits
            current_firm_production (np.ndarray): Firm production
            current_firm_price (np.ndarray): Product prices
            current_firm_profits (np.ndarray): Firm profits
            current_firm_industries (np.ndarray): Industry classifications
            current_household_new_real_wealth (np.ndarray): New wealth
            taxes_less_subsidies_rates (np.ndarray): Net tax rates
            current_total_exports (float): Total exports
        """
        # Taxes on production
        self.ts.taxes_production.append(
            [np.sum(taxes_less_subsidies_rates[current_firm_industries] * current_firm_production * current_firm_price)]
        )

        # Value-added taxes
        self.ts.taxes_vat.append([self.states["Value-added Tax"] * np.sum(current_ind_realised_cons)])

        # Taxes on capital formation
        self.ts.taxes_cf.append(
            [self.states["Capital Formation Tax"] * np.sum(np.maximum(0.0, current_household_new_real_wealth))]
        )

        # Corporate income taxes
        self.ts.taxes_corporate_income.append(
            [
                self.states["Profit Tax"]
                * (np.sum(np.maximum(current_firm_profits, 0)) + np.sum(np.maximum(current_bank_profits, 0)))
            ]
        )

        # Taxes on exports
        self.ts.taxes_exports.append([self.states["Export Tax"] * current_total_exports])

        # Total wages of employed individuals
        tot_wages_employed_ind = np.sum([current_ind_employee_income[current_ind_activity == ActivityStatus.EMPLOYED]])

        # Taxes on income
        self.ts.taxes_income.append(
            [
                self.states["Income Tax"] * (1 - self.states["Employee Social Insurance Tax"]) * tot_wages_employed_ind
                + self.states["Income Tax"] * current_total_rent_paid
                + self.states["Income Tax"] * current_income_financial_assets.sum(),
            ]
        )
        self.ts.taxes_rental_income.append([self.states["Income Tax"] * current_total_rent_paid])

        # Taxes on employer social insurance
        self.ts.taxes_employer_si.append([self.states["Employer Social Insurance Tax"] * tot_wages_employed_ind])

        # Taxes on employee social insurance
        self.ts.taxes_employee_si.append([self.states["Employee Social Insurance Tax"] * tot_wages_employed_ind])

    def compute_taxes_on_products(self) -> float:
        """Calculate total taxes on products and production.

        Aggregates various product-related taxes:
        - Production taxes
        - Value-added tax (VAT)
        - Capital formation tax
        - Export taxes

        Returns:
            float: Total tax revenue from products and production
        """
        return (
            self.ts.current("taxes_production")[0]
            + self.ts.current("taxes_vat")[0]
            + self.ts.current("taxes_cf")[0]
            + self.ts.current("taxes_exports")[0]
        )

    def compute_revenue(
        self,
        household_rent_paid_to_government: float,
    ) -> float:
        """Calculate total government revenue.

        Aggregates all revenue sources:
        - All tax revenues
        - Social insurance contributions
        - Rental income from public housing

        Args:
            household_rent_paid_to_government (float): Rent from public housing

        Returns:
            float: Total government revenue
        """
        self.ts.total_rent_received.append([household_rent_paid_to_government])
        return (
            self.ts.current("taxes_production")[0]
            + self.ts.current("taxes_vat")[0]
            + self.ts.current("taxes_cf")[0]
            + self.ts.current("taxes_corporate_income")[0]
            + self.ts.current("taxes_exports")[0]
            + self.ts.current("taxes_income")[0]
            + self.ts.current("taxes_employee_si")[0]
            + self.ts.current("taxes_employer_si")[0]
            + household_rent_paid_to_government
        )

    def _current_debt(self) -> float:
        """Return the latest debt level as a scalar (£)."""
        debt = self.ts.current("debt")
        if isinstance(debt, (np.ndarray, list)):
            return float(debt[0])
        return float(debt)

    def compute_deficit(
        self,
        current_ind_activity: np.ndarray,
        current_household_social_transfers: np.ndarray,
        current_government_nominal_amount_spent: np.ndarray,
        government_interest_rates: float,
    ) -> np.ndarray:
        """Calculate the government deficit.

        Computes deficit as the difference between:
        Expenditures:
        - Unemployment benefits
        - Social transfers
        - Government spending
        - Debt service: policy rate on debt for non-GBR countries; gilt coupons
          and redemptions for GBR (recorded before ``compute_deficit``).
          ``debt_interest_payments`` stores the interest part only: the policy
          rate times debt, or gilt coupons. Redemptions stay in the deficit
          and are excluded from that series.

        And:
        - Total revenue

        Args:
            current_ind_activity (np.ndarray): Individual activity status
            current_household_social_transfers (np.ndarray): Social transfers
            current_government_nominal_amount_spent (np.ndarray): Spending
            government_interest_rates (float): Interest rate on debt

        Returns:
            np.ndarray: Government deficit (positive = deficit)
        """
        total_unemployment_benefits = (
            np.sum(current_ind_activity == ActivityStatus.UNEMPLOYED)
            * self.ts.current("unemployment_benefits_by_individual")[0]
        )
        total_household_social_transfers = np.sum(current_household_social_transfers)
        all_benefits = total_unemployment_benefits + total_household_social_transfers
        self.ts.total_social_transfers.append([all_benefits])
        if self.gilts_in_issue is None:
            interest_payments = government_interest_rates * self._current_debt()
            debt_service = interest_payments
        else:
            interest_payments = self.ts.current("total_gilts_coupons_paid")[0]
            debt_service = interest_payments + self.ts.current("total_gilts_redemptions")[0]
        self.ts.debt_interest_payments.append([interest_payments])

        return np.array(
            [
                all_benefits
                + np.sum(current_government_nominal_amount_spent)
                - self.ts.current("revenue")[0]
                + debt_service
            ]
        )

    def compute_debt(self) -> np.ndarray:
        """Return government debt from the current gilt stock.

        When ``gilts_in_issue`` is tracked, debt is the sum of nominal amounts for
        conventional gilts and uplifted amounts for index-linked gilts. This should
        be appended after gilt issuance each period so debt reflects the updated
        stock rather than the fiscal deficit directly.

        Returns:
            np.ndarray: Government debt level (£)
        """
        if self.gilts_in_issue is not None:
            return np.array([total_gilts_in_issue(self.gilts_in_issue)])

        return np.array([self._current_debt() + self.ts.current("deficit")[0]])

    def revalue_ilg(self, rpi_inflation: float) -> None:
        """Revalue index-linked gilts for the current period's RPI inflation.

        Updates ``index_ratio`` and ``uplifted_amount`` for index-linked
        gilts before coupon payments and redemptions are calculated.

        Args:
            rpi_inflation (float): Quarterly RPI inflation rate (decimal)
        """
        if self.gilts_in_issue is None or self.gilts_in_issue.empty:
            return
        if "gilt_type" not in self.gilts_in_issue.columns:
            return

        index_linked = _index_linked_mask(self.gilts_in_issue)
        if not index_linked.any():
            return

        inflation_factor = 1.0 + rpi_inflation
        self.gilts_in_issue.loc[index_linked, "index_ratio"] *= inflation_factor

        if "uplifted_amount" not in self.gilts_in_issue.columns:
            self.gilts_in_issue["uplifted_amount"] = np.nan

        missing_uplifted = index_linked & self.gilts_in_issue["uplifted_amount"].isna()
        self.gilts_in_issue.loc[missing_uplifted, "uplifted_amount"] = (
            self.gilts_in_issue.loc[missing_uplifted, "amount_in_issue"]
            * self.gilts_in_issue.loc[missing_uplifted, "index_ratio"]
        )
        self.gilts_in_issue.loc[index_linked, "uplifted_amount"] *= inflation_factor

    def make_coupon_payments(self, quarter: int) -> float:
        """Pay gilt coupons due in the current quarter.

        In quarters 1 and 3, sums ``coupon_due`` for gilts with ``coupon_q1q3 == 1``.
        In quarters 2 and 4, sums ``coupon_due`` for gilts with ``coupon_q2q4 == 1``.

        Args:
            quarter (int): Current calendar quarter (1-4)

        Returns:
            float: Total coupon payments in £ (zero for non-GBR countries)
        """
        if self.gilts_in_issue is None or self.gilts_in_issue.empty:
            total_coupons_paid = 0.0
        elif quarter in (1, 3):
            paying = self.gilts_in_issue["coupon_q1q3"] == 1
            total_coupons_paid = _coupon_payments_due(self.gilts_in_issue, paying)
        elif quarter in (2, 4):
            paying = self.gilts_in_issue["coupon_q2q4"] == 1
            total_coupons_paid = _coupon_payments_due(self.gilts_in_issue, paying)
        else:
            total_coupons_paid = 0.0

        self.ts.total_gilts_coupons_paid.append([total_coupons_paid])
        return total_coupons_paid

    def make_redemptions(self, year: int, quarter: int) -> float:
        """Redeem gilts maturing in the current quarter.

        Sums ``amount_in_issue`` for maturing gilts and removes them from
        ``gilts_in_issue``.

        Args:
            year (int): Current calendar year
            quarter (int): Current calendar quarter (1-4)

        Returns:
            float: Total redemptions in £mn (zero for non-GBR countries)
        """
        if self.gilts_in_issue is None or self.gilts_in_issue.empty:
            total_gilts_redemptions = 0.0
        else:
            maturing = (self.gilts_in_issue["maturity_year"] == year) & (
                self.gilts_in_issue["maturity_quarter"] == quarter
            )
            total_gilts_redemptions = _redemption_amount_due(self.gilts_in_issue, maturing)
            self.gilts_in_issue = self.gilts_in_issue.loc[~maturing].reset_index(drop=True)

        self.ts.total_gilts_redemptions.append([total_gilts_redemptions])
        return total_gilts_redemptions

    def target_maturity_mix(self, deficit: float, year: int, quarter: int) -> dict[int, float]:
        """Split issuance across maturities to move the stock mix toward its target.

        Compares the target stock weights from initialisation with the current mix
        (after redemptions, with ``quarters_til_maturity`` updated for the date).
        Issuance is allocated across buckets with positive weight gaps; if no bucket
        is underweight, issuance follows the target mix.

        Args:
            deficit (float): Fiscal deficit to cover through new issuance (£)
            year (int): Current calendar year
            quarter (int): Current calendar quarter (1-4)

        Returns:
            dict[int, float]: New issuance amount (£) by ``quarters_til_maturity``
        """
        if self.gilts_in_issue is None or self.target_maturity_weights is None or deficit <= 0:
            return {}

        gilts = self.gilts_in_issue.copy()
        gilts["quarters_til_maturity"] = (gilts["maturity_year"] - year) * 4 + (gilts["maturity_quarter"] - quarter)
        current_weights = compute_maturity_weights(gilts)

        issue_weights = {
            maturity: max(self.target_maturity_weights[maturity] - current_weights.get(maturity, 0.0), 0.0)
            for maturity in self.target_maturity_weights
        }
        total_issue_weight = sum(issue_weights.values())
        if total_issue_weight == 0:
            issue_weights = dict(self.target_maturity_weights)
            total_issue_weight = sum(issue_weights.values())

        return {
            maturity: deficit * weight / total_issue_weight for maturity, weight in issue_weights.items() if weight > 0
        }

    def forecast_gilt_prices(
        self,
        maturities: dict[int, float],
        policy_rate: float,
        year: int,
        quarter: int,
    ) -> dict[int, float]:
        """Estimate clean auction prices for planned gilt issuance by maturity.

        Forecasts a maturity-specific yield from the policy rate plus an estimated
        term premium, sets the new-issue coupon at the DMO 0.25% tick below that
        yield, and prices the gilt on a semi-annual convention.

        Args:
            maturities (dict[int, float]): Planned issuance buckets keyed by
                ``quarters_til_maturity`` (values are cash amounts, only keys are used)
            policy_rate (float): Current central bank policy rate (decimal, e.g. 0.02)
            year (int): Current calendar year
            quarter (int): Current calendar quarter (1-4)

        Returns:
            dict[int, float]: Forecast clean price per £100 nominal by maturity bucket
        """
        if self.gilts_in_issue is None or self.gilts_in_issue.empty or not maturities:
            return {}

        return self.functions["gilt_pricing"].forecast_prices_by_maturity(
            maturities=maturities,
            gilts=self.gilts_in_issue,
            policy_rate=policy_rate,
            year=year,
            quarter=quarter,
        )

    def issue_gilts(
        self,
        issuance_mix: dict[int, float],
        policy_rate: float,
        year: int,
        quarter: int,
        deficit: float,
    ) -> dict[int, float]:
        """Issue new gilts to meet the cash targets in ``issuance_mix``.

        Realised yields add a deficit-based risk premium to the forecast yield curve.
        Nominal issued in each bucket is ``cash_target / (realised_price / 100)``.

        Args:
            issuance_mix (dict[int, float]): Cash to raise (£) by ``quarters_til_maturity``
            policy_rate (float): Current central bank policy rate (decimal)
            year (int): Current calendar year
            quarter (int): Current calendar quarter (1-4)
            deficit (float): Current fiscal deficit (£)

        Returns:
            dict[int, float]: Realised clean price per £100 nominal by maturity bucket
        """
        if self.gilts_in_issue is None or self.gilts_in_issue.empty or not issuance_mix:
            self.ts.deficit_risk_premium_pct.append([0.0])
            if self.gilts_in_issue is not None:
                self.ts.debt.append(self.compute_debt())
            return {}

        debt = self._current_debt()
        deficit_risk_premium = self.functions["gilt_pricing"].deficit_risk_premium_pct(deficit, debt)
        self.ts.deficit_risk_premium_pct.append([deficit_risk_premium])
        self.gilts_in_issue, realised_prices = self.functions["gilt_pricing"].issue_gilts_to_stock(
            gilts=self.gilts_in_issue,
            issuance_mix=issuance_mix,
            policy_rate=policy_rate,
            year=year,
            quarter=quarter,
            deficit=deficit,
            debt=debt,
        )
        self.ts.debt.append(self.compute_debt())
        return realised_prices

    def save_to_h5(self, group: h5py.Group):
        """Save government data to HDF5 format.

        Stores all time series data in the specified HDF5 group.

        Args:
            group (h5py.Group): HDF5 group to save data in
        """
        self.ts.write_to_h5("central_government", group)

    def total_taxes(self):
        """Calculate total tax revenue on products.

        Returns:
            float: Aggregate tax revenue from all product-related taxes
        """
        return self.ts.get_aggregate("taxes_on_products")

    def total_revenue(self):
        """Get total revenue time series.

        Returns:
            np.ndarray: Aggregate total revenue over time
        """
        return self.ts.get_aggregate("revenue")

    def total_deficit(self):
        """Get total deficit time series.
        Returns:
            np.ndarray: Aggregate total deficit over time
        """
        return self.ts.get_aggregate("deficit")

    def total_debt(self):
        """Get total debt time series.
        Returns:
            np.ndarray: Aggregate total debt over time
        """
        return self.ts.get_aggregate("debt")
