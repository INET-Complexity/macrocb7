"""Module for handling tax-related data across different countries.

This module provides a structured way to collect and manage various tax rates and related
financial metrics for different countries. It integrates data from multiple sources including
World Bank, OECD, and Eurostat to provide a comprehensive view of a country's tax structure.
For the United Kingdom, rates can instead be calculated from ONS public-sector receipts.
"""

from dataclasses import dataclass

import pandas as pd

from macro_data.configuration.countries import Country
from macro_data.configuration.region import Region
from macro_data.readers import DataReaders
from macro_data.readers.economic_data.ons_reader import annual_receipts

# ONS Central Database Identifiers assigned to each model tax.
# Each code is an additive block. "Of which" lines inside a block are not listed again.
# Together these codes sum to public-sector current receipts (JW2O).
GBR_RECEIPT_GROUPS = {
    "value_added_tax": (
        "NZGF",  # VAT
        "CUDG",  # fuel duties
        "GTAO",  # tobacco duties
        "MF6V",  # alcohol duties
        "FV2H",  # customs duties
        "BKST",  # stamp taxes on shares
        "EKED",  # vehicle excise duties paid by businesses
        "ACCJ",  # petroleum revenue tax
        "MF6Z",  # miscellaneous taxes on income and wealth
        "LIQR",  # other central government taxes
        "NMHM",  # council tax
        "AHGR",  # other local government taxes
        "JW2K",  # public sector gross operating surplus
        "AHIO",  # other public sector receipts
    ),
    "income_tax": ("LIBR",),
    "profit_tax": (
        "CPRN",  # corporation tax
        "CUKY",  # business rates
    ),
    "social_contributions": ("AIIH",),
    "capital_formation_tax": (
        "MM9F",  # stamp duty land tax
        "MF6W",  # other taxes on production
        "AHHZ",  # interest and dividend receipts
    ),
}


def _as_country(country: Country | str | Region) -> Country:
    if isinstance(country, Region):
        return country.parent_country
    if isinstance(country, str):
        return Country(country)
    return country


def _receipt(annual: pd.Series, code: str) -> float:
    if code not in annual.index:
        raise KeyError(f"ONS public-sector receipts have no series {code}.")
    value = annual[code]
    if isinstance(value, pd.Series) or pd.isna(value):
        raise ValueError(f"ONS series {code} is missing for this year.")
    return float(value)


def _closest_marginal_rate(frame: pd.DataFrame, country: Country, year: int) -> float:
    """OECD marginal social-insurance rate, using the nearest published year."""
    rows = frame.loc[(frame["COU"] == country) & (frame["RATE_THRESH"] == "01_MR")]
    if rows.empty:
        raise ValueError(f"No OECD statutory social-insurance rate for {country}.")
    years = rows["YEA"].astype(int)
    if (years == year).any():
        chosen = year
    else:
        chosen = min(years.unique(), key=lambda value: (abs(int(value) - year), -int(value)))
    return float(rows.loc[years == chosen, "Value"].iloc[0]) / 100.0


def _oecd_social_statutory_rates(oecd, country: Country, year: int) -> tuple[float, float]:
    """Employer and employee statutory rates used to split National Insurance.

    ``OECDEconData.read_tau_sif`` drops the year before it looks for a neighbour,
    so a year past the end of the extract raises. The fallback reads the same
    table and takes the nearest published marginal rate.
    """
    try:
        return float(oecd.read_tau_sif(country, year)), float(oecd.read_tau_siw(country, year))
    except ValueError:
        return (
            _closest_marginal_rate(oecd.data["employers_contribution_social_insurance"], country, year),
            _closest_marginal_rate(oecd.data["employees_contribution_social_insurance"], country, year),
        )


def _sum_receipts(annual: pd.Series, codes: tuple[str, ...]) -> float:
    return sum(_receipt(annual, code) for code in codes)


def _positive_base(bases: dict[str, float], name: str) -> float:
    base = float(bases[name])
    if base <= 0:
        raise ValueError(f"ONS {name} must be positive to calculate a tax rate, got {base}.")
    return base


def gbr_tax_rates_from_receipts(
    annual_receipts_gbp_m: pd.Series,
    bases_gbp_m: dict[str, float],
    employer_statutory: float,
    employee_statutory: float,
    risk_premium: float,
) -> "TaxData":
    """Calculate model tax rates from one calendar year of UK receipts.

    Receipts and bases are both £ million, so each rate is dimensionless.
    The rates follow the bases the model multiplies:

    - Value-added tax is VAT plus every current receipt that is not assigned to
      income tax, National Insurance, profit tax or capital-formation tax, divided
      by household final consumption at purchasers' prices. The residual includes
      excise and customs duties, council tax, other central government taxes, the
      public sector's gross operating surplus and its other receipts. The model
      multiplies the rate by household consumption.
    - Export tax is zero. Customs duties are in the VAT residual.
    - Social contributions (AIIH, mainly National Insurance) are split between
      employers and employees in proportion to the OECD statutory marginal rates,
      then each part is divided by compensation of employees.
    - Income tax is set so that ``rate * (1 - employee social-insurance rate) *
      compensation of employees`` equals income-tax receipts (LIBR: PAYE,
      self-assessment, capital gains tax, and other income tax, net of tax credits).
      That is the wage term in central-government tax revenue. The same rate is
      also applied to private rent and financial income.
    - Profit tax is corporation tax plus business rates, divided by gross operating
      surplus and mixed income. The model applies the rate to positive accounting
      profits, which are narrower than this surplus.
    - Capital-formation tax is stamp duty land tax, other taxes on production, and
      public-sector interest and dividend receipts, divided by whole-economy gross
      fixed capital formation. The model applies the rate to household capital
      formation.
    - The risk premium is not a receipt and is passed through unchanged.

    Args:
        annual_receipts_gbp_m: Calendar-year receipt flows in £ million, indexed by CDID.
        bases_gbp_m: Supply-and-use totals in £ million for the same year.
        employer_statutory: OECD employer social-insurance rate, as a decimal.
        employee_statutory: OECD employee social-insurance rate, as a decimal.
        risk_premium: Firm risk premium, as a decimal.

    Returns:
        TaxData: Rates for the taxes already in the model.
    """
    statutory = float(employer_statutory) + float(employee_statutory)
    if statutory <= 0:
        raise ValueError("OECD statutory social-insurance rates are required to split UK National Insurance.")

    compensation = _positive_base(bases_gbp_m, "compensation_of_employees")
    social_contributions = _sum_receipts(annual_receipts_gbp_m, GBR_RECEIPT_GROUPS["social_contributions"])
    employee_rate = float(employee_statutory) / statutory * social_contributions / compensation
    employer_rate = float(employer_statutory) / statutory * social_contributions / compensation
    if employee_rate >= 1:
        raise ValueError("The employee social-insurance rate must be below 1 to back out income tax.")

    income_receipts = _sum_receipts(annual_receipts_gbp_m, GBR_RECEIPT_GROUPS["income_tax"])
    income_rate = income_receipts / ((1.0 - employee_rate) * compensation)

    return TaxData(
        value_added_tax=_sum_receipts(annual_receipts_gbp_m, GBR_RECEIPT_GROUPS["value_added_tax"])
        / _positive_base(bases_gbp_m, "household_consumption"),
        export_tax=0.0,
        employer_social_insurance_tax=employer_rate,
        employee_social_insurance_tax=employee_rate,
        profit_tax=_sum_receipts(annual_receipts_gbp_m, GBR_RECEIPT_GROUPS["profit_tax"])
        / _positive_base(bases_gbp_m, "gross_operating_surplus"),
        income_tax=income_rate,
        capital_formation_tax=_sum_receipts(annual_receipts_gbp_m, GBR_RECEIPT_GROUPS["capital_formation_tax"])
        / _positive_base(bases_gbp_m, "gross_fixed_capital_formation"),
        risk_premium=float(risk_premium),
    )


@dataclass
class TaxData:
    """Container for various tax rates and financial metrics for a specific country.

    This class aggregates different types of tax rates and financial metrics that are
    relevant for economic modeling and analysis. It provides both direct tax rates
    (like income and profit taxes) and indirect tax rates (like VAT), as well as
    social insurance contributions and risk premiums.

    Attributes:
        value_added_tax (float): Value Added Tax (VAT) rate.
        export_tax (float): Tax rate applied to exports.
        employer_social_insurance_tax (float): Social insurance tax rate paid by employers.
        employee_social_insurance_tax (float): Social insurance tax rate paid by employees.
        profit_tax (float): Corporate profit tax rate.
        income_tax (float): Personal income tax rate.
        capital_formation_tax (float): Tax rate on capital formation.
        risk_premium (float): Risk premium rate for firms.
    """

    value_added_tax: float
    export_tax: float
    employer_social_insurance_tax: float
    employee_social_insurance_tax: float
    profit_tax: float
    income_tax: float
    capital_formation_tax: float
    risk_premium: float

    @classmethod
    def from_readers(cls, readers: DataReaders, country: Country, year: int):
        """Create a TaxData instance by fetching data from various data readers.

        Great Britain uses :meth:`from_readers_gbr` when the ONS receipts workbook
        and the supply-and-use workbook are both in the ONS data directory.
        Otherwise the international sources below are used.

        Args:
            readers (DataReaders): Collection of data readers for accessing different data sources.
            country (Country): Country for which to fetch tax data.
            year (int): Year for which to fetch tax data.

        Returns:
            TaxData: Instance containing tax rates and financial metrics for the specified
                    country and year.
        """
        if _as_country(country) == Country("GBR") and readers.ons.has_public_sector_receipts():
            return cls.from_readers_gbr(readers, country, year)
        return cls(
            value_added_tax=readers.world_bank.get_tau_vat(country, year),
            export_tax=readers.get_export_taxes(country, year),
            employer_social_insurance_tax=readers.oecd_econ.read_tau_sif(country, year),
            employee_social_insurance_tax=readers.oecd_econ.read_tau_siw(country, year),
            profit_tax=readers.oecd_econ.read_tau_firm(country, year),
            income_tax=readers.oecd_econ.read_tau_income(country, year),
            risk_premium=readers.eurostat.firm_risk_premium(country, year),
            capital_formation_tax=readers.eurostat.taxrate_on_capital_formation(country, year),
        )

    @classmethod
    def from_readers_gbr(cls, readers: DataReaders, country: Country, year: int):
        """Create UK tax rates from ONS receipts and supply-and-use totals.

        Social contributions are split with the OECD statutory employer and employee
        rates. A year missing from that extract uses the nearest published marginal
        rate. The firm risk premium stays the Eurostat estimate, because it is not
        a public-sector receipt. See :func:`gbr_tax_rates_from_receipts` for the
        base used for each rate.

        Args:
            readers: Readers providing ``ons``, ``oecd_econ``, and ``eurostat``.
            country: Must be GBR, or a region of GBR.
            year: Calendar year. Receipts need all four quarters, and the supply-and-use
                tables need a sheet for the same year.

        Returns:
            TaxData: UK rates for the taxes already in the model.
        """
        country = _as_country(country)
        if country != Country("GBR"):
            raise ValueError("ONS public-sector receipts are only available for GBR.")
        annual = annual_receipts(readers.ons.public_sector_receipts_quarterly(), year)
        employer_statutory, employee_statutory = _oecd_social_statutory_rates(readers.oecd_econ, country, year)
        return gbr_tax_rates_from_receipts(
            annual,
            readers.ons.supply_use_bases(year),
            employer_statutory=employer_statutory,
            employee_statutory=employee_statutory,
            risk_premium=readers.eurostat.firm_risk_premium(country, year),
        )
