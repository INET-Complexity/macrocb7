"""UK tax rates implied by ONS public-sector receipts and supply-use bases."""

from pathlib import Path

import pandas as pd
import pytest

from macro_data.configuration.countries import Country
from macro_data.configuration.region import Region
from macro_data.processing.country_data.tax_data import (
    GBR_RECEIPT_GROUPS,
    TaxData,
    _oecd_social_statutory_rates,
    gbr_tax_rates_from_receipts,
)
from macro_data.readers.economic_data.ons_reader import (
    RECEIPTS_WORKBOOK,
    annual_receipts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
REAL_ONS = PROJECT_ROOT / "inet-macro-dev" / "data" / "raw_data" / "ons"


def _receipts(**overrides: float) -> pd.Series:
    values = {code: 0.0 for codes in GBR_RECEIPT_GROUPS.values() for code in codes}
    values.update(overrides)
    return pd.Series(values)


def _rates() -> TaxData:
    receipts = _receipts(
        NZGF=100.0, CUDG=7.0, JW2K=3.0, LIBR=200.0, CPRN=50.0, CUKY=10.0, AIIH=80.0, MM9F=10.0, MF6W=4.0, AHHZ=6.0
    )
    bases = {
        "household_consumption": 1000.0,
        "compensation_of_employees": 800.0,
        "gross_operating_surplus": 500.0,
        "gross_fixed_capital_formation": 400.0,
        "exports": 900.0,
    }
    return gbr_tax_rates_from_receipts(
        receipts,
        bases,
        employer_statutory=0.138,
        employee_statutory=0.12,
        risk_premium=0.02,
    )


def test_gbr_rates_match_the_model_tax_bases():
    rates = _rates()
    employee_share = 0.12 / (0.138 + 0.12)
    employee_rate = employee_share * 80.0 / 800.0
    employer_rate = (0.138 / (0.138 + 0.12)) * 80.0 / 800.0

    assert rates.value_added_tax == pytest.approx((100.0 + 7.0 + 3.0) / 1000.0)
    assert rates.export_tax == 0.0
    assert rates.employer_social_insurance_tax == pytest.approx(employer_rate)
    assert rates.employee_social_insurance_tax == pytest.approx(employee_rate)
    assert rates.income_tax == pytest.approx(200.0 / ((1.0 - employee_rate) * 800.0))
    assert rates.profit_tax == pytest.approx((50.0 + 10.0) / 500.0)
    assert rates.capital_formation_tax == pytest.approx((10.0 + 4.0 + 6.0) / 400.0)
    assert rates.risk_premium == pytest.approx(0.02)


def test_missing_oecd_year_uses_the_nearest_statutory_social_rates():
    class Oecd:
        data = {
            "employers_contribution_social_insurance": pd.DataFrame(
                {"COU": ["GBR"], "YEA": [2021], "RATE_THRESH": ["01_MR"], "Value": [13.8]}
            ),
            "employees_contribution_social_insurance": pd.DataFrame(
                {"COU": ["GBR"], "YEA": [2021], "RATE_THRESH": ["01_MR"], "Value": [12.0]}
            ),
        }

        @staticmethod
        def read_tau_sif(country, year):
            raise ValueError("no row for this year")

        @staticmethod
        def read_tau_siw(country, year):
            raise ValueError("no row for this year")

    employer, employee = _oecd_social_statutory_rates(Oecd(), Country("GBR"), 2023)
    assert employer == pytest.approx(0.138)
    assert employee == pytest.approx(0.12)


def test_social_contributions_cannot_be_split_without_statutory_rates():
    receipts = _receipts(NZGF=1.0, LIBR=1.0, CPRN=1.0, AIIH=1.0, MM9F=1.0)
    bases = {
        "household_consumption": 10.0,
        "compensation_of_employees": 10.0,
        "gross_operating_surplus": 10.0,
        "gross_fixed_capital_formation": 10.0,
        "exports": 10.0,
    }
    with pytest.raises(ValueError, match="statutory"):
        gbr_tax_rates_from_receipts(
            receipts,
            bases,
            employer_statutory=0.0,
            employee_statutory=0.0,
            risk_premium=0.0,
        )


def test_receipt_groups_assign_each_block_once():
    codes = [code for group in GBR_RECEIPT_GROUPS.values() for code in group]
    assert len(codes) == len(set(codes))
    assert "CUKY" in GBR_RECEIPT_GROUPS["profit_tax"]
    assert {"MF6W", "AHHZ", "MM9F"} <= set(GBR_RECEIPT_GROUPS["capital_formation_tax"])
    assert "NZGF" in GBR_RECEIPT_GROUPS["value_added_tax"]
    assert "CUDG" in GBR_RECEIPT_GROUPS["value_added_tax"]


class _Ons:
    def __init__(self, root: Path):
        self.root = root

    def has_public_sector_receipts(self) -> bool:
        return (self.root / RECEIPTS_WORKBOOK).exists() and (
            self.root / "ons_input_output_supply_use_tables.xlsx"
        ).exists()

    def public_sector_receipts_quarterly(self) -> pd.DataFrame:
        from macro_data.readers.economic_data.ons_reader import ONSReader

        return ONSReader(self.root).public_sector_receipts_quarterly()

    def supply_use_bases(self, year: int) -> dict[str, float]:
        from macro_data.readers.economic_data.ons_reader import ONSReader

        return ONSReader(self.root).supply_use_bases(year)


class _Readers:
    def __init__(self, root: Path):
        self.ons = _Ons(root)

    class oecd_econ:
        @staticmethod
        def read_tau_sif(country, year):
            assert country == Country("GBR")
            assert year == 2019
            return 0.138

        @staticmethod
        def read_tau_siw(country, year):
            return 0.12

    class eurostat:
        @staticmethod
        def firm_risk_premium(country, year):
            return 0.004


@pytest.mark.skipif(not (REAL_ONS / RECEIPTS_WORKBOOK).exists(), reason="ONS receipts workbook is not in the raw data")
def test_gbr_from_readers_uses_2019_ons_totals():
    rates = TaxData.from_readers_gbr(_Readers(REAL_ONS), Country("GBR"), 2019)
    region_rates = TaxData.from_readers_gbr(
        _Readers(REAL_ONS),
        Region("GBR_TEST", Country("GBR"), "Test"),
        2019,
    )

    employee_rate = (0.12 / 0.258) * 143_952 / 1_091_121
    assert rates.value_added_tax == pytest.approx(329_119 / 1_377_461)
    assert rates.profit_tax == pytest.approx(80_805 / 896_342)
    assert rates.capital_formation_tax == pytest.approx(72_637 / 424_262)
    assert rates.employee_social_insurance_tax == pytest.approx(employee_rate)
    assert rates.employer_social_insurance_tax == pytest.approx((0.138 / 0.258) * 143_952 / 1_091_121)
    assert rates.income_tax == pytest.approx(201_107 / ((1.0 - employee_rate) * 1_091_121))
    assert rates.export_tax == 0.0
    assert rates.risk_premium == pytest.approx(0.004)
    assert region_rates == rates

    from macro_data.readers.economic_data.ons_reader import ONSReader

    reader = ONSReader(REAL_ONS)
    for year in (2019, 2023, 2025):
        annual = annual_receipts(reader.public_sector_receipts_quarterly(), year)
        assigned = [code for group in GBR_RECEIPT_GROUPS.values() for code in group]
        assert sum(float(annual[code]) for code in assigned) == pytest.approx(float(annual["JW2O"]), abs=0.5)


def test_from_readers_gbr_rejects_other_countries():
    with pytest.raises(ValueError, match="GBR"):
        TaxData.from_readers_gbr(_Readers(REAL_ONS), Country("FRA"), 2019)


def test_from_readers_uses_ons_receipts_for_gbr_when_the_workbook_is_present(monkeypatch):
    def fake_gbr(cls, readers, country, year):
        return TaxData(0.1, 0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)

    monkeypatch.setattr(TaxData, "from_readers_gbr", classmethod(fake_gbr))

    class Ons:
        def has_public_sector_receipts(self):
            return True

    class Readers:
        ons = Ons()

    rates = TaxData.from_readers(Readers(), Country("GBR"), 2019)
    assert rates.value_added_tax == pytest.approx(0.1)
    assert rates.income_tax == pytest.approx(0.5)


def test_from_readers_keeps_international_sources_without_the_ons_workbook():
    class Ons:
        def has_public_sector_receipts(self):
            return False

    class WorldBank:
        def get_tau_vat(self, country, year):
            return 0.13

    class Oecd:
        def read_tau_sif(self, country, year):
            return 0.138

        def read_tau_siw(self, country, year):
            return 0.12

        def read_tau_firm(self, country, year):
            return 0.19

        def read_tau_income(self, country, year):
            return 0.23

    class Eurostat:
        def firm_risk_premium(self, country, year):
            return 0.004

        def taxrate_on_capital_formation(self, country, year):
            return 0.03

    class Readers:
        ons = Ons()
        world_bank = WorldBank()
        oecd_econ = Oecd()
        eurostat = Eurostat()

        def get_export_taxes(self, country, year):
            return 0.0

    rates = TaxData.from_readers(Readers(), Country("GBR"), 2019)
    assert rates.value_added_tax == pytest.approx(0.13)
    assert rates.profit_tax == pytest.approx(0.19)
    assert rates.income_tax == pytest.approx(0.23)
