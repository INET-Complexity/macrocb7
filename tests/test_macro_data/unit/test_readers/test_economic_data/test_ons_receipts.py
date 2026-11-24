"""ONS public-sector receipts: monthly flows summed to calendar quarters."""

from pathlib import Path

import pandas as pd
import pytest

from macro_data.readers.economic_data.ons_reader import (
    RECEIPTS_WORKBOOK,
    annual_receipts,
    read_public_sector_receipts,
    receipts_to_quarters,
)

PROJECT_ROOT = Path(__file__).resolve().parents[5]
REAL_ONS = PROJECT_ROOT / "inet-macro-dev" / "data" / "raw_data" / "ons"
REAL_RECEIPTS = REAL_ONS / RECEIPTS_WORKBOOK


def _write_receipts(path: Path, months: list[tuple[str, float, float]]) -> None:
    """Write a Time Series sheet. Each month is (label, VAT total, VAT other)."""
    rows = [[None] for _ in range(4)]
    rows.append(
        ["Time period", "Value added tax - total (£ millions)", "Value added tax - of which other (£ millions)"]
    )
    rows.append(["Dataset identifier code", "NZGF", "CTRU"])
    for label, total, other in months:
        rows.append([label, total, other])
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_excel(path, sheet_name="Time Series", header=False, index=False)


def test_monthly_receipts_sum_to_complete_calendar_quarters(tmp_path: Path):
    workbook = tmp_path / RECEIPTS_WORKBOOK
    _write_receipts(
        workbook,
        [
            ("2019 Jan", 10, 8),
            ("2019 Feb", 20, 15),
            ("2019 Mar", 30, 22),
            ("2019 Apr", 40, 31),
        ],
    )

    monthly = read_public_sector_receipts(workbook)
    quarterly = receipts_to_quarters(monthly)

    assert list(monthly.index) == [
        pd.Timestamp("2019-01-01"),
        pd.Timestamp("2019-02-01"),
        pd.Timestamp("2019-03-01"),
        pd.Timestamp("2019-04-01"),
    ]
    assert float(monthly.loc[pd.Timestamp("2019-01-01"), "NZGF"]) == 10
    assert list(quarterly.index.astype(str)) == ["2019Q1"]
    assert float(quarterly.loc["2019Q1", "NZGF"]) == 60
    assert float(quarterly.loc["2019Q1", "CTRU"]) == 45


def test_annual_receipts_require_four_quarters(tmp_path: Path):
    workbook = tmp_path / RECEIPTS_WORKBOOK
    months = []
    for month in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]:
        months.append((f"2019 {month}", 1.0, 1.0))
    months.append(("2020 Jan", 5.0, 5.0))
    _write_receipts(workbook, months)

    quarterly = receipts_to_quarters(read_public_sector_receipts(workbook))
    annual = annual_receipts(quarterly, 2019)

    assert float(annual["NZGF"]) == 12
    with pytest.raises(ValueError, match="2020"):
        annual_receipts(quarterly, 2020)


@pytest.mark.skipif(not REAL_RECEIPTS.exists(), reason=f"ONS receipts workbook not at {REAL_RECEIPTS}")
def test_published_2019_vat_is_the_sum_of_its_months():
    from macro_data.readers.economic_data.ons_reader import ONSReader

    reader = ONSReader(REAL_ONS)
    monthly = reader.public_sector_receipts_monthly()
    q1 = monthly.loc["2019-01":"2019-03", "NZGF"].sum()
    quarterly = reader.public_sector_receipts_quarterly()

    assert float(quarterly.loc["2019Q1", "NZGF"]) == pytest.approx(q1)
    assert float(annual_receipts(quarterly, 2019)["NZGF"]) == pytest.approx(155_148)
    assert "2026Q4" not in set(quarterly.index.astype(str))
