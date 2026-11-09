"""
Module for reading UK Debt Management Office (DMO) gilt data.

Reads pre-processed CSV extracts for the model's t=0 initialisation quarter from
``raw_data/DMO/``. Expected layout::

    DMO/
    ├── csv_gilts_in_issue/
    │   └── YYYY-MM-DD.csv
    └── csv_holdings/
        └── YYYY-MM-DD.csv

Each CSV filename should start with the snapshot year-month (``YYYY-MM``). The
reader selects files whose first seven characters match the initialisation quarter.

Example:
    ```python
    from pathlib import Path
    from macro_data.readers.economic_data.dmo_reader import DMOReader

    reader = DMOReader(
        path=Path("path/to/raw_data/DMO"),
        year=2014,
        quarter=1,
    )
    gilts = reader.gilts_in_issue
    holders = reader.gilt_holders
    ```
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

QUARTER_END = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}


def quarter_end_date(year: int, quarter: int) -> date:
    """Return the calendar quarter-end date for a year and quarter (1-4)."""
    if quarter not in QUARTER_END:
        raise ValueError(f"quarter must be 1-4, got {quarter}")
    month, day = QUARTER_END[quarter]
    return date(year, month, day)


def initialisation_year_month(year: int, quarter: int) -> str:
    """Return the ``YYYY-MM`` prefix used to match initialisation CSV filenames."""
    month, _ = QUARTER_END[quarter]
    return f"{year:04d}-{month:02d}"


def resolve_initialisation_csv(directory: Path, year_month: str) -> Path:
    """Locate the CSV for an initialisation quarter in ``directory``."""
    if not directory.is_dir():
        raise FileNotFoundError(f"DMO data directory not found: {directory}")

    matches = sorted(path for path in directory.glob("*.csv") if path.name[:7] == year_month)
    if not matches:
        raise FileNotFoundError(
            f"No DMO CSV found with filename prefix {year_month} in {directory}"
        )
    return matches[0]


class DMOReader:
    """Reader for UK DMO gilt stocks and holder distribution data.

    Args:
        path: Path to the ``DMO`` directory under ``raw_data``.
        year: Initialisation year (t=0).
        quarter: Initialisation quarter (1-4).

    Attributes:
        gilts_in_issue: Gilt stocks-in-issue table for the initialisation quarter.
        gilt_holders: Normalised gilt-holder distribution for the initialisation quarter.
        as_of_date: Quarter-end snapshot date used to select the CSV files.
    """

    def __init__(self, path: Path | str, year: int, quarter: int):
        self.path = Path(path)
        self.year = year
        self.quarter = quarter
        self.as_of_date = quarter_end_date(year, quarter)
        year_month = initialisation_year_month(year, quarter)

        gilts_path = resolve_initialisation_csv(
            self.path / "csv_gilts_in_issue",
            year_month,
        )
        holders_path = resolve_initialisation_csv(
            self.path / "csv_holdings",
            year_month,
        )

        self.gilts_in_issue = pd.read_csv(gilts_path)
        self.gilt_holders = pd.read_csv(holders_path)
