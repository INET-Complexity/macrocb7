"""
Module for reading and processing UK Office for National Statistics (ONS) data.

This module provides functionality to read and analyze firm size distribution data
from the UK Office for National Statistics. It specializes in fitting Zeta
distributions to firm size data and mapping between different industry classification
systems.

Key Features:
    - Reads firm size distribution data from ONS
    - Fits Zeta distributions to firm size data
    - Maps between SIC07 and ISIC industry classifications
    - Calculates shape parameters for firm size distributions by sector

Example:
    ```python
    from pathlib import Path

    # Initialize reader
    reader = ONSReader(path=Path("path/to/ons_data"))

    # Get Zeta distribution parameters by sector
    sector_zetas = reader.get_firm_size_zetas()
    ```

Note:
    - Uses tab-separated CSV files for data input
    - Assumes specific file naming conventions for data files
    - Handles UK-specific industry classifications
"""

import re
import string
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import zetac

from macro_data.configuration.countries import Country
from macro_data.configuration.region import Region
from macro_data.readers.io_tables.industries import ONS_INDUSTRIES, ONS_MERGED_CODES
from macro_data.readers.socioeconomic_data.structural_mappings import (
    ONS_CAPITAL_LABEL_GROUPS,
    ONS_DETAIL_CODE_MAP,
    select_latest_year,
)


def _ons_codes_for_wiod(wiod_codes: list[str]) -> list[str]:
    """ONS industries whose published detail map falls in these WIOD codes."""
    wanted = set(wiod_codes)
    normalized = {" ".join(key.split()): value for key, value in ONS_DETAIL_CODE_MAP.items()}
    return [code for code in ONS_INDUSTRIES if normalized.get(code) in wanted]


class ONSReader:
    """
    Reader class for UK Office for National Statistics (ONS) data.

    This class handles reading and processing of ONS data files, particularly
    focusing on firm size distributions and sector mappings.

    Args:
        path (Path | str): Path to directory containing ONS data files

    Attributes:
        files_with_codes (dict[str, str]): Mapping of data categories to file names
        data (dict[str, pd.DataFrame]): Dictionary of loaded ONS datasets
    """

    def __init__(self, path: Path | str):
        """Initialize the ONSReader with data path."""
        # Load data files
        self.path = Path(path)
        self.files_with_codes = self.get_files_with_codes()
        self.data = {
            key: pd.read_csv(
                self.path / (self.files_with_codes[key] + ".csv"),
                sep="\t",
                header=0,
                index_col=0,
            )
            for key in self.files_with_codes.keys()
        }

    @staticmethod
    def _allocate_total(total: float, codes: list[str], va_by_code: dict[str, float]) -> dict[str, float]:
        if not codes:
            return {}
        if len(codes) == 1:
            return {codes[0]: total}
        weights = [max(0.0, va_by_code.get(code, 0.0)) for code in codes]
        weight_sum = sum(weights)
        if weight_sum <= 0:
            equal_share = total / len(codes)
            return {code: equal_share for code in codes}
        return {code: total * weight / weight_sum for code, weight in zip(codes, weights, strict=True)}

    @staticmethod
    def get_files_with_codes() -> dict[str, str]:
        """
        Get mapping of data categories to file names.

        Returns:
            dict[str, str]: Dictionary mapping data categories to their file names,
                           including firm sizes and sector mappings
        """
        return {
            "uk_firm_sizes": "UKCompSizes",
            "uk_sector_map": "UKSec_map",
        }

    @staticmethod
    def zeta_dist(x: np.ndarray, a: float) -> np.ndarray:
        """
        Calculate normalized Zeta distribution values.

        Args:
            x (np.ndarray): Input values (firm sizes)
            a (float): Shape parameter of the Zeta distribution

        Returns:
            np.ndarray: Normalized probability values from Zeta distribution

        Note:
            Uses Riemann zeta function minus 1 (zetac) for calculations
        """
        z = 1 / (x**a * zetac(a))
        return z / sum(z)

    def get_firm_size_zetas(self) -> dict[int, float]:
        """
        Calculate Zeta distribution shape parameters for each industry sector.

        Returns:
            dict[int, float]: Dictionary mapping sector indices (0-20) to their
                             corresponding Zeta distribution shape parameters

        Note:
            - Fits Zeta distributions to empirical firm size distributions
            - Maps SIC07 sectors to ISIC sectors
            - Returns average shape parameter when multiple SIC07 sectors map to
              same ISIC sector
        """
        # get shape parameters for zeta distribution
        firms_df = self.data["uk_firm_sizes"]
        group_means = [np.mean([int(val) for val in c.split("-")]) for c in firms_df.columns[:-1]]
        shapes = {}
        for i, row in firms_df.iterrows():
            freq = row[:-1].map(lambda x: int(x.replace(",", "")))
            freq = freq / np.sum(freq)
            shapes[i] = curve_fit(self.zeta_dist, group_means, freq, p0=[1.16])[0][0]

        # map shape parameters to ISIC sector
        map_df = self.data["uk_sector_map"]
        map_isic = {l: [] for l in list(string.ascii_uppercase)[:21]}
        for i, row in map_df.iterrows():
            for sec in re.findall(r"[A-Z]", row["SIC07 section letter"]):
                if row.name in shapes.keys():
                    map_isic[sec].append(shapes[row.name])

        return {i: np.mean(map_isic[sec]) for i, sec in enumerate(map_isic.keys())}

    def get_structural_country_rows(
        self,
        country: Country | Region,
        requested_year: int,
        output_country: str | None = None,
        use_ons_industries: bool = False,
    ) -> tuple[list[dict[str, object]], dict[str, int]]:
        if isinstance(country, Region):
            country = country.parent_country
        if country != Country("GBR"):
            raise ValueError("ONS structural data is only available for GBR.")

        structural_dir = self.path
        supply_excel = pd.ExcelFile(structural_dir / "ons_input_output_supply_use_tables.xlsx")
        available_supply_years = sorted(
            int(sheet.rsplit(" ", 1)[-1])
            for sheet in supply_excel.sheet_names
            if sheet.startswith("Table 2 - Int Con ")
        )
        supply_year = select_latest_year(pd.Series(available_supply_years), requested_year, "ONS supply-use")
        supply_df = pd.read_excel(supply_excel, sheet_name=f"Table 2 - Int Con {supply_year}", header=None)

        code_row_candidates = supply_df.index[(supply_df.iloc[:, 2] == "A01") & (supply_df.iloc[:, 9] == "C101")]
        if code_row_candidates.empty:
            raise RuntimeError(f"Could not locate code header row in ONS supply-use table for {supply_year}.")
        code_row = supply_df.loc[code_row_candidates[0]]

        labels = supply_df.iloc[:, 1].fillna("").astype(str).str.strip()
        try:
            comp_row = supply_df.loc[labels == "Compensation of employees"].iloc[0]
            cap_row = supply_df.loc[labels == "Gross operating surplus and mixed income"].iloc[0]
            va_row = supply_df.loc[labels == "Gross valued added at basic prices"].iloc[0]
        except IndexError as exc:
            raise RuntimeError(f"Could not locate required ONS rows for {supply_year}.") from exc

        detail_values: dict[tuple[str, str], float] = defaultdict(float)
        for col_idx in range(2, len(code_row)):
            raw_code = code_row.iloc[col_idx]
            if pd.isna(raw_code):
                continue
            raw_code_str = " ".join(str(raw_code).split())
            if raw_code_str == "" or raw_code_str.lower().startswith("total"):
                continue
            if use_ons_industries:
                merged_code = ONS_MERGED_CODES.get(raw_code_str, raw_code_str)
                wiod_code = merged_code if merged_code in ONS_INDUSTRIES else None
            else:
                wiod_code = ONS_DETAIL_CODE_MAP.get(raw_code_str)
                if wiod_code is None:
                    wiod_code = ONS_DETAIL_CODE_MAP.get(str(raw_code).strip())
            if wiod_code is None:
                continue
            for variable, row in (("COMP", comp_row), ("CAP", cap_row), ("VA", va_row)):
                value = pd.to_numeric(row.iloc[col_idx], errors="coerce")
                if pd.isna(value):
                    continue
                detail_values[(wiod_code, variable)] += float(value)

        capstk_df = pd.read_csv(structural_dir / "ons_capstk.csv", header=None)
        year_values = pd.to_numeric(capstk_df.iloc[7:, 0], errors="coerce").dropna().astype(int)
        capital_year = select_latest_year(year_values, requested_year, "ONS capital stock")
        capital_row = capstk_df.loc[capstk_df.iloc[:, 0].astype(str) == str(capital_year)]
        if capital_row.empty:
            raise ValueError(f"No ONS capital-stock row found for {capital_year}.")
        capital_row = capital_row.iloc[0]
        title_row = capstk_df.iloc[0]

        capital_totals: dict[str, float] = {}
        marker = "Gross capital stock (£bn): S.1: TOTAL: Ind "
        for idx in range(1, len(title_row)):
            title = title_row.iloc[idx]
            if pd.isna(title):
                continue
            title = str(title)
            if not title.startswith(marker) or not title.endswith(": CP"):
                continue
            label = title[len(marker) : -len(": CP")].strip()
            value = pd.to_numeric(capital_row.iloc[idx], errors="coerce")
            if pd.isna(value):
                continue
            capital_totals[label] = float(value) * 1_000.0

        va_by_code = {code: value for (code, variable), value in detail_values.items() if variable == "VA"}
        for labels_group, target_codes in ONS_CAPITAL_LABEL_GROUPS:
            if use_ons_industries:
                target_codes = _ons_codes_for_wiod(target_codes)
            total = sum(capital_totals.get(label, 0.0) for label in labels_group)
            if total <= 0:
                continue
            allocation = self._allocate_total(total, target_codes, va_by_code)
            for code, value in allocation.items():
                detail_values[(code, "K")] += value

        output_country = output_country or country.value
        rows = [
            {"country": output_country, "code": code, "variable": variable, "Value": value}
            for (code, variable), value in sorted(detail_values.items())
        ]
        return rows, {"CAP": supply_year, "COMP": supply_year, "K": capital_year, "VA": supply_year}
