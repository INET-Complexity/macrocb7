"""
This module provides functionality for reading and processing data from the ONS's Wealth and Assets Survey (WAS). 
The WAS is a detailed survey that collects household-level data on households' income and wealth 
for Great Britain (England, Wales, and Scotland).

Key Features:
- Read and process WAS survey data from multiple waves (Rounds 1-8)
- Handle both household and individual level data
- Map standardized variable names from WAS to HFCS-compatible format
- Filter and clean survey responses
- Support for Stata (.dta) file format

The module supports reading various types of WAS data:
1. Person files: Personal characteristics, income, employment
2. Household files: Assets, liabilities, housing characteristics

Example:
    ```python
    from pathlib import Path
    from macro_data.readers.population_data.was_reader import WASReader

    # Read most recent WAS data for Great Britain in 2022
    # Automatically selects round 8 (2020-2022) since it's the most recent <= 2022
    was = WASReader.from_stata(
        country_name="United Kingdom",
        country_name_short="GB",
        year=2022,
        was_data_path=Path("path/to/was/data")
    )

    # Access household and individual data
    households = was.households_df
    individuals = was.individuals_df
    ```

Note:
    WAS data is already in GBP, so no currency conversion is needed.
"""

from pathlib import Path

import logging
import numpy as np
import pandas as pd

# Round-based person weight: variable name differs per round/wave (not a simple {round} template).
PERSON_WEIGHT_BY_SUFFIX = {
    "w1": "XS_wgtW1",
    "w2": "XS_calwgtW2",
    "w3": "W3xswgt",
    "w4": "W4xshhwgt",
    "w5": "W5xshhswgt",
    "r6": "R6xshhswgt",
    "r7": "R7xshhwgt",
    "r8": "R8xshhwgt",
}

# Person-file variables: placeholders {round} are replaced by variable suffix (w1..w5, r6..r8).
person_var_mapping = {
    "person{round}": "Person number",
    "CASE{round}": "Household identifier",
    "sex{round}": "Sex",
    "DVAge17{round}": "Grouped age (17 categories)",
    "edlevel{round}": "DV - Education level",
    "wrking{round}": "Whether working in reference week",
    "YInAc{round}": "Reason for economic inactivity",
    "YInAct{round}": "Reason for economic inactivity",  # Fallback when YInAc not found (WAS naming varies)
    "siccode{round}": "SICCODE",
    "sic_2digit{round}": "SICCODE 2-digit",
    
    # Income
    "DVGIEmp{round}": "Usual gross annual earnings for employees (main and second job)",   
    "DVGISE{round}": "Total Annual Gross self employed income (main and second job)",  
    "DVGrsRentAmtAnnual{round}": "DV - Annual amount (£) received from rental income",
    "dvrentamtannual{round}": "DV - Annual rental income (alternate)",  # Fallback when dvrentincamannual missing
    "RentAmt{round}": "DV - Annual rental income (alternate)",  # Second fallback when dvrentincamannual/dvrentamtannual missing
    "fincv{round}": "Total income in £ over last 12 months received in dividends, interest or return on investments",
    "DVNIINV{round}": "Approx interest received, dividends or return on investments",  # Fallback for fincv, banded 1-11
    "FSavAb{round}": "Savings in the past two years",  # Categorical 1-11, mapped via FSAVAB_BAND_TO_GBP

    # Property and business (person-level)
    "uvals{round}": "Value of second homes",
    "BworthB{round}": "Approximate value of share of business after deducting outstanding debts",
    "UNumHs{round}": "Number of second homes",
    "UNumHs{round}_i": "Number of Second Homes Imputed",
    "UNumHs{round}_iflag": "Second Homes Imputation Flag",
    "UBuyLet{round}": "number of buy to let properties",
    "UBuyLet{round}_i": "Buy to Let Properties Imputed",
    "UBuyLet{round}_iflag": "Buy to Let Imputation Flag",
    "hhldr{round}": "Whether owns or rents accomodation",  # Whether owns or rents accommodation
}

# Survey missing-value codes for rental income: -7 = not applicable → NaN; -9/-8/-6 = value unknown → nominal
RENTAL_INCOME_NA_CODES = [-7]  # Not applicable (no rental income)
RENTAL_INCOME_UNKNOWN_CODES = [-9, -8, -6]  # Receives rent but value unknown; impute 1000.01
RENTAL_INCOME_NOMINAL_IMPUTE = 12000.01  # Annual rental income; nominal for value-unknown codes

# DVNIINV: Approx interest/dividends/return – band codes 1–11 to midpoint GBP (annual)
# -7 = does not apply → NaN; -9/-8/-6 → 100.01
DVNIINV_BAND_TO_GBP = {
    1: 50,        # Less than £100
    2: 174.5,     # £100 to £249
    3: 374.5,     # £250 to £499
    4: 624.5,     # £500 to £749
    5: 874.5,     # £750 to £999
    6: 1499.5,    # £1,000 to £1,999
    7: 3499.5,    # £2,000 to £4,999
    8: 7499.5,    # £5,000 to £9,999
    9: 17499.5,   # £10,000 to £24,999
    10: 37499.5,  # £25,000 to £49,999
    11: 75000,    # £50,000 or more
}
FINCV_NA_CODES = [-7]
FINCV_UNKNOWN_CODES = [-9, -8, -6]
FINCV_NOMINAL_IMPUTE = 100.01

# FSavAb: Savings in the past two years – band codes 1–11 to midpoint GBP (two-year total)
FSAVAB_BAND_TO_GBP = {
    1: -12_500,   # -£10,000+
    2: -7_500,    # -£9,999 to -£5,000
    3: -3_000,    # -£4,999 to -£1,000
    4: -500,      # -£999 to -£1
    5: 0,         # £0
    6: 500,       # £1 to £999
    7: 3_000,     # £1,000 to £4,999
    8: 7_500,     # £5,000 to £9,999
    9: 17_500,    # £10,000 to £24,999
    10: 62_500,   # £25,000 to £99,999
    11: 125_000,  # £100,000+
}

household_var_mapping = {
    "CASE{round}": "Household identifier",
    "{round}xshhwgt": "Household weight",
    "hholdtype{round}": "DV - Type of household",
    "DVGrsRentAmtAnnual{round}_aggr": "Annual Household Income - Gross rental income",  
    #"DVNetRentAmtAnnual{round}_aggr": "Annual Household Income - Net rental income",  
    "DVGIINV{round}_aggr": "Annual Household Income - Gross investment income", 
    #"DVNIINV{round}_aggr": "Annual Household Income - Net investment income", 
    "DVGIPPen{round}_aggr": "Annual Household Income - Gross occupational or private pension", 
    "DVBenefitAnnual{round}_aggr": "Annual Household Income - Total benefits received",
    "Dvtotgir{round}": "Total gross regular household annual income",  
    "DVTotInc_AHC{round}": "Total net regular household annual income (after housing costs)",

   # Household Assets
    "hvalue{round}": "Current value of main residence",
    "DVHValue{round}": "Value of main residence",
    "DVHseVal{round}_sum": "Total value of other houses",
    "OthPropVal{round}_sum": "Total value of other property excluding main property",
    "DVProperty{round}": "Sum of all property values",
    "Dvtotvehval{round}": "Total value of all vehicles",
    "Allgd{round}": "Value of all household goods and collectables",
    "DVSaVal{round}_aggr": "Total value of savings accounts",
    "DVFFAssets{round}_aggr": "Total value of all formal financial assets",
    "DVFInvOtV{round}_aggr": "Value of other investments (formal financial assets)",
    "TOTPEN{round}_aggr": "Total value of individual pension wealth",
    "totalpen{round}_aggr": "Total value of individual pension wealth",  # Fallback when TOTPEN missing

    # Household Liabilities
    "Totmort{round}": "Total mortgage on main residence",  # Total mortgage on main residence
    "DVHseDebt{round}_sum": "Total debt houses not main residence",  # Total debt houses not main residence
    "OthMort{round}_sum": "Total property debt excluding main residence",  # Total property debt excluding main residence
    "TOTCSC{round}_aggr": "Hhold total outstanding credit/store/charge card balance",
    "TOTCSC{round}_SUM": "Hhold total outstanding credit/store/charge card balance",  # Fallback when _aggr missing

    "DBurdH{round}": "Burden from non-mortgage debt",  # Burden from non-mortgage debt
    
    # Housing Characteristics
    "ten1{round}": "Tenure Status of the Main Residence",
    "llord{round}": "Landlord",
    "dvrentpaid{round}": "How much is usual household rent", #annual
}

def get_var_mapping(variable_suffix: str, base_mapping: dict[str, str]) -> dict[str, str]:
    """
    Generate variable mapping for a specific WAS round/wave using the variable suffix.

    Parameters
    ----------
    variable_suffix : str
        The variable suffix ("w1", "w2", "w3", "w4", "w5", "r6", "r7", "r8")
    base_mapping : dict[str, str]
        Either person_var_mapping or household_var_mapping (source name -> standardized name).

    Returns
    -------
    dict[str, str]
        Variable mapping with {round} replaced by variable_suffix.
    """
    var_mapping = {}
    for was_var, hfcs_var in base_mapping.items():
        mapped_var = was_var.format(round=variable_suffix)
        var_mapping[mapped_var] = hfcs_var
    if base_mapping is person_var_mapping and variable_suffix in PERSON_WEIGHT_BY_SUFFIX:
        var_mapping[PERSON_WEIGHT_BY_SUFFIX[variable_suffix]] = "Round-based person weight"
    return var_mapping

# List of variables containing numerical values that need conversion to numeric
var_numerical = [
    # Income variables
    "Total gross regular household annual income",  # Total gross regular household annual income
    "Annual Household Income - Gross Employment income",  # Gross annual income from employment
    "Annual Household Income - Gross Self-Employed income",  # Gross annual self-employed income
    "DV - Annual amount (£) received from rental income",
    "DV - Annual rental income (alternate)",
    "Annual Household Income - Gross rental income",  # Gross rental income
    "Annual Household Income - Net rental income",  # Net rental income
    "Total income in £ over last 12 months received in dividends, interest or return on investments",
    "Approx interest received, dividends or return on investments",
    "Annual Household Income - Gross investment income",  # Gross investment income
    "Annual Household Income - Net investment income",  # Net investment income
    "Annual Household Income - Gross occupational or private pension",  # Annual Household Income - Gross occupational or private pension
    "Annual Household Income - Total benefits received",  # Total benefits received
    "Pensioner Benefits 1",
    "Total net regular household annual income (after housing costs)",  # Total net regular household annual income (after housing costs)
    "Savings in the past two years",
    "Round-based person weight",

    # Asset variables
    "Current value of main residence",  # Current value of main residence
    "Value of main residence",  # Alternative main residence value
    "Total value of other houses",  # Total value of other houses
    "Value of second homes",  # Value of second homes
    "Total value of other property excluding main property",  # Total value of other property excluding main property
    "Sum of all property values",  # Sum of all property values
    "Total value of all vehicles",  # Total value of all vehicles
    "Value of all household goods and collectables",  # Value of all household goods and collectables
    "Approximate value of share of business after deducting outstanding debts",  # Approximate value of share of business
    "Total value of savings accounts",  # Total value of savings accounts
    "Total value of all formal financial assets",  # Total value of formal financial assets (covers mutual funds, bonds, shares, managed accounts)
    "Value of other investments (formal financial assets)",  # Value of other investments
    "Total value of individual pension wealth",  # Total value of individual pension wealth
    "Number of second homes", # Number of second homes
    "Imputed Number of second homes", # Imputed Number of second homes
    "number of buy to let properties", # Number of buy to let properties
    "Imputed number of buy to let properties", # Imputed Number of buy to let properties
    
    # Liability variables
    "Burden of mortgage and other debt on household",  # Burden of mortgage and other debt on household
    "Total mortgage on main residence",  # Total mortgage on main residence
    "Total debt houses not main residence",  # Total debt houses not main residence
    "Total property debt excluding main residence",  # Total property debt excluding main residence
    "Hhold total outstanding credit/store/charge card balance",  # Hhold total outstanding credit/store/charge card balance
    "Burden from non-mortgage debt",  # Burden from non-mortgage debt
    
    # Housing variables
    "How much is usual household rent",  # How much is usual household rent
]


class WASReader:
    """
    A class for reading and processing Wealth and Assets Survey (WAS) data.

    This class handles the reading and initial processing of WAS data, including:
    - Loading survey waves 1-5 and rounds 6-8
    - Joining household and individual data
    - Standardizing variable names to HFCS-compatible format
    - Handling Stata (.dta) file format

    Parameters
    ----------
    country_name_short : str
        Two-letter country code (must be "GB" for Great Britain)
    individuals_df : pd.DataFrame
        DataFrame containing individual-level survey data
    households_df : pd.DataFrame
        DataFrame containing household-level survey data

    Attributes
    ----------
    country_name_short : str
        Two-letter country code (always "GB")
    individuals_df : pd.DataFrame
        Processed individual-level data
    households_df : pd.DataFrame
        Processed household-level data
    """

    def __init__(
        self,
        country_name_short: str,
        individuals_df: pd.DataFrame,
        households_df: pd.DataFrame,
    ):
        self.country_name_short = country_name_short
        self.individuals_df = individuals_df
        self.households_df = households_df

    @classmethod
    def from_stata(
        cls,
        country_name: str,
        country_name_short: str,
        year: int,
        was_data_path: Path,
        round_number: int | None = None,
    ) -> "WASReader":
        """
        Create a WASReader instance from Stata (.dta) files.

        This method reads and processes WAS survey files from Stata format, including:
        - Person files: Personal characteristics and income
        - Household files: Household assets and liabilities

        Parameters
        ----------
        country_name : str
            Full country name (e.g., "United Kingdom")
        country_name_short : str
            Two-letter country code (e.g., "GB")
        year : int
            Survey year
        was_data_path : Path
            Base path to WAS data files
        round_number : int | None, optional
            WAS round/wave number to read. If None, automatically loads the most recent dataset 
            with end year <= the specified year parameter (default: None)

        Returns
        -------
        WASReader
            Initialized reader with processed survey data

        Notes
        -----
        - Files are expected to be named was_round_X_person_eul_*.dta and was_round_X_hhold_eul_*.dta
          OR was_wave_X_person_eul_*.dta and was_wave_X_hhold_eul_*.dta
        - The method searches for both "round" and "wave" naming patterns
        - If round_number is None, automatically detects and loads the most recent dataset 
          available before or equal to the specified year
        - WAS data is already in GBP, so conversion is typically 1:1
        """
        import glob
        
        # Resolve the path to ensure it's absolute and correct
        was_data_path = Path(was_data_path).resolve()
        
        # Get configuration for this year (file pattern type, number, and variable suffix)
        if round_number is None:
            pattern_type, number, suffix = cls._get_was_config_for_year(was_data_path, year)
        else:
            # If round_number is explicitly provided, determine pattern type and suffix
            if round_number <= 5:
                pattern_type = "wave"
                suffix = f"w{round_number}"
            else:
                pattern_type = "round"
                suffix = f"r{round_number}"
            number = round_number
        
        # Build file paths based on pattern type
        person_path = str(was_data_path / f"was_{pattern_type}_{number}_person_eul_*.dta")
        household_path = str(was_data_path / f"was_{pattern_type}_{number}_hhold_eul_*.dta")
        
        # Find actual files matching the patterns
        person_files = glob.glob(person_path)
        household_files = glob.glob(household_path)
        
        if not person_files:
            raise FileNotFoundError(
                f"No person files found matching pattern: {person_path}"
            )
        if not household_files:
            raise FileNotFoundError(
                f"No household files found matching pattern: {household_path}"
            )
        
        individuals_df = cls.read_stata(
            path=person_files[0],
            country_name=country_name,
            country_name_short=country_name_short,
            year=year,
            variable_suffix=suffix,
            file_type="person",
        )
        households_df = cls.read_stata(
            path=household_files[0],
            country_name=country_name,
            country_name_short=country_name_short,
            year=year,
            variable_suffix=suffix,
            file_type="household",
        )

        return cls(
            country_name_short=country_name_short,
            individuals_df=individuals_df,
            households_df=households_df,
        )
    
    # Mapping of years to file pattern type and variable suffix
    YEAR_TO_WAS_CONFIG = {
        # Wave 1: 2006-2008
        2006: ("wave", 1, "w1"),
        2007: ("wave", 1, "w1"),
        2008: ("wave", 1, "w1"),
        # Wave 2: 2009-2010
        2009: ("wave", 2, "w2"),
        2010: ("wave", 2, "w2"),
        # Wave 3: 2011-2012
        2011: ("wave", 3, "w3"),
        2012: ("wave", 3, "w3"),
        # Wave 4: 2013-2014
        2013: ("wave", 4, "w4"),
        2014: ("wave", 4, "w4"),
        # Wave 5: 2015-2016
        2015: ("wave", 5, "w5"),
        2016: ("wave", 5, "w5"),
        # Round 6: 2017-2018
        2017: ("round", 6, "r6"),
        2018: ("round", 6, "r6"),
        # Round 7: 2019-2020
        2019: ("round", 7, "r7"),
        2020: ("round", 7, "r7"),
        # Round 8: 2021-2022
        2021: ("round", 8, "r8"),
        2022: ("round", 8, "r8"),
    }
    
    @staticmethod
    def _get_was_config_for_year(was_data_path: Path, year: int) -> tuple[str, int, str]:
        """
        Get the WAS configuration (file pattern type, number, and variable suffix) for a given year.
        
        Parameters
        ----------
        was_data_path : Path
            Base path to WAS data files (used for validation only)
        year : int
            Target year
            
        Returns
        -------
        tuple[str, int, str]
            A tuple of (pattern_type, number, suffix) where:
            - pattern_type: "wave" or "round" (for file naming)
            - number: The wave/round number (1-8)
            - suffix: The variable suffix ("w1", "w2", "w3", "w4", "w5", "r6", "r7", "r8")
            
        Raises
        ------
        ValueError
            If the year is not supported (not in YEAR_TO_WAS_CONFIG mapping)
        FileNotFoundError
            If no WAS data files are found in the specified path
        """
        # Check if year is in the mapping
        if year not in WASReader.YEAR_TO_WAS_CONFIG:
            supported_years = sorted(WASReader.YEAR_TO_WAS_CONFIG.keys())
            raise ValueError(
                f"Year {year} is not supported. Supported years: {min(supported_years)}-{max(supported_years)}"
            )
        
        pattern_type, number, suffix = WASReader.YEAR_TO_WAS_CONFIG[year]
        
        # Validate that files exist for this wave/round
        import glob
        was_data_path = Path(was_data_path).resolve()
        
        # Check for files based on pattern type
        if pattern_type == "round":
            file_pattern = str(was_data_path / f"was_round_{number}_*_eul_*.dta")
        else:  # pattern_type == "wave"
            file_pattern = str(was_data_path / f"was_wave_{number}_*_eul_*.dta")
        
        matching_files = glob.glob(file_pattern)
        
        if not matching_files:
            raise FileNotFoundError(
                f"No WAS data files found for {pattern_type} {number} in {was_data_path}. "
                f"Expected files matching: was_{pattern_type}_{number}_*_eul_*.dta"
            )
        
        return (pattern_type, number, suffix)

    @staticmethod
    def read_stata(
        path: Path | str,
        country_name: str,
        country_name_short: str,
        year: int,
        variable_suffix: str,
        file_type: str,
    ) -> pd.DataFrame:
        """
        Read and process a single WAS Stata (.dta) file.

        Uses person_var_mapping for person files and household_var_mapping for household files.

        Parameters
        ----------
        path : Path | str
            Path to the Stata file
        country_name : str
            Full country name
        country_name_short : str
            Two-letter country code for filtering
        year : int
            Survey year
        variable_suffix : str
            Variable suffix for mapping ("w1", "w2", "w3", "w4", "w5", "r6", "r7", "r8")
        file_type : str
            "person" or "household"; selects which variable mapping to use.

        Returns
        -------
        pd.DataFrame
            Processed DataFrame with standardized columns
        """
        base_mapping = (
            person_var_mapping if file_type == "person" else household_var_mapping
        )
        var_mapping = get_var_mapping(variable_suffix, base_mapping)

        df = pd.read_stata(path, preserve_dtypes=False, convert_categoricals=False)
        df_columns_lower = {col.lower(): col for col in df.columns}

        available_vars = []
        actual_column_mapping = {}
        matched_targets = set()

        # For rounds 5+, also try W{n} fallback when R{n} not found (WAS naming varies)
        alt_suffix = (
            f"w{variable_suffix[1:]}" if variable_suffix in ("r5", "r6", "r7", "r8") else None
        )

        for expected_var, mapped_name in var_mapping.items():
            if mapped_name in matched_targets:
                continue
            lookup_key = expected_var.lower()
            if lookup_key in df_columns_lower:
                actual_col = df_columns_lower[lookup_key]
                available_vars.append(actual_col)
                actual_column_mapping[actual_col] = mapped_name
                matched_targets.add(mapped_name)
            elif alt_suffix and variable_suffix.lower() in expected_var.lower():
                fallback_var = expected_var.replace(variable_suffix, alt_suffix)
                fallback_key = fallback_var.lower()
                if fallback_key in df_columns_lower:
                    actual_col = df_columns_lower[fallback_key]
                    available_vars.append(actual_col)
                    actual_column_mapping[actual_col] = mapped_name
                    matched_targets.add(mapped_name)

        _log_mapping_diagnostics(
            var_mapping=var_mapping,
            actual_column_mapping=actual_column_mapping,
            variable_suffix=variable_suffix,
            file_type=file_type,
        )

        df = df[available_vars].copy()
        df.rename(columns=actual_column_mapping, inplace=True)

        if file_type == "person" and "Person number" in df.columns:
            df.set_index("Person number", inplace=True)

        var_numerical_union = [v for v in var_numerical if v in df.columns]
        for col in var_numerical_union:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        if file_type == "person":
            _apply_rental_income_missing_codes(df)
            _apply_rental_income_fallback(df)
            _apply_investment_income_missing_codes(df)
            _apply_investment_income_fallback(df)
        return df


# Pairs of standard names that are logically interchangeable: if either member is
# present in the .dta file, the mapped data is effectively available. Downstream
# code (``_apply_rental_income_fallback`` / ``_apply_investment_income_fallback``)
# consolidates the pair into the primary name after reading. Used by
# ``_log_mapping_diagnostics`` to avoid false-positive "missing" warnings.
LOGICAL_FALLBACK_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "DV - Annual amount (£) received from rental income",
        "DV - Annual rental income (alternate)",
    ),
    (
        "Total income in £ over last 12 months received in dividends, interest or return on investments",
        "Approx interest received, dividends or return on investments",
    ),
    ("SICCODE", "SICCODE 2-digit"),
)


def _log_mapping_diagnostics(
    var_mapping: dict[str, str],
    actual_column_mapping: dict[str, str],
    variable_suffix: str,
    file_type: str,
) -> None:
    """
    Emit alias- and pair-aware diagnostics for a WAS Stata read.

    - INFO (one line per fallback actually used): a non-primary source variable
      (either a same-standard-name alias, e.g. YInAct in place of YInAc, or an
      R↔W suffix fallback) was used because the primary was absent.
    - WARNING (single line, only if non-empty): standard variables with no
      available source after considering aliases AND ``LOGICAL_FALLBACK_PAIRS``.

    This replaces the previous blanket "missing N source variables" warning,
    which over-reported by flagging every absent alias even when a sibling
    source covered the same standard name.
    """
    logger = logging.getLogger(__name__)

    primary_by_standard: dict[str, str] = {}
    for source, standard in var_mapping.items():
        primary_by_standard.setdefault(standard, source)

    matched_standards = set(actual_column_mapping.values())

    for actual_col, standard in actual_column_mapping.items():
        primary = primary_by_standard[standard]
        if actual_col.lower() != primary.lower():
            logger.info(
                "WAS reader: fallback used for standard '%s' (%s, suffix '%s') — "
                "sourced from '%s' because primary '%s' is absent.",
                standard, file_type, variable_suffix, actual_col, primary,
            )

    unavailable_standards: list[str] = []
    all_standards = dict.fromkeys(var_mapping.values())
    for standard in all_standards:
        if standard in matched_standards:
            continue
        paired_partner = next(
            (
                b if standard == a else a
                for a, b in LOGICAL_FALLBACK_PAIRS
                if standard in (a, b)
            ),
            None,
        )
        if paired_partner is not None and paired_partner in matched_standards:
            continue
        unavailable_standards.append(standard)

    if unavailable_standards:
        logger.warning(
            "WAS reader: %d mapped variable(s) unavailable for suffix '%s' (%s): %s",
            len(unavailable_standards), variable_suffix, file_type,
            ", ".join(unavailable_standards[:50]),
        )


def _apply_rental_income_missing_codes(df: pd.DataFrame) -> None:
    """Set -7 to NaN (not applicable); -9/-8/-6 to 12000.01 (receives rent, value unknown)."""
    rental_cols = [
        "DV - Annual amount (£) received from rental income",
        "DV - Annual rental income (alternate)",
    ]
    for col in rental_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .replace(RENTAL_INCOME_NA_CODES, np.nan)
                .replace(RENTAL_INCOME_UNKNOWN_CODES, RENTAL_INCOME_NOMINAL_IMPUTE)
            )


def _apply_rental_income_fallback(df: pd.DataFrame) -> None:
    """Use dvrentamtannual or RentAmt (alternate) when dvrentincamannual is missing."""
    primary = "DV - Annual amount (£) received from rental income"
    alternate = "DV - Annual rental income (alternate)"
    if alternate in df.columns:
        if primary not in df.columns:
            df.rename(columns={alternate: primary}, inplace=True)
        else:
            missing = df[primary].isna()
            if missing.any():
                df.loc[missing, primary] = df.loc[missing, alternate]
            df.drop(columns=[alternate], inplace=True)


def _apply_investment_income_missing_codes(df: pd.DataFrame) -> None:
    """Set -7 to NaN; -9/-8/-6 to 100.01. For DVNIINV, map bands 1-11 to GBP midpoints."""
    primary = "Total income in £ over last 12 months received in dividends, interest or return on investments"
    alternate = "Approx interest received, dividends or return on investments"
    for col in [primary, alternate]:
        if col not in df.columns:
            continue
        df[col] = (
            df[col]
            .replace(FINCV_NA_CODES, np.nan)
            .replace(FINCV_UNKNOWN_CODES, FINCV_NOMINAL_IMPUTE)
        )
    if alternate in df.columns:
        mask = df[alternate].isin(DVNIINV_BAND_TO_GBP.keys())
        mapped = df[alternate].map(DVNIINV_BAND_TO_GBP)
        df[alternate] = df[alternate].astype(float)
        df.loc[mask, alternate] = mapped[mask]


def _apply_investment_income_fallback(df: pd.DataFrame) -> None:
    """Use DVNIINV (alternate) when fincv is missing."""
    primary = "Total income in £ over last 12 months received in dividends, interest or return on investments"
    alternate = "Approx interest received, dividends or return on investments"
    if alternate in df.columns:
        if primary not in df.columns:
            df.rename(columns={alternate: primary}, inplace=True)
        else:
            missing = df[primary].isna()
            if missing.any():
                df.loc[missing, primary] = df.loc[missing, alternate]
            df.drop(columns=[alternate], inplace=True)
