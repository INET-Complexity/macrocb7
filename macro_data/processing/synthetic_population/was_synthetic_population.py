import logging
from typing import Optional

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

from macro_data.configuration.countries import Country
from macro_data.processing.synthetic_population.was_household_tools import (
    set_household_housing_data,
    set_household_types,
)
from macro_data.processing.synthetic_population.was_individual_tools import (
    process_individual_data,
)
from macro_data.processing.synthetic_population.synthetic_population import (
    SyntheticPopulation,
    default_target_investment,
)
from macro_data.processing.synthetic_population.utils import (
    ensure_minimum_workers_in_industries,
)
from macro_data.readers.default_readers import DataReaders
from macro_data.readers.exogenous_data import ExogenousCountryData
from macro_data.readers.population_data.was_reader import FSAVAB_BAND_TO_GBP
from macro_data.util.imputation import apply_iterative_imputer
from macro_data.util.regressions import fit_linear

# WAS-specific column restrictions - using standard column names (matching HFCS and households.py expectations)
RESTRICT_COLS = [
    "Type",
    "Corresponding Individuals ID",
    "Corresponding Bank ID",
    "Corresponding Inhabited House ID",
    "Corresponding Renters",
    "Corresponding Property Owner",
    "Corresponding Additionally Owned Houses ID",
    "Income",
    "Investment",
    "Employee Income",
    "Regular Social Transfers",
    "Rental Income from Real Estate",
    "Income from Financial Assets",
    "Saving Rate",
    "Rent Paid",
    "Rent Imputed",
    "Wealth",
    "Net Wealth",
    "Wealth in Real Assets",
    "Value of the Main Residence",
    "Value of other Properties",
    "Wealth Other Real Assets",
    "Wealth in Deposits",
    "Wealth in Other Financial Assets",
    "Wealth in Financial Assets",
    "Outstanding Balance of HMR Mortgages",
    "Outstanding Balance of Mortgages on other Properties",
    "Outstanding Balance of other Non-Mortgage Loans",
    "Debt",
    "Debt Installments",
    "Tenure Status of the Main Residence",
    "Landlord",
    "Number of Properties other than Household Main Residence",
    "Number of second homes",
    "Number of buy to let properties",
    "Consumption",
]

class SyntheticWASPopulation(SyntheticPopulation):
    """
    A class representing a synthetic population generated from WAS (Wealth and Assets Survey) data.

    This class extends the base SyntheticPopulation class to handle WAS-specific data processing,
    including UK-specific household characteristics, wealth patterns, and housing data.
    
    Note: WAS data is UK-specific. While the interface maintains country_name parameters for
    compatibility with the base class, all instances will use UK data regardless of input.

    Attributes:
        country_name (str): Always "United Kingdom" (hardcoded for WAS data).
        country_name_short (str): Always "GB" (hardcoded for WAS data).
        scale (int): The scale of the population.
        year (int): The year of the population data.
        industries (list[str]): The list of industries.
        individual_data (pd.DataFrame): The DataFrame containing individual data.
        household_data (pd.DataFrame): The DataFrame containing household data.
        social_housing_rent (float): The rent for social housing.
        coefficient_fa_income (float): The coefficient for FA income.
        consumption_weights (np.ndarray): The array of consumption weights.
        consumption_weights_by_income (np.ndarray): The array of consumption weights by income.

    Methods:
        from_readers(cls, readers, country_name, country_name_short, scale, year, industry_data, industries, total_unemployment_benefits, rent_as_fraction_of_unemployment_rate, n_quantiles=5):
            Creates a SyntheticWASPopulation instance from data readers. Note: country_name parameters
            are maintained for interface compatibility but only UK data will be used.

        restrict(self):
            Restricts the household data to selected columns.

        compute_household_wealth(self):
            Computes the wealth-related fields in the household data.

        compute_household_income(self, total_social_transfers):
            Computes the income-related fields in the household data.

        set_household_housing_data(self, rent_as_fraction_of_unemployment_rate, unemployment_benefits_by_capita):
            Sets the housing-related fields in the household data.
    """

    def __init__(
        self,
        country_name: str,
        country_name_short: str,
        scale: int,
        year: int,
        industries: list[str],
        individual_data: pd.DataFrame,
        household_data: pd.DataFrame,
        social_housing_rent: float,
        coefficient_fa_income: float,
        consumption_weights: np.ndarray,
        consumption_weights_by_income: np.ndarray,
        investment: np.ndarray,
    ):
        # WAS data is UK-specific, so UK values hardcoded regardless of input
        uk_country_name = "GBR"
        uk_country_name_short = "GB"
        
        saving_rates_model = LinearRegression()
        social_transfers_model = LinearRegression()
        wealth_distribution_model = LinearRegression()
        super().__init__(
            uk_country_name,
            uk_country_name_short,
            scale,
            year,
            industries,
            individual_data,
            household_data,
            social_housing_rent,
            coefficient_fa_income,
            consumption_weights,
            consumption_weights_by_income,
            investment,
            saving_rates_model,
            social_transfers_model,
            wealth_distribution_model,
        )

    @classmethod
    def from_readers(
        cls,
        readers: DataReaders,
        country_name: Country,
        country_name_short: str,
        scale: int,
        year: int,
        quarter: int,
        industry_data: dict[str, pd.DataFrame],
        industries: list[str],
        total_unemployment_benefits: float,
        exogenous_data: ExogenousCountryData,
        rent_as_fraction_of_unemployment_rate: float = 0.25,
        n_quantiles: int = 5,
        population_ratio: float = 1.0,
        proxied_country: str | Country = None,
        yearly_factor: float = 4.0,
    ) -> "SyntheticWASPopulation":
        """
        Creates a synthetic population from WAS data readers.
        
        Note: WAS data is UK-specific. The country_name parameter is maintained for interface
        compatibility but only UK/GBR data will be used regardless of the input.

        Args:
            cls: The class object.
            readers (DataReaders): The data readers object.
            country_name (Country): The country object (should be UK/GBR for WAS data).
            country_name_short (str): The short name of the country (ignored, UK used internally).
            scale (int): The scaling factor.
            year (int): The year.
            quarter (int): The quarter.
            industry_data (dict[str, pd.DataFrame]): The industry data.
            industries (list[str]): The list of industries.
            total_unemployment_benefits (float): The total unemployment benefits.
            exogenous_data (ExogenousCountryData): The exogenous data.
            rent_as_fraction_of_unemployment_rate (float): The rent as fraction of unemployment rate.
            n_quantiles (int): The number of quantiles.
            population_ratio (float): The population ratio.
            proxied_country (str | Country): The proxied country.
            yearly_factor (float): The yearly factor.

        Returns:
            SyntheticWASPopulation: The synthetic population.
        """
        # WAS data is UK-specific - hardcode UK country for data retrieval
        uk_country = Country.UNITED_KINGDOM  # Use UNITED_KINGDOM enum value for UK
        
        # Get WAS data for UK (regardless of input country_name)
        # Try looking up by Country object first
        was_reader = readers.was.get(uk_country)
        
        # If not found, try to find any Country object in the dictionary that represents UK
        if was_reader is None:
            for country_key in readers.was.keys():
                if (hasattr(country_key, 'value') and country_key.value == "GBR") or \
                   (hasattr(country_key, 'to_two_letter_code') and country_key.to_two_letter_code() == "GB"):
                    was_reader = readers.was[country_key]
                    break
        
        if was_reader is None:
            raise ValueError(f"No WAS data available for UK (WAS is UK-specific)")

        # Get household and individual data from WAS
        households_df = was_reader.households_df.copy()
        individuals_df = was_reader.individuals_df.copy()
        
        # Debug: Check raw WAS data values - all variables needed to run the script
        def _check_cols(df: pd.DataFrame, cols: list[str], label: str) -> None:
            print(f"\nDEBUG WAS: {label} shape: {df.shape}")
            for col in cols:
                if col in df.columns:
                    non_zero = (df[col] != 0).sum()
                    non_na = df[col].notna().sum()
                    mean_val = df[col].mean() if non_na > 0 else 0
                    print(f"DEBUG WAS:   {col}: {non_na} non-NA, {non_zero} non-zero, mean={mean_val:,.0f}")
                else:
                    print(f"DEBUG WAS:   {col}: COLUMN NOT FOUND")

        key_cols_household = [
            # Identity / linking
            "Household identifier",
            # Wealth – assets
            "Value of main residence",
            "Total value of other houses",
            "Total value of savings accounts",
            "Total value of all formal financial assets",
            "Other Assets",
            "Total value of individual pension wealth",
            # Wealth – liabilities
            "Total mortgage on main residence",
            "Total debt houses not main residence",
            "Total property debt excluding main residence",
            "Hhold total outstanding credit/store/charge card balance",
            "Outstanding Balance of other Non-Mortgage Loans",
            # Income
            "Total gross regular household annual income",
            "Total net regular household annual income (after housing costs)",
            "Annual Household Income - Gross rental income",
            "Annual Household Income - Gross investment income",
            "Annual Household Income - Total benefits received",
            # Housing
            "Tenure Status of the Main Residence",
            "Landlord",
            "How much is usual household rent",
        ]
        key_cols_individual = [
            # Identity / linking
            "Person number",
            "Household identifier",
            # Demographics
            "Sex",
            "Grouped age (17 categories)",
            "Age",
            "DV - Education level",
            # Employment
            "Whether working in reference week",
            "Reason for economic inactivity",
            "SICCODE",
            "SICCODE 2-digit",
            "Employment Industry",
            # Income
            "Usual gross annual earnings for employees (main and second job)",
            "Total Annual Gross self employed income (main and second job)",
            # Property / savings (for aggregation)
            "Number of second homes",
            "number of buy to let properties",
            "Savings in the past two years",
        ]
        print(f"\nDEBUG WAS: ALL raw household columns: {list(households_df.columns)}")
        _check_cols(households_df, key_cols_household, "Household data")
        print(f"\nDEBUG WAS: ALL raw individual columns: {list(individuals_df.columns)}")
        _check_cols(individuals_df, key_cols_individual, "Individual data")

        # Get unemployment and participation rates from labour stats
        unemployment_rate = exogenous_data.labour_stats.loc[f"{year}-Q{quarter}", "Unemployment Rate (Value)"].iloc[0]
        participation_rate = exogenous_data.labour_stats.loc[f"{year}-Q{quarter}", "Participation Rate (Value)"].iloc[0]

        # Convert grouped age to continuous age if needed
        if "Grouped age (17 categories)" in individuals_df.columns and "Age" not in individuals_df.columns:
            # Map WAS 17-category age groups to continuous ages
            # Categories typically represent 5-year age bands: 0-4, 5-9, 10-14, ..., 75-79, 80+
            def convert_grouped_age_to_continuous(grouped_age):
                """Convert WAS grouped age categories to continuous ages."""
                if pd.isna(grouped_age):
                    return np.nan
                
                # WAS uses 17 age categories (typically 5-year bands up to 80+)
                # Map category number to midpoint of age range
                age_midpoints = {
                    1: 2.5,    # 0-4
                    2: 7.5,    # 5-9
                    3: 12.5,   # 10-14
                    4: 17.5,   # 15-19
                    5: 22.5,   # 20-24
                    6: 27.5,   # 25-29
                    7: 32.5,   # 30-34
                    8: 37.5,   # 35-39
                    9: 42.5,   # 40-44
                    10: 47.5,  # 45-49
                    11: 52.5,  # 50-54
                    12: 57.5,  # 55-59
                    13: 62.5,  # 60-64
                    14: 67.5,  # 65-69
                    15: 72.5,  # 70-74
                    16: 77.5,  # 75-79
                    17: 85.0,  # 80+ (using 85 as midpoint estimate)
                }
                
                # If it's already a numeric value, use it directly
                if isinstance(grouped_age, (int, float)):
                    category = int(grouped_age)
                    if category in age_midpoints:
                        # Add some randomness within the 5-year band for realism
                        base_age = age_midpoints[category]
                        if category == 17:  # 80+ category, use wider range
                            return base_age + np.random.uniform(-5, 10)
                        else:
                            return base_age + np.random.uniform(-2.5, 2.5)
                
                return np.nan
            
            individuals_df["Age"] = individuals_df["Grouped age (17 categories)"].apply(convert_grouped_age_to_continuous)
        
        # Ensure Age column exists (rename if present with different name, or create if missing)
        if "Age" not in individuals_df.columns:
            # Check for other possible age column names
            age_cols = [col for col in individuals_df.columns if "age" in col.lower() and "grouped" not in col.lower()]
            if age_cols:
                individuals_df["Age"] = individuals_df[age_cols[0]]
            else:
                # If no age column found, create one with NaN values (will be filled later)
                individuals_df["Age"] = np.nan

        # Map WAS column names to expected names for individual processing
        column_mapping = {
            "Sex": "Gender",
            "DV - Education level": "Education",
            "Whether working in reference week": "Labour Status",
            "SICCODE": "Employment Industry",
            "Usual gross annual earnings for employees (main and second job)": "Employee Income",
            "Total Annual Gross self employed income (main and second job)": "Self-Employment Income Total",
            "Household identifier": "HID",
            "Number of second homes": "Number of second homes",
            "number of buy to let properties": "number of buy to let properties",
        }
        
        # Apply column mappings (only if source column exists and target doesn't)
        for was_col, expected_col in column_mapping.items():
            if was_col in individuals_df.columns and expected_col not in individuals_df.columns:
                individuals_df[expected_col] = individuals_df[was_col]

        # Fallback: use SICCODE 2-digit when full SICCODE is missing for Employment Industry
        if "SICCODE 2-digit" in individuals_df.columns:
            if "Employment Industry" not in individuals_df.columns:
                individuals_df["Employment Industry"] = individuals_df["SICCODE 2-digit"]
            else:
                missing = individuals_df["Employment Industry"].isna()
                if missing.any():
                    individuals_df.loc[missing, "Employment Industry"] = individuals_df.loc[
                        missing, "SICCODE 2-digit"
                    ]

        # Ensure HID is set from Household identifier if needed
        if "HID" not in individuals_df.columns:
            if "Household identifier" in individuals_df.columns:
                individuals_df["HID"] = individuals_df["Household identifier"]
            else:
                # Create sequential HIDs if no household identifier available
                individuals_df["HID"] = range(len(individuals_df))
        
        # Ensure all required columns exist (initialize with defaults if missing)
        required_columns = {
            "Gender": 1,  # Default to male (1=male, 2=female)
            "Age": np.nan,  # Already handled above
            "Education": np.nan,
            "Labour Status": 2,  # Default to unemployed (1=employed, 2=unemployed, 3=inactive, 4=student)
            "Employee Income": 0.0,
            "Self-Employment Income Total": 0.0,  # Self-employment income
            "Employment Industry": np.nan,
            "Activity Status": np.nan,  # Will be set during processing
            "Income from Unemployment Benefits": 0.0,  # Will be set during processing
            "Income": 0.0,  # Needed by rate-adjustment functions; recomputed later
        }
        
        for col, default_val in required_columns.items():
            if col not in individuals_df.columns:
                individuals_df[col] = default_val
        
        # Ensure numeric columns are numeric type
        numeric_cols = [
            "Age", "Education", "Labour Status", "Employee Income", "Self-Employment Income Total",
            "Activity Status", "Income", "Income from Unemployment Benefits", "Reason for economic inactivity",
        ]
        for col in numeric_cols:
            if col in individuals_df.columns:
                individuals_df[col] = pd.to_numeric(individuals_df[col], errors="coerce")
        
        # Map working status to labour status codes if needed
        # WAS "Whether working in reference week" typically: 1 = working, 2 = not working
        # Expected Labour Status: 1 = employed, 2 = unemployed, 3 = inactive, 4 = student
        if "Labour Status" in individuals_df.columns:
            # Convert WAS working status (1=working, 2=not working) to Labour Status codes
            # Only update if values are in WAS format (1 or 2)
            unique_vals = individuals_df["Labour Status"].dropna().unique()
            if set(unique_vals).issubset({1, 2}) and not set(unique_vals).issubset({1, 2, 3, 4}):
                # Map WAS format: 1 -> 1 (employed), 2 -> 2 (unemployed)
                individuals_df["Labour Status"] = individuals_df["Labour Status"].replace({1: 1, 2: 2})

        # Aggregate Number of Properties from individuals before process_individual_data drops these columns
        _hid = "HID" if "HID" in individuals_df.columns else "Corresponding Household ID"
        _sh, _btl = "Number of second homes", "number of buy to let properties"
        second_by_hid: pd.Series | None = None
        btl_by_hid: pd.Series | None = None
        if _sh in individuals_df.columns and _btl in individuals_df.columns:
            # WAS uses negative special codes for missing/not-applicable; do not treat them as true counts.
            individuals_df[_sh] = pd.to_numeric(individuals_df[_sh], errors="coerce").fillna(0).clip(lower=0)
            individuals_df[_btl] = pd.to_numeric(individuals_df[_btl], errors="coerce").fillna(0).clip(lower=0)
            _agg = individuals_df.groupby(_hid)[[_sh, _btl]].sum()
            prop_total_by_hid = _agg[_sh].fillna(0) + _agg[_btl].fillna(0)
            second_by_hid = _agg[_sh].fillna(0)
            btl_by_hid = _agg[_btl].fillna(0)
        else:
            prop_total_by_hid = None

        # FSavAb → GBP per person, max per household (must run before process_individual_data drops columns)
        two_year_savings_by_hid: pd.Series | None = None
        _sav = "Savings in the past two years"
        if _sav in individuals_df.columns and "HID" in individuals_df.columns:
            _codes = pd.to_numeric(individuals_df[_sav], errors="coerce")
            _gbp = _codes.map(
                lambda c: FSAVAB_BAND_TO_GBP.get(int(c), 0)
                if pd.notna(c) and 1 <= c <= 11
                else 0
            )
            two_year_savings_by_hid = individuals_df.assign(_gbp=_gbp).groupby("HID")["_gbp"].max()

        # Reset index to 0, 1, 2, ... so positional indices from np.flatnonzero match .iloc/.loc
        individuals_df = individuals_df.reset_index(drop=True)

        # Process individual data with WAS-specific tools
        individuals_df = process_individual_data(
            individual_data=individuals_df,
            industries=industries,
            scale=scale,
            total_unemployment_benefits=total_unemployment_benefits,
            unemployment_rate=unemployment_rate,
            participation_rate=participation_rate,
            n_firms_by_industry=industry_data["industry_vectors"]["Number of Firms"].values,
        )

        # Ensure minimum workers in industries
        individuals_df = ensure_minimum_workers_in_industries(individuals_df, len(industries))

        # Benefits base used for social_housing_rent and the rent floor.
        # Matches hfcs_synthetic_population.py: divide total benefits by the number
        # of unemployed individuals (not the total population).
        n_unemployed = int(np.sum(individuals_df["Activity Status"] == 2))
        if n_unemployed <= 0:
            logging.warning(
                "WAS: no unemployed individuals detected (Activity Status == 2); "
                "falling back to scale=%d as divisor for unemployment benefits.",
                scale,
            )
            unemployment_benefits_per_unemployed = total_unemployment_benefits / max(scale, 1)
        else:
            unemployment_benefits_per_unemployed = total_unemployment_benefits / n_unemployed

        # Initialize required household columns before processing
        if "Type" not in households_df.columns:
            households_df["Type"] = np.nan
        
        # Ensure household has HID column for linking
        if "Household identifier" in households_df.columns:
            if "HID" not in households_df.columns:
                households_df["HID"] = households_df["Household identifier"]
        
        # Create mapping from HID to list of individual indices
        if "Corresponding Individuals ID" not in households_df.columns:
            # Group individuals by household
            individuals_df_reset = individuals_df.reset_index()  # Reset index to get positional indices
            if "HID" in individuals_df_reset.columns:
                household_to_individuals = individuals_df_reset.groupby("HID").apply(
                    lambda x: x.index.tolist()
                ).to_dict()
                households_df["Corresponding Individuals ID"] = households_df["HID"].map(
                    household_to_individuals
                ).fillna("").apply(lambda x: x if isinstance(x, list) else [])
            else:
                # If no HID mapping, create sequential mapping
                households_df["Corresponding Individuals ID"] = [
                    [i] for i in range(len(individuals_df))
                ][:len(households_df)]

        # Set household types using WAS-specific tools
        households_df = set_household_types(households_df, individuals_df)

        # Map WAS household column names to expected names and initialize missing columns
        # WAS tenure: 1=own outright, 2=buying with mortgage, 3=shared ownership, 4=rent, 5=rent-free, 6=squatting
        # WAS landlord (for renters): 1=local authority, 2=housing association (social); 3–7=private/other
        has_rent_data = "How much is usual household rent" in households_df.columns
        household_column_mapping = {
            "Tenure Status of the Main Residence": "Tenure",
            "How much is usual household rent": "Rent Paid",
            "Value of main residence": "Value of the Main Residence",
            "Total value of other houses": "Value of other Properties",
            "Annual Household Income - Gross rental income": "Rental Income from Real Estate",
            "Total gross regular household annual income": "Income",
            "Total net regular household annual income (after housing costs)": "Income after housing",
            "Savings in the past two years": "Two-Year Savings",
        }

        # Two-Year Savings from pre-aggregated FSavAb (individuals_df no longer has person-level savings here)
        if two_year_savings_by_hid is not None and "Two-Year Savings" not in households_df.columns:
            if "HID" in households_df.columns:
                households_df["Two-Year Savings"] = households_df["HID"].map(two_year_savings_by_hid).fillna(0)

        # Apply household column mappings
        for was_col, expected_col in household_column_mapping.items():
            if was_col in households_df.columns and expected_col not in households_df.columns:
                households_df[expected_col] = households_df[was_col]
        
        # Initialize required household columns with defaults if missing
        required_household_columns = {
            "Tenure": 1,  # WAS: 1=own outright, 2=mortgage, 3=shared ownership, 4=rent, 5=rent-free, 6=squatting
            "Rent Paid": 0.0,
            "Value of the Main Residence": 0.0,
            "Number of Properties other than Household Main Residence": 0,
            "Value of other Properties": 0.0,
            "Rental Income from Real Estate": 0.0,
            "Income": 0.0,
            "Outstanding Balance of Mortgages on other Properties": 0.0,
        }
        
        for col, default_val in required_household_columns.items():
            if col not in households_df.columns:
                households_df[col] = default_val

        # Overwrite Number of Properties with aggregated individual data (used by set_household_housing_data)
        if prop_total_by_hid is not None:
            hhid = "HID" if "HID" in households_df.columns else "Household identifier"
            if hhid in households_df.columns:
                households_df["Number of Properties other than Household Main Residence"] = (
                    households_df[hhid].map(prop_total_by_hid).fillna(0).astype(int)
                )
                if second_by_hid is not None and btl_by_hid is not None:
                    households_df["Number of second homes"] = (
                        households_df[hhid].map(second_by_hid).fillna(0).astype(int)
                    )
                    households_df["number of buy to let properties"] = (
                        households_df[hhid].map(btl_by_hid).fillna(0).astype(int)
                    )
            else:
                logging.warning(
                    "WAS housing: household identifier column is missing in household data; "
                    "cannot map individual property counts to households."
                )
        
        # Ensure numeric columns are numeric
        household_numeric_cols = [
            "Tenure", "Tenure Status of the Main Residence", "Landlord", "Rent Paid", "Value of the Main Residence",
            "Number of Properties other than Household Main Residence",
            "Number of second homes", "number of buy to let properties",
            "Value of other Properties", "Rental Income from Real Estate",
            "Employee Income", "Regular Social Transfers", "Income from Financial Assets",
            "Wealth in Deposits", "Outstanding Balance of HMR Mortgages",
            "Outstanding Balance of Mortgages on other Properties", "Income",
            "Income after housing", "Two-Year Savings",
        ]

        for col in household_numeric_cols:
            if col in households_df.columns:
                households_df[col] = pd.to_numeric(households_df[col], errors="coerce")
                if col == "Number of Properties other than Household Main Residence":
                    households_df[col] = households_df[col].fillna(0).astype(int)

        # Detect renter tenure code from landlord responses if available.
        # Landlord 1-7 indicates a renter relationship in WAS.
        detected_renter_codes = (4,)
        if "Tenure" in households_df.columns and "Landlord" in households_df.columns:
            landlord = pd.to_numeric(households_df["Landlord"], errors="coerce")
            tenure = pd.to_numeric(households_df["Tenure"], errors="coerce")
            landlord_renter_mask = landlord.isin([1, 2, 3, 4, 5, 6, 7])
            candidate_codes = (
                tenure.loc[landlord_renter_mask].dropna().astype(int).value_counts().index.tolist()
            )
            if candidate_codes:
                detected_renter_codes = tuple(sorted(set(candidate_codes)))
                logging.warning(
                    "WAS tenure detection: inferred renter tenure codes from Landlord values: %s",
                    detected_renter_codes,
                )
            else:
                logging.warning(
                    "WAS tenure detection: no valid Landlord 1-7 rows found; using default renter code (4)."
                )

        # Fallback rent paid when no rent column in source data
        if not has_rent_data:
            tenure = pd.to_numeric(households_df["Tenure"], errors="coerce").fillna(1)
            income = households_df["Income"].fillna(0)
            social_housing_rent = (
                rent_as_fraction_of_unemployment_rate * unemployment_benefits_per_unemployed
            )
            # Renters: social (landlord 1-2) use social_housing_rent; private use 0.3 * income
            is_renter = tenure.isin(detected_renter_codes)
            if "Landlord" in households_df.columns:
                landlord = pd.to_numeric(households_df["Landlord"], errors="coerce")
                is_social_renter = is_renter & landlord.isin([1, 2])
            else:
                is_social_renter = pd.Series(False, index=households_df.index)
            is_private_renter = is_renter & ~is_social_renter
            households_df.loc[:, "Rent Paid"] = 0.0
            households_df.loc[is_social_renter, "Rent Paid"] = social_housing_rent
            households_df.loc[is_private_renter, "Rent Paid"] = (0.3 * income).loc[is_private_renter]
            logging.info(
                "WAS: no rent column; applied fallback with renter codes=%s: social renters=%d, private renters=%d, owners/other=0",
                detected_renter_codes,
                int(is_social_renter.sum()),
                int(is_private_renter.sum()),
            )
            if int((households_df["Rent Paid"] > 0).sum()) == 0:
                logging.warning(
                    "WAS fallback rent: all Rent Paid values are zero after fallback. "
                    "Check tenure coding and landlord coding for this wave."
                )

        # Per-household adult count (age >= 18), matching the runtime definition in
        # households.py so the t=0 social-rent floor uses the same multiplier as t=1.
        _ind_ages = pd.to_numeric(individuals_df["Age"], errors="coerce").fillna(0).to_numpy()
        hh_adult_count = households_df["Corresponding Individuals ID"].apply(
            lambda ids: int(np.sum(_ind_ages[np.asarray(ids, dtype=int)] >= 18))
            if isinstance(ids, (list, np.ndarray)) and len(ids) > 0
            else 0
        )

        # Set housing data using WAS-specific tools.
        # ``unemployment_benefits_by_capita`` is misnamed in the HFCS tool signature:
        # it is actually benefits per unemployed individual (see hfcs_synthetic_population.py).
        households_df = set_household_housing_data(
            household_data=households_df,
            scale=scale,
            rent_as_fraction_of_unemployment_rate=rent_as_fraction_of_unemployment_rate,
            unemployment_benefits_by_capita=unemployment_benefits_per_unemployed,
            skip_rent_floor=not has_rent_data,
            renter_codes=detected_renter_codes,
            hh_adult_count=hh_adult_count,
        )

        # Convert WAS tenure to HFCS codes for downstream compatibility
        # HFCS: 1=own, 2=part own, 3=private rent, 4=free use, -1=social rent
        _t = pd.to_numeric(households_df["Tenure"], errors="coerce").fillna(1)
        was_to_hfcs = {1: 1, 2: 2, 3: 2, 4: 3, 5: 4, 6: 4}
        hfcs_tenure = _t.map(lambda x: was_to_hfcs.get(int(x), 1))
        # Enforce landlord-based social/private split when available:
        # llord 1-2 => social (-1), llord 3-7 => private renter (3)
        if "Landlord" in households_df.columns:
            _ll = pd.to_numeric(households_df["Landlord"], errors="coerce")
            social_mask = _ll.isin([1, 2])
            private_mask = _ll.isin([3, 4, 5, 6, 7])
            hfcs_tenure = hfcs_tenure.astype(float)
            hfcs_tenure.loc[social_mask] = -1
            hfcs_tenure.loc[private_mask] = 3
            logging.info(
                "WAS tenure mapping from Landlord: social=%d (llord 1-2), private=%d (llord 3-7).",
                int(social_mask.sum()),
                int(private_mask.sum()),
            )
        households_df["Tenure"] = hfcs_tenure
        if "Tenure Status of the Main Residence" in households_df.columns:
            households_df["Tenure Status of the Main Residence"] = hfcs_tenure

        # Sample households and individuals
        households_df, individuals_df = sample_households(
            was_households_data=households_df,
            was_individuals_data=individuals_df,
            n_households=scale,
        )
        
        # Set initial values
        set_initial_values(households_df, scale)

        # Get self.consumption_weights weights from ICIO data
        consumption_weights = industry_data["industry_vectors"]["Household Consumption in LCU"].values
        consumption_weights = consumption_weights / consumption_weights.sum()

        # Get investment weights
        investment_weights = industry_data["industry_vectors"]["Household Capital Inputs in LCU"].values
        investment_weights = investment_weights / investment_weights.sum()

        # Recompute ``unemployment_benefits_per_unemployed`` on the SAMPLED individuals so
        # it matches the runtime divisor in ``central_government_ts.py`` (which uses
        # ``number_of_unemployed_individuals`` from the sampled model population). The
        # pre-sampling figure used inside ``set_household_housing_data`` differs because
        # sampling drops a substantial share of the raw WAS frame.
        n_unemployed_sampled = int(np.sum(individuals_df["Activity Status"] == 2))
        if n_unemployed_sampled <= 0:
            unemployment_benefits_per_unemployed = total_unemployment_benefits / max(scale, 1)
        else:
            unemployment_benefits_per_unemployed = total_unemployment_benefits / n_unemployed_sampled

        # Class-level per-adult social housing rent. Used by
        # ``synthetic_central_government`` as a fallback and by downstream calibration.
        social_housing_rent = (
            rent_as_fraction_of_unemployment_rate * unemployment_benefits_per_unemployed
        )

        # Align social renters' ``Rent Paid`` with the runtime rule in
        # ``households.compute_rent`` / ``DefaultSocialHousing.compute_social_housing_rent``:
        # ``rate * benefit_per_unemployed * Number_of_Adults``. WAS survey rent for social
        # tenants often exceeds this formula, which caused ``Total Social Housing Rent``
        # received by central government to differ markedly between t=0 and t=1 (the
        # runtime always uses the formula, ignoring any survey rent stored on the household).
        _ages_sampled = pd.to_numeric(individuals_df["Age"], errors="coerce").fillna(0).to_numpy()
        hh_adult_count_sampled = households_df["Corresponding Individuals ID"].apply(
            lambda ids: int(np.sum(_ages_sampled[np.asarray(ids, dtype=int)] >= 18))
            if isinstance(ids, (list, np.ndarray)) and len(ids) > 0
            else 0
        ).clip(lower=1)
        is_social_hh = households_df["Tenure"] == -1
        social_rent_per_hh = social_housing_rent * hh_adult_count_sampled
        households_df.loc[is_social_hh, "Rent Paid"] = social_rent_per_hh.loc[is_social_hh].astype(float)

        logging.info(
            "WAS social-rent alignment at t=0: n_social=%d n_unemployed_sampled=%d "
            "benefit_per_unemployed=%.4g rate=%.4f per-adult_rent=%.4g "
            "sum(social_rent_paid)=%.4g avg_adults_in_social=%.3f",
            int(is_social_hh.sum()),
            n_unemployed_sampled,
            float(unemployment_benefits_per_unemployed),
            float(rent_as_fraction_of_unemployment_rate),
            float(social_housing_rent),
            float(social_rent_per_hh.loc[is_social_hh].sum()),
            float(hh_adult_count_sampled.loc[is_social_hh].mean()) if int(is_social_hh.sum()) > 0 else 0.0,
        )

        # Calculate coefficient for financial assets income
        coefficient_fa_income = 0.05  # Default value, can be adjusted based on WAS data

        if "Landlord" not in households_df.columns:
            households_df["Landlord"] = np.nan

        return cls(
            country_name="GBR",  # Hardcoded UK value
            country_name_short="GB",        # Hardcoded UK short code
            scale=scale,
            year=year,
            industries=industries,
            individual_data=individuals_df,
            household_data=households_df,
            social_housing_rent=social_housing_rent,
            coefficient_fa_income=coefficient_fa_income,
            consumption_weights=consumption_weights,
            consumption_weights_by_income=np.array([consumption_weights] * n_quantiles),
            investment=investment_weights,
        )

    def restrict(self) -> None:
        """Restrict the household data to selected columns."""
        self.household_data = self.household_data[RESTRICT_COLS]

    def compute_household_wealth(self, independents: Optional[list[str]] = None) -> None:
        """
        Compute household wealth from WAS data.

        Args:
            independents (Optional[list[str]]): List of independent variables for wealth computation.
        """
        # Set real assets wealth
        self.set_household_other_real_assets_wealth()
        self.set_household_other_properties()
        self.set_household_total_real_assets()

        # Set financial assets wealth
        self.set_household_deposits()
        self.set_household_other_financial_assets()
        self.set_household_financial_assets()

        # Set total wealth
        self.set_household_wealth()

        # Set debt
        self.set_household_mortgage_debt()
        self.set_household_other_debt()
        self.set_household_debt()

        # Set net wealth
        self.set_household_net_wealth()

    def compute_household_income(
        self,
        total_social_transfers: float,
        independents: Optional[list[str]] = None,
    ) -> None:
        """
        Compute household income from WAS data.

        Args:
            total_social_transfers (float): Total social transfers.
            independents (Optional[list[str]]): List of independent variables for income computation.
        """
        # Set employee income
        self.set_household_employee_income()

        # Set social transfers
        self.set_household_social_transfers(
            total_social_transfers=total_social_transfers, 
            independents=independents
        )

        # Set income from financial assets
        self.set_household_income_from_financial_assets()

        # Set total income
        self.set_household_income()

    def set_household_other_properties(self) -> None:
        """Set household other properties from WAS data."""
        # Sum other properties across all individuals in household (group by HID)
        hid_col = "HID" if "HID" in self.individual_data.columns else "Corresponding Household ID"
        hhid_col = "HID" if "HID" in self.household_data.columns else "Household identifier"
        second_homes = "Number of second homes"
        btl = "number of buy to let properties"  # was_reader uses lowercase
        if second_homes in self.individual_data.columns and btl in self.individual_data.columns:
            agg = self.individual_data.groupby(hid_col)[[second_homes, btl]].sum()
            total = agg[second_homes].fillna(0) + agg[btl].fillna(0)
            self.household_data["Number of second homes"] = (
                self.household_data[hhid_col].map(agg[second_homes].fillna(0)).fillna(0).astype(int)
            )
            self.household_data["number of buy to let properties"] = (
                self.household_data[hhid_col].map(agg[btl].fillna(0)).fillna(0).astype(int)
            )
        else:
            total = pd.Series(0.0, index=self.household_data[hhid_col].unique())
        self.household_data["Number of Properties other than Household Main Residence"] = (
            self.household_data[hhid_col].map(total).fillna(0).astype(int)
        )

    def set_household_other_real_assets_wealth(self) -> None:
        """Set other real assets wealth from WAS data."""
        # Use mapped column name if available
        other_houses_col = "Value of other Properties" if "Value of other Properties" in self.household_data.columns else "Total value of other houses"
        if other_houses_col not in self.household_data.columns:
            self.household_data[other_houses_col] = 0.0
        
        biz_col = "Approximate value of share of business after deducting outstanding debts"
        if biz_col in self.household_data.columns:
            biz_wealth = self.household_data[biz_col].fillna(0)
        elif biz_col in self.individual_data.columns:
            hid_col = "HID" if "HID" in self.individual_data.columns else "Corresponding Household ID"
            hhid_col = "HID" if "HID" in self.household_data.columns else "Household identifier"
            hh_biz = self.individual_data.groupby(hid_col)[biz_col].sum()
            biz_wealth = self.household_data[hhid_col].map(hh_biz).fillna(0)
        else:
            biz_wealth = pd.Series(0.0, index=self.household_data.index)

        other_real_assets = (
            self.household_data[other_houses_col].fillna(0) +
            self.household_data.get("Total value of all vehicles", pd.Series(0, index=self.household_data.index)).fillna(0) +
            self.household_data.get("Value of all household goods and collectables", pd.Series(0, index=self.household_data.index)).fillna(0) +
            biz_wealth
        )
        self.household_data["Wealth Other Real Assets"] = other_real_assets
        self.household_data.loc[:, "Wealth Other Real Assets"] *= self.scale

    def set_household_total_real_assets(self) -> None:
        """Set total real assets wealth from WAS data."""
        # Use mapped column name if available
        main_residence_col = "Value of the Main Residence" if "Value of the Main Residence" in self.household_data.columns else "Value of main residence"
        if main_residence_col not in self.household_data.columns:
            self.household_data[main_residence_col] = 0.0
        
        self.household_data["Wealth in Real Assets"] = (
            self.household_data[main_residence_col].fillna(0) +
            self.household_data["Wealth Other Real Assets"]
        )

    def set_household_deposits(self) -> None:
        """Set deposits wealth from WAS data."""
        # Check if column exists, if not try to find it or create with 0
        if "Total value of savings accounts" not in self.household_data.columns:
            # Check if it already exists as "Wealth in Deposits" (might have been set earlier)
            if "Wealth in Deposits" in self.household_data.columns:
                self.household_data.loc[:, "Wealth in Deposits"] *= self.scale
                return
            # Savings data not available in this WAS wave/round - set to 0
            # Note: Some WAS waves (e.g., Wave 4) may not include savings account data at household level
            logging.warning(
                f"WAS data does not contain 'Total value of savings accounts' column. "
                f"Setting 'Wealth in Deposits' to 0.0 for all households. "
                f"This may be expected for certain WAS waves/rounds."
            )
            self.household_data["Total value of savings accounts"] = 0.0
        # Only fillna if the column has actual data, preserve existing values
        if "Wealth in Deposits" not in self.household_data.columns:
            self.household_data["Wealth in Deposits"] = self.household_data["Total value of savings accounts"].fillna(0)
        else:
            # If column exists, update only NaN values, preserve existing data
            self.household_data["Wealth in Deposits"] = self.household_data["Wealth in Deposits"].fillna(
                self.household_data["Total value of savings accounts"].fillna(0)
            )
        self.household_data.loc[:, "Wealth in Deposits"] *= self.scale

    def set_household_other_financial_assets(self) -> None:
        """Set other financial assets wealth from WAS data."""
        # Ensure all columns exist
        for col in ["Total value of all formal financial assets", "Other Assets", "Total value of individual pension wealth"]:
            if col not in self.household_data.columns:
                self.household_data[col] = 0.0
        
        other_financial_assets = (
            self.household_data["Total value of all formal financial assets"].fillna(0) +
            self.household_data["Other Assets"].fillna(0) +
            self.household_data["Total value of individual pension wealth"].fillna(0)
        )
        self.household_data["Wealth in Other Financial Assets"] = other_financial_assets
        self.household_data.loc[:, "Wealth in Other Financial Assets"] *= self.scale

    def set_household_financial_assets(self) -> None:
        """Set total financial assets wealth from WAS data."""
        self.household_data["Wealth in Financial Assets"] = (
            self.household_data["Wealth in Deposits"] +
            self.household_data["Wealth in Other Financial Assets"]
        )

    def set_household_wealth(self) -> None:
        """Set total household wealth from WAS data."""
        self.household_data["Wealth"] = (
            self.household_data["Wealth in Real Assets"] +
            self.household_data["Wealth in Financial Assets"]
        )

    def set_household_mortgage_debt(self) -> None:
        """Set mortgage debt from WAS data."""
        # Ensure columns exist
        for col in ["Total mortgage on main residence", "Total property debt excluding main residence"]:
            if col not in self.household_data.columns:
                self.household_data[col] = 0.0
        
        mortgage_debt = (
            self.household_data["Total mortgage on main residence"].fillna(0) +
            self.household_data["Total property debt excluding main residence"].fillna(0)
        )
        self.household_data["Outstanding Balance of HMR Mortgages"] = mortgage_debt

    def set_household_other_debt(self) -> None:
        """Set other debt from WAS data."""
        # Ensure columns exist
        for col in ["Hhold total outstanding credit/store/charge card balance", "Outstanding Balance of other Non-Mortgage Loans"]:
            if col not in self.household_data.columns:
                self.household_data[col] = 0.0
        
        other_debt = (
            self.household_data["Hhold total outstanding credit/store/charge card balance"].fillna(0) +
            self.household_data["Outstanding Balance of other Non-Mortgage Loans"].fillna(0)
        )
        self.household_data["Outstanding Balance of other Non-Mortgage Loans"] = other_debt
        self.household_data.loc[:, "Outstanding Balance of other Non-Mortgage Loans"] *= self.scale

    def set_household_debt(self) -> None:
        """Set total household debt from WAS data."""
        self.household_data["Debt"] = (
            self.household_data["Outstanding Balance of HMR Mortgages"].fillna(0) +
            self.household_data["Outstanding Balance of other Non-Mortgage Loans"].fillna(0)
        )

    def set_household_net_wealth(self) -> None:
        """Set net household wealth from WAS data."""
        self.household_data["Net Wealth"] = (
            self.household_data["Wealth"] - self.household_data["Debt"]
        )

    def set_household_employee_income(self) -> None:
        """Set household employee income from WAS data."""
        if "Corresponding Individuals ID" in self.household_data.columns:
            self.household_data["Employee Income"] = [
                self.individual_data.loc[
                    self.household_data["Corresponding Individuals ID"].iloc[i], "Income"
                ].sum()
                if isinstance(
                    self.household_data["Corresponding Individuals ID"].iloc[i],
                    (list, np.ndarray),
                )
                else 0.0
                for i in range(len(self.household_data))
            ]
        else:
            hid_col = "HID" if "HID" in self.household_data.columns else "Household identifier"
            ind_hid = "HID" if "HID" in self.individual_data.columns else "Corresponding Household ID"
            income_by_hid = self.individual_data.groupby(ind_hid)["Income"].sum()
            self.household_data["Employee Income"] = (
                self.household_data[hid_col].map(income_by_hid).fillna(0).values
            )

    def set_household_social_transfers(
        self, total_social_transfers: float, independents: Optional[list[str]] = None
    ) -> None:
        """
        Set household social transfers to match aggregate ``total_social_transfers``, following the
        HFCS pipeline: impute benefits and pension income, merge into a single transfer measure,
        normalize to shares, re-predict shares with ``fit_linear`` on ``independents``, then rescale.

        WAS maps ``DVBenefitAnnual*_aggr`` to ``Annual Household Income - Total benefits received``
        and occupational/private pension income to
        ``Annual Household Income - Gross occupational or private pension``. When those columns are
        absent, components start at zero and the uniform-share path is used before regression.
        """
        if independents is None:
            independents = ["Income", "Debt"]

        benefits_col = "Annual Household Income - Total benefits received"
        pension_income_col = "Annual Household Income - Gross occupational or private pension"

        if benefits_col in self.household_data.columns:
            self.household_data["Regular Social Transfers"] = pd.to_numeric(
                self.household_data[benefits_col], errors="coerce"
            ).fillna(0)
        else:
            self.household_data["Regular Social Transfers"] = 0.0

        if pension_income_col in self.household_data.columns:
            self.household_data["Income from Pensions"] = pd.to_numeric(
                self.household_data[pension_income_col], errors="coerce"
            ).fillna(0)
        else:
            self.household_data["Income from Pensions"] = 0.0

        self.household_data = apply_iterative_imputer(
            self.household_data,
            [
                "Type",
                "Net Wealth",
                "Regular Social Transfers",
                "Income from Pensions",
            ],
            min_value=0,
        )

        self.household_data["Regular Social Transfers"] += self.household_data["Income from Pensions"].values
        self.household_data["Income from Pensions"] = 0.0

        st_sum = float(self.household_data["Regular Social Transfers"].sum())
        n_hh = max(len(self.household_data), 1)
        if st_sum > 0:
            self.household_data["Regular Social Transfers"] /= st_sum
        else:
            self.household_data["Regular Social Transfers"] = np.full(n_hh, 1.0 / n_hh)

        social_transfers = fit_linear(
            data=self.household_data,
            independents=independents,
            dependent="Regular Social Transfers",
            model=self.social_transfers_model,
        )
        social_transfers = np.asarray(social_transfers, dtype=float)
        social_transfers[social_transfers < 0] = 0.0
        self.household_data["Regular Social Transfers"] = social_transfers

        pred_sum = float(self.household_data["Regular Social Transfers"].sum())
        if pred_sum > 0:
            self.household_data["Regular Social Transfers"] *= total_social_transfers / pred_sum
        else:
            self.household_data["Regular Social Transfers"] = total_social_transfers / n_hh

    def set_household_income_from_financial_assets(self) -> None:
        """Set income from financial assets: survey income scaled like HFCS, then yield on other financial wealth."""
        hh_col = "Annual Household Income - Gross investment income"
        person_col = "Total income in £ over last 12 months received in dividends, interest or return on investments"
        if hh_col in self.household_data.columns:
            self.household_data["Income from Financial Assets"] = self.household_data[hh_col].fillna(0)
        elif person_col in self.household_data.columns:
            self.household_data["Income from Financial Assets"] = self.household_data[person_col].fillna(0)
        else:
            self.household_data["Income from Financial Assets"] = 0.0

        fa_mask = np.logical_not(
            np.isnan(self.household_data["Income from Financial Assets"].values.astype(float))
        )
        self.household_data["Income from Financial Assets"] *= self.scale
        wofa = self.household_data["Wealth in Other Financial Assets"].values.astype(float)
        inc_scaled = self.household_data["Income from Financial Assets"].values.astype(float)
        denom = wofa[fa_mask].sum()
        if denom > 0 and np.any(fa_mask):
            self.coefficient_fa_income = (inc_scaled[fa_mask].sum() / self.yearly_factor) / denom
        self.household_data["Income from Financial Assets"] = self.coefficient_fa_income * wofa

    def set_household_income(self) -> None:
        """Set total household income from WAS data.

        Match HFCS behaviour: total ``Income`` is the sum of components built in
        ``set_household_employee_income``, ``set_household_social_transfers``, etc.

        Do **not** keep ``Total gross regular household annual income`` as ``Income``
        when that column exists: it is survey annual GBP and is not on the same
        construction / scale as individual ``Income`` after ``fill_individual_employee_income``
        (``* scale / 4``). Keeping it also leaves ``Income`` at 0 when the gross column
        was missing and was defaulted to 0.0 in ``from_readers``, while individuals
        still have positive processed incomes.
        """
        self.household_data["Income"] = (
            self.household_data["Employee Income"].fillna(0)
            + self.household_data["Regular Social Transfers"].fillna(0)
            + self.household_data["Rental Income from Real Estate"].fillna(0)
            + self.household_data["Income from Financial Assets"].fillna(0)
        )

    def set_debt_installments(
        self, consumption_installments: np.ndarray, ce_installments: np.ndarray, mortgage_installments: np.ndarray
    ) -> None:
        """
        Set debt installments from WAS data.

        Args:
            consumption_installments (np.ndarray): Consumption loan installments.
            ce_installments (np.ndarray): Credit expansion installments.
            mortgage_installments (np.ndarray): Mortgage installments.
        """
        # Calculate total debt installments
        total_installments = consumption_installments + ce_installments + mortgage_installments
        # Ensure total_installments is the right length
        if isinstance(total_installments, (int, float)) or (hasattr(total_installments, '__len__') and len(total_installments) == 1):
            # If scalar or single value, broadcast to all households
            self.household_data["Debt Installments"] = np.full(len(self.household_data), total_installments if isinstance(total_installments, (int, float)) else total_installments[0])
        else:
            self.household_data["Debt Installments"] = total_installments

    def set_household_saving_rates(self, independents: Optional[list[str]] = None) -> None:
        """Set household saving rates as ratio of two-year savings (GBP, converted to annual) to income."""
        if "Two-Year Savings" not in self.household_data.columns:
            # If the amount column is missing entirely, use a direct saving-rate fallback (5%),
            # not a nominal two-year amount of 0.05 GBP.
            logging.warning("WAS saving rates: Two-Year Savings column not found; using Saving Rate fallback of 0.05.")
            income = self.household_data["Income"].fillna(0)
            self.household_data["Saving Rate"] = 0.05
            self.household_data["Saving"] = 0.05 * income
            self.household_data["Two-Year Savings"] = 2.0 * self.household_data["Saving"]
            sr = self.household_data["Saving Rate"].fillna(0).values
            logging.warning(
                "WAS saving rates (initial fallback-rate): income[min/mean/max]=[%.6g, %.6g, %.6g], "
                "saving_rate[min/mean/max]=[%.6g, %.6g, %.6g], >0=%d/%d",
                float(np.nanmin(income.values)) if len(income.values) else float("nan"),
                float(np.nanmean(income.values)) if len(income.values) else float("nan"),
                float(np.nanmax(income.values)) if len(income.values) else float("nan"),
                float(np.nanmin(sr)) if len(sr) else float("nan"),
                float(np.nanmean(sr)) if len(sr) else float("nan"),
                float(np.nanmax(sr)) if len(sr) else float("nan"),
                int(np.sum(sr > 0)),
                int(len(sr)),
            )
            return

        two_year_savings = self.household_data["Two-Year Savings"].fillna(0).values
        # Convert two-year savings to annual for saving rate (divide by 2)
        self.household_data["Saving"] = two_year_savings / 2

        income = self.household_data["Income"].fillna(0)
        safe_income = income.replace(0, np.nan)
        saving_rate = (self.household_data["Saving"] / safe_income).fillna(0)
        self.household_data["Saving Rate"] = saving_rate.clip(lower=0, upper=1 - 1e-6)
        sr = self.household_data["Saving Rate"].fillna(0).values
        logging.warning(
            "WAS saving rates (initial): two_year_savings[min/mean/max]=[%.6g, %.6g, %.6g], "
            "income[min/mean/max]=[%.6g, %.6g, %.6g], saving_rate[min/mean/max]=[%.6g, %.6g, %.6g], >0=%d/%d",
            float(np.nanmin(two_year_savings)) if len(two_year_savings) else float("nan"),
            float(np.nanmean(two_year_savings)) if len(two_year_savings) else float("nan"),
            float(np.nanmax(two_year_savings)) if len(two_year_savings) else float("nan"),
            float(np.nanmin(income.values)) if len(income.values) else float("nan"),
            float(np.nanmean(income.values)) if len(income.values) else float("nan"),
            float(np.nanmax(income.values)) if len(income.values) else float("nan"),
            float(np.nanmin(sr)) if len(sr) else float("nan"),
            float(np.nanmean(sr)) if len(sr) else float("nan"),
            float(np.nanmax(sr)) if len(sr) else float("nan"),
            int(np.sum(sr > 0)),
            int(len(sr)),
        )

    def set_household_investment_rates(
        self,
        capital_formation_taxrate: float,
        default_investment_rates: np.ndarray | float = 0.2,
    ) -> None:
        """Set household investment rates from WAS data.

        Builds a cross-sectional rate with income/wealth heterogeneity and then
        anchors the aggregate to IOT (matching the first pass in
        ``SyntheticHFCSPopulation.set_household_investment_rates``). Without this
        anchor the ad-hoc 0.15-based rate is disconnected from IOT household capital
        formation, forcing ``normalise_household_investment`` to apply a large
        factor that compresses the distribution and makes t=0/t=1 GFCF sensitive
        to the rescale. ``default_investment_rates`` is kept only for signature
        compatibility with the HFCS version.

        Args:
            capital_formation_taxrate (float): Capital formation tax rate.
            default_investment_rates (np.ndarray | float): Unused; retained for API
                compatibility with the HFCS pipeline.
        """
        _ = default_investment_rates  # signature compatibility only
        income = self.household_data["Income"]
        wealth = self.household_data["Wealth"]

        income_ratio = income / (income.mean() + 1e-6)
        wealth_ratio = wealth / (wealth.mean() + 1e-6)

        base_investment_rate = 0.15
        income_effect = 0.1 * np.log(income_ratio + 1)
        wealth_effect = 0.05 * np.log(wealth_ratio + 1)

        investment_rate = base_investment_rate + income_effect + wealth_effect
        investment_rate = np.clip(investment_rate, 0, 0.4).astype(float)

        # First-pass IOT anchoring: rescale the heterogeneous rate so that the
        # implied aggregate household investment matches ``self.investment.sum()``
        # (the IOT household capital-inputs total). This mirrors the HFCS path and
        # leaves ``normalise_household_investment`` with a near-unit correction.
        investment_weights = self.investment_weights
        income_vals = income.values
        implied_investment = np.outer(investment_weights, investment_rate.values * income_vals) / (
            1 + capital_formation_taxrate
        )
        iot_total = float(self.investment.sum())
        implied_total = float(implied_investment.sum())
        if implied_total > 0 and iot_total > 0:
            anchor_factor = iot_total / implied_total
            investment_rate = investment_rate * anchor_factor
            logging.info(
                "WAS set_household_investment_rates: IOT anchor factor=%.4f "
                "rate_after[min/mean/max]=[%.4g, %.4g, %.4g]",
                anchor_factor,
                float(investment_rate.min()),
                float(investment_rate.mean()),
                float(investment_rate.max()),
            )

        self.household_data["Investment Rate"] = investment_rate

    @property
    def industry_consumption_before_vat(self):
        """Calculate household consumption by industry before VAT from WAS data."""
        current_hh_consumption = default_desired_consumption(
            income_=self.household_data["Income"].values,
            consumption_weights_=self.consumption_weights,
            saving_rates_=self.household_data["Saving Rate"].values,
            tau_vat_=0,
        )
        return current_hh_consumption

    def normalise_household_consumption(
        self,
        iot_hh_consumption: np.ndarray | pd.Series,
        vat: float,
        positive_saving_rates_only: bool = True,
        independents: Optional[list[str]] = None,
    ) -> None:
        """
        Normalizes the household consumption based on the input parameters.
        This is necessary because we need to match the household consumption to the IOT data.

        We first adjust the savings rate of the households by multiplying it with a factor that ensures that the total
        consumption of the households across all sectors and income quantiles matches the aggregate household consumption.

        Next, we need to make sure that the different consumption shares of the different quantiles match the aggregate household consumption
        for each sector. We do this by solving a constrained optimisation problem, where the constraints are that the consumptions match,
        and that is set up so that the consumption shares are a weighted average of the consumption shares of the quantiles
        (from the consumption_weights attribute) and of the averaged consumption shares over all quantiles.

        This attempts to get consumption shares that are not too far from the quantile data, but that also match the aggregate consumption.

        Args:
            iot_hh_consumption (np.ndarray | pd.Series): The household consumption to be normalized.
            vat (float): The value-added tax rate.
            positive_saving_rates_only (bool, optional): Flag indicating whether to enforce positive saving rates only. Defaults to True.
            independents (Optional[list[str]], optional): List of independent variables. Defaults to None.
        """
        if independents is None:
            independents = ["Income", "Debt"]
        cons_weights = self.consumption_weights
        income = self.household_data["Income"].values
        sr = self.household_data["Saving Rate"].values
        sr_before = np.array(sr, copy=True)
        current_hh_consumption = default_desired_consumption(
            income_=income,
            consumption_weights_=cons_weights,
            saving_rates_=sr,
            tau_vat_=vat,
        )

        # Adjust saving rates
        current_total = current_hh_consumption.sum()
        if not np.isfinite(current_total) or current_total == 0:
            logging.warning("WAS consumption normalization: current consumption total is non-finite or zero; skipping rescale.")
            factor = 1.0
        else:
            factor = iot_hh_consumption.sum() / current_total
        logging.warning(
            "WAS consumption normalization (step1): current_total=%.6g, iot_total=%.6g, factor=%.6g, "
            "sr_before[min/mean/max]=[%.6g, %.6g, %.6g]",
            float(current_total),
            float(iot_hh_consumption.sum()),
            float(factor),
            float(np.nanmin(sr_before)) if len(sr_before) else float("nan"),
            float(np.nanmean(sr_before)) if len(sr_before) else float("nan"),
            float(np.nanmax(sr_before)) if len(sr_before) else float("nan"),
        )
        self.household_data["Saving Rate"] = 1 - (1 - self.household_data["Saving Rate"]) * factor
        # Guard: if step1 drives all households non-positive, keep pre-step1 saving rates.
        sr_after_step1 = self.household_data["Saving Rate"].values
        if len(sr_after_step1) > 0 and np.all(sr_after_step1 <= 0):
            logging.warning(
                "WAS consumption normalization (guard): step1 produced non-positive Saving Rate for all households; "
                "reverting to pre-step1 Saving Rate values."
            )
            self.household_data["Saving Rate"] = sr_before
        if positive_saving_rates_only:
            sr = self.household_data["Saving Rate"].values
            n_neg_before_clip = int(np.sum(sr < 0))
            sr[sr < 0] = 0.0
            current_hh_consumption = default_desired_consumption(
                income_=income,
                consumption_weights_=cons_weights,
                saving_rates_=sr,
                tau_vat_=vat,
            )
            diff = iot_hh_consumption.sum() - current_hh_consumption.sum()
            inc_sr = (1.0 / (1 + vat) * np.outer(cons_weights, sr * income).T).sum()
            if not np.isfinite(inc_sr) or inc_sr == 0:
                # Debug: verify which condition causes the warning
                all_income_zero = np.all(income == 0) or np.all(income <= 0)
                all_sr_zero = np.all(sr == 0)
                income_has_nan_inf = not np.all(np.isfinite(income))
                sr_has_nan_inf = not np.all(np.isfinite(sr))
                small_sample = len(income) < 10
                logging.warning(
                    "WAS consumption normalization: income-weighted savings sum is non-finite or zero; skipping rescale. "
                    "DEBUG: all_income_zero=%s, all_sr_zero=%s, income_has_nan_inf=%s, sr_has_nan_inf=%s, small_sample=%s (n=%d)",
                    all_income_zero, all_sr_zero, income_has_nan_inf, sr_has_nan_inf, small_sample, len(income),
                )
                factor = 1.0
            else:
                factor = 1.0 - diff / inc_sr
            sr = np.nan_to_num(sr, nan=0.0, posinf=0.0, neginf=0.0)
            if (not np.isfinite(factor)) or (factor <= 0):
                logging.warning(
                    "WAS consumption normalization (guard step2): factor2 is non-finite/non-positive (%.6g); "
                    "keeping current Saving Rate unchanged before step2 scaling.",
                    float(factor),
                )
                sr_after = sr
            else:
                sr_after = np.clip(factor * sr, 0.0, 1 - 1e-6)
            self.household_data["Saving Rate"] = sr_after
            sr_after = self.household_data["Saving Rate"].values
            logging.warning(
                "WAS consumption normalization (step2): diff=%.6g, inc_sr=%.6g, factor2=%.6g, "
                "neg_before_clip=%d, sr_after[min/mean/max]=[%.6g, %.6g, %.6g], >0=%d/%d",
                float(diff),
                float(inc_sr),
                float(factor),
                n_neg_before_clip,
                float(np.nanmin(sr_after)) if len(sr_after) else float("nan"),
                float(np.nanmean(sr_after)) if len(sr_after) else float("nan"),
                float(np.nanmax(sr_after)) if len(sr_after) else float("nan"),
                int(np.sum(sr_after > 0)),
                int(len(sr_after)),
            )

        safe_income = self.household_data["Income"].fillna(0)
        safe_sr = self.household_data["Saving Rate"].fillna(0)
        self.household_data["Consumption"] = 1 / (1 + vat) * (1 - safe_sr) * safe_income

        # Overwrite the model
        fit_linear(
            data=self.household_data,
            independents=independents,
            dependent="Saving Rate",
            model=self.saving_rates_model,
        )

    def normalise_household_investment(
        self, tau_cf: float, iot_hh_investment: np.ndarray | pd.Series, positive_investment_rates: bool = True
    ):
        """Normalize household investment from WAS data to match IOT aggregate.

        Mirrors ``SyntheticHFCSPopulation.normalise_household_investment``: we rescale
        ``Investment Rate`` (and the industry-level ``self.investment`` vector) by the
        ratio of IOT total to current implied total, then re-derive the per-household
        ``Investment`` column from the rescaled rate. This matters because the runtime
        (``households.py``) recomputes household investment at t=1 from ``Investment
        Rate * Income / (1 + tau_cf)`` and ignores the ``Investment`` column; if we
        only scaled ``Investment`` here the t=0 (scaled) and t=1 (unscaled-rate) GFCF
        totals would diverge.

        Args:
            tau_cf (float): Capital formation tax rate.
            iot_hh_investment (np.ndarray | pd.Series): IOT household investment.
            positive_investment_rates (bool): Unused; kept for API compatibility with
                the HFCS version and the abstract parent.
        """
        inv_weights = np.asarray(iot_hh_investment) / np.asarray(iot_hh_investment).sum()
        income = self.household_data["Income"].values
        investment_rate = self.household_data["Investment Rate"].values

        current_hh_investment = default_target_investment(
            income_=income,
            investment_rate=investment_rate,
            tau_cf_=tau_cf,
            investment_weights_=inv_weights,
        )

        iot_total = float(np.asarray(iot_hh_investment).sum())
        current_total = float(current_hh_investment.sum())
        factor = iot_total / (current_total + 1e-12)

        self.household_data["Investment Rate"] = factor * investment_rate
        self.investment = self.investment * factor

        self.household_data["Investment"] = (
            self.household_data["Income"] * self.household_data["Investment Rate"]
        ) / (1 + tau_cf)

        logging.info(
            "WAS investment normalisation: iot_total=%.6g current_total=%.6g factor=%.4f "
            "rate_before[min/mean/max]=[%.4g, %.4g, %.4g] rate_after[min/mean/max]=[%.4g, %.4g, %.4g]",
            iot_total,
            current_total,
            factor,
            float(np.nanmin(investment_rate)) if len(investment_rate) else float("nan"),
            float(np.nanmean(investment_rate)) if len(investment_rate) else float("nan"),
            float(np.nanmax(investment_rate)) if len(investment_rate) else float("nan"),
            float(self.household_data["Investment Rate"].min()),
            float(self.household_data["Investment Rate"].mean()),
            float(self.household_data["Investment Rate"].max()),
        )

    def match_consumption_weights_by_income(
        self,
        weights_by_income: np.ndarray | pd.DataFrame,
        iot_hh_consumption: pd.Series,
        vat: float,
        consumption_variance: float = 0.1,
    ) -> None:
        """
        Assign per-household sectoral consumption weights by income quantile.

        Args:
            weights_by_income (np.ndarray | pd.DataFrame): Weights by income.
            iot_hh_consumption (pd.Series): IOT household consumption (unused here; kept for API parity with HFCS).
            vat (float): VAT rate (unused here; kept for API parity with HFCS).
            consumption_variance (float): Unused here; kept for API parity with HFCS.

        Note:
            Unlike ``SyntheticHFCSPopulation.match_consumption_weights_by_income``, this does **not**
            run a constrained optimisation that pulls quantile-specific sectoral shares toward the
            national-accounts IOT vector. It only picks the column of ``weights_by_income`` for each
            household's income quantile. Total consumption is still aligned to IOT in
            ``normalise_household_consumption``, but **sectoral** demand patterns by income are not
            secondarily reconciled against ``iot_hh_consumption`` the way the HFCS path does.
        """
        # WAS: quantile lookup only. HFCS: optimises blend of quantile weights vs IOT sectoral vector.
        income = self.household_data["Income"].values
        
        # Create income quantiles
        n_quantiles = weights_by_income.shape[1] if hasattr(weights_by_income, 'shape') else 5
        income_quantiles = pd.qcut(income, n_quantiles, labels=False, duplicates='drop')
        
        # Assign consumption weights based on income quantiles
        if isinstance(weights_by_income, pd.DataFrame):
            consumption_weights_by_income = weights_by_income.values
        else:
            consumption_weights_by_income = weights_by_income
        
        # Apply weights to households based on their income quantile
        # consumption_weights_by_income shape: (n_industries, n_quantiles)
        n_industries = consumption_weights_by_income.shape[0]
        household_weights = np.zeros((len(self.household_data), n_industries))
        for i, quantile in enumerate(income_quantiles):
            if not np.isnan(quantile) and int(quantile) < consumption_weights_by_income.shape[1]:
                household_weights[i] = consumption_weights_by_income[:, int(quantile)]
        
        self.consumption_weights_by_income = household_weights

    def set_wealth_distribution_function(self, independents: Optional[list[str]] = None) -> None:
        """
        Set wealth distribution function from WAS data.

        Args:
            independents (Optional[list[str]]): List of independent variables.
        """
        # Use WAS-specific wealth distribution modeling
        # This is a simplified version - can be enhanced with more sophisticated modeling
        income = self.household_data["Income"].values
        income = np.nan_to_num(income, nan=0.0, posinf=0.0, neginf=0.0)
        # Use Age column if available (converted from grouped age), otherwise use grouped age or default
        if "Age" in self.individual_data.columns:
            # Aggregate age to household level (use mean age of household members)
            individual_id_col = "HID" if "HID" in self.individual_data.columns else "Household identifier"
            household_id_col = "HID" if "HID" in self.household_data.columns else "Household identifier"
            household_ages = self.individual_data.groupby(individual_id_col)["Age"].mean()
            age = self.household_data[household_id_col].map(household_ages).fillna(45).values
        elif "Grouped age (17 categories)" in self.individual_data.columns:
            # Use grouped age as fallback
            individual_id_col = "HID" if "HID" in self.individual_data.columns else "Household identifier"
            household_id_col = "HID" if "HID" in self.household_data.columns else "Household identifier"
            household_ages = self.individual_data.groupby(individual_id_col)["Grouped age (17 categories)"].mean()
            age = self.household_data[household_id_col].map(household_ages).fillna(45).values
        else:
            age = np.ones(len(income)) * 45
        age = np.nan_to_num(age, nan=45.0, posinf=45.0, neginf=45.0)
        
        # Simple wealth distribution model based on income and age
        # Higher income and older households tend to have more wealth
        income_effect = 0.8 * np.log(income + 1e-6)
        age_effect = 0.1 * (age - 25) / 10  # Age effect normalized
        
        predicted_wealth = income_effect + age_effect
        predicted_wealth = np.maximum(predicted_wealth, 0)  # Ensure non-negative
        predicted_wealth = np.nan_to_num(predicted_wealth, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Store the wealth distribution function
        self.wealth_distribution_model = LinearRegression()
        X = np.column_stack([income, age])
        valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(predicted_wealth)
        if valid_mask.sum() == 0:
            logging.warning("WAS wealth distribution: no finite rows available; using zeros model.")
            self.wealth_distribution_model.fit(np.array([[0.0, 45.0]]), np.array([0.0]))
        else:
            self.wealth_distribution_model.fit(X[valid_mask], predicted_wealth[valid_mask])

    def add_emissions(
        self, emission_factors_array: np.ndarray, emitting_indices: list[int] | np.ndarray, tau_cf: float
    ) -> None:
        """
        Add emissions data from WAS data.

        Args:
            emission_factors_array (np.ndarray): Emission factors array.
            emitting_indices (list[int] | np.ndarray): Emitting indices.
            tau_cf (float): Capital formation tax rate.
        """
        # Calculate emissions based on consumption and investment
        consumption = self.household_data["Consumption"].values
        investment = self.household_data["Investment"].values
        
        # Convert to proper numpy arrays if they contain lists
        if len(consumption) > 0 and isinstance(consumption[0], list):
            consumption = np.array([np.array(c) for c in consumption])
        if len(investment) > 0 and isinstance(investment[0], list):
            investment = np.array([np.array(i) for i in investment])
        
        # Calculate emissions from consumption
        consumption_emissions = np.zeros(len(consumption))
        for i, idx in enumerate(emitting_indices):
            if idx < consumption.shape[1] if len(consumption.shape) > 1 else idx < len(consumption):
                consumption_emissions += consumption[:, idx] * emission_factors_array[i]
        
        # Calculate emissions from investment
        investment_emissions = np.zeros(len(investment))
        for i, idx in enumerate(emitting_indices):
            if idx < investment.shape[1] if len(investment.shape) > 1 else idx < len(investment):
                investment_emissions += investment[:, idx] * emission_factors_array[i]
        
        # Total emissions
        total_emissions = consumption_emissions + investment_emissions
        self.household_data["Emissions"] = total_emissions

    @property
    def total_emissions(self) -> float:
        """Get total emissions from WAS data."""
        if "Emissions" in self.household_data.columns:
            return self.household_data["Emissions"].sum()
        else:
            return 0.0


def sample_households(
    was_households_data: pd.DataFrame,
    was_individuals_data: pd.DataFrame,
    n_households: int,
    output_shares: Optional[dict[str, pd.Series]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sample households and individuals from WAS data.

    Args:
        was_households_data (pd.DataFrame): WAS household data.
        was_individuals_data (pd.DataFrame): WAS individual data.
        n_households (int): Number of households to sample.
        output_shares (Optional[dict[str, pd.Series]]): Output shares.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Sampled household and individual data.
    """
    # Sample households
    if len(was_households_data) > n_households:
        sampled_households = was_households_data.sample(n=n_households, random_state=42)
    else:
        sampled_households = was_households_data.copy()
    
    # Get corresponding individuals
    # Use HID if available, otherwise fall back to Household identifier
    household_id_col = "HID" if "HID" in sampled_households.columns else "Household identifier"
    if household_id_col not in sampled_households.columns:
        # If neither exists, create HID from index
        sampled_households["HID"] = sampled_households.index
        household_id_col = "HID"
    
    household_ids = sampled_households[household_id_col].unique()
    
    # Ensure individuals have the same ID column
    individual_id_col = "HID" if "HID" in was_individuals_data.columns else "Household identifier"
    if individual_id_col not in was_individuals_data.columns:
        # If neither exists, try to match by creating HID from index or Corresponding Household ID
        if "Corresponding Household ID" in was_individuals_data.columns:
            was_individuals_data["HID"] = was_individuals_data["Corresponding Household ID"]
        else:
            was_individuals_data["HID"] = range(len(was_individuals_data))
        individual_id_col = "HID"
    
    sampled_individuals = was_individuals_data[was_individuals_data[individual_id_col].isin(household_ids)].copy()

    # Remap household IDs to contiguous [0..n_households-1] so downstream bincount shapes match.
    sampled_households = sampled_households.reset_index(drop=True).copy()
    old_household_ids = sampled_households[household_id_col].values
    hid_map = {old_id: new_id for new_id, old_id in enumerate(old_household_ids)}

    sampled_households["HID"] = np.arange(len(sampled_households), dtype=int)
    if "Household identifier" in sampled_households.columns:
        sampled_households["Household identifier"] = sampled_households["HID"]

    sampled_individuals[individual_id_col] = sampled_individuals[individual_id_col].map(hid_map)
    sampled_individuals = sampled_individuals[sampled_individuals[individual_id_col].notna()].copy()
    sampled_individuals[individual_id_col] = sampled_individuals[individual_id_col].astype(int)
    sampled_individuals["HID"] = sampled_individuals[individual_id_col]
    sampled_individuals["Corresponding Household ID"] = sampled_individuals[individual_id_col]
    sampled_individuals = sampled_individuals.reset_index(drop=True)

    # Rebuild Corresponding Individuals ID with sampled individual positional indices.
    hh_to_inds = sampled_individuals.reset_index().groupby("HID")["index"].apply(list)
    sampled_households["Corresponding Individuals ID"] = sampled_households["HID"].map(hh_to_inds).apply(
        lambda x: x if isinstance(x, list) else []
    )

    return sampled_households, sampled_individuals


def set_initial_values(household_data: pd.DataFrame, scale: int):
    """
    Set initial values for household data.

    Args:
        household_data (pd.DataFrame): Household data.
        scale (int): Scale factor.
    """
    # Set initial values for missing columns
    if "Corresponding Bank ID" not in household_data.columns:
        household_data["Corresponding Bank ID"] = np.random.randint(0, scale // 10, len(household_data))
    
    if "Corresponding Individuals ID" not in household_data.columns:
        household_data["Corresponding Individuals ID"] = range(len(household_data))
    
    # Set other missing columns to default values
    for col in ["Corresponding Inhabited House ID", "Corresponding Renters", 
                "Corresponding Property Owner", "Corresponding Additionally Owned Houses ID"]:
        if col not in household_data.columns:
            household_data[col] = 0

def default_desired_consumption(
    income_: np.ndarray,
    consumption_weights_: np.ndarray,
    saving_rates_: np.ndarray,
    tau_vat_: float,
) -> np.ndarray:
    """
    Calculate default desired consumption from WAS data.

    Args:
        income_ (np.ndarray): Income array.
        consumption_weights_ (np.ndarray): Consumption weights.
        saving_rates_ (np.ndarray): Saving rates.
        tau_vat_ (float): VAT rate.

    Returns:
        np.ndarray: Desired consumption.
    """
    return 1.0 / (1 + tau_vat_) * np.outer(consumption_weights_, (1 - saving_rates_) * income_).T