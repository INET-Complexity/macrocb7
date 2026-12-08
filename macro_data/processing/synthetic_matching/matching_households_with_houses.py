"""Module for harmonizing household and housing unit data.

This module harmonizes housing data from different sources:
1. Household Survey Data:
   - Reported property ownership
   - Rental payments
   - Housing wealth
   - Tenure status

2. Property Register Data:
   - Housing unit values
   - Rental income
   - Ownership records
   - Social housing status

The harmonization process involves:
1. Owner-Occupied Housing:
   - Reconciling ownership records
   - Harmonizing property values
   - Adjusting imputed rents
   - Validating relationships

2. Rental Market:
   - Reconciling landlord holdings
   - Harmonizing rental income
   - Adjusting rental rates
   - Matching tenant records

3. Data Validation:
   - Removing outliers
   - Imputing missing values
   - Ensuring market consistency
   - Validating relationships

Note:
    This module focuses on harmonizing housing data from different sources
    to create a consistent initial state. The actual housing market dynamics
    are implemented in the simulation package.

    HFCS-style tenure codes used downstream (including after WAS is mapped to
    the same scheme): 1 = own, 2 = part-own, 3 = private rent, 4 = free use,
    and -1 = social rent. This module treats part-owners and free-users as
    owner-occupiers. Private renters (3) are matched to buy-to-let stock;
    social renters (-1) are not and should carry Corresponding Inhabited
    House ID -1 for the macromodel rent routine.

    When household data includes both ``Number of second homes`` and a BTL count
    column (``number of buy to let properties`` / ``Number of buy to let properties``),
    only BTL units enter the rental matching pool and ``Corresponding Additionally
    Owned Houses ID``; second homes are excluded from tenant matching. Surveys
    without that split (e.g. HFCS) keep the previous behaviour: all non-primary
    properties are treated as BTL for this step. If those columns exist but are
    all zero while ``Number of Properties other than Household Main Residence`` is
    positive (placeholder columns), the split is ignored so private renters are not
    reclassified to social housing solely due to BTL summing to zero.

    If the second-home and BTL count columns imply at least one non-primary property
    but ``Number of Properties other than Household Main Residence`` is zero or too small
    (mapping inconsistency in some WAS builds), ``_btl_allocation`` bumps ``other`` to
    ``second homes + BTL`` so BTL stock and ``rental_df`` are not empty by construction.

    **Preserving rich tenure mixes (e.g. WAS):** Survey-specific columns are respected:
    (i) second-home vs BTL split keeps holiday homes out of the tenant-matching pool;
    (ii) when ``Landlord`` codes are present, the overflow heuristic that reclassifies
    private renters (tenure 3) to social (-1) is skipped, so observed landlord/tenant
    structure is not overwritten solely because BTL stock is scarce.
"""

import logging

import numpy as np
import pandas as pd
import scipy as sp
from scipy.optimize import linear_sum_assignment as lsa
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer  # noqa

from macro_data.processing.synthetic_population.synthetic_population import (
    SyntheticPopulation,
)
from macro_data.util.clean_data import remove_outliers
from macro_data.util.imputation import apply_iterative_imputer

logger = logging.getLogger(__name__)

_BTL_COLUMN_NAMES = ("number of buy to let properties", "Number of buy to let properties")


def _tenure_series(household_data: pd.DataFrame) -> pd.Series | None:
    """HFCS-style tenure as float (handles ``3`` vs ``3.0``). None if no tenure column."""
    if "Tenure" in household_data.columns:
        col = "Tenure"
    elif "Tenure Status of the Main Residence" in household_data.columns:
        col = "Tenure Status of the Main Residence"
    else:
        return None
    return pd.to_numeric(household_data[col], errors="coerce")


def _btl_allocation(household_data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """BTL counts per household and value of other properties attributed to BTL.

    Second homes do not receive rental rows. ``Value of other Properties`` is
    split in proportion to (BTL / other properties) when a WAS-style split is
    present; otherwise all of it is attributed to BTL (HFCS-style).

    Returns:
        btl_counts: int array, length ``len(household_data)``
        value_btl: float array, BTL share of ``Value of other Properties``
    """
    n = len(household_data)
    other = (
        pd.to_numeric(
            household_data["Number of Properties other than Household Main Residence"],
            errors="coerce",
        )
        .fillna(0)
        .clip(lower=0)
        .values.astype(int)
    )
    sh_col = "Number of second homes"
    btl_col = next((c for c in _BTL_COLUMN_NAMES if c in household_data.columns), None)
    if sh_col in household_data.columns and btl_col is not None:
        second_raw = pd.to_numeric(household_data[sh_col], errors="coerce").fillna(0).clip(lower=0).values.astype(int)
        btl_raw = pd.to_numeric(household_data[btl_col], errors="coerce").fillna(0).clip(lower=0).values.astype(int)
        # Some WAS builds report other=0 while second+btl>0; bump other so BTL stock survives.
        other = np.maximum(other, second_raw + btl_raw)
        second = np.minimum(second_raw, other)
        btl = np.minimum(btl_raw, np.maximum(0, other - second))
        # Placeholder columns (all zero) with other>0: fall back to HFCS-style (all non-primary = BTL)
        # so private renters are not forced into social housing solely because BTL sums to zero.
        if int(np.sum(second)) == 0 and int(np.sum(btl)) == 0 and int(np.sum(other)) > 0:
            btl = other.copy()
    else:
        btl = other.copy()
    v_other = pd.to_numeric(household_data["Value of other Properties"], errors="coerce").fillna(0).values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(other > 0, btl.astype(float) / other.astype(float), 0.0)
    value_btl = v_other * frac
    return btl, value_btl


def set_housing_df(
    synthetic_population: SyntheticPopulation,
    rental_income_taxes: float,
    social_housing_rent: float,
    total_imputed_rent: float,
    total_paid_rent: float | None = None,
) -> pd.DataFrame:
    """Create and harmonize the housing market dataset.

    This function reconciles housing data through several steps:
    1. Owner-Occupied Properties:
       - Reconciling ownership records with survey data
       - Harmonizing property values across sources
       - Computing consistent imputed rents

    2. Rental Properties:
       - Reconciling landlord holdings with property records
       - Harmonizing rental income with payments
       - Adjusting for tax effects
       - Validating social housing data

    3. Data Cleaning:
       - Removing outliers in values and rents
       - Imputing missing data points
       - Validating price-rent relationships
       - Ensuring data consistency

    4. Market Reconciliation:
       - Harmonizing tenant-property relationships
       - Recording consistent ownership data
       - Updating household records

    Args:
        synthetic_population (SyntheticPopulation): Household survey data
        rental_income_taxes (float): Tax rate on rental income
        social_housing_rent (float): Standardized social housing rent
        total_imputed_rent (float): Total imputed rent for owned properties
        total_paid_rent (float, optional): Total rent paid by tenants, private and social.
            Private rents are scaled to meet it after matching. Survey rents are kept if None.

    Returns:
        pd.DataFrame: Harmonized housing market data with consistent
            ownership and rental relationships
    """
    owners_df = create_owners_df(synthetic_population)

    synthetic_population.household_data.loc[
        owners_df["Corresponding Owner Household ID"], "Corresponding Inhabited House ID"
    ] = owners_df["House ID"].to_numpy(dtype=np.int64, copy=False)

    synthetic_population.household_data.loc[
        owners_df["Corresponding Owner Household ID"], "Corresponding Property Owner"
    ] = owners_df["Corresponding Owner Household ID"].to_numpy(dtype=np.int64, copy=False)

    landlord_ids, num_additional_properties, property_values_btl = housing_info_from_population(
        rental_income_taxes, synthetic_population
    )

    rental_income = synthetic_population.household_data["Rental Income from Real Estate"].values

    rental_df = create_rental_df(
        num_additional_properties=num_additional_properties,
        landlord_ids=landlord_ids,
        property_values=property_values_btl,
        id_start=int(owners_df["House ID"].max()) + 1,
        rental_income=rental_income,
        rental_income_taxes=rental_income_taxes,
    )
    n_hh = len(synthetic_population.household_data)
    if len(rental_df) == 0:
        additionnally_owned_house_ids = [[] for _ in range(n_hh)]
    else:
        additionnally_owned_house_ids = np.array_split(rental_df.index, np.cumsum(num_additional_properties))[:-1]

    synthetic_population.household_data["Corresponding Additionally Owned Houses ID"] = additionnally_owned_house_ids

    if len(owners_df) == 0 or len(rental_df) == 0:
        logger.warning(
            "Housing concatenation: owners_df or rental_df is empty "
            "(owners_df=%d rows, rental_df=%d rows). Result may have unexpected dtypes.",
            len(owners_df),
            len(rental_df),
        )
    if len(rental_df) == 0:
        housing_df = owners_df.copy()
    else:
        housing_df = pd.concat([owners_df, rental_df], ignore_index=True)
    housing_df = housing_df.reset_index(drop=True)

    if len(housing_df) == 0:
        logger.warning("Housing dataframe is empty; skipping harmonization and returning empty dataframe.")
        return housing_df

    v = pd.to_numeric(housing_df["Value"], errors="coerce")
    r = pd.to_numeric(housing_df["Rent"], errors="coerce")
    finite = v.notna() & r.notna() & np.isfinite(v.to_numpy()) & np.isfinite(r.to_numpy())
    # Enforce a minimum price-to-annual-rent ratio of 60 before imputing.
    invalid_values = finite & (v < 60.0 * r)
    housing_df.loc[invalid_values, "Value"] = np.nan

    if len(housing_df) > 1 and housing_df[["Rent", "Value"]].notna().all().all():
        try:
            housing_df = remove_outliers(housing_df, cols=["Rent", "Value"], quantile=0.2, use_logpdf=False)
        except (ValueError, RuntimeWarning):
            pass

    if all(col in housing_df.columns for col in ["Rent", "Value"]):
        if not housing_df[["Rent", "Value"]].notna().any().all():
            logger.warning(
                "Housing imputation: Rent or Value has no observed values; " "skipping imputer and filling with 0."
            )
        else:
            try:
                housing_df = apply_iterative_imputer(housing_df, ["Rent", "Value"])
            except (ValueError, IndexError):
                pass
        # Cast first to avoid fillna downcast warning.
        cols = housing_df[["Rent", "Value"]].astype(float)
        housing_df[["Rent", "Value"]] = cols.fillna(0)

    housing_df["Rent"] = housing_df["Rent"].astype(float)
    rent_under_social_housing = housing_df["Rent"] < social_housing_rent
    housing_df.loc[rent_under_social_housing, "Rent"] = float(social_housing_rent)

    if len(landlord_ids) > 0:
        restate_values = np.concatenate(
            [
                [property_values_btl[landlord_id] / num_additional_properties[landlord_id]]
                * num_additional_properties[landlord_id]
                for landlord_id in landlord_ids
            ]
        )
    else:
        restate_values = np.array([])
    if len(restate_values) > 0 and owners_df.shape[0] < len(housing_df):
        housing_df.loc[owners_df.shape[0] :, "Value"] = restate_values

    # Rescale owner-occupied imputed rents so their sum matches ``total_imputed_rent``.
    owned_houses = housing_df["Is Owner-Occupied"]
    synthetic_population.household_data["Rent Imputed"] = 0.0
    owned_rent_sum = housing_df.loc[owned_houses, "Rent"].sum()
    rescale_factor = total_imputed_rent / owned_rent_sum if owned_rent_sum else 0.0
    housing_df.loc[owned_houses, "Rent"] *= rescale_factor

    # Owners, part-owners and free-users all get an imputed rent entry.
    t_own = _tenure_series(synthetic_population.household_data)
    if t_own is None:
        owner_indices = np.ones(len(synthetic_population.household_data), dtype=bool)
    else:
        owner_indices = t_own.isin([1, 2, 4]).fillna(False).to_numpy(dtype=bool)
    synthetic_population.household_data.loc[owner_indices, "Rent Imputed"] = housing_df.loc[owned_houses, "Rent"].values

    match_renters_to_properties(
        synthetic_population=synthetic_population,
        housing_market_df=housing_df,
        rental_income_taxes=rental_income_taxes,
    )
    if total_paid_rent is not None:
        scale_private_rents(synthetic_population.household_data, housing_df, total_paid_rent)

    return housing_df


def scale_private_rents(household_data: pd.DataFrame, housing_df: pd.DataFrame, total_paid_rent: float) -> None:
    """Scale private rents so that, with social rent, rent paid sums to ``total_paid_rent``.

    Tenants' rent, the rent of let houses and landlords' rental income are scaled by the
    same factor, so rent paid still equals rent received plus tax. Social rent follows
    the government rule and is left unchanged.
    """
    t = _tenure_series(household_data)
    if t is None:
        return
    private = t.eq(3).fillna(False).to_numpy(dtype=bool)
    private_rent = household_data.loc[private, "Rent Paid"].sum()
    if private_rent <= 0:
        return
    factor = max(total_paid_rent - household_data.loc[~private, "Rent Paid"].sum(), 0.0) / private_rent
    household_data.loc[private, "Rent Paid"] *= factor
    household_data["Rental Income from Real Estate"] *= factor
    let = ~pd.Series(housing_df["Is Owner-Occupied"], dtype="boolean").fillna(False).astype(bool)
    housing_df.loc[let, "Rent"] *= factor


def create_owners_df(synthetic_population: SyntheticPopulation) -> pd.DataFrame:
    """Create dataframe of owner-occupied properties.

    This function creates a dataframe of owner-occupied properties and their households by:
    1. Fetching a list of all households that own, part own or have free use of their home
    2. Creates unique IDs for each of their houses
    3. Creates separate columns for owner ID and occupant ID
    4. Uses corresponding household ID from the survey to fill owner and occupant ID columns

    The simplifying assumption is that households that part own or have free use of their property
    will one day own their property outright (e.g. through rent-to-buy or inheritance).

    Args:
        synthetic_population (SyntheticPopulation): Household survey data
            with tenure information

    Returns:
        pd.DataFrame: Harmonized owner-occupied property dataset with:
            - House ID: Unique property identifier
            - Is Owner-Occupied: Always True for this dataset
            - Corresponding Owner Household ID: Owner identifier
            - Corresponding Inhabitant Household ID: Same as owner
            - Value: Harmonized property value
            - Rent: NaN (filled later with imputed rent)
    """
    t = _tenure_series(synthetic_population.household_data)
    if t is None:
        households_owning = np.ones(len(synthetic_population.household_data), dtype=bool)
    else:
        households_owning = t.isin([1, 2, 4]).fillna(False).to_numpy(dtype=bool)
    owners_df = pd.DataFrame(index=range(households_owning.sum()))
    owners_df["House ID"] = owners_df.index

    owners_df["Is Owner-Occupied"] = True
    owners_df["Corresponding Owner Household ID"] = synthetic_population.household_data.loc[households_owning].index
    owners_df["Corresponding Inhabitant Household ID"] = synthetic_population.household_data.loc[
        households_owning
    ].index

    owners_df = pd.merge(
        owners_df,
        synthetic_population.household_data["Value of the Main Residence"],
        right_index=True,
        left_on="Corresponding Owner Household ID",
    )

    owners_df.rename(columns={"Value of the Main Residence": "Value"}, inplace=True)

    owners_df["Rent"] = np.nan
    return owners_df


def create_rental_df(
    num_additional_properties: np.ndarray,
    landlord_ids: np.ndarray | list,
    property_values: np.ndarray,
    id_start: int,
    rental_income: np.ndarray,
    rental_income_taxes: float,
) -> pd.DataFrame:
    """Create dataframe of rented properties.

    This function created a dataframe of rented properties, their owners and their occupants by:
    1. Creating a dataframe with one row per rented property
    2. Assigning unique IDs to each property
    3. Assigning landlord IDs to each property
    4. Assigning rental income to each property
    5. Assigning property values to each property

    The process ensures:
    - Property holdings match across sources
    - Rental income is consistently recorded
    - Tax effects are properly handled
    - Values are properly distributed

    Args:
        num_additional_properties (np.ndarray): Properties per landlord
        landlord_ids (np.ndarray | list): Unique landlord identifiers
        property_values (np.ndarray): Total property values per landlord
        id_start (int): Starting ID for rental properties
        rental_income (np.ndarray): Rental income per landlord
        rental_income_taxes (float): Tax rate on rental income

    Returns:
        pd.DataFrame: Harmonized rental property dataset with:
            - House ID: Unique property identifier
            - Is Owner-Occupied: Always False
            - Corresponding Owner Household ID: Landlord identifier
            - Rent: Harmonized rental rate
            - Value: Reconciled property value
    """
    number_available_properties = int(num_additional_properties.sum())
    rental_df = pd.DataFrame(index=range(number_available_properties))
    rental_df["House ID"] = rental_df.index + id_start
    rental_df["Is Owner-Occupied"] = False
    if len(landlord_ids) == 0:
        return pd.DataFrame(
            columns=["House ID", "Is Owner-Occupied", "Value", "Rent", "Corresponding Owner Household ID"]
        )

    ownership_array = np.concatenate(
        [[landlord_id] * num_additional_properties[landlord_id] for landlord_id in landlord_ids]
    )

    rental_df["Corresponding Owner Household ID"] = ownership_array

    rental_df["Rent"] = (
        1.0
        / (1 - rental_income_taxes)
        * np.concatenate(
            [
                [rental_income[landlord_id] / num_additional_properties[landlord_id]]
                * num_additional_properties[landlord_id]
                for landlord_id in landlord_ids
            ]
        )
    )

    rental_df["Value"] = np.concatenate(
        [
            [property_values[landlord_id] / num_additional_properties[landlord_id]]
            * num_additional_properties[landlord_id]
            for landlord_id in landlord_ids
        ]
    )

    rental_df.index = rental_df["House ID"]

    return rental_df


def housing_info_from_population(rental_income_taxes: float, synthetic_population: SyntheticPopulation):
    """Create landlord IDs and number of BTL properties per landlord.

    This function estimates the number of buy-to-let properties per landlord and their IDs by:
    1. Counting up all the renters using survey tenure status (response ``3``)
    2. Counting up non-primary properties that are BTL (or all such properties if no second-home split)
    3. If more renters than BTL units, the additional renters are assumed to be social renters
       (via :func:`set_social_housing_renters`)
    4. Rescaling rent paid to match rent received minus taxes
    5. Fetching owner IDs and assigning them to houses as landlord IDs

    When ``Number of second homes`` and a BTL column are present, second homes are
    excluded from the rental stock. Otherwise (e.g. HFCS), all non-primary
    properties are treated as BTL for matching.

    Args:
        rental_income_taxes (float): Tax rate on rental income
        synthetic_population (SyntheticPopulation): Household survey data

    Returns:
        tuple:
            - landlord_ids (np.ndarray): Unique landlord identifiers
            - num_additional_properties (np.ndarray): BTL properties per household (positional index)
            - property_values_btl (np.ndarray): ``Value of other Properties`` share on BTL units per household
    """
    household_data = synthetic_population.household_data
    btl_counts, property_values_btl = _btl_allocation(household_data)

    t = _tenure_series(household_data)
    num_renters = 0 if t is None else int(t.eq(3).sum())
    num_other_properties_owned = int(np.sum(btl_counts))

    # When survey ``Landlord`` codes are present we trust the social/private split from the data
    # (llord 1-2 => social, llord 3-7 => private) and do not reclassify via the overflow heuristic.
    has_landlord_codes = (
        "Landlord" in household_data.columns
        and pd.to_numeric(household_data["Landlord"], errors="coerce").isin([1, 2, 3, 4, 5, 6, 7]).any()
    )
    if num_renters > num_other_properties_owned and not has_landlord_codes:
        set_social_housing_renters(num_other_properties_owned, num_renters, synthetic_population)

    # Rescale total rent received to match rent paid minus taxes.
    ind_curr_btl = np.flatnonzero(household_data["Rental Income from Real Estate"] > 0.0)
    if len(ind_curr_btl) > 0:
        rent_income_sum = household_data.loc[ind_curr_btl, "Rental Income from Real Estate"].sum()
        if rent_income_sum > 0:
            rescale_variable = (1 - rental_income_taxes) * household_data["Rent Paid"].sum() / rent_income_sum
            household_data.loc[ind_curr_btl, "Rental Income from Real Estate"] *= rescale_variable
    num_additional_properties = btl_counts.astype(int)
    landlord_ids = np.flatnonzero(num_additional_properties > 0)
    return landlord_ids, num_additional_properties, property_values_btl


def set_social_housing_renters(
    num_other_properties_owned: int,
    num_renters: int,
    synthetic_population: SyntheticPopulation,
):
    """Social housing allocation.

    If there are more renters than surplus properties owned by owner-occupying households,
    this function defines them as social renters:
    1. Count how many renters there are (tenure code ``3``)
    2. Count whether there are more renters than surplus properties
    3. Assign those excess renters to social housing by giving them tenure status ``-1``
    4. Update those households' tenure status records
    5. Update the rent they pay to the social housing rent level

    This is a placeholder simplification pending further work to incorporate social housing data.

    Args:
        num_other_properties_owned (int): Total private rental properties
        num_renters (int): Total number of renters
        synthetic_population (SyntheticPopulation): Household survey data
    """
    t = _tenure_series(synthetic_population.household_data)
    if t is None:
        ind_curr_renting = np.array([], dtype=int)
    else:
        ind_curr_renting = np.flatnonzero(t.eq(3).to_numpy())

    if "Income" not in synthetic_population.household_data.columns:
        synthetic_population.household_data["Income"] = 0.0

    # Never force landlord-coded private renters (Landlord 3-7) into social housing.
    if "Landlord" in synthetic_population.household_data.columns:
        landlord = pd.to_numeric(synthetic_population.household_data["Landlord"], errors="coerce")
        private_landlord_mask = landlord.isin([3, 4, 5, 6, 7]).values
        ind_curr_renting = ind_curr_renting[~private_landlord_mask[ind_curr_renting]]

    if len(ind_curr_renting) > 0:
        renters_now_in_sh_rel = np.argsort(synthetic_population.household_data["Income"].values[ind_curr_renting])[
            0 : num_renters - num_other_properties_owned
        ]
    else:
        renters_now_in_sh_rel = np.array([], dtype=int)
    renters_now_in_sh = ind_curr_renting[renters_now_in_sh_rel]

    if "Tenure" in synthetic_population.household_data.columns:
        tenure_col = "Tenure"
    elif "Tenure Status of the Main Residence" in synthetic_population.household_data.columns:
        tenure_col = "Tenure Status of the Main Residence"
    else:
        tenure_col = "Tenure"
        synthetic_population.household_data[tenure_col] = 1  # default to owning
    synthetic_population.household_data.loc[renters_now_in_sh, tenure_col] = -1
    synthetic_population.household_data.loc[renters_now_in_sh, "Rent Paid"] = synthetic_population.social_housing_rent


def match_renters_to_properties(
    synthetic_population: SyntheticPopulation,
    housing_market_df: pd.DataFrame,
    rental_income_taxes: float,
    max_matching_size: int = 1000,
) -> None:
    """Match renters to properties.

    This function allocates renters to rented out properties by:
    1. Fetching renters' data on how much rent they pay
    2. Fetching landlords' data on how much rent they receive
    3. Matching renters to landlords by finding the closest rent paid to rent received
    4. Make sure non-renters don't pay rent
    5. Update renters' rent to be in line with housing market data

    This matching is fairly imprecise. Part-owners who pay rent are omitted from this process,
    instead treated like owner-occupiers.

    Args:
        synthetic_population (SyntheticPopulation): Household survey data
        housing_market_df (pd.DataFrame): Property register data
        rental_income_taxes (float): Tax rate on rental income
        max_matching_size (int, optional): Maximum chunk size for processing.
            Defaults to 1000.
    """
    is_owner = pd.Series(housing_market_df["Is Owner-Occupied"], dtype="boolean").fillna(False).astype(bool)
    rented = ~is_owner
    rented_arr = rented.to_numpy()
    # Positional indexing with ``iloc`` to avoid index-alignment issues.
    if rented_arr.any():
        rent_rec = housing_market_df.iloc[rented_arr, housing_market_df.columns.get_loc("Rent")].values
    else:
        rent_rec = np.array([])

    t = _tenure_series(synthetic_population.household_data)
    if t is None:
        renters_ind = np.array([], dtype=int)
        renters = pd.Series(False, index=synthetic_population.household_data.index)
        owner_mask = pd.Series(True, index=synthetic_population.household_data.index)
        social_mask = None
    else:
        renters = t.eq(3).fillna(False)
        renters_ind = np.flatnonzero(renters.to_numpy())
        owner_mask = t.isin([1, 2, 4]).fillna(False)
        social_mask = t.eq(-1).fillna(False)
    rent_paid = synthetic_population.household_data.loc[renters, "Rent Paid"].values

    # Chunking assumes equal chunk sizes for rental rows and renters; rectangular matching
    # (e.g. more BTL units than private renters when Landlord codes block overflow) needs one shot.
    if len(rent_rec) != len(rent_paid):
        n_split = 1
    else:
        n_split = int(len(rent_rec) / max_matching_size) if len(rent_rec) > max_matching_size else 1
    rent_rec_split = np.array_split(rent_rec, n_split)
    rent_paid_split = np.array_split(rent_paid, n_split)

    split_offset_rec, split_offset_paid = 0, 0
    corr_renters_by_house_id_rel = np.full(rent_rec.shape, np.nan)

    for chunk_ind in range(len(rent_rec_split)):
        curr_rent_rec = rent_rec_split[chunk_ind]
        curr_rent_paid = rent_paid_split[chunk_ind]
        cost = sp.spatial.distance_matrix(curr_rent_rec[:, None], curr_rent_paid[:, None])
        curr_properties, curr_renters = lsa(cost)
        corr_renters_by_house_id_rel[split_offset_rec + curr_properties] = renters_ind[curr_renters + split_offset_paid]
        split_offset_rec += len(curr_rent_rec)
        split_offset_paid += len(curr_rent_paid)

    corr_renters_by_house_id_hb = np.full(housing_market_df.shape[0], np.nan)
    corr_renters_by_house_id_hb[rented_arr] = corr_renters_by_house_id_rel
    housing_market_df.loc[rented, "Corresponding Inhabitant Household ID"] = corr_renters_by_house_id_hb[rented_arr]

    housing_market_df["Up for Rent"] = housing_market_df["Corresponding Inhabitant Household ID"].isna()

    housing_market_df["Corresponding Owner Household ID"] = housing_market_df[
        "Corresponding Owner Household ID"
    ].astype(int)

    owners_to_renters = (
        housing_market_df.loc[rented]
        .groupby("Corresponding Owner Household ID")["Corresponding Inhabitant Household ID"]
        .apply(list)
    )

    synthetic_population.household_data["Corresponding Renters"] = [
        [] for _ in range(len(synthetic_population.household_data))
    ]
    mapped_renters = synthetic_population.household_data.index.map(owners_to_renters)
    synthetic_population.household_data.loc[~mapped_renters.isna(), "Corresponding Renters"] = mapped_renters[
        ~mapped_renters.isna()
    ]

    mapped_df = housing_market_df.dropna(subset=["Corresponding Inhabitant Household ID"]).set_index(
        "Corresponding Inhabitant Household ID"
    )
    mapped_df.index = mapped_df.index.astype(int)
    mapped_df.index.name = synthetic_population.household_data.index.name

    house_ids_mapped = pd.to_numeric(mapped_df["House ID"], errors="coerce").astype(np.int64)
    synthetic_population.household_data.loc[mapped_df.index, "Corresponding Inhabited House ID"] = house_ids_mapped
    if social_mask is not None:
        synthetic_population.household_data.loc[social_mask, "Corresponding Inhabited House ID"] = -1

    # Only reset rent for owners / part-owners / free-users; preserve processed rent for renters.
    synthetic_population.household_data.loc[owner_mask, "Rent Paid"] = 0

    # Update rent for renting households using housing market data where available.
    # This preserves survey-processed rent for households not mapped to a specific house.
    ior_col = mapped_df["Is Owner-Occupied"]
    is_owner_renters = pd.Series(
        np.where(ior_col.isna(), False, ior_col.astype(bool)),
        index=ior_col.index,
        dtype=bool,
    )
    renter_mapping = mapped_df.loc[~is_owner_renters].dropna()
    if len(renter_mapping) > 0:
        synthetic_population.household_data.loc[renter_mapping.index, "Rent Paid"] = renter_mapping["Rent"]

    rental_income = rented & ~housing_market_df["Up for Rent"]

    earned_rent = housing_market_df.loc[rental_income].groupby("Corresponding Owner Household ID")["Rent"].sum() * (
        1 - rental_income_taxes
    )
    earned_rent.index.name = synthetic_population.household_data.index.name

    # Zero rental income for every household before reassigning earned rent to matched BTL
    # landlords. Households with rental income from properties outside the BTL pool (e.g. second
    # homes / holiday lets) have no tenant counterpart inside the model, so keeping their income
    # would inflate the GDP income side without a matching output-side flow and break the
    # rent-accounting identity ``real_rent_paid == hh_rental_income + cg_rent_received + taxes_rental_income``.
    # Modelling external rent flows properly would require adding them to the output side as well.
    synthetic_population.household_data["Rental Income from Real Estate"] = 0.0
    synthetic_population.household_data.loc[earned_rent.index.values, "Rental Income from Real Estate"] = (
        earned_rent.values
    )

    synthetic_population.household_data["Corresponding Additionally Owned Houses ID"] = (
        synthetic_population.household_data["Corresponding Additionally Owned Houses ID"].apply(list)
    )

    synthetic_population.household_data["Rent Paid"] = synthetic_population.household_data["Rent Paid"].fillna(0)
    synthetic_population.household_data["Rental Income from Real Estate"] = synthetic_population.household_data[
        "Rental Income from Real Estate"
    ].fillna(0)
