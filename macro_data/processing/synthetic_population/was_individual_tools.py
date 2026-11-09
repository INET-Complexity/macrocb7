import logging

import numpy as np
import pandas as pd

from macro_data.readers.io_tables.industries import ALL_INDUSTRIES, ONS_INDUSTRIES
from macro_data.readers.io_tables.mappings import ICIO_AGGREGATE_INV
from macro_data.util.clean_data import remove_outliers
from macro_data.util.imputation import apply_iterative_imputer

# UK SIC 2007 coincides with NACE Rev. 2 at division (2-digit) level. (first, last, industry) ranges map
# divisions to the model's ICIO industries, e.g. A01 covers A01-A02 and J62 covers J62-J63.
SIC_DIVISION_RANGES = [
    (1, 2, "A01"),
    (3, 3, "A03"),
    (5, 6, "B05"),
    (7, 8, "B07"),
    (9, 9, "B09"),
    (10, 12, "C10T12"),
    (13, 15, "C13T15"),
    (16, 16, "C16"),
    (17, 18, "C17"),
    *[(d, d, f"C{d}") for d in range(19, 31)],
    (31, 33, "C31T33"),
    (35, 35, "D"),
    (36, 39, "E"),
    (41, 43, "F"),
    (45, 47, "G"),
    *[(d, d, f"H{d}") for d in range(49, 54)],
    (55, 56, "I"),
    (58, 60, "J58T60"),
    (61, 61, "J61"),
    (62, 63, "J62"),
    (64, 66, "K"),
    (68, 68, "L"),
    (69, 75, "M"),
    (77, 82, "N"),
    (84, 84, "O"),
    (85, 85, "P"),
    (86, 88, "Q"),
    (90, 99, "R_S"),  # includes T (households as employers) and U (extraterritorial), as for HFCS
]
SIC_DIVISION_TO_INDUSTRY = {
    d: industry for first, last, industry in SIC_DIVISION_RANGES for d in range(first, last + 1)
}

# Inclusive ranges on the zero-padded 5-digit SIC integer (01110 is 1110).
ONS_SIC_RANGES = [
    (1110, 1700, "A01"),
    (2100, 2400, "A02"),
    (3110, 3220, "A03"),
    (5100, 5200, "B05"),
    (6100, 6200, "B06 & B07"),
    (7100, 7290, "B06 & B07"),
    (8110, 8990, "B08"),
    (9100, 9900, "B09"),
    (10110, 10130, "C101"),
    (10200, 10390, "C102_3"),
    (10410, 10420, "C104"),
    (10510, 10520, "C105"),
    (10610, 10620, "C106"),
    (10710, 10730, "C107"),
    (10810, 10890, "C108"),
    (10910, 10920, "C109"),
    (11010, 11060, "C1101T1106 & C12"),
    (11070, 11070, "C1107"),
    (12000, 12000, "C1101T1106 & C12"),
    (13100, 13990, "C13"),
    (14110, 14390, "C14"),
    (15110, 15200, "C15"),
    (16100, 16290, "C16"),
    (17110, 17290, "C17"),
    (18110, 18200, "C18"),
    (19100, 19200, "C19"),
    (20110, 20119, "C20A"),
    (20120, 20129, "C20C"),
    (20130, 20139, "C20A"),
    (20140, 20149, "C20B"),
    (20150, 20159, "C20A"),
    (20160, 20179, "C20B"),
    (20200, 20209, "C20C"),
    (20300, 20309, "C203"),
    (20410, 20420, "C204"),
    (20510, 20590, "C205"),
    (20600, 20609, "C20B"),
    (21100, 21200, "C21"),
    (22110, 22290, "C22"),
    (23110, 23490, "C23OTHER"),
    (23510, 23690, "C235_6"),
    (23700, 23990, "C23OTHER"),
    (24100, 24390, "C241T243"),
    (24410, 24540, "C244_5"),
    (25110, 25990, "C25"),
    (26110, 26800, "C26"),
    (27110, 27900, "C27"),
    (28110, 28990, "C28"),
    (29100, 29320, "C29"),
    (30110, 30120, "C301"),
    (30200, 30200, "C30OTHER"),
    (30300, 30300, "C303"),
    (30400, 30400, "C30OTHER"),
    (30910, 30990, "C30OTHER"),
    (31010, 31090, "C31"),
    (32110, 32990, "C32"),
    (33110, 33149, "C33OTHER"),
    (33150, 33150, "C3315"),
    (33160, 33160, "C3316"),
    (33170, 33200, "C33OTHER"),
    (35110, 35140, "D351"),
    (35210, 35300, "D352_3"),
    (36000, 36000, "E36"),
    (37000, 37000, "E37"),
    (38110, 38320, "E38"),
    (39000, 39000, "E39"),
    (41100, 43990, "F41, F42 & F43"),
    (45110, 45400, "G45"),
    (46110, 46900, "G46"),
    (47110, 47990, "G47"),
    (49100, 49200, "H491_2"),
    (49310, 49500, "H493T495"),
    (50100, 50400, "H50"),
    (51100, 51220, "H51"),
    (52100, 52290, "H52"),
    (53100, 53200, "H53"),
    (55100, 55900, "I55"),
    (56100, 56300, "I56"),
    (58110, 58290, "J58"),
    (59110, 60200, "J59 & J60"),
    (61100, 61900, "J61"),
    (62010, 62090, "J62"),
    (63110, 63990, "J63"),
    (64110, 64990, "K64"),
    (65110, 65300, "K65.1-2 & K65.3"),
    (66110, 66300, "K66"),
    (68100, 68209, "L68BXL683"),
    (68310, 68320, "L683"),
    (69101, 69109, "M691"),
    (69201, 69209, "M692"),
    (70100, 70220, "M70"),
    (71110, 71200, "M71"),
    (72110, 72200, "M72"),
    (73110, 73200, "M73"),
    (74100, 74900, "M74"),
    (75000, 75000, "M75"),
    (77110, 77400, "N77"),
    (78100, 78300, "N78"),
    (79110, 79900, "N79"),
    (80100, 80300, "N80"),
    (81100, 81300, "N81"),
    (82110, 82990, "N82"),
    (84110, 84300, "O84"),
    (85100, 85600, "P85"),
    (86100, 86900, "Q86"),
    (87100, 88990, "Q87 & Q88"),
    (90010, 90040, "R90"),
    (91010, 91040, "R91"),
    (92000, 92000, "R92"),
    (93110, 93290, "R93"),
    (94110, 94990, "S94"),
    (95110, 95290, "S95"),
    (96010, 96090, "S96"),
    (97000, 97000, "T97"),
]


def _uses_ons_industries(industries: list[str]) -> bool:
    industry_set = set(industries)
    return industry_set.issubset(ONS_INDUSTRIES) and not industry_set.issubset(ALL_INDUSTRIES)


def _ons_codes_for_sic(value: float) -> list[str]:
    if pd.isna(value) or value <= 0:
        return []
    code = int(value)
    if code < 100:
        start = code * 1000
        end = start + 999
        matches = []
        for first, last, industry in ONS_SIC_RANGES:
            if last >= start and first <= end and industry not in matches:
                matches.append(industry)
        return matches
    five_digit = int(f"{code:05d}") if code < 10000 else code
    hits = [(last - first, industry) for first, last, industry in ONS_SIC_RANGES if first <= five_digit <= last]
    if not hits:
        return []
    hits.sort()
    return [hits[0][1]]


def sic_to_industry(
    sic: pd.Series,
    industries: list[str],
    value_added: pd.Series | None = None,
) -> pd.Series:
    """Map WAS SIC 2007 codes to positions in ``industries`` (NaN where missing or unmapped).

    WAS stores either the 2-digit division (1-99) or the full 5-digit code as an integer, which loses the
    leading zero of divisions 01-09 (e.g. 01110 -> 1110), so codes of 1000 or more are divided by 1000.
    Industries absent from ``industries`` (e.g. a model run on aggregate sectors) fall back to their section.
    ONS industry lists map a 5-digit code to one industry and split a division across the ONS
    codes it covers in proportion to value added.
    """
    sic = pd.to_numeric(sic, errors="coerce")
    if _uses_ons_industries(industries):
        return _sic_to_ons_positions(sic, industries, value_added)
    division = sic.where(sic < 1000, sic // 1000).where(sic > 0)
    industry = division.map(SIC_DIVISION_TO_INDUSTRY)
    industry = industry.where(industry.isin(industries), industry.map(ICIO_AGGREGATE_INV))
    return industry.map(dict(zip(industries, range(len(industries)))))


def _sic_to_ons_positions(
    sic: pd.Series,
    industries: list[str],
    value_added: pd.Series | None,
) -> pd.Series:
    position = {code: index for index, code in enumerate(industries)}
    weights = value_added if value_added is not None else pd.Series(dtype=float)
    assigned = pd.Series(np.nan, index=sic.index, dtype=float)
    grouped: dict[tuple[str, ...], list] = {}
    for index, value in sic.items():
        candidates = [code for code in _ons_codes_for_sic(value) if code in position]
        if not candidates:
            continue
        if len(candidates) == 1:
            assigned.at[index] = position[candidates[0]]
            continue
        grouped.setdefault(tuple(candidates), []).append(index)
    for candidates, indexes in grouped.items():
        shares = np.array([max(float(weights.get(code, 0.0)), 0.0) for code in candidates])
        if shares.sum() <= 0:
            shares = np.ones(len(candidates))
        shares = shares / shares.sum()
        positions = [position[code] for code in candidates]
        drawn = np.random.choice(positions, size=len(indexes), p=shares)
        assigned.loc[indexes] = drawn
    return assigned


def process_individual_data(
    individual_data: pd.DataFrame,
    industries: list[str],
    scale: int,
    total_unemployment_benefits: float,
    unemployment_rate: float,
    participation_rate: float,
    n_firms_by_industry: list[int] | np.ndarray,
    value_added: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Process individual data by performing various data cleaning and transformation steps.

    Args:
        individual_data (pd.DataFrame): The individual data to be processed.
        industries (list[str]): The list of industries.
        scale (int): The scale factor.
        total_unemployment_benefits (float): The total unemployment benefits.
        unemployment_rate (float): The unemployment rate.
        participation_rate (float): The participation rate.
        n_firms_by_industry (list[int] | np.ndarray): The number of firms by industry.

    Returns:
        pd.DataFrame: The processed individual data.
    """

    n_industries = len(industries)

    # Age is left out of outlier removal. The check nulls every listed column, and
    # filling those ages from gender alone piles people onto the mean age.
    if len(individual_data) > 10:
        individual_data = remove_outliers(
            data=individual_data,
            cols=["Employee Income", "Gender", "Education", "Labour Status"],
            use_logpdf=False,
        )
    individual_data = fill_missing_gender(individual_data)
    individual_data = fill_individual_age(individual_data)
    individual_data = fill_individual_education(individual_data)
    individual_data = fill_individual_labour_status(individual_data)
    # Ensure Income exists for rate-adjustment functions (created later if missing)
    if "Income" not in individual_data.columns:
        individual_data["Income"] = (
            individual_data["Employee Income"].fillna(0.0).values
            + individual_data["Income from Unemployment Benefits"].fillna(0.0).values
        )
    individual_data = set_individual_activity_status(
        individual_data=individual_data,
        unemployment_rate=unemployment_rate,
        participation_rate=participation_rate,
    )
    individual_data = fill_individual_nace(
        individual_data,
        industries,
        n_firms_by_industry,
        n_industries,
        value_added=value_added,
    )
    n_unemployed = np.sum(individual_data["Activity Status"] == 2)

    # DANGER: if we don't have total unemployment benefits
    # we set them to 0; must be checked or filled in another way
    if total_unemployment_benefits is None:
        total_unemployment_benefits = 0.0
        logging.warning("Total unemployment benefits not found, setting to 0.0")

    individual_data = fill_individual_employee_income(
        individual_data, unemployment_benefits_by_individual=total_unemployment_benefits / n_unemployed, scale=scale
    )
    individual_data = set_individual_unemployed_income(
        individual_data, unemployment_benefits_by_individual=total_unemployment_benefits / n_unemployed
    )
    individual_data["Income"] = (
        individual_data["Employee Income"].fillna(0.0).values
        + individual_data["Income from Unemployment Benefits"].fillna(0.0).values
    )

    # Create Corresponding Household ID from HID column
    individual_data["Corresponding Household ID"] = individual_data["HID"]

    individual_data = individual_data[
        [
            "Gender",
            "Age",
            "Education",
            "Activity Status",
            "Employment Industry",
            "Employee Income",
            "Income from Unemployment Benefits",
            "Income",
            "Corresponding Household ID",
        ]
    ].copy()

    individual_data.loc[:, "Corresponding Invested Firm"] = np.nan
    individual_data.loc[:, "Corresponding Invested Bank"] = np.nan

    return individual_data


def fill_missing_gender(individual_data: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing gender values in the individual_data DataFrame using a probabilistic approach.

    Parameters:
        individual_data (pd.DataFrame): DataFrame containing individual data.

    Returns:
        pd.DataFrame: DataFrame with missing gender values filled.

    """
    missing_genders = individual_data["Gender"].isna()
    p_male = (individual_data["Gender"] == 1).mean()
    p_female = (individual_data["Gender"] == 2).mean()
    p_total = p_male + p_female
    p_male /= p_total
    p_female /= p_total
    individual_data.loc[missing_genders, "Gender"] = np.random.choice(
        [1, 2],
        missing_genders.sum(),
        p=[
            p_male,
            p_female,
        ],
        replace=True,
    )
    return individual_data


# DVAge17 (Round 7): 1 = 0-4, then five-year bands through 16 = 75-79, and 17 = 80+.
_WAS_AGE_MIDPOINT = {
    1: 2.5,
    2: 7.5,
    3: 12.5,
    4: 17.5,
    5: 22.5,
    6: 27.5,
    7: 32.5,
    8: 37.5,
    9: 42.5,
    10: 47.5,
    11: 52.5,
    12: 57.5,
    13: 62.5,
    14: 67.5,
    15: 72.5,
    16: 77.5,
    17: 85.0,
}


def age_in_was_band(grouped_age: float) -> float:
    """Draw a single year of age inside the WAS 17-category band."""
    if pd.isna(grouped_age):
        return np.nan
    category = int(grouped_age)
    midpoint = _WAS_AGE_MIDPOINT.get(category)
    if midpoint is None:
        return np.nan
    # 80+ is an open band; the others are five years wide.
    if category == 17:
        return midpoint + np.random.uniform(-5, 10)
    return midpoint + np.random.uniform(-2.5, 2.5)


def fill_individual_age(individual_data: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing ages without collapsing them onto the mean.

    A known WAS age band is redrawn inside that band. Otherwise the age is drawn
    from the observed ages of the same gender. Students are drawn from ages 6 to 18.
    """
    missing = individual_data["Age"].isna()
    grouped_col = "Grouped age (17 categories)"
    if missing.any() and grouped_col in individual_data.columns:
        grouped = pd.to_numeric(individual_data.loc[missing, grouped_col], errors="coerce")
        known_band = grouped.notna() & grouped.between(1, 17)
        individual_data.loc[grouped.index[known_band], "Age"] = grouped[known_band].map(age_in_was_band).to_numpy()
        missing = individual_data["Age"].isna()

    if not missing.any():
        return individual_data

    is_student = individual_data["Labour Status"] == 4
    student_missing = missing & is_student
    if student_missing.any():
        student_ages = individual_data.loc[is_student & ~missing & individual_data["Age"].between(6, 18), "Age"]
        pool = student_ages.to_numpy() if len(student_ages) else np.arange(6, 19)
        individual_data.loc[student_missing, "Age"] = np.random.choice(pool, int(student_missing.sum()), replace=True)
        missing = individual_data["Age"].isna()

    if not missing.any():
        return individual_data

    observed = individual_data.loc[~individual_data["Age"].isna(), "Age"]
    if observed.empty:
        individual_data.loc[missing, "Age"] = np.random.uniform(0, 100, int(missing.sum()))
        return individual_data

    for gender, idx in individual_data.loc[missing].groupby(individual_data["Gender"], dropna=False).groups.items():
        same_gender = individual_data["Gender"].eq(gender) & individual_data["Age"].notna()
        pool = individual_data.loc[same_gender, "Age"]
        if pool.empty:
            pool = observed
        individual_data.loc[idx, "Age"] = np.random.choice(pool.to_numpy(), size=len(idx), replace=True)
    return individual_data


def fill_individual_education(individual_data: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values in the 'Education' column of the individual_data DataFrame using iterative imputation.

    Parameters:
        individual_data (pd.DataFrame): The DataFrame containing individual data.

    Returns:
        pd.DataFrame: The DataFrame with missing values in the 'Education' column imputed.
    """
    individual_data = apply_iterative_imputer(individual_data, columns=["Gender", "Age", "Education"])
    individual_data["Education"] = individual_data["Education"].astype(int)
    return individual_data


def fill_individual_labour_status(individual_data: pd.DataFrame) -> pd.DataFrame:
    individual_data.loc[individual_data["Age"] < 16, "Labour Status"] = 4  # student
    individual_data.loc[individual_data["Labour Status"].isna(), "Labour Status"] = 2  # unemployed
    return individual_data


# Reason for economic inactivity: 1–6 = inactive; -9/-8 = not applicable/refusal → unemployed
REASON_INACTIVE_CODES = [1, 2, 3, 4, 5, 6]  # Student, caring, sick, retired, other


def convert_labour_status_to_activity_status(ls: int | float) -> int:
    """Convert labour status to activity status, handling missing/unknown values."""
    if pd.isna(ls):
        return 2  # Default to unemployed for missing values
    ls_int = int(ls)
    activity_status_map = {
        1: 1,  # Working → EMPLOYED
        2: 2,  # Not working → UNEMPLOYED (split by reason in set_individual_activity_status)
        4: 3,  # Student → NOT_ECONOMICALLY_ACTIVE
        -8: 2,
        -9: 2,
    }
    return activity_status_map.get(ls_int, 2)


def set_individual_activity_status(
    individual_data: pd.DataFrame,
    unemployment_rate: float,
    participation_rate: float,
) -> pd.DataFrame:
    """
    Sets the activity status of individuals in the given DataFrame based on the provided unemployment rate
    and participation rate.

    Parameters:
        individual_data (pd.DataFrame): The DataFrame containing individual data.
        unemployment_rate (float): The desired unemployment rate.
        participation_rate (float): The desired participation rate.

    Returns:
        pd.DataFrame: The updated DataFrame with activity status set for each individual.
    """
    # Turn the labour status into an activity status
    individual_data["Activity Status"] = individual_data["Labour Status"].map(
        convert_labour_status_to_activity_status,
    )
    # For labour status 2 (not working): use Reason for economic inactivity to split
    # UNEMPLOYED (2) vs NOT_ECONOMICALLY_ACTIVE (3). Reason 1–6 = inactive.
    if "Reason for economic inactivity" in individual_data.columns:
        ls2 = individual_data["Labour Status"].isin([2, 2.0])
        reason = pd.to_numeric(individual_data["Reason for economic inactivity"], errors="coerce")
        individual_data.loc[ls2 & reason.isin(REASON_INACTIVE_CODES), "Activity Status"] = 3

    # Adjust according to the participation rate
    current_participation_rate = np.sum(
        np.logical_and(
            individual_data["Activity Status"] != 3,
            individual_data["Age"] >= 16,
        )
    ) / np.sum(individual_data["Age"] >= 16)

    if participation_rate >= current_participation_rate:
        increase_participation_rate(individual_data, participation_rate)
    else:
        decrease_participation_rate(individual_data, participation_rate)

    # Adjust according to the unemployment rate
    n_unemployed = np.sum(individual_data["Activity Status"] == 2)
    n_employed = np.sum(individual_data["Activity Status"] == 1)
    current_unemployment_rate = n_unemployed / (n_unemployed + n_employed)

    if unemployment_rate >= current_unemployment_rate:
        increase_unemployment_rate(individual_data, n_employed, n_unemployed, unemployment_rate)
    else:
        decrease_unemployment_rate(individual_data, n_employed, n_unemployed, unemployment_rate)

    return individual_data


def decrease_unemployment_rate(
    individual_data: pd.DataFrame, n_employed: int, n_unemployed: int, unemployment_rate: float
) -> None:
    """
    Decreases the unemployment rate by transitioning individuals from unemployed to employed.

    Args:
        individual_data (pd.DataFrame): DataFrame containing individual data.
        n_employed (int): Number of currently employed individuals.
        n_unemployed (int): Number of currently unemployed individuals.
        unemployment_rate (float): Current unemployment rate.

    Returns:
        None
    """
    n_additional_employed = int(n_unemployed - unemployment_rate * (n_employed + n_unemployed))
    unemployed_pos = np.flatnonzero(individual_data["Activity Status"] == 2)
    n_select = min(max(0, n_additional_employed), len(unemployed_pos))
    if n_select > 0:
        rnd_pos = np.random.choice(unemployed_pos, n_select, replace=False)
        individual_data.iloc[rnd_pos, individual_data.columns.get_loc("Activity Status")] = 1
        for col in ["Employment Industry", "Employee Income", "Income from Unemployment Benefits", "Income"]:
            individual_data.iloc[rnd_pos, individual_data.columns.get_loc(col)] = np.nan


def increase_unemployment_rate(
    individual_data: pd.DataFrame, n_employed: int, n_unemployed: int, unemployment_rate: float
) -> None:
    """
    Increase the unemployment rate in the individual data by updating the activity status and income information.

    Parameters:
        individual_data (pd.DataFrame): The DataFrame containing individual data.
        n_employed (int): The number of individuals currently employed.
        n_unemployed (int): The number of individuals currently unemployed.
        unemployment_rate (float): The desired unemployment rate.

    Returns:
        None
    """
    n_additional_unemployed = int(unemployment_rate * (n_employed + n_unemployed) - n_unemployed)
    employed_pos = np.flatnonzero(individual_data["Activity Status"] == 1)
    n_select = min(max(0, n_additional_unemployed), len(employed_pos))
    if n_select > 0:
        rnd_pos = np.random.choice(employed_pos, n_select, replace=False)
        individual_data.iloc[rnd_pos, individual_data.columns.get_loc("Activity Status")] = 2
        for col in ["Employment Industry", "Employee Income", "Income from Unemployment Benefits", "Income"]:
            individual_data.iloc[rnd_pos, individual_data.columns.get_loc(col)] = np.nan


def decrease_participation_rate(individual_data: pd.DataFrame, participation_rate: float) -> None:
    """
    Decreases the participation rate of economically active individuals in the given DataFrame.

    Args:
        individual_data (pd.DataFrame): The DataFrame containing individual data.
        participation_rate (float): The desired participation rate.

    Returns:
        None
    """
    economically_active = np.logical_and(
        individual_data["Activity Status"] != 3,
        individual_data["Age"] >= 16,
    )

    n_additional_nea = int(economically_active.sum() - participation_rate * np.sum(individual_data["Age"] >= 16))
    unemployed = np.logical_and(
        individual_data["Activity Status"] == 2,
        individual_data["Age"] >= 16,
    )

    unemployed_pos = np.flatnonzero(unemployed)
    n_select = min(max(0, n_additional_nea), len(unemployed_pos))
    rnd_pos = np.random.choice(unemployed_pos, n_select, replace=False)
    individual_data.iloc[rnd_pos, individual_data.columns.get_loc("Activity Status")] = 3
    for col in ["Employment Industry", "Employee Income", "Income from Unemployment Benefits", "Income"]:
        individual_data.iloc[rnd_pos, individual_data.columns.get_loc(col)] = np.nan


def increase_participation_rate(individual_data: pd.DataFrame, participation_rate: float) -> None:
    """
    Increase the participation rate in the individual data by modifying the activity status of individuals.

    Args:
        individual_data (pd.DataFrame): The DataFrame containing individual data.
        participation_rate (float): The desired participation rate.

    Returns:
        None
    """
    economically_active = np.logical_and(
        individual_data["Activity Status"] != 3,
        individual_data["Age"] >= 16,
    )
    n_additional_unemployed = int(participation_rate * np.sum(individual_data["Age"] >= 16) - economically_active.sum())
    not_economically_active = np.logical_and(
        individual_data["Activity Status"] == 3,
        individual_data["Age"] >= 16,
    )
    nea_pos = np.flatnonzero(not_economically_active)
    n_select = min(max(0, n_additional_unemployed), len(nea_pos))
    if n_select > 0:
        rnd_pos = np.random.choice(nea_pos, n_select, replace=False)
        individual_data.iloc[rnd_pos, individual_data.columns.get_loc("Activity Status")] = 2
        for col in ["Employment Industry", "Employee Income", "Income from Unemployment Benefits", "Income"]:
            individual_data.iloc[rnd_pos, individual_data.columns.get_loc(col)] = np.nan


def fill_individual_nace(
    individual_data: pd.DataFrame,
    industries: list[str],
    n_firms_by_industry: list[int] | np.ndarray,
    n_industries: int = 43,
    value_added: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Fill in missing values in the 'Employment Industry' column of the individual_data DataFrame
    based on the provided industries list.

    Args:
        individual_data (pd.DataFrame): DataFrame containing individual data.
        industries (list[str]): List of industries.
        n_firms_by_industry (list[int] | np.ndarray): Number of firms by industry.

    Returns:
        pd.DataFrame: DataFrame with missing values in the 'Employment Industry' column filled.

    """
    # SIC 2007 codes -> industry positions; negative WAS codes (-9 not applicable, -8 don't know) become NaN
    individual_data["Employment Industry"] = sic_to_industry(
        individual_data["Employment Industry"],
        industries,
        value_added=value_added,
    )
    unmapped = individual_data["Activity Status"].eq(1) & individual_data["Employment Industry"].isna()
    logging.info(
        "WAS industry: %d of %d employed individuals have no usable SIC code",
        unmapped.sum(),
        (individual_data["Activity Status"] == 1).sum(),
    )

    # Assumption
    individual_data.loc[individual_data["Activity Status"] == 3, "Employment Industry"] = np.nan

    # Count employees by sector - ensure we get a Series, not a DataFrame
    n_employees_by_sector_series = individual_data.groupby("Employment Industry", group_keys=False)[
        "Activity Status"
    ].apply(lambda x: (x == 1).sum())
    # Use the actual number of industries, not the default n_industries
    actual_n_industries = len(industries)
    n_employees_by_sector_series = (
        n_employees_by_sector_series.reindex(range(actual_n_industries)).fillna(0).astype("int")
    )

    n_employees_by_sector = n_employees_by_sector_series.values

    for ind in range(len(industries)):
        individual_data, n_employees_by_sector = reassign_industry(
            ind,
            n_firms_by_industry,
            n_employees_by_sector,
            individual_data,
        )

    # frequencies = np.array(
    #     [
    #         np.sum(
    #             np.logical_and(
    #                 individual_data["Activity Status"] < 3,
    #                 individual_data["Employment Industry"] == ind,
    #             )
    #         )
    #         for ind in range(len(industries))
    #     ]
    # ).astype(float)
    # frequencies /= np.sum(frequencies)
    # Labour-force members still without an industry (mostly the unemployed, who have no SIC code) are drawn
    # in proportion to the industry mix of those with one (uniformly if nobody has one)
    in_labour_force = individual_data["Activity Status"] < 3
    frequencies = (
        individual_data.loc[in_labour_force, "Employment Industry"]
        .value_counts()
        .reindex(range(len(industries)), fill_value=0)
        .to_numpy(dtype=float)
    )
    frequencies = frequencies / frequencies.sum() if frequencies.sum() > 0 else None

    # fill in missing sector of unemployed people (use iloc: flatnonzero returns positions)
    mask = np.logical_and(in_labour_force, pd.isnull(individual_data["Employment Industry"]))
    individuals_without_industry_pos = np.flatnonzero(mask)

    new_industries = np.random.choice(
        range(len(industries)), len(individuals_without_industry_pos), replace=True, p=frequencies
    )

    individual_data.iloc[individuals_without_industry_pos, individual_data.columns.get_loc("Employment Industry")] = (
        new_industries
    )

    # # Fill-in missing sectors
    # sectors_missing = np.where(frequencies == 0)[0]
    # individuals_missing_industry = np.where(
    #     np.logical_and(
    #         individual_data["Activity Status"] < 3,
    #         pd.isnull(individual_data["Employment Industry"]).values,
    #     )
    # )[0]
    # individual_data.loc[individuals_missing_industry, "Employment Industry"] = np.random.choice(
    #     sectors_missing,
    #     len(individuals_missing_industry),
    #     replace=True,
    # )
    #
    # individual_data.loc[individual_data["Activity Status"] == 3, "Employment Industry"] = np.nan
    return individual_data


def reassign_industry(
    ind: int,
    n_firms_by_industry: list[int] | np.ndarray,
    n_employees_by_industry: list[int] | np.ndarray,
    individual_data: pd.DataFrame,
):
    # we need to have at least one employee per firm
    # so we first compute the number of extra employees needed that we need to reassign
    n_extra = n_firms_by_industry[ind] - n_employees_by_industry[ind]
    if n_extra > 0:
        # boolean mask for individual data with Activity Status == 1 and Employment Industry nan
        mask = np.logical_and(
            individual_data["Activity Status"] == 1,
            pd.isnull(individual_data["Employment Industry"]),
        )
        # get the indices of the individuals that satisfy the mask
        individuals_without_industry = individual_data.index[mask]

        # if we have less individuals that can be reassigned than the number of extra employees needed
        # we will reassign them
        if len(individuals_without_industry) < n_extra:
            # the number of individuals that must be reassigned
            reset_ind = n_extra - len(individuals_without_industry)

            # iterate over industry and identify employees within industry that can be reassigned
            individuals_having_industry = []
            for i in range(len(n_employees_by_industry)):
                list_employed_in_industry = select_employed_in_industry(individual_data, i)
                n_select = len(list_employed_in_industry) - n_firms_by_industry[i]
                # Only select if we have individuals and need to select some
                if len(list_employed_in_industry) > 0 and n_select > 0:
                    individuals_having_industry += list(
                        np.random.choice(list_employed_in_industry, n_select, replace=False)
                    )

            individuals_having_industry = np.array(individuals_having_industry)

            # then we select randomly from this index a number reset_ind of them
            # and set their industry to nan
            if len(individuals_having_industry) > 0:
                # Make sure we don't try to select more than available
                n_to_select = min(reset_ind, len(individuals_having_industry))
                individuals_to_reassign = np.random.choice(individuals_having_industry, n_to_select, replace=False)
                individual_data.loc[individuals_to_reassign, "Employment Industry"] = np.nan

            # now get the individuals without industry again
            mask = np.logical_and(
                individual_data["Activity Status"] == 1,
                pd.isnull(individual_data["Employment Industry"]),
            )
            individuals_without_industry = individual_data.index[mask]

        # pick n_extra of the employed without an industry and assign them to this one, so every firm has a worker
        if len(individuals_without_industry) > 0:
            # Make sure we don't try to select more than available
            n_to_select = min(n_extra, len(individuals_without_industry))
            individuals_to_reassign = np.random.choice(individuals_without_industry, n_to_select, replace=False)
            individual_data.loc[individuals_to_reassign, "Employment Industry"] = ind

        # Count employed people by industry position. The industry column is numeric
        # because missing SIC codes are NaN, so cast before counting.
        employed = individual_data["Activity Status"].eq(1)
        employed_industries = (
            pd.to_numeric(individual_data.loc[employed, "Employment Industry"], errors="coerce").dropna().astype(int)
        )
        n_employees_by_industry_series = employed_industries.value_counts()
        # Ensure we have the correct size by reindexing to include all industries
        n_employees_by_industry = (
            n_employees_by_industry_series.reindex(range(len(n_firms_by_industry))).fillna(0).astype(int).values
        )

    return individual_data, n_employees_by_industry


def select_employed_in_industry(individual_data: pd.DataFrame, industry: int) -> np.ndarray:
    """
    Selects the employed individuals in the given industry from the individual_data DataFrame.

    Parameters:
        individual_data (pd.DataFrame): DataFrame containing individual data.
        industry (int): The industry to select employed individuals from.

    Returns:
        np.ndarray: The indices of employed individuals in the given industry.
    """
    mask = np.logical_and(
        individual_data["Activity Status"] == 1,
        individual_data["Employment Industry"] == industry,
    )
    return individual_data.index[mask].values


def fill_individual_employee_income(
    individual_data: pd.DataFrame, unemployment_benefits_by_individual: float, scale: int
) -> pd.DataFrame:
    """
    Fills the 'Employee Income' column in the individual_data DataFrame for employed individuals.
    The function applies iterative imputation to estimate missing values based on 'Age' and 'Education'.
    It also performs several adjustments and rescaling of the 'Employee Income' values.

    Parameters:
        individual_data (pd.DataFrame): DataFrame containing individual data.
        unemployment_benefits_by_individual (float): Unemployment benefits received by each individual.
        scale (int): Scaling factor for the 'Employee Income' values.

    Returns:
        pd.DataFrame: DataFrame with the 'Employee Income' column filled and adjusted.
    """
    is_employed = individual_data["Activity Status"] == 1

    # We're not explicitly modelling this
    individual_data["Employee Income"] += individual_data["Self-Employment Income Total"].fillna(0.0).values
    individual_data.loc[
        individual_data["Employee Income"] < 0,
        "Employee Income",
    ] = 0.0
    no_income = individual_data["Employee Income"] == 0.0
    individual_data.loc[is_employed & no_income, "Employee Income"] = np.nan
    individual_data = apply_iterative_imputer(
        individual_data, columns=["Employee Income", "Age", "Education"], selection=is_employed, min_value=0
    )

    # Only employed individuals receive employee income
    individual_data.loc[individual_data["Activity Status"] != 1, "Employee Income"] = 0.0

    # Each record stands for ``scale`` people, and model income is a quarterly flow.
    individual_data.loc[:, "Employee Income"] *= scale
    individual_data.loc[:, "Employee Income"] /= 4.0

    # The benefit argument is an annual amount. Compare it on the same quarterly basis.
    quarterly_benefit = unemployment_benefits_by_individual / 4.0
    is_employed = individual_data["Activity Status"] == 1
    below_benefit = is_employed & individual_data["Employee Income"].lt(quarterly_benefit)
    individual_data.loc[below_benefit, "Employee Income"] = quarterly_benefit
    return individual_data


def set_individual_unemployed_income(
    individual_data: pd.DataFrame,
    unemployment_benefits_by_individual: float,
) -> pd.DataFrame:
    """
    Sets the income from unemployment benefits for each individual in the given DataFrame.

    Parameters:
        individual_data (pd.DataFrame): The DataFrame containing individual data.
        unemployment_benefits_by_individual (float): The amount of unemployment benefits received by each individual.

    Returns:
        pd.DataFrame: The updated DataFrame with the income from unemployment benefits added.
    """
    is_unemployed = individual_data["Activity Status"] == 2
    not_unemployed = individual_data["Activity Status"] != 2

    individual_data["Income from Unemployment Benefits"] = 0.0
    individual_data.loc[is_unemployed, "Income from Unemployment Benefits"] = unemployment_benefits_by_individual

    # Only unemployed individuals receive unemployment income
    individual_data.loc[not_unemployed, "Income from Unemployment Benefits"] = 0.0
    return individual_data
