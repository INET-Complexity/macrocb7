import numpy as np
import pandas as pd

# ONS construction is one industry. Low-carbon heat is electricity supply.
CONSTRUCTION = "F41, F42 & F43"
ELECTRICITY = "D351"

simple_hh_split = pd.DataFrame(
    {"year": [*range(2025, 2051)], ELECTRICITY: [0.6] * 7 + [1] * 19, CONSTRUCTION: [0.4] * 7 + [0] * 19}
).set_index("year")

FOOD_AND_DRINK = [
    "C101",
    "C102_3",
    "C104",
    "C105",
    "C106",
    "C107",
    "C108",
    "C109",
    "C1101T1106 & C12",
    "C1107",
]
CHEMICALS = ["C203", "C204", "C205", "C20A", "C20B", "C20C"]
# Manufacturing codes with no other CCC capex match, plus C32.
OTHER_INDUSTRY = [
    "C13",
    "C14",
    "C15",
    "C16",
    "C18",
    "C21",
    "C22",
    "C25",
    "C26",
    "C27",
    "C301",
    "C303",
    "C30OTHER",
    "C31",
    "C32",
    "C3315",
    "C3316",
    "C33OTHER",
]

# Capex for these labels is written as an equal split, then replaced once at the
# start of the simulation with shares of initial output. Energy demand stays equal.
# Non-residential buildings, Engineered removals, and Residential buildings are not reweighted.
INDUSTRY_CAPEX_OUTPUT_GROUPS = {
    "Food and drink": FOOD_AND_DRINK,
    "Chemicals": CHEMICALS,
    "Other industry": OTHER_INDUSTRY,
}
_INDUSTRY_CODE_TO_CAPEX_GROUP = {code: group for group, codes in INDUSTRY_CAPEX_OUTPUT_GROUPS.items() for code in codes}


def residential_buildings_from_data(measure_path="dev/data/CCC_raw_data_measure_level.csv", rounding=1):

    ccc_measure_data = pd.read_csv(
        measure_path, encoding="latin1", usecols=["sector", "subsector", "measure_name", "variable", "year", "value"]
    )

    residential_buildings = (
        ccc_measure_data.loc[
            (
                (ccc_measure_data["sector"] == "Residential buildings")
                & (ccc_measure_data["subsector"] == "Heat in existing homes")
                & (ccc_measure_data["measure_name"].isin(["Low carbon heat", "Energy efficiency"]))
                & (ccc_measure_data["variable"] == "Cost: additional capital expenditure (unadjusted)")
            )
        ]
        .groupby(["year", "measure_name"])
        .sum("value")
        .reset_index()
        .pivot(index="year", columns="measure_name", values="value")
    )

    residential_buildings["total"] = (
        residential_buildings["Energy efficiency"] + residential_buildings["Low carbon heat"]
    )
    residential_buildings[CONSTRUCTION] = residential_buildings["Energy efficiency"] / residential_buildings["total"]
    residential_buildings[ELECTRICITY] = residential_buildings["Low carbon heat"] / residential_buildings["total"]

    residential_buildings.drop(["Energy efficiency", "Low carbon heat", "total"], axis=1, inplace=True)
    return residential_buildings.round(rounding)


def wide_energy(df):
    energy = df.loc[
        (df["variable"].str.startswith(("Energy: gross demand", "Energy: final demand")))
        & (df["industry_code"] != "Other"),
        ["industry_code", "year", "scenario", "variable", "value"],
    ].copy()

    # Rename energy types
    energy["Energy"] = energy["variable"].replace(
        {
            r"^Energy: (final|gross) demand bioenergy": "Other",
            r"^Energy: (final|gross) demand electricity": "electricity",
            r"^Energy: (final|gross) demand gas abated": "gas",
            r"^Energy: (final|gross) demand gas unabated": "gas",
            r"^Energy: (final|gross) demand gas": "gas",
            r"^Energy: (final|gross) demand hydrogen": "Other",
            r"^Energy: (final|gross) demand non-bio waste": "Other",
            r"^Energy: (final|gross) demand oil": "fossil fuel",
            r"^Energy: (final|gross) demand solid fuel": "solid fuel",
            r"^Energy: (final|gross) demand SAF": "Other",
            r"^Energy: (final|gross) demand ammonia": "Other",
            r"^Energy: (final|gross) demand methanol": "Other",
            r"^Energy: (final|gross) demand synmethanol": "Other",
            r"^Energy: (final|gross) demand total": "Other",
        },
        regex=True,
    )

    # Aggregate by types & pivot to wide format
    energySIC = (
        energy.groupby(["industry_code", "year", "Energy", "scenario"])
        .sum("value")
        .reset_index()
        .pivot_table(index=["industry_code", "year", "scenario"], columns="Energy", values="value")
    )
    # Aggregate types into useful combos. Oil stays in "fossil fuel"; solid fuel is separate.
    if "fossil fuel" not in energySIC.columns:
        energySIC["fossil fuel"] = 0.0
    if "solid fuel" not in energySIC.columns:
        energySIC["solid fuel"] = 0.0
    energySIC["fossil fuel + gas"] = energySIC["gas"] + energySIC["fossil fuel"]
    energySIC["electricity + gas"] = energySIC["electricity"] + energySIC["gas"]
    energySIC["total energy"] = (
        energySIC["electricity"] + energySIC["gas"] + energySIC["fossil fuel"] + energySIC["solid fuel"]
    )
    energySIC.drop("Other", axis=1, inplace=True)

    energySIC = (energySIC * 1000).round(3)  # TWh -> GWh

    energySIC = abs(energySIC.clip(lower=0))

    # Calculate ratio of Baseline & CB7 scenarios
    baseline = energySIC.xs("Baseline", level="scenario").replace(0, np.nan)
    cb7 = energySIC.xs("Balanced Pathway", level="scenario")
    baseline, cb7 = baseline.align(cb7)
    ratio = cb7 / baseline

    return ratio.reset_index()


def household_energy_multipliers(
    df: pd.DataFrame,
    base_year: int = 2025,
    target_year: int = 2050,
    scenario: str = "Balanced Pathway",
) -> dict[str, float]:
    """Calculate household retrofit energy multipliers from CCC final demand.

    Electricity is ``D351``, gas supply is ``D352_3``, oil is ``C19``, and solid fuel is ``B05``.
    """
    required_columns = {"year", "scenario", "variable", "value"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError("Household energy multipliers: missing required columns: " f"{sorted(missing_columns)}")

    energy = df.loc[
        (df["scenario"] == scenario) & df["variable"].str.startswith("Energy: final demand"),
        ["year", "variable", "value"],
    ].copy()
    energy["year"] = pd.to_numeric(energy["year"], errors="coerce")
    energy["value"] = pd.to_numeric(energy["value"], errors="coerce")
    energy = energy.dropna(subset=["year", "value"])
    if (energy["value"] < 0).any():
        raise ValueError("Household energy multipliers: demand values must be non-negative.")

    energy["Energy"] = energy["variable"].replace(
        {
            r"^Energy: final demand electricity": "electricity",
            r"^Energy: final demand gas abated": "gas",
            r"^Energy: final demand gas unabated": "gas",
            r"^Energy: final demand gas": "gas",
            r"^Energy: final demand oil": "oil",
            r"^Energy: final demand solid fuel": "solid fuel",
        },
        regex=True,
    )
    energy = energy.loc[energy["Energy"].isin(["electricity", "gas", "oil", "solid fuel"])]
    demand = energy.groupby(["year", "Energy"], as_index=False)["value"].sum()

    available_years = set(demand["year"].astype(int))
    missing_years = {base_year, target_year} - available_years
    if missing_years:
        raise ValueError(
            "Household energy multipliers: missing CCC final-demand year(s): "
            f"{sorted(missing_years)} for scenario '{scenario}'."
        )

    demand_by_energy = demand.pivot(index="year", columns="Energy", values="value")
    required_energies = {"electricity", "gas", "oil", "solid fuel"}
    missing_energies = required_energies - set(demand_by_energy.columns)
    if missing_energies:
        raise ValueError(
            "Household energy multipliers: missing CCC final-demand energy type(s): "
            f"{sorted(missing_energies)} for scenario '{scenario}'."
        )

    multipliers = {}
    for industry_code, energy_type in (
        (ELECTRICITY, "electricity"),
        ("D352_3", "gas"),
        ("C19", "oil"),
        ("B05", "solid fuel"),
    ):
        base_demand = float(demand_by_energy.loc[base_year, energy_type])
        target_demand = float(demand_by_energy.loc[target_year, energy_type])
        if not np.isfinite(base_demand) or not np.isfinite(target_demand):
            raise ValueError(f"Household energy multipliers: non-finite demand for '{energy_type}'.")
        if base_demand == 0:
            raise ValueError(f"Household energy multipliers: 2025 demand for '{energy_type}' is zero.")
        multipliers[industry_code] = target_demand / base_demand

    return multipliers


def _expand_industry_codes(df: pd.DataFrame, label_column: str, mapping: dict[str, list[str]]) -> pd.DataFrame:
    """Map a CCC label to one or more ONS codes, splitting ``value`` equally."""
    df = df.reset_index(drop=True)
    df = df.assign(_codes=df[label_column].map(lambda label: mapping.get(label, [label])))
    df = df.explode("_codes")
    n_codes = df.groupby(level=0)["_codes"].transform("size")
    df["value"] = df["value"] / n_codes
    df["industry_code"] = df["_codes"]
    return df.drop(columns="_codes").reset_index(drop=True)


def _sector_map(engineered_removals: str) -> dict[str, list[str]]:
    return {
        "Agriculture": ["A01"],
        "Aviation": ["H51"],
        "Electricity supply": [ELECTRICITY],
        "Engineered removals": [engineered_removals],
        "F-gases": ["C20A"],
        "Non-residential buildings": [CONSTRUCTION],
        "Shipping": ["H50"],
        "Surface transport": ["H493T495"],
        "Waste": ["E38"],
    }


def _industry_subsector_map() -> dict[str, list[str]]:
    return {
        "Food and drink": FOOD_AND_DRINK,
        "Paper": ["C17"],
        "Chemicals": CHEMICALS,
        "Cement and lime": ["C235_6"],
        "Glass and other minerals": ["C23OTHER"],
        "Iron and steel": ["C241T243"],
        "Non-ferrous metals": ["C244_5"],
        "Non-road mobile machinery": ["C28"],
        "Vehicles": ["C29"],
        "Other industry": OTHER_INDUSTRY,
    }


def _fuel_subsector_map() -> dict[str, list[str]]:
    return {
        "Fossil fuel supply": ["C19"],
        "Bioenergy supply": ["Other"],
        "Low-carbon hydrogen supply": ["C20A"],
        "Synthetic fuels": ["C20B"],
    }


LANDUSE_SUBSECTOR_MAP = {
    "Forestry": ["A02"],
    "Bioenergy crops": ["A01"],
    "Cropland": ["A01"],
    "Grassland": ["A01"],
    "Other land use": ["Other"],
    "Settlements": ["Other"],
    "Wetland": ["A01"],
}


def wide_costs(df, cost_col="Cost: additional capital expenditure annualised (adjusted)"):
    costs = df.loc[
        (df["variable"] == cost_col) & (df["industry_code"] != "Other") & (df["scenario"] == "Balanced Pathway")
    ].copy()
    CAPEX = (
        costs.groupby(["industry_code", "year", "variable"])
        .sum("value")
        .reset_index()
        .pivot(index=["industry_code", "year"], columns="variable", values="value")
        .reset_index()
    )
    CAPEX = CAPEX.rename(columns={cost_col: "extra_capex_pounds"})
    return CAPEX


def _output_group_capex_frame(parts: list[tuple[str, str, pd.Series]], scale: float) -> pd.DataFrame:
    """Long frame of the capex each output-weighted group contributed to each ONS code."""
    rows = []
    for group, code, series in parts:
        for year, value in series.items():
            amount = 0.0 if pd.isna(value) else float(value) * scale
            rows.append(
                {
                    "group": group,
                    "industry_code": code,
                    "year": int(year),
                    "extra_capex_pounds": amount,
                }
            )
    return pd.DataFrame(rows, columns=["group", "industry_code", "year", "extra_capex_pounds"])


def process_ccc(
    firms_CAPEX,
    firms_energy,
    hh_CAPEX,
    hh_energy,
    sector_path="dev/data/raw_data/CCC/CCC_sector.csv",
    subsector_path="dev/data/raw_data/CCC/CCC_subsector.csv",
    residential_buildings_split=simple_hh_split,
    engineered_removals_capex_split={CONSTRUCTION: 0.42, "C28": 0.58},
):
    data = {}

    # Read CCC sector level data. Capex and the energy buyers share this map except
    # engineered removals (capex is split below; energy buyers stay on E39).
    # F-gases is C20A for both. Other industry uses the same codes for both.
    sector_rows = pd.read_csv(
        sector_path, encoding="latin1", usecols=["sector", "year", "variable", "scenario", "value"]
    )
    ccc_sector = _expand_industry_codes(sector_rows, "sector", _sector_map("C28"))
    energy_sector = _expand_industry_codes(sector_rows, "sector", _sector_map("E39"))

    # Read CCC subsector level data for fuel, industry, land, hh dissaggregation
    ccc_subsector = pd.read_csv(
        subsector_path, encoding="latin1", usecols=["sector", "subsector", "year", "variable", "scenario", "value"]
    )

    if firms_CAPEX or firms_energy:
        industry_rows = ccc_subsector.loc[ccc_subsector["sector"] == "Industry"].copy()
        industry_subsector = _expand_industry_codes(industry_rows, "subsector", _industry_subsector_map())
        energy_industry = _expand_industry_codes(industry_rows, "subsector", _industry_subsector_map())
        fuel_rows = ccc_subsector.loc[ccc_subsector["sector"] == "Fuel supply"].copy()
        # Synthetic fuels is C20B for both capex and energy demand.
        fuel_subsector = _expand_industry_codes(fuel_rows, "subsector", _fuel_subsector_map())
        energy_fuel = _expand_industry_codes(fuel_rows, "subsector", _fuel_subsector_map())
        landuse_subsector = _expand_industry_codes(
            ccc_subsector.loc[ccc_subsector["sector"] == "Land use"].copy(),
            "subsector",
            LANDUSE_SUBSECTOR_MAP,
        )

    ################## FIRMS ENERGY ###################

    if firms_energy:
        CCC_sector_subsector = pd.concat([energy_sector, energy_industry, energy_fuel, landuse_subsector])
        # Process energy demand data for firms across sectors & disaggregated subsectors
        data["firms_energy"] = wide_energy(
            CCC_sector_subsector.loc[
                ~CCC_sector_subsector["industry_code"].isin(
                    # Exclude sectors that have been disaggregated & hh sector
                    ["Industry", "Fuel Supply", "Land use", "Other", "Residential buildings"]
                )
            ]
        )

    if firms_CAPEX:
        # Hold "Engineered removals" out of the one-to-one map to allow for splitting the CAPEX between two sectors
        removals_mask = ccc_sector["sector"] == "Engineered removals"
        removals = ccc_sector.loc[removals_mask]
        sector_costs = wide_costs(
            ccc_sector.loc[~removals_mask & (ccc_sector["industry_code"] != "Residential buildings")]
        ).pivot(index=["year"], columns="industry_code", values="extra_capex_pounds")

        # Map dissaggregated sectors to their subsector dataframes
        subsector_data = {"Industry": industry_subsector, "Fuel supply": fuel_subsector, "Land use": landuse_subsector}
        # Equal-split slices that the capex hook replaces with initial-output shares.
        # Fuel supply and land use are not recorded, so hydrogen and synthetic fuels stay put.
        output_group_parts: list[tuple[str, str, pd.Series]] = []

        for sector in subsector_data.keys():
            # Extract costs for all subsectors in a dissagregated sector
            subsector_costs = wide_costs(
                subsector_data[sector],
                cost_col="Cost: additional capital expenditure (unadjusted)",  # subsector level cost_col
            ).pivot(index=["year"], columns="industry_code", values="extra_capex_pounds")

            # Calculate ratio of total sector costs for each subsector
            subsector_costs["Total"] = subsector_costs.sum(axis=1)
            for col in [col for col in subsector_costs.columns if col != "Total"]:
                allocated = sector_costs[sector] * subsector_costs[col] / subsector_costs["Total"]
                if sector == "Industry":
                    group = _INDUSTRY_CODE_TO_CAPEX_GROUP.get(col)
                    if group is not None:
                        output_group_parts.append((group, col, allocated.copy()))
                if col in sector_costs.columns:
                    sector_costs[col] = sector_costs[col].add(allocated, fill_value=0)
                else:
                    sector_costs[col] = allocated
            sector_costs.drop(sector, axis=1, inplace=True)

        # Add engineered-removals CAPEX: 0.42 to construction, 0.58 to machinery.
        if engineered_removals_capex_split:
            removals_by_year = wide_costs(removals.assign(industry_code="Engineered removals")).set_index("year")[
                "extra_capex_pounds"
            ]
            removals_by_year = removals_by_year.reindex(sector_costs.index).fillna(0)
            for code, weight in engineered_removals_capex_split.items():
                addition = removals_by_year * weight
                if code in sector_costs.columns:
                    sector_costs[code] = sector_costs[code].add(addition, fill_value=0)
                else:
                    sector_costs[code] = addition

        # Wide to long by industry codes
        CAPEX = sector_costs.reset_index().melt(
            id_vars="year", value_vars=sector_costs.columns, var_name="industry_code", value_name="extra_capex_pounds"
        )
        CAPEX["extra_capex_pounds"] *= 1000000

        data["firms_CAPEX"] = CAPEX
        data["firms_CAPEX_output_groups"] = _output_group_capex_frame(output_group_parts, scale=1000000)

    ################ HOUSEHOLDS ################

    if hh_CAPEX or hh_energy:
        households = ccc_sector.loc[ccc_sector["industry_code"] == "Residential buildings"]

    if hh_energy:
        data["households_energy"] = wide_energy(households).drop("industry_code", axis=1)
        data["households_energy_multipliers"] = household_energy_multipliers(households)

    # CAPEX schedule is also needed when hh_energy-only: retrofit pacing with zero cost.
    if hh_CAPEX or hh_energy:
        households_split = (
            households[["year", "variable", "scenario", "value"]]
            .set_index("year")
            .merge(residential_buildings_split, on="year", how="left")
            .reset_index()
        )

        for col in residential_buildings_split.columns:
            households_split[col] = households_split["value"] * households_split[col]
        households_split.drop(["value"], axis=1, inplace=True)

        households_split = households_split.melt(
            id_vars=["year", "scenario", "variable"],
            value_vars=[*residential_buildings_split.columns],
            var_name="industry_code",
        ).reset_index()

        households_CAPEX = wide_costs(households_split)
        households_CAPEX["extra_capex_pounds"] *= 1000000
        data["households_CAPEX"] = households_CAPEX

    return data
