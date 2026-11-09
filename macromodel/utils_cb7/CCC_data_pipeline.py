import numpy as np
import pandas as pd

simple_hh_split = pd.DataFrame(
    {"year": [*range(2025, 2051)], "D": [0.6] * 7 + [1] * 19, "F": [0.4] * 7 + [0] * 19}
).set_index("year")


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
    residential_buildings["F"] = residential_buildings["Energy efficiency"] / residential_buildings["total"]
    residential_buildings["D"] = residential_buildings["Low carbon heat"] / residential_buildings["total"]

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
            r"^Energy: (final|gross) demand solid fuel": "fossil fuel",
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
    # Aggregate types into useful combos
    energySIC["fossil fuel + gas"] = energySIC["gas"] + energySIC["fossil fuel"]
    energySIC["electricity + gas"] = energySIC["electricity"] + energySIC["gas"]
    energySIC["total energy"] = energySIC["electricity"] + energySIC["gas"] + energySIC["fossil fuel"]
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

    The returned industry codes match the household retrofit energy hook:
    ``D`` represents electricity and ``B05`` represents fossil fuel plus gas.
    The consumption-weight hook also applies the ``B05`` factor to ``C19``.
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
            r"^Energy: final demand oil": "fossil fuel",
            r"^Energy: final demand solid fuel": "fossil fuel",
        },
        regex=True,
    )
    energy = energy.loc[energy["Energy"].isin(["electricity", "gas", "fossil fuel"])]
    demand = energy.groupby(["year", "Energy"], as_index=False)["value"].sum()
    demand["Energy"] = demand["Energy"].replace({"gas": "fossil fuel + gas"})
    demand = demand.groupby(["year", "Energy"], as_index=False)["value"].sum()

    available_years = set(demand["year"].astype(int))
    missing_years = {base_year, target_year} - available_years
    if missing_years:
        raise ValueError(
            "Household energy multipliers: missing CCC final-demand year(s): "
            f"{sorted(missing_years)} for scenario '{scenario}'."
        )

    demand_by_energy = demand.pivot(index="year", columns="Energy", values="value")
    required_energies = {"electricity", "fossil fuel + gas"}
    missing_energies = required_energies - set(demand_by_energy.columns)
    if missing_energies:
        raise ValueError(
            "Household energy multipliers: missing CCC final-demand energy type(s): "
            f"{sorted(missing_energies)} for scenario '{scenario}'."
        )

    multipliers = {}
    for industry_code, energy_type in (("D", "electricity"), ("B05", "fossil fuel + gas")):
        base_demand = float(demand_by_energy.loc[base_year, energy_type])
        target_demand = float(demand_by_energy.loc[target_year, energy_type])
        if not np.isfinite(base_demand) or not np.isfinite(target_demand):
            raise ValueError(f"Household energy multipliers: non-finite demand for '{energy_type}'.")
        if base_demand == 0:
            raise ValueError(f"Household energy multipliers: 2025 demand for '{energy_type}' is zero.")
        multipliers[industry_code] = target_demand / base_demand

    return multipliers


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


def process_ccc(
    firms_CAPEX,
    firms_energy,
    hh_CAPEX,
    hh_energy,
    sector_path="dev/data/raw_data/CCC/CCC_sector.csv",
    subsector_path="dev/data/raw_data/CCC/CCC_subsector.csv",
    residential_buildings_split=simple_hh_split,
    engineered_removals_capex_split={"F": 0.42, "C28": 0.58},  # Default sectors matched with "Engineered removals"
):
    data = {}

    # Read CCC sector level data
    ccc_sector = pd.read_csv(
        sector_path, encoding="latin1", usecols=["sector", "year", "variable", "scenario", "value"]
    )
    # Match CCC sectors to SICs
    ccc_sector["industry_code"] = ccc_sector["sector"].replace(
        {
            "Agriculture": "A01",
            "Aviation": "H51",
            "Electricity supply": "D",
            "Engineered removals": "C31T33",  # This is the 1-sector match; overwritten later with a 2-sector match
            "F-gases": "C20",
            # 'Fuel supply':'Other',              # Dissagregated
            # 'Industry':'Other',                 # Dissagregated
            # 'Land use': 'C16',                  # Dissagregated
            "Non-residential buildings": "F",
            # 'Residential buildings':'Other',    # Households
            "Shipping": "H50",
            "Surface transport": "H49",
            "Waste": "E",
        }
    )

    # Read CCC subsector level data for fuel, industry, land, hh dissaggregation
    ccc_subsector = pd.read_csv(
        subsector_path, encoding="latin1", usecols=["sector", "subsector", "year", "variable", "scenario", "value"]
    )

    if firms_CAPEX or firms_energy:
        # Filter to Industry sector and match industry subsectors to SICs
        industry_subsector = ccc_subsector.loc[ccc_subsector["sector"] == "Industry"].copy()
        industry_subsector["industry_code"] = industry_subsector["subsector"].replace(
            {
                "Food and drink": "C10T12",
                "Paper": "C17",
                "Chemicals": "C20",
                "Cement and lime": "C23",
                "Glass and other minerals": "C23",
                "Iron and steel": "C24",
                "Non-ferrous metals": "C24",
                "Non-road mobile machinery": "C28",
                "Vehicles": "C29",
                "Other industry": "C31T33",
            }
        )

        # Filter to Fuel sector and match Fuel subsectors to SICs
        fuel_subsector = ccc_subsector.loc[ccc_subsector["sector"] == "Fuel supply"].copy()
        fuel_subsector["industry_code"] = fuel_subsector["subsector"].replace(
            {
                "Fossil fuel supply": "C19",
                "Bioenergy supply": "Other",
                "Low-carbon hydrogen supply": "C20",
                "Synthetic fuels": "C20",
            }
        )

        # Filter to Land Use sector and match Land Use subsectors to SICs
        landuse_subsector = ccc_subsector.loc[ccc_subsector["sector"] == "Land use"].copy()
        landuse_subsector["industry_code"] = landuse_subsector["subsector"].replace(
            {
                "Forestry": "C16",
                "Bioenergy crops": "A01",
                "Cropland": "A01",
                "Grassland": "A01",
                "Other land use": "Other",
                "Settlements": "Other",
                "Wetland": "A01",
            }
        )

    ################## FIRMS ENERGY ###################

    if firms_energy:
        CCC_sector_subsector = pd.concat([ccc_sector, industry_subsector, fuel_subsector, landuse_subsector])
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

        for sector in subsector_data.keys():
            # Extract costs for all subsectors in a dissagregated sector
            subsector_costs = wide_costs(
                subsector_data[sector],
                cost_col="Cost: additional capital expenditure (unadjusted)",  # subsector level cost_col
            ).pivot(index=["year"], columns="industry_code", values="extra_capex_pounds")

            # Calculate ratio of total sector costs for each subsector
            subsector_costs["Total"] = subsector_costs.sum(axis=1)
            for col in [col for col in subsector_costs.columns if col != "Total"]:
                sector_costs[col] = sector_costs[sector] * subsector_costs[col] / subsector_costs["Total"]
            sector_costs.drop(sector, axis=1, inplace=True)

        # Split the CAPEX for "Engineered removals" between F and C28 after disaggregation.
        if engineered_removals_capex_split:
            removals_by_year = wide_costs(removals.assign(industry_code="Engineered removals")).set_index("year")[
                "extra_capex_pounds"
            ]
            removals_by_year = removals_by_year.reindex(sector_costs.index).fillna(0)
            for code, weight in engineered_removals_capex_split.items():
                addition = removals_by_year * weight
                if code in sector_costs.columns:  # sector_costs is a year-by-industry table
                    # F already holds non-residential buildings, and C28 already holds the machinery share of Industry
                    # "Engineered removals" has been kept aside and is now added to sectors F and C28
                    sector_costs[code] = sector_costs[code].add(addition, fill_value=0)
                else:
                    sector_costs[code] = addition

        # Wide to long by industry codes
        CAPEX = sector_costs.reset_index().melt(
            id_vars="year", value_vars=sector_costs.columns, var_name="industry_code", value_name="extra_capex_pounds"
        )
        CAPEX["extra_capex_pounds"] *= 1000000

        data["firms_CAPEX"] = CAPEX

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
