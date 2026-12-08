"""Firms energy transition pre-hook.

Buyer industries in the schedule have their electricity, oil, gas, and solid-fuel
input requirements rescaled. ``build_firms_energy_transition_schedule`` builds that
schedule from the CCC sector and subsector sheets for either the 104 ONS industries
or the 42 OECD industries. Industries the CCC sheets do not cover keep electricity
at 1 and a straight-line fall to 0 in oil, gas, and solid fuel.
"""

import logging
from pathlib import Path
from typing import Callable, Sequence, Union

import numpy as np
import pandas as pd

from macromodel.simulation import Simulation
from macromodel.utils_cb7.CCC_data_pipeline import (
    CHEMICALS,
    CONSTRUCTION,
    FOOD_AND_DRINK,
    LANDUSE_SUBSECTOR_MAP,
    _expand_industry_codes,
    _fuel_subsector_map,
    _industry_subsector_map,
    _sector_map,
)

# ONS buyers that are not themselves OECD industries roll up to these codes
# when the model is running the 42-sector list.
_OECD_PARENT = {
    "D351": "D",
    "E38": "E",
    "E39": "C31T33",
    CONSTRUCTION: "F",
    "H493T495": "H49",
    "A02": "C16",
    "C235_6": "C23",
    "C23OTHER": "C23",
    "C241T243": "C24",
    "C244_5": "C24",
    "C20A": "C20",
    "C20B": "C20",
}
_OECD_PARENT.update({code: "C10T12" for code in FOOD_AND_DRINK})
_OECD_PARENT.update({code: "C20" for code in CHEMICALS})
_OECD_PARENT.update(
    {
        "C13": "C13T15",
        "C14": "C13T15",
        "C15": "C13T15",
        "C18": "C17",
        "C301": "C30",
        "C303": "C30",
        "C30OTHER": "C30",
        "C31": "C31T33",
        "C32": "C31T33",
        "C3315": "C31T33",
        "C3316": "C31T33",
        "C33OTHER": "C31T33",
    }
)

_MULTIPLIER_COLUMNS = {
    "electricity": "electricity_multiplier",
    "oil": "oil_multiplier",
    "gas": "gas_multiplier",
    "solid fuel": "solid_fuel_multiplier",
}


def _energy_type(variable: str) -> str | None:
    """Return the carrier for a CCC final or gross demand variable."""
    text = str(variable)
    if not (text.startswith("Energy: final demand") or text.startswith("Energy: gross demand")):
        return None
    if "electricity" in text:
        return "electricity"
    if "solid fuel" in text:
        return "solid fuel"
    if "oil" in text:
        return "oil"
    if "gas" in text:
        return "gas"
    return None


def _buyer_on_model_list(code: str, industries: set[str]) -> str | None:
    """Keep an ONS buyer, or its OECD aggregate when that is the model list."""
    if code in industries:
        return code
    parent = _OECD_PARENT.get(code)
    if parent is not None and parent in industries:
        return parent
    return None


def _mapped_ccc_demand(sector: pd.DataFrame, subsector: pd.DataFrame) -> pd.DataFrame:
    """Map CCC sector and subsector rows onto the energy-buyer codes."""
    frames = [_expand_industry_codes(sector, "sector", _sector_map("E39"))]
    for label, mapping in (
        ("Industry", _industry_subsector_map()),
        ("Fuel supply", _fuel_subsector_map()),
        ("Land use", LANDUSE_SUBSECTOR_MAP),
    ):
        rows = subsector.loc[subsector["sector"] == label]
        if not rows.empty:
            frames.append(_expand_industry_codes(rows, "subsector", mapping))
    return pd.concat(frames, ignore_index=True)


def _ccc_multipliers(demand: pd.DataFrame) -> pd.DataFrame:
    """Balanced Pathway demand divided by Baseline demand, by buyer and year."""
    demand = demand.copy()
    demand["energy"] = demand["variable"].map(_energy_type)
    demand = demand.dropna(subset=["energy"])
    demand["year"] = pd.to_numeric(demand["year"], errors="coerce")
    demand["value"] = pd.to_numeric(demand["value"], errors="coerce")
    demand = demand.dropna(subset=["year", "value"])
    if demand.empty:
        return pd.DataFrame(columns=["industry_code", "year", *_MULTIPLIER_COLUMNS.values()])

    totals = demand.groupby(["industry_code", "year", "energy", "scenario"], as_index=False)["value"].sum()
    wide = totals.pivot_table(
        index=["industry_code", "year", "energy"],
        columns="scenario",
        values="value",
        aggfunc="sum",
    )
    baseline = wide["Baseline"] if "Baseline" in wide.columns else pd.Series(np.nan, index=wide.index)
    balanced = wide["Balanced Pathway"] if "Balanced Pathway" in wide.columns else pd.Series(np.nan, index=wide.index)
    ratio = (balanced / baseline.replace(0, np.nan)).where(lambda values: np.isfinite(values), 1.0)
    multipliers = ratio.unstack("energy").rename(columns=_MULTIPLIER_COLUMNS).reset_index()
    multipliers["year"] = multipliers["year"].astype(int)
    return multipliers


def build_firms_energy_transition_schedule(
    industries: Sequence[str],
    sector_path: Union[str, Path],
    subsector_path: Union[str, Path],
    first_year: int = 2025,
    last_year: int = 2050,
) -> pd.DataFrame:
    """Build the firm energy schedule for either the ONS or the OECD industry list.

    CCC buyers keep the ONS code when that code is in ``industries``. Otherwise the
    demand rolls up to the OECD aggregate (``D351`` to ``D``, ``C20A`` to ``C20``,
    and so on) when that aggregate is the code the model is using. Every other
    model industry gets electricity fixed at 1 and a straight-line fall from 1 to 0
    in oil, gas, and solid fuel.

    The returned multipliers are Balanced Pathway demand divided by Baseline demand.
    The hook treats them as input requirements and stores the reciprocal.
    """
    if last_year <= first_year:
        raise ValueError("Firm energy schedule: last_year must be after first_year.")

    sector = pd.read_csv(sector_path, encoding="latin1", usecols=["sector", "year", "variable", "scenario", "value"])
    subsector = pd.read_csv(
        subsector_path,
        encoding="latin1",
        usecols=["sector", "subsector", "year", "variable", "scenario", "value"],
    )
    industry_set = set(industries)
    mapped = _mapped_ccc_demand(sector, subsector)
    mapped["industry_code"] = [_buyer_on_model_list(code, industry_set) for code in mapped["industry_code"].astype(str)]
    mapped = mapped.dropna(subset=["industry_code"])

    years = list(range(first_year, last_year + 1))
    schedule = pd.DataFrame(
        [(code, year) for code in industries for year in years],
        columns=["industry_code", "year"],
    )
    ratios = _ccc_multipliers(mapped)
    ratios = ratios.loc[ratios["year"].between(first_year, last_year)]
    schedule = schedule.merge(ratios, on=["industry_code", "year"], how="left")

    ccc_buyers = set(ratios["industry_code"])
    unaffected = ~schedule["industry_code"].isin(ccc_buyers)
    span = last_year - first_year
    linear = (last_year - schedule.loc[unaffected, "year"]) / span
    schedule.loc[unaffected, "electricity_multiplier"] = 1.0
    for column in ("oil_multiplier", "gas_multiplier", "solid_fuel_multiplier"):
        schedule.loc[unaffected, column] = linear.to_numpy()
    for column in _MULTIPLIER_COLUMNS.values():
        if column not in schedule.columns:
            schedule[column] = np.nan
        schedule[column] = schedule[column].fillna(1.0)

    return schedule[["industry_code", "year", *_MULTIPLIER_COLUMNS.values()]].reset_index(drop=True)


def create_firms_energy_transition_hook(
    country_code: str,
    csv_path: Union[str, Path, None] = None,
    electricity_sector_code: str = "D351",
    oil_sector_codes: tuple[str, ...] = ("C19",),
    gas_sector_code: str = "D352_3",
    solid_fuel_sector_code: str = "B05",
    schedule: pd.DataFrame | None = None,
) -> Callable[[Simulation, int, int, int], None]:
    """Create the firms energy transition pre-hook.

    Args:
        country_code: Country code (e.g. "GBR").
        csv_path: Path to a CSV with per-industry multipliers (applied by buyer industry_code):
            ["industry_code", "year", "electricity_multiplier", "oil_multiplier",
            "gas_multiplier", "solid_fuel_multiplier"]
            Every industry_code in the file is treated as a buyer; missing model industries
            keep a multiplier of 1.0. Ignored when ``schedule`` is provided.
        electricity_sector_code: Industry code for electricity inputs. Defaults to "D351".
        oil_sector_codes: Industry codes for oil inputs. Defaults to ("C19",).
        gas_sector_code: Industry code for gas inputs. Defaults to "D352_3".
        solid_fuel_sector_code: Industry code for solid-fuel inputs. Defaults to "B05".
        schedule: Multiplier table from ``build_firms_energy_transition_schedule``.
    """
    if schedule is not None:
        df = schedule
    elif csv_path is not None:
        df = pd.read_csv(csv_path)
    else:
        raise ValueError("Firms energy transition hook: provide csv_path or schedule.")

    # Check for required columns
    required = [
        "industry_code",
        "year",
        "electricity_multiplier",
        "oil_multiplier",
        "gas_multiplier",
        "solid_fuel_multiplier",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Firms energy transition hook: CSV file missing required columns "
            f"{missing}. Found columns: {list(df.columns)}"
        )

    # Normalise types
    df = df.copy()
    df["industry_code"] = df["industry_code"].astype(str)
    df["year"] = df["year"].astype(int)

    csv_industries: set[str] = set(df["industry_code"].unique().tolist())
    if not csv_industries:
        raise ValueError("Firms energy transition hook: CSV file contains no industry_code rows.")

    # IMPORTANT: In this model, "intermediate_inputs_productivity_matrix" is used as a productivity term:
    # - required inputs are computed as production / productivity
    # - feasible production from stocks is productivity * stock
    #
    # Therefore, if the CCC CSV multipliers represent "input requirement multipliers"
    # (e.g. 0.5 means you need half as much of that input per unit output),
    # we must apply the RECIPROCAL when mapping them onto productivity.
    #
    # Hard zeros (or negative values) would imply infinite productivity; we clip at eps.
    eps = 1e-5
    for col in ["electricity_multiplier", "oil_multiplier", "gas_multiplier", "solid_fuel_multiplier"]:
        df[col] = df[col].astype(float)
        df.loc[df[col] <= 0.0, col] = eps
        df[col] = 1.0 / np.clip(df[col], eps, None)

    # Find the years in the CSV file
    years_in_csv: set[int] = set(df["year"].unique().tolist())

    # Build (year x industry_code) matrices
    def _yearly_matrix(value_col: str) -> pd.DataFrame:
        wide = df.pivot(index="year", columns="industry_code", values=value_col)
        wide.index = wide.index.astype(int)
        wide.index.name = "year"
        return wide.sort_index()

    elec_yearly = _yearly_matrix("electricity_multiplier")
    oil_yearly = _yearly_matrix("oil_multiplier")
    gas_yearly = _yearly_matrix("gas_multiplier")
    solid_fuel_yearly = _yearly_matrix("solid_fuel_multiplier")

    # Return a NumPy vector of multipliers for the intervention year
    def _vector_for_year(yearly: pd.DataFrame, *, year_int: int, industries_list: list[str]) -> np.ndarray:
        if yearly.empty:
            return np.ones(len(industries_list), dtype=float)  # Missing values default to 1.0
        row = yearly.loc[year_int]  # Select the row corresponding to the intervention year
        # If the CSV does not provide a multiplier for some industry, default to 1.0
        return row.reindex(industries_list).fillna(1.0).to_numpy(dtype=float)

    warned_unknown_industries = [False]

    def firms_energy_transition_hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        country = simulation.countries[country_code]
        firms = country.firms
        industries = firms.industries

        # Update intervention matrices only on quarter starts (months 1, 4, 7, 10).
        month_int = int(month)
        if month_int not in (1, 4, 7, 10):
            return

        if not warned_unknown_industries[0]:
            unknown = sorted(csv_industries.difference(industries))
            if unknown:
                logging.warning(
                    "Firms energy transition hook: CSV industry_code values not in "
                    f"country '{country_code}' industry list will be ignored: {unknown}"
                )
            warned_unknown_industries[0] = True

        year_int = int(year)
        planning_year_int = year_int + 1 if month_int == 10 else year_int

        # Define the electricity, oil, gas, and solid-fuel producers
        electricity_idx = industries.index(electricity_sector_code) if electricity_sector_code in industries else None
        oil_input_indices = [industries.index(c) for c in oil_sector_codes if c in industries]
        gas_input_idx = industries.index(gas_sector_code) if gas_sector_code in industries else None
        solid_fuel_idx = industries.index(solid_fuel_sector_code) if solid_fuel_sector_code in industries else None

        # Define which inputs are modified
        touched_input_indices: list[int] = []
        if electricity_idx is not None:
            touched_input_indices.append(electricity_idx)
        if oil_input_indices:
            touched_input_indices.extend(oil_input_indices)
        if gas_input_idx is not None:
            touched_input_indices.append(gas_input_idx)
        if solid_fuel_idx is not None:
            touched_input_indices.append(solid_fuel_idx)

        n_firms = len(firms.states["Industry"])
        n_industries = len(industries)
        firm_industry_idx = firms.states["Industry"]

        # Make sure that firms.states[state_key] exists and has the correct shape
        def _ensure_matrix(state_key: str) -> np.ndarray:
            mat = firms.states.get(state_key)
            if mat is None or mat.shape != (n_firms, n_industries):
                mat = np.ones((n_firms, n_industries), dtype=float)
                firms.states[state_key] = mat
            elif not np.issubdtype(mat.dtype, np.floating):
                mat = mat.astype(float, copy=False)
                firms.states[state_key] = mat
            return mat

        def _apply_for_year(mat: np.ndarray, apply_year: int) -> None:
            # Reset to one before applying any new multipliers
            for idx in touched_input_indices:
                mat[:, idx] = 1.0

            # If the year does not exist in the CSV file, do nothing
            if apply_year not in years_in_csv:
                return

            if electricity_idx is not None:
                vec = _vector_for_year(elec_yearly, year_int=apply_year, industries_list=industries)
                mat[:, electricity_idx] = vec[firm_industry_idx]

            if oil_input_indices:
                vec = _vector_for_year(oil_yearly, year_int=apply_year, industries_list=industries)
                for idx in oil_input_indices:
                    mat[:, idx] = vec[firm_industry_idx]

            if gas_input_idx is not None:
                vec = _vector_for_year(gas_yearly, year_int=apply_year, industries_list=industries)
                mat[:, gas_input_idx] = vec[firm_industry_idx]

            if solid_fuel_idx is not None:
                vec = _vector_for_year(solid_fuel_yearly, year_int=apply_year, industries_list=industries)
                mat[:, solid_fuel_idx] = vec[firm_industry_idx]

        # Modify coefficients used for current production.
        current_mat = _ensure_matrix("intermediate_tech_intervention_multipliers")
        _apply_for_year(current_mat, year_int)

        # Modify coefficients used to plan intermediate input purchases.
        # At Q4 (month 10), look ahead one year so firms can adjust stocks in advance.
        planning_mat = _ensure_matrix("intermediate_tech_intervention_multipliers_planning")
        _apply_for_year(planning_mat, planning_year_int)

    return firms_energy_transition_hook
