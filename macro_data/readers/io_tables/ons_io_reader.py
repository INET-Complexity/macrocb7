"""Read ONS supply and use tables into an :class:`ICIOReader`.

The workbook sheets are named with the table description and the year, for example
``Table 2 - Int Con 2014``. The reader builds the same country-by-industry table the
rest of the model reads from OECD ICIO files. It is only valid for a GBR-only run:
imports become the rest-of-world block and exports become GBR sales to that block.

Supply and use tables are product by industry at purchasers' prices. Each product is
treated as supplied by the industry with the same code. Purchasers'-price use in Great
Britain is split between domestic supply and imports using

    imports / (domestic output + imports)

from the supply sheet. Exports stay on the GBR rows. The split is then scaled so the
GBR and rest-of-world rows add up to domestic output and imports at basic prices.

Rent is handled as in the OECD reader: actual and imputed rent are taken out of
household purchases (see remove_housing_services) and paid in the housing market, and
owner-occupied housing (L68A) is folded into other real estate.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from macro_data.configuration.countries import Country
from macro_data.readers.economic_data.exchange_rates import ExchangeRatesReader
from macro_data.readers.io_tables.icio_reader import (
    ICIOReader,
    normalise_iot,
    remove_housing_services,
)
from macro_data.readers.io_tables.industries import (
    ONS_AGGREGATE,
    ONS_INDUSTRIES,
    ONS_MERGED_CODES,
    ONS_PRODUCT_ALIASES,
    ONS_SUPPLY_USE_CODES,
)
from macro_data.readers.socioeconomic_data.structural_mappings import select_latest_year

SUPPLY_SHEET = "Table 1 - Supply"
USE_SHEET = "Table 2 - Int Con"
FINAL_DEMAND_SHEET = "Table 2 - Final Demand"
HHFCE_SHEET = "Table 3 - HHFCE"

DOMESTIC_OUTPUT = "Total domestic output of products at basic prices"
TOTAL_IMPORTS = "Total imports of goods and services"
HOUSEHOLDS = "Households"
NPISH = "Non-profit institutions serving households"
CENTRAL_GOVERNMENT = "Central government"
LOCAL_GOVERNMENT = "Local government"
GFCF = "Gross fixed capital formation"
VALUABLES = "Valuables"
INVENTORIES = "Changes in inventories"
EXPORTS = "Total exports of goods and services"
IMPUTED_RENT = "Imputed rentals for households"
ACTUAL_RENT = "Actual rentals for households"
TAXES_ON_PRODUCTION = "Taxes less subsidies on production"


def _clean(value: object) -> str:
    return " ".join(str(value).split())


def _canonical(code: str) -> str:
    code = _clean(code)
    if code.startswith("CPA_"):
        code = code[4:]
    return ONS_PRODUCT_ALIASES.get(code, code)


def _sheet_name(sheet_names: list[str], description: str, year: int) -> tuple[str, int]:
    years = []
    for sheet in sheet_names:
        prefix, _, suffix = sheet.rpartition(" ")
        if prefix == description and suffix.isdigit():
            years.append(int(suffix))
    chosen = select_latest_year(pd.Series(years), year, f"ONS {description}")
    return f"{description} {chosen}", chosen


def _header_columns(row: pd.Series) -> dict[str, int]:
    columns = {}
    for col, value in row.items():
        if pd.isna(value):
            continue
        columns[_clean(value)] = int(col)
    return columns


def _numeric_column(frame: pd.DataFrame, column: int) -> pd.Series:
    return pd.to_numeric(frame.iloc[:, column], errors="coerce").fillna(0.0)


class ONSIOReader(ICIOReader):
    """ICIO-shaped reader filled from the ONS supply and use workbook."""

    def get_updated_dictionary(self) -> dict:
        grouped = {section: [] for section in ONS_AGGREGATE}
        for code in self.industries:
            section = next(
                (name for name, members in ONS_AGGREGATE.items() if code in members),
                None,
            )
            if section is not None:
                grouped[section].append(code)
        return grouped

    @classmethod
    def from_supply_use(
        cls,
        path: Path | str,
        year: int,
        exchange_rates: ExchangeRatesReader,
        investment_fractions: dict[str | Country, dict[str, float]],
        considered_countries: list[str | Country] | None = None,
        yearly_factor: float = 4.0,
    ) -> "ONSIOReader":
        """Build a reader for one year of ONS supply and use tables.

        Args:
            path: Workbook ``ons_input_output_supply_use_tables.xlsx``.
            year: Requested year. The latest sheet at or before this year is used.
            exchange_rates: Converts £ million into the USD units used by ICIO readers.
            investment_fractions: Firm, household and government shares of GFCF for GBR.
            considered_countries: Must be exactly GBR.
            yearly_factor: Annual to sub-annual factor. Defaults to quarterly.

        Raises:
            ValueError: If the modelled country is not GBR alone, or investment shares
                for that country are missing.
        """
        if considered_countries is None:
            considered_countries = [Country("GBR")]
        country = _require_gbr(considered_countries)
        if country not in investment_fractions:
            raise ValueError(f"Investment shares for {country} are required to read ONS supply and use tables.")

        workbook = pd.ExcelFile(path)
        supply_sheet, supply_year = _sheet_name(workbook.sheet_names, SUPPLY_SHEET, year)
        use_sheet, use_year = _sheet_name(workbook.sheet_names, USE_SHEET, year)
        final_sheet, final_year = _sheet_name(workbook.sheet_names, FINAL_DEMAND_SHEET, year)
        hhfce_sheet, hhfce_year = _sheet_name(workbook.sheet_names, HHFCE_SHEET, year)
        sheet_year = min(supply_year, use_year, final_year, hhfce_year)
        if sheet_year != year:
            warnings.warn(
                f"ONS supply and use tables have no sheet for {year}; using {sheet_year}.",
                stacklevel=2,
            )

        codes, industries = list(ONS_SUPPLY_USE_CODES), list(ONS_INDUSTRIES)
        fold = _fold_matrix(codes, industries)
        supply = _read_supply(pd.read_excel(workbook, sheet_name=supply_sheet, header=None), codes)
        use = _read_use(pd.read_excel(workbook, sheet_name=use_sheet, header=None), codes)
        final_demand = _read_final_demand(pd.read_excel(workbook, sheet_name=final_sheet, header=None), codes)
        hhfce = pd.read_excel(workbook, sheet_name=hhfce_sheet, header=None)
        imputed_rent = fold @ _read_hhfce_column(hhfce, codes, IMPUTED_RENT)
        actual_rent = fold @ _read_hhfce_column(hhfce, codes, ACTUAL_RENT)
        supply = {name: fold @ values for name, values in supply.items()}
        use = {"intermediate": fold @ use["intermediate"] @ fold.T, "taxes": fold @ use["taxes"]}
        final_demand = {name: fold @ values for name, values in final_demand.items()}

        domestic, imported, exports = _split_use(supply, use, final_demand)
        # A product's basic-price supply can fall short of the same-named industry's
        # intermediate use (secondary production). Top up that product's domestic sales
        # so value added stays non-negative when the table is squared.
        _cover_intermediate_use(domestic, imported, exports, use["taxes"])
        fx = exchange_rates.from_usd_to_lcu(country, sheet_year)
        scale = 1e6 / fx
        domestic = {name: values * scale for name, values in domestic.items()}
        imported = {name: values * scale for name, values in imported.items()}

        iot = _assemble_table(
            country=country,
            industries=industries,
            domestic=domestic,
            imported=imported,
            exports=exports * scale,
            taxes=use["taxes"] * scale,
        )
        # As in the OECD reader, actual and imputed rent are paid in the housing market.
        imputed_removed = paid_removed = 0.0
        for position in np.flatnonzero(imputed_rent + actual_rent):
            rent = imputed_rent[position] + actual_rent[position]
            removed = remove_housing_services(iot, country, industries[position], rent * scale)
            imputed_removed += removed * imputed_rent[position] / rent
            paid_removed += removed * actual_rent[position] / rent
        iot = normalise_iot(
            iot,
            industries=industries,
            considered_countries=[country],
            investment_fractions=investment_fractions,
        )
        iot = _align_industries(iot, [country], industries)

        return cls(
            iot=iot,
            considered_countries=[country],
            industries=industries,
            imputed_rents={country: float(imputed_removed) / yearly_factor * fx},
            year=year,
            yearly_factor=yearly_factor,
            paid_rents={country: float(paid_removed) / yearly_factor * fx},
        )


def _require_gbr(considered_countries: list[str | Country]) -> str | Country:
    codes = [country.value if isinstance(country, Country) else str(country) for country in considered_countries]
    if codes != ["GBR"]:
        raise ValueError(
            "ONS supply and use tables can only be read when GBR is the only modelled country, " f"not {codes}."
        )
    return considered_countries[0]


def _fold_matrix(codes: list[str], industries: list[str]) -> np.ndarray:
    """0/1 matrix summing supply-and-use codes into modelled industries (see ONS_MERGED_CODES)."""
    fold = np.zeros((len(industries), len(codes)))
    for column, code in enumerate(codes):
        fold[industries.index(ONS_MERGED_CODES.get(code, code)), column] = 1.0
    return fold


def _product_rows(frame: pd.DataFrame, industries: list[str]) -> dict[str, int]:
    rows = {}
    for index, code in frame.iloc[:, 0].items():
        if pd.isna(code):
            continue
        canonical = _canonical(str(code))
        if canonical in industries and canonical not in rows:
            rows[canonical] = int(index)
    missing = [code for code in industries if code not in rows]
    if missing:
        raise ValueError(f"ONS table is missing product rows: {missing[:5]}")
    return rows


def _read_supply(frame: pd.DataFrame, industries: list[str]) -> dict[str, np.ndarray]:
    header_row = _find_header_row(frame, DOMESTIC_OUTPUT)
    columns = _header_columns(frame.loc[header_row])
    rows = _product_rows(frame, industries)
    domestic = np.zeros(len(industries))
    imports = np.zeros(len(industries))
    for position, code in enumerate(industries):
        row = rows[code]
        domestic[position] = _numeric_column(frame.iloc[[row]], columns[DOMESTIC_OUTPUT]).iloc[0]
        imports[position] = _numeric_column(frame.iloc[[row]], columns[TOTAL_IMPORTS]).iloc[0]
    return {"domestic": np.maximum(domestic, 0.0), "imports": np.maximum(imports, 0.0)}


def _read_use(frame: pd.DataFrame, industries: list[str]) -> dict[str, np.ndarray]:
    code_rows = frame.index[(frame.iloc[:, 2] == "A01") & (frame.iloc[:, 9] == "C101")]
    if len(code_rows) == 0:
        raise ValueError("Could not find the ONS industry header row.")
    code_row = frame.loc[code_rows[0]]
    industry_columns = {}
    for col, code in code_row.items():
        if pd.isna(code) or int(col) < 2:
            continue
        canonical = _canonical(str(code))
        if canonical in industries and canonical not in industry_columns:
            industry_columns[canonical] = int(col)
    missing = [code for code in industries if code not in industry_columns]
    if missing:
        raise ValueError(f"ONS use table is missing industries: {missing[:5]}")

    rows = _product_rows(frame, industries)
    intermediate = np.zeros((len(industries), len(industries)))
    for row_position, code in enumerate(industries):
        product_row = frame.iloc[rows[code]]
        for col_position, industry in enumerate(industries):
            value = pd.to_numeric(product_row.iloc[industry_columns[industry]], errors="coerce")
            intermediate[row_position, col_position] = 0.0 if pd.isna(value) else max(float(value), 0.0)

    labels = frame.iloc[:, 1].map(lambda value: "" if pd.isna(value) else _clean(value))
    tax_rows = frame.index[labels == TAXES_ON_PRODUCTION]
    if len(tax_rows) == 0:
        raise ValueError("ONS use table has no taxes-less-subsidies row.")
    tax_row = frame.loc[tax_rows[0]]
    taxes = np.zeros(len(industries))
    for position, industry in enumerate(industries):
        value = pd.to_numeric(tax_row.iloc[industry_columns[industry]], errors="coerce")
        taxes[position] = 0.0 if pd.isna(value) else float(value)
    return {"intermediate": intermediate, "taxes": taxes}


def _read_final_demand(frame: pd.DataFrame, industries: list[str]) -> dict[str, np.ndarray]:
    header_row = _find_header_row(frame, HOUSEHOLDS)
    columns = _header_columns(frame.loc[header_row])
    rows = _product_rows(frame, industries)
    fields = {
        "households": [columns[HOUSEHOLDS], columns[NPISH]],
        "government": [columns[CENTRAL_GOVERNMENT], columns[LOCAL_GOVERNMENT]],
        "capital": [columns[GFCF], columns[VALUABLES], columns[INVENTORIES]],
        "exports": [columns[EXPORTS]],
    }
    demand = {name: np.zeros(len(industries)) for name in fields}
    for position, code in enumerate(industries):
        product_row = frame.iloc[rows[code]]
        for name, cols in fields.items():
            total = 0.0
            for col in cols:
                value = pd.to_numeric(product_row.iloc[col], errors="coerce")
                if pd.notna(value):
                    total += float(value)
            demand[name][position] = max(total, 0.0)
    return demand


def _read_hhfce_column(frame: pd.DataFrame, industries: list[str], label: str) -> np.ndarray:
    """One household-spending column by product. The sheet merges a few products, so missing rows stay zero."""
    header_row = _find_header_row(frame, label)
    columns = _header_columns(frame.loc[header_row])
    column = columns[label]
    rent = np.zeros(len(industries))
    position = {code: index for index, code in enumerate(industries)}
    for index, code in frame.iloc[:, 0].items():
        if pd.isna(code):
            continue
        canonical = _canonical(str(code))
        if canonical not in position:
            continue
        value = pd.to_numeric(frame.iat[int(index), column], errors="coerce")
        if pd.notna(value):
            rent[position[canonical]] += max(float(value), 0.0)
    return rent


def _find_header_row(frame: pd.DataFrame, text: str) -> int:
    for index, row in frame.iterrows():
        if any(pd.notna(value) and text in _clean(value) for value in row.tolist()):
            return int(index)
    raise ValueError(f"Could not find an ONS header containing {text!r}.")


def _split_use(
    supply: dict[str, np.ndarray],
    use: dict[str, np.ndarray],
    final_demand: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Split purchasers'-price use into basic-price domestic and imported flows.

    Within Great Britain, each product's use is shared between domestic output and
    imports. Those two blocks are then scaled to the supply-sheet totals. Exports are
    supplied from domestic output and are not imported.
    """
    n_products, n_industries = use["intermediate"].shape
    gbr_use = np.concatenate(
        [
            use["intermediate"],
            final_demand["households"][:, None],
            final_demand["government"][:, None],
            final_demand["capital"][:, None],
        ],
        axis=1,
    )
    domestic_use = np.zeros_like(gbr_use)
    imported_use = np.zeros_like(gbr_use)
    exports = np.zeros(n_products)

    for product in range(n_products):
        users = gbr_use[product]
        user_total = users.sum()
        export_total = final_demand["exports"][product]
        domestic_output = supply["domestic"][product]
        imported_output = supply["imports"][product]
        basic = domestic_output + imported_output
        if user_total > 0 and basic > 0:
            import_share = imported_output / basic
            imported_use[product] = import_share * users
            domestic_use[product] = (1.0 - import_share) * users
        elif user_total > 0 and imported_output > 0:
            imported_use[product] = users

        domestic_total = domestic_use[product].sum() + export_total
        if domestic_total > 0 and domestic_output > 0:
            factor = domestic_output / domestic_total
            domestic_use[product] *= factor
            exports[product] = export_total * factor
        elif domestic_output > 0 and domestic_total == 0:
            exports[product] = domestic_output

        imported_total = imported_use[product].sum()
        if imported_total > 0 and imported_output > 0:
            imported_use[product] *= imported_output / imported_total
        elif imported_output > 0 and user_total <= 0:
            imported_use[product, 0] = imported_output

    return (
        {
            "intermediate": domestic_use[:, :n_industries],
            "households": domestic_use[:, n_industries],
            "government": domestic_use[:, n_industries + 1],
            "capital": domestic_use[:, n_industries + 2],
        },
        {
            "intermediate": imported_use[:, :n_industries],
            "households": imported_use[:, n_industries],
            "government": imported_use[:, n_industries + 1],
            "capital": imported_use[:, n_industries + 2],
        },
        exports,
    )


def _cover_intermediate_use(
    domestic: dict[str, np.ndarray],
    imported: dict[str, np.ndarray],
    exports: np.ndarray,
    taxes: np.ndarray,
) -> None:
    row_sum = (
        domestic["intermediate"].sum(axis=1)
        + domestic["households"]
        + domestic["government"]
        + domestic["capital"]
        + exports
    )
    intermediate_use = domestic["intermediate"].sum(axis=0) + imported["intermediate"].sum(axis=0)
    shortfall = intermediate_use + taxes - row_sum
    domestic["households"] = domestic["households"] + np.where(shortfall > 1e-6, shortfall + 1e-4, 0.0)


def _assemble_table(
    country: str | Country,
    industries: list[str],
    domestic: dict[str, np.ndarray],
    imported: dict[str, np.ndarray],
    exports: np.ndarray,
    taxes: np.ndarray,
) -> pd.DataFrame:
    row_index = pd.MultiIndex.from_tuples(
        [(country, code) for code in industries] + [("ROW", code) for code in industries],
        names=["Country", "Industry"],
    )
    column_index = pd.MultiIndex.from_tuples(
        [(country, code) for code in industries]
        + [("ROW", code) for code in industries]
        + [
            (country, "Household Consumption"),
            (country, "Government Consumption"),
            (country, "Fixed Capital Formation"),
            ("ROW", "Household Consumption"),
            ("ROW", "Government Consumption"),
            ("ROW", "Fixed Capital Formation"),
        ],
        names=["Country", "Industry"],
    )
    values = np.zeros((len(row_index), len(column_index)))
    n = len(industries)
    gbr = slice(0, n)
    rest = slice(n, 2 * n)
    values[gbr, gbr] = domestic["intermediate"]
    values[rest, gbr] = imported["intermediate"]
    gbr_household = 2 * n
    gbr_government = 2 * n + 1
    gbr_capital = 2 * n + 2
    row_household = 2 * n + 3
    values[gbr, gbr_household] = domestic["households"]
    values[rest, gbr_household] = imported["households"]
    values[gbr, gbr_government] = domestic["government"]
    values[rest, gbr_government] = imported["government"]
    values[gbr, gbr_capital] = domestic["capital"]
    values[rest, gbr_capital] = imported["capital"]
    values[gbr, row_household] = exports

    frame = pd.DataFrame(values, index=row_index, columns=column_index)
    frame.loc[("TOTAL", "Taxes Less Subsidies"), :] = np.nan
    frame.loc[("TOTAL", "Taxes Less Subsidies"), [(country, code) for code in industries]] = taxes
    # normalise_iot drops industries whose recorded value added is non-positive
    # before it recomputes value added from the flows.
    frame.loc[("TOTAL", "Value Added"), :] = np.nan
    frame.loc[("TOTAL", "Value Added"), frame.columns.get_level_values(1).isin(industries)] = 1.0
    return frame


def _align_industries(
    iot: pd.DataFrame,
    countries: list[str | Country],
    industries: list[str],
) -> pd.DataFrame:
    labels = list(countries) + ["ROW"]
    ordered_rows = [(country, code) for country in labels for code in industries]
    ordered_rows += [index for index in iot.index if index not in ordered_rows]
    ordered_columns = [(country, code) for country in labels for code in industries]
    ordered_columns += [column for column in iot.columns if column not in ordered_columns]
    return iot.reindex(index=ordered_rows, columns=ordered_columns)
