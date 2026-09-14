"""Utilities for creating empirical time-series inputs for calibration."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from macro_data.data_wrapper import DataWrapper


OBSERVED_DATA_COLUMNS = (
    "GDP",
    "CPI",
    "Household Consumption",
    "Government Consumption",
    "Gross Fixed Capital Formation",
)

# The calibration frame stores every observable twice, as a quarter-on-quarter
# rate and as a level, by suffixing the concept name. OBSERVED_DATA_COLUMNS
# holds the bare concept names, so this suffix is appended when looking them up.
CALIBRATION_GROWTH_SUFFIX = " (Growth)"

# Each observable is read from one of these sources.
IFS_SOURCE = "imf/IFS.csv"
EUROSTAT_GDP_SOURCE = "eurostat/namq_10_gdp.csv"
ONS_GDP_SOURCE = "ons/gross_gdp.csv"

# ONS series identifier. The file is a single-series time-series export whose
# CDID identifies the concept, so it is checked rather than assumed: ABMI is
# seasonally adjusted GDP as a chained volume measure.
ONS_GDP = "ABMI"
ONS_GDP_COUNTRY = "GBR"

# Eurostat national-accounts item code. The extract holds only current-price,
# seasonally and calendar adjusted quarterly GDP.
EUROSTAT_GDP = "B1GQ"
EUROSTAT_GDP_UNIT = "CP_MNAC"
EUROSTAT_GDP_ADJUSTMENT = "SCA"

# IMF International Financial Statistics indicator codes. IFS holds every
# calibration observable as a quarterly, seasonally adjusted level series for
# one country, so the remaining four targets share a single file and vintage.
IFS_NOMINAL_GDP = "NGDP_SA_XDC"
IFS_CPI_INDEX = "PCPI_IX"
IFS_HOUSEHOLD_CONSUMPTION = "NCPHI_SA_XDC"
IFS_NPISH_CONSUMPTION = "NCPHN_SA_XDC"
IFS_GOVERNMENT_CONSUMPTION = "NCGG_SA_XDC"
IFS_CAPITAL_FORMATION = "NFI_SA_XDC"
IFS_INVENTORY_CHANGES = "NINV_SA_XDC"
IFS_EXPORTS = "NX_SA_XDC"
IFS_IMPORTS = "NM_SA_XDC"

# Household consumption rearranged out of the expenditure identity
# GDP = C_H + C_G + GFCF + inventories + exports - imports. IFS omits
# household consumption for several countries but publishes every other term,
# and its expenditure components carry no statistical discrepancy, so the
# residual reproduces the published series exactly where both are available.
HOUSEHOLD_CONSUMPTION_RESIDUAL = (
    (IFS_NOMINAL_GDP, 1.0),
    (IFS_GOVERNMENT_CONSUMPTION, -1.0),
    (IFS_CAPITAL_FORMATION, -1.0),
    (IFS_INVENTORY_CHANGES, -1.0),
    (IFS_EXPORTS, -1.0),
    (IFS_IMPORTS, 1.0),
)


@dataclass(frozen=True)
class ObservableRecipe:
    """How to build one calibration observable from raw level series.

    Attributes:
        indicator_codes: Series codes whose levels are added together. These
            are IFS indicator codes or Eurostat ``na_item`` codes, depending on
            ``source``.
        source: Raw file the levels are read from.
        fallback_terms: Signed ``(code, weight)`` pairs used when the country
            lacks one of ``indicator_codes``. Codes refer to the same source.
    """

    indicator_codes: tuple[str, ...]
    source: str = IFS_SOURCE
    fallback_terms: tuple[tuple[str, float], ...] = ()

    @property
    def terms(self) -> tuple[tuple[str, float], ...]:
        """Return the preferred level as signed ``(code, weight)`` pairs."""
        return tuple((code, 1.0) for code in self.indicator_codes)


# Each observable is a quarterly log growth rate of the level series below, and
# each is the empirical counterpart of one series in
# ``macrocalib.observers.observer_all_markets``. The IFS expenditure components
# are undeflated, matching the model's current-price ``total_*_fce`` series.
# GDP comes from the ONS chained volume measure, which is a real series and so
# does not match the model's current-price ``gdp_output``.
OBSERVED_DATA_RECIPES = {
    "GDP": ObservableRecipe((ONS_GDP,), source=ONS_GDP_SOURCE),
    "CPI": ObservableRecipe((IFS_CPI_INDEX,)),
    "Household Consumption": ObservableRecipe(
        (IFS_HOUSEHOLD_CONSUMPTION, IFS_NPISH_CONSUMPTION),
        fallback_terms=HOUSEHOLD_CONSUMPTION_RESIDUAL,
    ),
    "Government Consumption": ObservableRecipe((IFS_GOVERNMENT_CONSUMPTION,)),
    "Gross Fixed Capital Formation": ObservableRecipe((IFS_CAPITAL_FORMATION,)),
}


def _country_code(country: object) -> str:
    """Return a country code from either a string or Country enum."""
    return str(getattr(country, "value", country))


def _period_index(index: pd.Index) -> pd.PeriodIndex:
    """Convert a calibration-data index to quarterly periods."""
    return pd.PeriodIndex([pd.Period(value, freq="Q") for value in index], freq="Q")


def _find_country_columns(data: pd.DataFrame, country: str | None) -> list[object]:
    """Find the five calibration columns belonging to one country."""
    if not isinstance(data.columns, pd.MultiIndex) or data.columns.nlevels < 2:
        raise ValueError("Calibration data must have country and observable column levels.")

    country_values = list(data.columns.get_level_values(0).unique())
    if country is None:
        candidates = [value for value in country_values if _country_code(value) != "ROW"]
        if len(candidates) != 1:
            raise ValueError("Specify country when calibration data contains multiple countries.")
        country_value = candidates[0]
    else:
        matching_values = [value for value in country_values if _country_code(value) == country]
        if not matching_values:
            raise ValueError(f"Country {country!r} is not present in calibration data.")
        country_value = matching_values[0]

    columns = []
    for observable in OBSERVED_DATA_COLUMNS:
        # The bare concept name is preferred, so a frame that already uses it
        # keeps working, and the growth-suffixed name is the fallback.
        match = next(
            (
                column
                for candidate in (observable, f"{observable}{CALIBRATION_GROWTH_SUFFIX}")
                for column in data.columns
                if column[0] == country_value and column[1] == candidate
            ),
            None,
        )
        if match is None:
            raise ValueError(f"Calibration data is missing {observable!r} for {_country_code(country_value)}.")
        columns.append(match)
    return columns


def create_observed_data(
    datawrapper: DataWrapper,
    start_date: str | pd.Timestamp | int,
    n_quarters: int,
    country: str | None = None,
) -> np.ndarray:
    """Create empirical observables for a quarterly calibration window.

    The returned array has shape ``(1, n_quarters * 5)`` so it can be passed
    directly as ``x`` to the posterior after ``data_simulated`` is flattened.
    Columns follow the simulation observer order: GDP growth, CPI inflation,
    household-consumption growth, government-consumption growth, and
    investment growth.

    Args:
        datawrapper: Preprocessed data containing real calibration series.
        start_date: First quarter, such as ``"2017-Q1"`` or ``"2017-01-01"``.
            An integer year is interpreted as its first quarter.
        n_quarters: Number of consecutive quarters to return.
        country: Optional country code. If omitted, the only non-ROW country
            in the calibration data is selected.

    Raises:
        ValueError: If the window, country, or required observables are absent,
            or if the window contains missing values.
    """
    if n_quarters <= 0:
        raise ValueError("n_quarters must be positive.")

    if isinstance(start_date, int):
        start_period = pd.Period(f"{start_date}-Q1", freq="Q")
    else:
        start_period = pd.Period(start_date, freq="Q")
    target_periods = pd.period_range(start=start_period, periods=n_quarters, freq="Q")

    calibration_data = datawrapper.calibration_data
    periods = _period_index(calibration_data.index)
    period_positions = {period: position for position, period in enumerate(periods)}
    missing_periods = [period for period in target_periods if period not in period_positions]
    if missing_periods:
        raise ValueError(f"Calibration data is missing requested quarters: {missing_periods}.")

    columns = _find_country_columns(calibration_data, country)
    row_positions = [period_positions[period] for period in target_periods]
    values = calibration_data.iloc[row_positions].loc[:, columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Calibration data contains missing or non-finite observable values.")

    return values.reshape(1, -1)


def _ifs_quarter_labels(periods: pd.PeriodIndex) -> list[str]:
    """Return IFS column labels such as ``"2014Q1"`` for each quarter."""
    return [f"{period.year}Q{period.quarter}" for period in periods]


def _english_country_name(raw_data_path: Path, country: object) -> str:
    """Translate an ISO alpha-3 code into the English name IFS indexes by."""
    code = _country_code(country)
    if len(code) != 3:
        return code

    path = raw_data_path / "notation" / "wikipedia-iso-country-codes.csv"
    codes = pd.read_csv(path, usecols=["English short name lower case", "Alpha-3 code"])
    matches = codes.loc[
        codes["Alpha-3 code"].str.upper() == code.upper(),
        "English short name lower case",
    ]
    if matches.empty:
        raise ValueError(f"Country {code!r} is not present in {path.name}.")
    return str(matches.iloc[0])


def _read_ons_series(raw_data_path: Path, country: object) -> tuple[str, pd.Series]:
    """Read the quarterly observations from the ONS time-series export.

    The file is the standard ONS single-series download: metadata rows, then
    annual rows, then quarterly rows labelled ``"2014 Q1"``. Only the quarterly
    block is kept.

    Args:
        raw_data_path: Directory holding the ``ons`` folder.
        country: Country code. The file covers the United Kingdom only.

    Returns:
        The series CDID and its quarterly levels indexed by period.

    Raises:
        ValueError: If the country is not the United Kingdom, or the file holds
            no quarterly observations.
    """
    code = _country_code(country)
    if code.upper() != ONS_GDP_COUNTRY:
        raise ValueError(
            f"{ONS_GDP_SOURCE} covers {ONS_GDP_COUNTRY} only; {code!r} was requested."
        )

    path = raw_data_path / ONS_GDP_SOURCE
    data = pd.read_csv(path, header=None, names=["label", "value"], dtype=str)
    labels = data["label"].astype(str).str.strip()

    cdid = labels.eq("CDID")
    if not cdid.any():
        raise ValueError(f"{path.name} has no CDID row identifying the series.")
    series_code = str(data.loc[cdid, "value"].iloc[0]).strip()

    quarterly = labels.str.fullmatch(r"\d{4} Q[1-4]", na=False)
    if not quarterly.any():
        raise ValueError(f"{path.name} has no quarterly observations.")

    levels = pd.Series(
        pd.to_numeric(data.loc[quarterly, "value"], errors="coerce").to_numpy(dtype=float),
        index=_period_index(labels[quarterly].str.replace(" ", "", regex=False)),
    )
    return series_code, levels.sort_index()


def _available_ons_codes(raw_data_path: Path, country: object) -> set[str]:
    """Return the single CDID published in the ONS time-series export."""
    series_code, _ = _read_ons_series(raw_data_path, country)
    return {series_code}


def _read_ons_gdp_levels(
    raw_data_path: Path,
    country: object,
    indicator_codes: tuple[str, ...],
    periods: pd.PeriodIndex,
) -> pd.DataFrame:
    """Read the ONS quarterly GDP levels for the requested quarters.

    Args:
        raw_data_path: Directory holding the ``ons`` folder.
        country: Country code. The file covers the United Kingdom only.
        indicator_codes: CDIDs to return. The file holds exactly one series.
        periods: Quarters to return, in order.

    Returns:
        Levels indexed by quarterly period with one column per CDID.

    Raises:
        ValueError: If the requested CDID or quarters are absent.
    """
    path = raw_data_path / ONS_GDP_SOURCE
    series_code, levels = _read_ons_series(raw_data_path, country)

    unexpected = [code for code in indicator_codes if code != series_code]
    if unexpected:
        raise ValueError(f"{path.name} holds series {series_code!r}, not {unexpected}.")

    missing_periods = [period for period in periods if period not in levels.index]
    if missing_periods:
        raise ValueError(
            f"{path.name} does not cover {missing_periods}. "
            f"It holds {levels.index.min()} to {levels.index.max()}."
        )

    return pd.DataFrame({code: levels.loc[periods] for code in indicator_codes})


# Eurostat geo codes follow ISO 3166-1 alpha-2 apart from these two.
EUROSTAT_GEO_OVERRIDES = {"GB": "UK", "GR": "EL"}


def _eurostat_geo_code(raw_data_path: Path, country: object) -> str:
    """Translate an ISO alpha-3 code into the geo code Eurostat indexes by."""
    code = _country_code(country)
    if len(code) != 3:
        return EUROSTAT_GEO_OVERRIDES.get(code.upper(), code.upper())

    path = raw_data_path / "notation" / "wikipedia-iso-country-codes.csv"
    codes = pd.read_csv(path, usecols=["Alpha-2 code", "Alpha-3 code"])
    matches = codes.loc[codes["Alpha-3 code"].str.upper() == code.upper(), "Alpha-2 code"]
    if matches.empty:
        raise ValueError(f"Country {code!r} is not present in {path.name}.")
    alpha_2 = str(matches.iloc[0]).upper()
    return EUROSTAT_GEO_OVERRIDES.get(alpha_2, alpha_2)


def _eurostat_country_rows(raw_data_path: Path, country: object) -> pd.DataFrame:
    """Return one country's quarterly current-price GDP observations."""
    path = raw_data_path / EUROSTAT_GDP_SOURCE
    data = pd.read_csv(
        path,
        usecols=["freq", "unit", "s_adj", "na_item", "geo", "TIME_PERIOD", "OBS_VALUE"],
    )
    geo = _eurostat_geo_code(raw_data_path, country)
    rows = data.loc[
        (data["geo"] == geo)
        & (data["freq"] == "Q")
        & (data["unit"] == EUROSTAT_GDP_UNIT)
        & (data["s_adj"] == EUROSTAT_GDP_ADJUSTMENT)
    ]
    if rows.empty:
        raise ValueError(
            f"{path.name} has no quarterly {EUROSTAT_GDP_UNIT}/{EUROSTAT_GDP_ADJUSTMENT} "
            f"observations for geo {geo!r}."
        )
    return rows


def _available_eurostat_codes(raw_data_path: Path, country: object) -> set[str]:
    """Return the Eurostat ``na_item`` codes published for one country."""
    return set(_eurostat_country_rows(raw_data_path, country)["na_item"])


def _read_eurostat_gdp_levels(
    raw_data_path: Path,
    country: object,
    indicator_codes: tuple[str, ...],
    periods: pd.PeriodIndex,
) -> pd.DataFrame:
    """Read one country's Eurostat GDP levels for the requested quarters.

    Args:
        raw_data_path: Directory holding the ``eurostat`` folder.
        country: Country code or Eurostat geo code.
        indicator_codes: ``na_item`` codes to return.
        periods: Quarters to return, in order.

    Returns:
        Levels indexed by quarterly period with one column per code.

    Raises:
        ValueError: If the file lacks the requested quarters or codes.
    """
    path = raw_data_path / EUROSTAT_GDP_SOURCE
    rows = _eurostat_country_rows(raw_data_path, country)

    missing_codes = [code for code in indicator_codes if code not in set(rows["na_item"])]
    if missing_codes:
        raise ValueError(f"{path.name} is missing na_item {missing_codes} for {country!r}.")

    levels = rows.loc[rows["na_item"].isin(indicator_codes)].pivot_table(
        index="TIME_PERIOD", columns="na_item", values="OBS_VALUE"
    )
    levels.index = _period_index(levels.index)

    missing_periods = [period for period in periods if period not in levels.index]
    if missing_periods:
        raise ValueError(
            f"{path.name} does not cover {missing_periods} for {country!r}. "
            f"It holds {levels.index.min()} to {levels.index.max()}."
        )

    return levels.loc[periods, list(indicator_codes)].astype(float)


def _available_ifs_codes(raw_data_path: Path, country_name: str) -> set[str]:
    """Return the IFS indicator codes published for one country.

    Only the three identity columns are read, so this is cheap enough to run
    before deciding which level series a country's observables can be built
    from.
    """
    path = raw_data_path / IFS_SOURCE
    data = pd.read_csv(
        path,
        encoding="latin-1",
        usecols=["Country Name", "Indicator Code", "Attribute"],
    )
    country_data = data.loc[
        (data["Attribute"] == "Value")
        & (data["Country Name"].str.strip().str.casefold() == country_name.casefold())
    ]
    if country_data.empty:
        raise ValueError(f"Country {country_name!r} is not present in {path.name}.")
    return set(country_data["Indicator Code"])


def _resolve_terms(
    name: str,
    recipe: ObservableRecipe,
    available_codes: set[str],
    country: object,
) -> tuple[tuple[str, float], ...]:
    """Choose the preferred or fallback level definition for one observable.

    Args:
        name: Observable name, used in messages.
        recipe: Candidate level definitions.
        available_codes: Series codes published for the country in the recipe's
            source.
        country: Country, used in messages.

    Returns:
        Signed ``(code, weight)`` pairs defining the observable's level.

    Raises:
        ValueError: If neither the preferred nor the fallback definition can be
            built from the available codes.
    """
    source = Path(recipe.source).name
    missing = [code for code in recipe.indicator_codes if code not in available_codes]
    if not missing:
        return recipe.terms

    fallback_missing = [
        code for code, _ in recipe.fallback_terms if code not in available_codes
    ]
    if recipe.fallback_terms and not fallback_missing:
        warnings.warn(
            f"{source} is missing {missing} for {_country_code(country)}; deriving "
            f"{name!r} from {[code for code, _ in recipe.fallback_terms]} instead.",
            stacklevel=3,
        )
        return recipe.fallback_terms

    raise ValueError(
        f"{source} is missing {missing} for {_country_code(country)} and {name!r} has "
        f"no usable fallback (missing {fallback_missing or 'no fallback defined'})."
    )


def _read_ifs_levels(
    raw_data_path: Path,
    country: object,
    indicator_codes: tuple[str, ...],
    periods: pd.PeriodIndex,
) -> pd.DataFrame:
    """Read one country's IFS level series for the requested quarters.

    Args:
        raw_data_path: Directory holding the ``imf`` and ``notation`` folders.
        country: Country code or English name.
        indicator_codes: IFS indicator codes to return.
        periods: Quarters to return, in order.

    Returns:
        Levels indexed by quarterly period with one column per indicator code.

    Raises:
        ValueError: If the file lacks the requested quarters, the country, or
            any requested indicator.
    """
    path = raw_data_path / IFS_SOURCE
    identity_columns = ["Country Name", "Indicator Code", "Attribute"]
    quarter_labels = _ifs_quarter_labels(periods)

    available = pd.read_csv(path, encoding="latin-1", nrows=0).columns
    missing_quarters = [label for label in quarter_labels if label not in available]
    if missing_quarters:
        raise ValueError(f"{path.name} does not cover quarters {missing_quarters}.")

    data = pd.read_csv(
        path,
        encoding="latin-1",
        usecols=identity_columns + quarter_labels,
        low_memory=False,
    )

    country_name = _english_country_name(raw_data_path, country)
    country_data = data.loc[
        (data["Attribute"] == "Value")
        & (data["Country Name"].str.strip().str.casefold() == country_name.casefold())
    ]
    if country_data.empty:
        raise ValueError(f"Country {country_name!r} is not present in {path.name}.")

    levels = country_data.set_index("Indicator Code")
    missing_codes = [code for code in indicator_codes if code not in levels.index]
    if missing_codes:
        raise ValueError(f"{path.name} is missing {missing_codes} for {country_name}.")

    levels = levels.loc[list(indicator_codes), quarter_labels].astype(float).T
    levels.index = periods
    return levels


# Each source provides an availability probe and a level reader, so observables
# can be sourced from different files without special-casing the caller.
SOURCE_READERS = {
    IFS_SOURCE: (
        lambda path, country: _available_ifs_codes(
            path, _english_country_name(path, country)
        ),
        _read_ifs_levels,
    ),
    EUROSTAT_GDP_SOURCE: (_available_eurostat_codes, _read_eurostat_gdp_levels),
    ONS_GDP_SOURCE: (_available_ons_codes, _read_ons_gdp_levels),
}


def observed_levels_from_raw(
    raw_data_path: Path | str,
    start_date: str | pd.Timestamp | int,
    n_quarters: int,
    country: object,
    observables: tuple[str, ...] = OBSERVED_DATA_COLUMNS,
) -> pd.DataFrame:
    """Build the quarterly observable levels from raw data.

    The observables are the empirical counterparts of the simulated series in
    ``macrocalib.observers.observer_all_markets``, and are returned as levels.
    Reducing them to growth rates is part of the inference step, so it is left
    to the caller.

    The returned frame holds ``n_quarters + 1`` rows: the window itself plus the
    quarter before it, which supplies the base for the first growth rate. This
    mirrors ``ts.historic`` on the simulation side, where the initial state
    precedes the simulated quarters, so differencing either one yields
    ``n_quarters`` rows.

    Args:
        raw_data_path: Directory holding the ``imf``, ``eurostat``, ``ons`` and
            ``notation`` folders.
        start_date: First quarter of the window, such as ``"2014-Q1"`` or
            ``"2014-01-01"``. An integer year is interpreted as its first
            quarter.
        n_quarters: Number of quarters in the window.
        country: Country code or English name.
        observables: Observables to build, in output order.

    Returns:
        Levels indexed by quarterly period, one column per observable.

    Raises:
        ValueError: If an observable is unknown, or if the window, country or
            required indicators are absent.
    """
    if n_quarters <= 0:
        raise ValueError("n_quarters must be positive.")

    unknown = [name for name in observables if name not in OBSERVED_DATA_RECIPES]
    if unknown:
        raise ValueError(f"No raw-data recipe for observables {unknown}.")

    if isinstance(start_date, int):
        start_period = pd.Period(f"{start_date}-Q1", freq="Q")
    else:
        start_period = pd.Period(start_date, freq="Q")

    path = Path(raw_data_path)
    recipes = {name: OBSERVED_DATA_RECIPES[name] for name in observables}

    # The quarter before the window supplies the base for the first growth rate.
    periods = pd.period_range(start=start_period - 1, periods=n_quarters + 1, freq="Q")

    # Resolve and read one source at a time, so an observable can come from a
    # different file without the others paying for it.
    terms: dict[str, tuple[tuple[str, float], ...]] = {}
    levels_by_source: dict[str, pd.DataFrame] = {}
    for source in dict.fromkeys(recipe.source for recipe in recipes.values()):
        available_codes_of, read_levels = SOURCE_READERS[source]
        available_codes = available_codes_of(path, country)

        source_names = [name for name, recipe in recipes.items() if recipe.source == source]
        for name in source_names:
            terms[name] = _resolve_terms(name, recipes[name], available_codes, country)

        source_codes = {code for name in source_names for code, _ in terms[name]}
        levels_by_source[source] = read_levels(
            path, country, tuple(sorted(source_codes)), periods
        )

    observable_levels = {}
    for name in observables:
        levels = levels_by_source[recipes[name].source]
        series = sum(weight * levels[code] for code, weight in terms[name])
        if not np.isfinite(series).all() or (series <= 0.0).any():
            raise ValueError(f"{name!r} has missing or non-positive levels for {country!r}.")
        observable_levels[name] = series

    return pd.DataFrame(observable_levels)


def create_observed_data_from_raw(
    raw_data_path: Path | str,
    start_date: str | pd.Timestamp | int,
    n_quarters: int,
    country: object,
    observables: tuple[str, ...] = OBSERVED_DATA_COLUMNS,
) -> np.ndarray:
    """Create the observed data for a quarterly window from raw data.

    Levels are returned as read, without reduction to growth rates. Taking log
    differences and averaging is the summary statistic used for inference, and
    it must be applied identically to the observed and simulated series, so it
    belongs with the inference code rather than here.

    The array has ``n_quarters + 1`` rows: the window plus the preceding
    quarter, which is the base for the first growth rate. Differencing it
    therefore yields ``n_quarters`` rows, matching the simulation observer.

    Args:
        raw_data_path: Directory holding the ``imf``, ``eurostat``, ``ons`` and
            ``notation`` folders.
        start_date: First quarter of the window.
        n_quarters: Number of quarters in the window.
        country: Country code or English name.
        observables: Observables to build, in output order.

    Returns:
        Levels of each observable, one row per quarter.
    """
    levels = observed_levels_from_raw(
        raw_data_path=raw_data_path,
        start_date=start_date,
        n_quarters=n_quarters,
        country=country,
        observables=observables,
    )
    return levels.to_numpy(dtype=float)
