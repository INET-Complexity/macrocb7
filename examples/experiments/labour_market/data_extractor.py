"""Build the empirical labour-market target vector ``y`` used for inference.

The labour-market observer called at the end of every ABM iteration returns a
fixed-length vector of summary statistics (see ``LABOUR_MARKET_OBSERVABLES``).
Inference needs an empirical counterpart of that vector, observed on the same
grid, so that a simulated path can be compared with the real one.

This module reads the offline OECD / World Bank CSV exports consumed by
``macro_data`` and writes a pickled dict holding the observation dates, the
observable names in observer order, the (T, K) value matrix and a mask flagging
which observables actually exist in the data.

France is an EU member, so every series is read directly and no proxy country
is involved.
"""

from __future__ import annotations

import datetime as dt
import os
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from macro_data.configuration.countries import Country
from macro_data.readers.economic_data.oecd_economic_data import OECDEconData
from macro_data.readers.economic_data.world_bank_reader import WorldBankReader

# Observer output layout. The empirical file uses the same ordering so that a
# simulated vector and the target vector can be compared position by position.
LABOUR_MARKET_OBSERVABLES = (
    "unemployment_rate",
    "vacancy_rate",
    "total_growth",
    "cpi_inflation",
    "hiring_rate",
    "separation_rate",
    "quit_rate",
    "random_firing_rate",
    "targeted_firing_rate",
    "quit_fire_ratio",
    "job_reallocation_rate",
    "total_compensation",
    "participation_rate",
)

# Observables with no usable French counterpart. Their slots are kept so that the
# vector stays aligned with the observer, but they are masked out of the target.
#
# The gross worker flows (hires, quits, firings) are internal to the ABM and have
# no counterpart in aggregate national statistics.
#
# The vacancy rate is excluded for two independent reasons. France is absent from
# the OECD registered-vacancies file (LAB_REG_VAC.csv), which covers 16 countries
# and reports French vacancies nowhere. And the ABM defines its vacancy rate as
# the unfilled share of desired labour, (desired - actual) / desired, whereas the
# OECD construct divides vacancies by the active population, so the two would not
# be comparable even if the series existed.
UNOBSERVED_OBSERVABLES = (
    "vacancy_rate",
    "hiring_rate",
    "separation_rate",
    "quit_rate",
    "random_firing_rate",
    "targeted_firing_rate",
    "quit_fire_ratio",
    "job_reallocation_rate",
)

# "level" series are directly comparable with the model, "growth" series are
# quarter-on-quarter rates of change because the ABM runs on a scaled economy
# whose nominal levels are not comparable with national accounts.
TRANSFORMS = {
    "unemployment_rate": "level",
    "total_growth": "growth",
    "cpi_inflation": "growth",
    "total_compensation": "growth",
    "participation_rate": "level",
}

SOURCES = {
    "unemployment_rate": "OECD harmonised unemployment rate (unemployment_rates.csv, TOT, quarterly)",
    "total_growth": "OECD quarterly national accounts (QNA.csv), GDP",
    "cpi_inflation": "OECD key economic indicators (KEI.csv), CPALTT01",
    "total_compensation": "OECD quarterly national accounts (QNA.csv), compensation of employees",
    "participation_rate": "World Bank labour force participation rate (SL.TLF.CACT.NE.ZS)",
    "labour_force": "OECD active population aged 15+ (STLABOUR.csv)",
    "employment": "OECD active population times one minus the unemployment rate",
}

# Auxiliary empirical series kept next to the observer vector. They are not part
# of ``y`` but are handy for rescaling the ABM population to French levels.
AUXILIARY_SERIES = ("labour_force", "employment")

DEFAULT_RAW_DATA_PATH = Path("/media/marves/ABM_DATA/oxford/inet/raw_data")
FALLBACK_RAW_DATA_PATH = Path(__file__).resolve().parents[3] / "tests" / "test_macro_data" / "unit" / "sample_raw_data"

DEFAULT_START = "1995-01-01"
DEFAULT_END = "2019-10-01"


def resolve_raw_data_path(raw_data_path: Optional[Path | str] = None) -> Path:
    """Locate the raw-data tree holding the OECD and World Bank CSV exports.

    Resolution order: explicit argument, ``MACRO_RAW_DATA_PATH``, the default
    external drive location, then the sample tree bundled with the tests.
    """
    if raw_data_path is not None:
        path = Path(raw_data_path)
        if not path.is_dir():
            raise FileNotFoundError(f"Raw data path does not exist: {path}")
        return path

    for candidate in (os.environ.get("MACRO_RAW_DATA_PATH"), DEFAULT_RAW_DATA_PATH, FALLBACK_RAW_DATA_PATH):
        if candidate is None:
            continue
        path = Path(candidate)
        if path.is_dir():
            if path == FALLBACK_RAW_DATA_PATH:
                warnings.warn(
                    f"Falling back to the sampled raw data in {path}. Series coverage is partial; "
                    "pass the full raw_data tree for production runs.",
                    stacklevel=2,
                )
            return path
    raise FileNotFoundError("Could not locate a raw data directory. Pass raw_data_path explicitly.")


def _quarterly_index(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="QS")


def _labour_force(oecd: OECDEconData, country: Country) -> pd.Series:
    """Quarterly active population aged 15+, in persons."""
    df = oecd.data["active_population_size"]
    df = df.loc[
        (df["LOCATION"] == country) & (df["SUBJECT"] == "LFACTTTT") & (df["FREQUENCY"] == "Q"),
        ["TIME", "Value"],
    ]
    if df.empty:
        return pd.Series(dtype=float)
    df = df.drop_duplicates(subset="TIME").set_index("TIME")["Value"].astype(float) * 1_000.0
    df.index = [pd.Timestamp(int(period[:4]), 3 * int(period[-1]) - 2, 1) for period in df.index]
    return df.sort_index()


def extract_labour_market_data(
    country: str,
    raw_data_path: Optional[Path | str] = None,
    start: str | pd.Timestamp = DEFAULT_START,
    end: str | pd.Timestamp = DEFAULT_END,
) -> pd.DataFrame:
    """Assemble the empirical labour-market series for a country on a quarterly grid.

    Returns a DataFrame indexed by quarter start whose columns follow
    ``LABOUR_MARKET_OBSERVABLES`` (the entries listed in
    ``UNOBSERVED_OBSERVABLES`` are all-NaN), followed by the auxiliary level
    series in ``AUXILIARY_SERIES``.
    """
    COUNTRY = Country(country)
    path = resolve_raw_data_path(raw_data_path)
    oecd = OECDEconData(path / "oecd_econ", scale_dict={})
    world_bank = WorldBankReader(path / "world_bank")

    index = _quarterly_index(start, end)
    frame = pd.DataFrame(index=index, columns=list(LABOUR_MARKET_OBSERVABLES) + list(AUXILIARY_SERIES), dtype=float)

    unemployment = oecd.get_unemployment_rate(COUNTRY)["Unemployment Rate"]
    frame["unemployment_rate"] = unemployment.reindex(index)

    national_accounts = oecd.get_na_growth_rates(COUNTRY)
    frame["total_growth"] = national_accounts["GDP"].reindex(index)
    if "Compensation of Employees" in national_accounts.columns:
        frame["total_compensation"] = national_accounts["Compensation of Employees"].reindex(index)

    frame["cpi_inflation"] = oecd.get_inflation(COUNTRY)["CPI Inflation"].reindex(index)

    frame["participation_rate"] = world_bank.get_participation_rate(COUNTRY)["Participation Rate"].reindex(index)

    labour_force = _labour_force(oecd, COUNTRY).reindex(index)
    frame["labour_force"] = labour_force
    frame["employment"] = labour_force * (1.0 - frame["unemployment_rate"])

    return frame


def build_payload(frame: pd.DataFrame, country: str, frequency: str, raw_data_path: Path) -> dict:
    """Package the frame into the dict stored inside the ``.npy`` file."""
    observer_frame = frame[list(LABOUR_MARKET_OBSERVABLES)]
    auxiliary_frame = frame[list(AUXILIARY_SERIES)]
    observed_mask = np.array(
        [name not in UNOBSERVED_OBSERVABLES for name in LABOUR_MARKET_OBSERVABLES],
        dtype=bool,
    )
    return {
        "country": str(Country(country).value),
        "frequency": frequency,
        "dates": frame.index.values.astype("datetime64[D]"),
        "names": LABOUR_MARKET_OBSERVABLES,
        "data": observer_frame.to_numpy(dtype=float),
        "observed_mask": observed_mask,
        "transforms": TRANSFORMS,
        "sources": SOURCES,
        "auxiliary_names": AUXILIARY_SERIES,
        "auxiliary_data": auxiliary_frame.to_numpy(dtype=float),
        "raw_data_path": str(raw_data_path),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
    }


def save_observed_data(country: str, start: str, end: str, payload: dict, output_dir: Path | str) -> Path:
    output_path = Path(output_dir) / f"{country}_{start}-{end}.npy"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, payload, allow_pickle=True)
    return output_path


if __name__ == "__main__":
    country =  "FRA"
    start = "1995-01-01"
    end = "2019-10-01"
    output_path = "/home/marves/code/oxford/data/cb7/output/"
  
    raw_data_path = resolve_raw_data_path( "/media/marves/MARCELA128/oxford_data/raw_data/")
    frame = extract_labour_market_data(country, raw_data_path, start=start, end=end)

    frequency = "Q"

    payload = build_payload(frame, country=country, frequency=frequency, raw_data_path=raw_data_path)
    output_path = save_observed_data(country, start, end,  payload, output_path)

    print(f"Wrote {output_path} with {len(frame)} {frequency} observations for {country}.")
    print("End of ground truth data extraction")

