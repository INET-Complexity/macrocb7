"""Shared WAS + ``DataReaders`` setup for ``SyntheticWASPopulation.from_readers`` tests.

Path resolution matches ``test_was_reader`` / ``test_was_population``:
``MACRO_TEST_RAW_DATA/was/stata`` if set, else ``macrocb7/inet-macro-dev/data/raw_data/was/stata``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from macro_data.configuration.countries import Country
from macro_data.processing.synthetic_population.was_synthetic_population import (
    SyntheticWASPopulation,
)
from macro_data.readers import AGGREGATED_INDUSTRIES
from macro_data.readers.default_readers import DataReaders
from macro_data.readers.exogenous_data import ExogenousCountryData, prepare_labour_stats

# macrocb7/tests/test_macro_data/unit/test_processing/was_pipeline_helpers.py -> parents[4] = macrocb7
_MACROCB7_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_RAW_DATA = _MACROCB7_ROOT / "inet-macro-dev" / "data" / "raw_data"


def was_stata_path() -> Path:
    if os.environ.get("MACRO_TEST_RAW_DATA"):
        return Path(os.environ["MACRO_TEST_RAW_DATA"]).resolve() / "was" / "stata"
    return _DEFAULT_RAW_DATA / "was" / "stata"


def raw_data_root() -> Path:
    return was_stata_path().parent.parent


def was_dta_available() -> bool:
    p = was_stata_path()
    if not p.is_dir():
        return False
    for pattern in ("was_round_*_person_eul_*.dta", "was_wave_*_person_eul_*.dta"):
        if list(p.glob(pattern)):
            return True
    return False


def industry_vectors_stub() -> pd.DataFrame:
    """Minimal industry vectors with the columns ``from_readers`` requires (values are dummy)."""
    n = len(AGGREGATED_INDUSTRIES)
    base = np.random.default_rng(0).random(n) * 1e6
    return pd.DataFrame(
        {
            "Output in LCU": base * 10,
            "Household Consumption in LCU": base,
            "Household Capital Inputs in LCU": base * 0.5,
            "Firm Capital Inputs in LCU": base * 2,
            "Government Consumption in LCU": base * 0.3,
            "Intermediate Inputs Use in LCU": base * 5,
            "Labour Compensation in LCU": base * 3,
            "Value Added in LCU": base * 4,
            "Taxes Less Subsidies in LCU": base * 0.1,
            "Exports in LCU": base * 0.8,
            "Imports in LCU": base * 0.6,
            "Number of Firms": np.random.default_rng(1).integers(10, 100, n),
        },
        index=AGGREGATED_INDUSTRIES,
    )


def build_synthetic_was_population_for_tests(
    *,
    year: int = 2014,
    scale: int = 2000,
) -> SyntheticWASPopulation:
    """Build UK WAS population via ``from_readers``; ``pytest.skip`` if data or readers unavailable."""
    if not was_dta_available():
        pytest.skip(f"No WAS person .dta under {was_stata_path()}")

    raw_data_path = raw_data_root()
    if not raw_data_path.is_dir():
        pytest.skip(f"Raw data root not found: {raw_data_path}")

    try:
        readers = DataReaders.from_raw_data(
            raw_data_path=raw_data_path,
            country_list=[Country.UNITED_KINGDOM],
            simulation_year=year,
            scale_dict={Country.UNITED_KINGDOM: scale},
            industries=AGGREGATED_INDUSTRIES,
            aggregate_industries=True,
            force_single_hfcs_survey=True,
            single_icio_survey=True,
        )
    except (FileNotFoundError, OSError, ValueError) as e:
        pytest.skip(f"DataReaders.from_raw_data failed ({e!r}); check full raw_data tree at {raw_data_path}")

    if Country.UNITED_KINGDOM not in readers.was:
        pytest.skip("WAS reader not loaded (no .dta under was/stata for this tree).")

    industry_data = {"industry_vectors": industry_vectors_stub()}
    labour_stats = prepare_labour_stats(Country.UNITED_KINGDOM, readers)
    exogenous_data = ExogenousCountryData(
        country_name=Country.UNITED_KINGDOM,
        inflation=pd.DataFrame(),
        national_accounts=pd.DataFrame(),
        labour_stats=labour_stats,
        house_price_index=pd.DataFrame(),
    )
    total_unemployment_benefits = readers.get_total_unemployment_benefits_lcu(Country.UNITED_KINGDOM, year)

    return SyntheticWASPopulation.from_readers(
        readers=readers,
        country_name=Country.UNITED_KINGDOM,
        country_name_short="GB",
        scale=scale,
        year=year,
        quarter=1,
        industry_data=industry_data,
        industries=AGGREGATED_INDUSTRIES,
        total_unemployment_benefits=total_unemployment_benefits,
        exogenous_data=exogenous_data,
        rent_as_fraction_of_unemployment_rate=0.25,
        n_quantiles=5,
    )
