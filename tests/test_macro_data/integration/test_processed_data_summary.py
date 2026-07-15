"""Descriptive smoke test for a processed ``data.pkl`` built by ``macro_data``.

Unlike the tests under ``unit/``, this loads a real, pre-built ``DataWrapper``
pickle rather than the small sample fixtures, so it is skipped automatically
when the file isn't present locally (``inet-macro-dev/`` is git-ignored).

Run with ``-s`` to see the printed summary tables, e.g.:
    uv run pytest tests/test_macro_data/integration/test_processed_data_summary.py -s
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from macro_data import DataWrapper

DATA_PATH = Path(__file__).resolve().parents[3] / "inet-macro-dev" / "data" / "processed_data" / "data.pkl"

AGENT_TABLES = {
    "Household": lambda country: country.population.household_data,
    "Firm": lambda country: country.firms.firm_data,
    "Bank": lambda country: country.banks.bank_data,
    "Government": lambda country: country.government_entities.gov_entity_data,
}


def summarise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, range, NA count and zero count for every numeric column of ``df``."""
    numeric = df.select_dtypes(include=np.number)
    return pd.DataFrame(
        {
            "mean": numeric.mean(),
            "min": numeric.min(),
            "max": numeric.max(),
            "n_na": df[numeric.columns].isna().sum(),
            "n_zero": (numeric == 0).sum(),
        }
    )


@pytest.mark.skipif(not DATA_PATH.exists(), reason=f"No processed data.pkl found at {DATA_PATH}")
class TestProcessedDataSummary:
    @pytest.fixture(scope="class")
    def data_wrapper(self) -> DataWrapper:
        return DataWrapper.init_from_pickle(DATA_PATH)

    def test_agent_counts(self, data_wrapper):
        """(a) Report, and sanity-check, the number of agents of each class per country."""
        for country_name, country in data_wrapper.synthetic_countries.items():
            for agent_name, accessor in AGENT_TABLES.items():
                n_agents = len(accessor(country))
                print(f"{country_name} - {agent_name}: {n_agents} agents")
                assert n_agents > 0, f"{country_name} has no {agent_name} agents"

    def test_key_variable_summary(self, data_wrapper):
        """(b) Report mean, range, NA count and zero count for every numeric column."""
        for country_name, country in data_wrapper.synthetic_countries.items():
            for agent_name, accessor in AGENT_TABLES.items():
                df = accessor(country)
                summary = summarise_columns(df)
                print(f"\n{country_name} - {agent_name} ({len(df)} agents)")
                print(summary.to_string())

                fully_na = summary.index[summary["n_na"] == len(df)]
                assert fully_na.empty, f"{country_name} {agent_name} has fully-NaN columns: {list(fully_na)}"
