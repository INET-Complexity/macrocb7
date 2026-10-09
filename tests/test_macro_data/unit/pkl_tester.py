"""Descriptive smoke test for a processed ``data.pkl`` built by ``macro_data``.

Unlike the other tests under ``unit/``, this loads a real, pre-built
``DataWrapper`` pickle rather than the small sample fixtures, so it is
skipped automatically when the file isn't present locally (``inet-macro-dev/``
is git-ignored).

Run with ``-s`` to see the printed summary tables, e.g.:
    uv run pytest tests/test_macro_data/unit/pkl_tester.py -s
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import seaborn as sns

from macro_data import DataWrapper

DATA_PATH = Path(__file__).resolve().parents[3] / "inet-macro-dev" / "data" / "processed_data" / "data_GBR_2019.pkl"
PLOT_DIR = Path(__file__).resolve().parent / "output" / "household_distributions"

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


def plot_household_income_wealth(household_data: pd.DataFrame, country_name: str, output_dir: Path) -> Path:
    """Save a histogram of household Income and Wealth to ``output_dir``.

    Both variables are typically right-skewed, so non-positive values are
    dropped and the x-axis is log-scaled to keep the distribution shape legible.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, column in zip(axes, ["Income", "Wealth"]):
        positive_values = household_data[column][household_data[column] > 0]
        sns.histplot(positive_values, bins=50, log_scale=True, ax=ax)
        ax.set_title(f"{country_name} - Household {column}")
        ax.set_xlabel(f"{column} (log scale)")

    fig.suptitle(f"{country_name}: Household Income and Wealth Distribution")
    fig.tight_layout()

    output_path = output_dir / f"{country_name}_household_income_wealth.png"
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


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

    def test_employed_with_zero_income(self, data_wrapper):
        """(d) Report how many individuals are employed (Activity Status == 1) but have zero Employee Income."""
        for country_name, country in data_wrapper.synthetic_countries.items():
            individuals = country.population.individual_data
            employed = individuals[individuals["Activity Status"] == 1]
            zero_income = employed[employed["Employee Income"].fillna(0.0) == 0.0]
            n_employed = len(employed)
            n_zero = len(zero_income)
            pct = 100 * n_zero / n_employed if n_employed else 0.0
            print(f"{country_name}: {n_zero}/{n_employed} employed individuals have zero income ({pct:.1f}%)")
            assert (
                n_zero == 0
            ), f"{country_name}: {n_zero} employed individuals ({pct:.1f}%) have a job but zero Employee Income"

    def test_household_income_wealth_distribution(self, data_wrapper):
        """(c) Plot the income and wealth distribution of households, saved as PNGs."""
        for country_name, country in data_wrapper.synthetic_countries.items():
            output_path = plot_household_income_wealth(
                household_data=country.population.household_data,
                country_name=country_name,
                output_dir=PLOT_DIR,
            )
            print(f"{country_name}: saved household Income/Wealth distribution plot to {output_path}")
            assert output_path.exists()
