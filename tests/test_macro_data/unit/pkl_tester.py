"""Descriptive checks and plots for a processed ``data.pkl`` built by ``macro_data``.

Unlike the other tests under ``unit/``, this loads a real, pre-built
``DataWrapper`` pickle rather than the small sample fixtures, so the tests are
skipped automatically when the file isn't present locally (``inet-macro-dev/``
is git-ignored).

The module serves two purposes:

* **pytest** - sanity checks on agent counts, column summaries, income and
  firm-employee links, plus generation of every figure in ``POPULATION_PLOTS``
  and ``FIRM_PLOTS``. Run with ``-s`` to see the printed summary tables::

      uv run pytest tests/test_macro_data/unit/pkl_tester.py -s

* **analysis script** - render the full set of synthetic-population figures
  (individuals, households and firms) for one or more pickles::

      uv run python tests/test_macro_data/unit/pkl_tester.py [PKL ...] [--out DIR] [--compare-only]

  When the pickles contain two or more populations, ``COMPARISON_PLOTS`` and a
  ``summary.csv`` of headline statistics are also written, e.g.::

      uv run python tests/test_macro_data/unit/pkl_tester.py ^
          inet-macro-dev/data/processed_data/data_GBR_2019.pkl ^
          inet-macro-dev/data/processed_data/data_FRA_2014.pkl

Figures are written under ``<out>/<pickle>/households``, ``<out>/<pickle>/firms``
and, for two or more populations, ``<out>/<pickle>_vs_<pickle>/comparisons``.
Chart titles still name the country and year, and the microdata country when a
proxy was used.

Monetary values are in the modelled country's local currency units (LCU), and
each household's values are its share of national aggregates (so aggregates are
fixed but per-household values scale with ``1 / number of households``).
``COMPARISON_PLOTS`` therefore only use scale-free measures (ratios to the
median, shares, Gini coefficients). When every population models the *same*
country (same currency and national aggregates), ``COMMON_CURRENCY_PLOTS`` add
direct comparisons in LCU, with per-household and per-person values rescaled to
the first population's household count; flows are not deflated between years.
No survey weights are applied because the synthetic population is already a
weighted resample.

Firm-demography figures (size distribution, firms per industry) need a pickle
built with ``single_firm_per_industry=False``; with the default of one
representative firm per industry only the industry-level figures are drawn.
"""

import argparse
import re
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import seaborn as sns

from macro_data import DataWrapper
from macro_data.configuration.countries import Country

plt.switch_backend("Agg")  # figures are only saved to file; the Tk backend is flaky under pytest on Windows

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "inet-macro-dev" / "data" / "processed_data"
DATA_PATH = PROCESSED_DIR / "data_GBR_2019_sav.pkl"
COMPARISONS = {
    "cross_country": [DATA_PATH, PROCESSED_DIR / "data_GBR_2019.pkl"],
    "common_currency": [DATA_PATH, PROCESSED_DIR / "data_GBR_FRA_2017.pkl"],  # UK microdata vs French proxy
}
PLOT_DIR = Path(__file__).resolve().parent / "output"

AGENT_TABLES = {
    "Household": lambda country: country.population.household_data,
    "Firm": lambda country: country.firms.firm_data,
    "Bank": lambda country: country.banks.bank_data,
    "Government": lambda country: country.government_entities.gov_entity_data,
}

# Codes shared by the WAS and HFCS pipelines (WAS tenure is remapped to HFCS codes).
GENDER = {1: "Male", 2: "Female"}
ACTIVITY = {1: "Employed", 2: "Unemployed", 3: "Inactive"}
TENURE = {1: "Owner", 2: "Owner (mortgage / part)", 3: "Private renter", 4: "Free use", -1: "Social renter"}
OWNERS, RENTERS = [1, 2], [3, -1]
INCOME_SOURCES = [
    "Employee Income",
    "Regular Social Transfers",
    "Income from Pensions",
    "Rental Income from Real Estate",
    "Income from Financial Assets",
]
# Components sum exactly to "Wealth in Real Assets" + "Wealth in Financial Assets" (= "Wealth") and to "Debt".
ASSETS = [
    "Value of the Main Residence",
    "Value of other Properties",
    "Wealth Other Real Assets",
    "Wealth in Deposits",
    "Wealth in Other Financial Assets",
]
DEBTS = [
    "Outstanding Balance of HMR Mortgages",
    "Outstanding Balance of Mortgages on other Properties",
    "Outstanding Balance of other Non-Mortgage Loans",
]
MONEY_COLUMNS = ["Income", "Wealth", "Net Wealth", "Debt", "Consumption", *INCOME_SOURCES, *ASSETS, *DEBTS]
OTHER_PROPERTIES = "Number of Properties other than Household Main Residence"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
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


def country_label(name: Country, country, path: Path | None = None) -> str:
    """``"<country> <year> (<pickle>)"``, noting the microdata country when a proxy was used.

    The pickle file name is part of the label, and therefore of the output folder, so two
    builds of the same country and year are not written on top of each other.
    """
    proxy = Country(country.population.country_name)
    label = f"{name} {country.population.year}" + (f" ({proxy} proxy)" if proxy != name else "")
    return f"{label} ({path.stem})" if path is not None else label


def load_countries(paths: list[Path]) -> dict:
    """Map labels (see ``country_label``) to every synthetic country in ``paths``."""
    countries = {}
    for path in paths:
        for name, country in DataWrapper.init_from_pickle(path).synthetic_countries.items():
            countries[country_label(name, country, path)] = country
    return countries


def common_currency(countries: dict) -> bool:
    """True when every population models the same country, so shares one currency and set of national aggregates."""
    return len({country.country_name for country in countries.values()}) == 1


def stack(countries: dict, table: str, rescale: bool = False) -> pd.DataFrame:
    """Concatenate ``table`` (e.g. ``"household_data"``) across populations, labelled in a ``Population`` column.

    With ``rescale``, ``MONEY_COLUMNS`` are multiplied by ``n_households / n_households_of_first_population``
    so that per-household values from samples of different sizes are expressed on a common footing.
    """
    n_ref = len(next(iter(countries.values())).population.household_data)
    frames = {}
    for label, country in countries.items():
        df = getattr(country.population, table).copy()
        if rescale:
            columns = df.columns.intersection(MONEY_COLUMNS)
            df[columns] *= len(country.population.household_data) / n_ref
        frames[label] = df
    return pd.concat(frames, names=["Population", None]).reset_index(level=0).reset_index(drop=True)


def slug(text: str) -> str:
    """Filesystem-safe name, e.g. ``"Firm size by industry"`` -> ``"firm_size_by_industry"``."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def pickle_stem(label: str) -> str:
    """File name recorded at the end of ``country_label``, e.g. ``data_GBR_2019_onsio``."""
    return label[label.rfind("(") + 1 : -1]


def comparison_name(countries: dict) -> str:
    """Pickle stems in label order, so ``data_GBR_2019_onsio_vs_data_GBR_2019``."""
    stems = list(dict.fromkeys(pickle_stem(label) for label in countries))
    return "_vs_".join(stems)


def lorenz(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative population share and cumulative share of the total of ``values``."""
    x = np.sort(values.to_numpy(dtype=float))
    return np.linspace(0, 1, len(x) + 1), np.r_[0, x.cumsum() / x.sum()]


def gini(values: pd.Series) -> float:
    """Gini coefficient of ``values`` (can exceed 1 when negative values are present)."""
    x = np.sort(values.to_numpy(dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def deciles(values: pd.Series) -> pd.Series:
    """Assign each observation to a decile (1-10), breaking ties by order."""
    return pd.qcut(values.rank(method="first"), 10, labels=range(1, 11))


def household_size(households: pd.DataFrame) -> pd.Series:
    return households["Corresponding Individuals ID"].apply(len)


# ---------------------------------------------------------------------------
# Individual-level figures
# ---------------------------------------------------------------------------
def plot_age_by_gender(population) -> plt.Figure:
    """Overlaid age histograms for men and women (5-year bins)."""
    ind = population.individual_data.assign(Gender=lambda d: d["Gender"].map(GENDER))
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(
        ind, x="Age", hue="Gender", hue_order=list(GENDER.values()), binwidth=5, multiple="dodge", shrink=0.9, ax=ax
    )
    ax.set_ylabel("Individuals")
    return fig


def plot_activity_by_age(population) -> plt.Figure:
    """Share of employed, unemployed and inactive individuals within each age band."""
    ind = population.individual_data
    age_band = pd.cut(ind["Age"], bins=range(0, 101, 10), right=False)
    shares = pd.crosstab(age_band, ind["Activity Status"].map(ACTIVITY), normalize="index")
    shares = shares.reindex(columns=[c for c in ACTIVITY.values() if c in shares])
    fig, ax = plt.subplots(figsize=(9, 5))
    shares.plot.bar(stacked=True, ax=ax, width=0.85)
    ax.set(xlabel="Age band", ylabel="Share of individuals")
    ax.legend(title="Activity status", bbox_to_anchor=(1, 1))
    return fig


def plot_education_by_gender(population) -> plt.Figure:
    """Counts of individuals by survey education code (-9 = not applicable), split by gender."""
    ind = population.individual_data.assign(Gender=lambda d: d["Gender"].map(GENDER))
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(ind, x="Education", hue="Gender", hue_order=list(GENDER.values()), ax=ax)
    ax.set(xlabel="Education code (survey-specific)", ylabel="Individuals")
    return fig


def plot_employee_income(population) -> plt.Figure:
    """Employee income of employed individuals: overall distribution and by gender/education."""
    employed = population.individual_data.query("`Activity Status` == 1 and `Employee Income` > 0")
    employed = employed.assign(Gender=employed["Gender"].map(GENDER))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(
        employed,
        x="Employee Income",
        hue="Gender",
        hue_order=list(GENDER.values()),
        bins=50,
        log_scale=True,
        element="step",
        ax=axes[0],
    )
    sns.boxplot(
        employed,
        x="Education",
        y="Employee Income",
        hue="Gender",
        hue_order=list(GENDER.values()),
        log_scale=True,
        fliersize=1,
        ax=axes[1],
    )
    axes[0].set_xlabel("Employee income (LCU, log scale)")
    axes[1].set(xlabel="Education code (survey-specific)", ylabel="Employee income (LCU, log scale)")
    return fig


def plot_employment_by_industry(population) -> plt.Figure:
    """Number of employed individuals in each industry."""
    employed = population.individual_data.query("`Activity Status` == 1")
    counts = employed["Employment Industry"].dropna().astype(int).value_counts().sort_index()
    counts.index = [population.industries[i] for i in counts.index]
    fig, ax = plt.subplots(figsize=(14, 5))
    counts.plot.bar(ax=ax)
    ax.set(xlabel="Industry", ylabel="Employed individuals")
    return fig


# ---------------------------------------------------------------------------
# Household-level figures
# ---------------------------------------------------------------------------
def plot_household_size(population) -> plt.Figure:
    """Distribution of the number of members per household."""
    fig, ax = plt.subplots(figsize=(8, 5))
    household_size(population.household_data).value_counts().sort_index().plot.bar(ax=ax)
    ax.set(xlabel="Household members", ylabel="Households")
    return fig


def plot_income_wealth_distribution(population) -> plt.Figure:
    """Log-scale histograms of household Income, Wealth and Net Wealth.

    All three are right-skewed, so non-positive values are dropped (their count
    is reported in each panel title) to keep the distribution shape legible.
    """
    hh = population.household_data
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, column in zip(axes, ["Income", "Wealth", "Net Wealth"]):
        positive = hh[column][hh[column] > 0]
        sns.histplot(positive, bins=50, log_scale=True, ax=ax)
        ax.set(title=f"{column} ({len(hh) - len(positive)} non-positive dropped)", xlabel=f"{column} (LCU, log scale)")
    return fig


def plot_lorenz_curves(population) -> plt.Figure:
    """Lorenz curves and Gini coefficients for household Income, Wealth and Net Wealth."""
    hh = population.household_data
    fig, ax = plt.subplots(figsize=(7, 7))
    for column in ["Income", "Wealth", "Net Wealth"]:
        ax.plot(*lorenz(hh[column]), label=f"{column} (Gini {gini(hh[column]):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect equality")
    ax.set(xlabel="Cumulative share of households", ylabel="Cumulative share of total")
    ax.legend()
    return fig


def income_sources_by_decile(hh: pd.DataFrame) -> pd.DataFrame:
    """Mean household income by source, for each household income decile."""
    return hh[INCOME_SOURCES].groupby(deciles(hh["Income"]), observed=True).mean()


def balance_sheet_by_decile(hh: pd.DataFrame) -> pd.DataFrame:
    """Mean household assets (positive) and debt (negative), for each net-wealth decile."""
    return hh[ASSETS].assign(Debt=-hh["Debt"]).groupby(deciles(hh["Net Wealth"]), observed=True).mean()


def plot_decile_bars(tables: dict[str, pd.DataFrame], xlabel: str, ylabel: str) -> plt.Figure:
    """Stacked bars of decile means, one panel per table on a shared y-axis so panels are directly comparable."""
    fig, axes = plt.subplots(1, len(tables), figsize=(8 * len(tables), 5), sharey=True, squeeze=False)
    for ax, (title, means) in zip(axes.flat, tables.items()):
        means.plot.bar(stacked=True, ax=ax, width=0.85, legend=False, rot=0)
        ax.axhline(0, color="k", lw=0.8)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1, 0.9))
    return fig


def plot_income_sources_by_decile(population) -> plt.Figure:
    """Mean household income by source, for each household income decile."""
    tables = {"": income_sources_by_decile(population.household_data)}
    return plot_decile_bars(tables, "Income decile", "Mean income (LCU)")


def plot_balance_sheet_by_decile(population) -> plt.Figure:
    """Mean household assets (positive) and debt (negative), for each net-wealth decile."""
    tables = {"": balance_sheet_by_decile(population.household_data)}
    return plot_decile_bars(tables, "Net wealth decile", "Mean value (LCU)")


def plot_tenure_by_decile(population) -> plt.Figure:
    """Share of each housing tenure status within each household income decile."""
    hh = population.household_data
    tenure = hh["Tenure Status of the Main Residence"].map(TENURE)
    shares = pd.crosstab(deciles(hh["Income"]), tenure, normalize="index")
    shares = shares.reindex(columns=[c for c in TENURE.values() if c in shares])
    fig, ax = plt.subplots(figsize=(10, 5))
    shares.plot.bar(stacked=True, ax=ax, width=0.85)
    ax.set(xlabel="Income decile", ylabel="Share of households")
    ax.legend(title="Tenure", bbox_to_anchor=(1, 1))
    return fig


def debt_by_decile(hh: pd.DataFrame) -> pd.DataFrame:
    """Mean outstanding debt by type, for each household income decile."""
    return hh[DEBTS].groupby(deciles(hh["Income"]), observed=True).mean()


def landlords_by_decile(hh: pd.DataFrame) -> pd.DataFrame:
    """Share of households owning property besides their main residence, and how many such households own."""
    n, decile = hh[OTHER_PROPERTIES], deciles(hh["Net Wealth"])
    return pd.DataFrame(
        {
            "Share owning other properties": n.gt(0).groupby(decile, observed=True).mean(),
            "Other properties per owner of any": n.where(n > 0).groupby(decile, observed=True).mean(),
        }
    )


def plot_decile_lines(tables: dict[str, pd.DataFrame], xlabel: str) -> plt.Figure:
    """One panel per column of the tables, with one line per table (population) in each panel."""
    columns = next(iter(tables.values())).columns
    fig, axes = plt.subplots(1, len(columns), figsize=(6 * len(columns), 5), squeeze=False)
    for ax, column in zip(axes.flat, columns):
        for label, table in tables.items():
            table[column].plot(marker="o", label=label, ax=ax)
        ax.set(title=column, xlabel=xlabel)
    if len(tables) > 1:
        fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1, 0.9))
    return fig


def _plot_housing_ratios(hh: pd.DataFrame, hue: str | None = None) -> plt.Figure:
    """Log-scale box plots, by tenure, of owners' house value / annual income and renters' rent / income.

    Income and rent are quarterly flows, so income is multiplied by 4 for the price-to-income ratio.
    """
    tenure, income = hh["Tenure Status of the Main Residence"], hh["Income"].where(hh["Income"] > 0)
    ratios = {
        "House value / annual income": (hh["Value of the Main Residence"] / (4 * income)).where(tenure.isin(OWNERS)),
        "Rent paid / income": (hh["Rent Paid"] / income).where(tenure.isin(RENTERS)),
    }
    hh = hh.assign(Tenure=tenure.map(TENURE), **ratios)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, column in zip(axes, ratios):
        data = hh[hh[column] > 0]
        order = [t for t in TENURE.values() if t in set(data["Tenure"])]
        sns.boxplot(data, x="Tenure", y=column, hue=hue, order=order, log_scale=True, fliersize=1, ax=ax)
        ax.set(title=column, ylabel=f"{column} (log scale)")
    return fig


def plot_debt_by_decile(population) -> plt.Figure:
    """Mean outstanding debt by type, for each household income decile."""
    return plot_decile_bars({"": debt_by_decile(population.household_data)}, "Income decile", "Mean debt (LCU)")


def _plot_rate_histogram(households: pd.DataFrame, rates: pd.Series, xlabel: str, window: tuple[float, float]) -> plt.Figure:
    """Histogram of ``rates`` for the bottom and top half of households by income.

    Households with no income are left out. Bars cover ``window``; the title counts
    households in each half whose rate falls outside it.
    """
    earners = households.loc[households["Income"] > 0, ["Income"]].copy()
    earners["Rate"] = rates.reindex(earners.index)
    earners = earners.replace([np.inf, -np.inf], np.nan).dropna()
    earners["Earners"] = np.where(
        earners["Income"].rank(method="first") <= len(earners) / 2, "Bottom 50%", "Top 50%"
    )
    low, high = window
    outside = earners.loc[(earners["Rate"] < low) | (earners["Rate"] > high), "Earners"].value_counts()
    bottom_outside = int(outside.get("Bottom 50%", 0))
    top_outside = int(outside.get("Top 50%", 0))
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(
        earners,
        x="Rate",
        hue="Earners",
        hue_order=["Bottom 50%", "Top 50%"],
        bins=40,
        binrange=window,
        element="step",
        ax=ax,
    )
    ax.set(
        xlabel=xlabel,
        ylabel="Households",
        title=f"Outside [{low:g}, {high:g}]: bottom 50% {bottom_outside}, top 50% {top_outside}",
    )
    return fig


def plot_saving_rate_histogram(population) -> plt.Figure:
    """Saving rates for the bottom and top half of households by income."""
    hh = population.household_data
    return _plot_rate_histogram(hh, hh["Saving Rate"], "Saving rate", (-1, 2))


def plot_consumption_rate_histogram(population) -> plt.Figure:
    """Consumption / income for the bottom and top half of households by income."""
    hh = population.household_data
    return _plot_rate_histogram(hh, hh["Consumption"] / hh["Income"], "Consumption / income", (-1, 2))


def plot_housing_costs(population) -> plt.Figure:
    """Owners' price-to-income and renters' rent-to-income ratios, by tenure."""
    return _plot_housing_ratios(population.household_data)


def plot_landlords_by_decile(population) -> plt.Figure:
    """Ownership of properties besides the main residence, for each household net-wealth decile."""
    return plot_decile_lines({"": landlords_by_decile(population.household_data)}, "Net wealth decile")


POPULATION_PLOTS: dict[str, Callable] = {
    "Age distribution by gender": plot_age_by_gender,
    "Activity status by age": plot_activity_by_age,
    "Education by gender": plot_education_by_gender,
    "Employee income of employed individuals": plot_employee_income,
    "Employment by industry": plot_employment_by_industry,
    "Household size": plot_household_size,
    "Household income and wealth distribution": plot_income_wealth_distribution,
    "Household Lorenz curves": plot_lorenz_curves,
    "Household income sources by income decile": plot_income_sources_by_decile,
    "Household balance sheet by net wealth decile": plot_balance_sheet_by_decile,
    "Housing tenure by income decile": plot_tenure_by_decile,
    "Household debt by income decile": plot_debt_by_decile,
    "Saving rate histogram": plot_saving_rate_histogram,
    "Consumption rate histogram": plot_consumption_rate_histogram,
    "Housing costs by tenure": plot_housing_costs,
    "Other property ownership by net wealth decile": plot_landlords_by_decile,
}


# ---------------------------------------------------------------------------
# Firm figures
#
# Each takes ``country.firms``. By default ``macro_data`` builds one representative firm per industry
# (``single_firm_per_industry``), so only the industry-level ``FIRM_PLOTS`` apply; the firm-demography
# figures need a build with several firms per industry. Firm sizes are in model employees, each of
# whom stands for roughly ``scale`` people, so only their shape (not their level) is meaningful.
# ---------------------------------------------------------------------------
INDUSTRY_STRUCTURE = ["Employment share", "Output share", "Output per employee (relative)"]
INDUSTRY_COSTS = [
    "Wages per employee (relative)",
    "Labour share (wages / output)",
    "Debt / equity",
    "Deposits / output",
]


def has_firm_demography(firms) -> bool:
    """True when at least one industry has more than one firm."""
    return len(firms.firm_data) > firms.firm_data["Industry"].nunique()


def industry_ratios(firms) -> pd.DataFrame:
    """Scale-free industry indicators from firm totals, indexed by industry name.

    Per-employee values are relative to the whole-economy value, so they compare across currencies.
    """
    totals = firms.firm_data.groupby("Industry")[
        ["Number of Employees", "Production", "Total Wages", "Debt", "Equity", "Deposits"]
    ].sum()
    totals.index = [firms.industries[i] for i in totals.index]
    employees, output, wages = totals["Number of Employees"], totals["Production"], totals["Total Wages"]
    return pd.DataFrame(
        {
            "Employment share": employees / employees.sum(),
            "Output share": output / output.sum(),
            "Output per employee (relative)": (output / employees) / (output.sum() / employees.sum()),
            "Wages per employee (relative)": (wages / employees) / (wages.sum() / employees.sum()),
            "Labour share (wages / output)": wages / output,
            "Debt / equity": totals["Debt"] / totals["Equity"],
            "Deposits / output": totals["Deposits"] / output,
        }
    )


def plot_industry_bars(tables: dict[str, pd.DataFrame], columns: list[str]) -> plt.Figure:
    """Horizontal bars by industry, one panel per column and one bar per table (population)."""
    fig, axes = plt.subplots(1, len(columns), figsize=(5 * len(columns), 12), sharey=True, squeeze=False)
    for ax, column in zip(axes.flat, columns):
        pd.DataFrame({label: table[column] for label, table in tables.items()}).plot.barh(
            ax=ax, width=0.8, legend=False
        )
        ax.set(title=column)
    axes.flat[0].invert_yaxis()
    if len(tables) > 1:
        fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1, 0.95))
    return fig


def _plot_firm_sizes(firms_by_label: dict) -> plt.Figure:
    """Complementary CDF of firm size (log-log; a straight line indicates a power law) and Lorenz curve of employment."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for label, firms in firms_by_label.items():
        size = np.sort(firms.firm_data["Number of Employees"].to_numpy())
        axes[0].step(
            size, 1 - np.arange(len(size)) / len(size), where="post", label=f"{label} ({len(size)} firms)".strip()
        )
        axes[1].plot(*lorenz(pd.Series(size)), label=f"{label} (Gini {gini(pd.Series(size)):.2f})".strip())
    axes[0].set(
        xscale="log",
        yscale="log",
        xlabel="Employees per firm (model agents)",
        ylabel="Share of firms this size or larger",
    )
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set(xlabel="Cumulative share of firms", ylabel="Cumulative share of employment")
    for ax in axes:
        ax.legend()
    return fig


def plot_industry_structure(firms) -> plt.Figure:
    """Employment and output shares, and relative labour productivity, by industry."""
    return plot_industry_bars({"": industry_ratios(firms)}, INDUSTRY_STRUCTURE)


def plot_industry_costs(firms) -> plt.Figure:
    """Relative wages, labour share, leverage and deposit holdings, by industry."""
    return plot_industry_bars({"": industry_ratios(firms)}, INDUSTRY_COSTS)


def plot_firm_size_distribution(firms) -> plt.Figure:
    """Firm size distribution and concentration of employment across firms."""
    return _plot_firm_sizes({"": firms})


def plot_firm_size_by_industry(firms) -> plt.Figure:
    """Number of firms, and distribution of employees per firm (log scale), in each industry."""
    fd = firms.firm_data.assign(Industry=lambda d: [firms.industries[i] for i in d["Industry"]])
    fig, axes = plt.subplots(1, 2, figsize=(14, 12), sharey=True)
    fd["Industry"].value_counts().reindex(firms.industries).plot.barh(ax=axes[0])
    sns.boxplot(
        fd, y="Industry", x="Number of Employees", order=firms.industries, log_scale=True, fliersize=1, ax=axes[1]
    )
    axes[0].invert_yaxis()
    axes[0].set(title="Firms", xlabel="Firms")
    axes[1].set(title="Employees per firm", xlabel="Employees per firm (model agents, log scale)")
    return fig


def plot_firm_finance_by_size(firms) -> plt.Figure:
    """Firm leverage and deposits / output against firm size, coloured by output per employee (log scales)."""
    fd = firms.firm_data
    ratios = {"Debt / equity": fd["Debt"] / fd["Equity"], "Deposits / output": fd["Deposits"] / fd["Production"]}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (title, ratio) in zip(axes, ratios.items()):
        points = ax.scatter(
            fd["Number of Employees"],
            ratio,
            c=np.log10(fd["Production"] / fd["Number of Employees"]),
            s=8,
            cmap="viridis",
        )
        ax.set(title=title, xscale="log", yscale="log", xlabel="Employees per firm (model agents)", ylabel=title)
    fig.colorbar(points, ax=axes[1], label="log10 output per employee (LCU)")
    return fig


FIRM_PLOTS: dict[str, Callable] = {
    "Industry structure": plot_industry_structure,
    "Industry wages and finance": plot_industry_costs,
}
FIRM_DEMOGRAPHY_PLOTS: dict[str, Callable] = {
    "Firm size distribution": plot_firm_size_distribution,
    "Firm size by industry": plot_firm_size_by_industry,
    "Firm finance by size": plot_firm_finance_by_size,
}


def firm_plots(firms) -> dict[str, Callable]:
    """The industry-level ``FIRM_PLOTS``, plus ``FIRM_DEMOGRAPHY_PLOTS`` when industries have several firms."""
    return FIRM_PLOTS | (FIRM_DEMOGRAPHY_PLOTS if has_firm_demography(firms) else {})


def compare_industry_structure(countries: dict) -> plt.Figure:
    """Employment and output shares, and relative labour productivity, by industry for each population."""
    return plot_industry_bars({label: industry_ratios(c.firms) for label, c in countries.items()}, INDUSTRY_STRUCTURE)


def compare_industry_costs(countries: dict) -> plt.Figure:
    """Relative wages, labour share, leverage and deposit holdings, by industry for each population."""
    return plot_industry_bars({label: industry_ratios(c.firms) for label, c in countries.items()}, INDUSTRY_COSTS)


def compare_firm_sizes(countries: dict) -> plt.Figure:
    """Firm size distributions and employment concentration of each population."""
    return _plot_firm_sizes({label: country.firms for label, country in countries.items()})


# ---------------------------------------------------------------------------
# Cross-population comparison figures (scale-free, so currencies need not match)
# ---------------------------------------------------------------------------
def compare_age(countries: dict) -> plt.Figure:
    """Age distribution of each population as a percentage of its individuals."""
    ind = stack(countries, "individual_data")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(ind, x="Age", hue="Population", binwidth=5, stat="percent", common_norm=False, element="step", ax=ax)
    ax.set_ylabel("Share of individuals (%)")
    return fig


def compare_labour_market_by_age(countries: dict) -> plt.Figure:
    """Employment rate (employed / all) and unemployment rate (unemployed / labour force) by 10-year age band."""
    ind = stack(countries, "individual_data")
    status = ind["Activity Status"]
    rates = pd.DataFrame(
        {
            "Population": ind["Population"],
            "Age band": (ind["Age"] // 10 * 10).clip(0, 90),
            "Employment rate": status.eq(1),
            "Unemployment rate": status.eq(2).where(status < 3),
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, column in zip(axes, ["Employment rate", "Unemployment rate"]):
        sns.lineplot(rates, x="Age band", y=column, hue="Population", marker="o", errorbar=None, ax=ax)
        ax.set_xlabel("Age band (lower bound)")
    return fig


def compare_household_size(countries: dict) -> plt.Figure:
    """Distribution of household size as a percentage of each population's households."""
    hh = stack(countries, "household_data")
    hh["Household members"] = hh["Corresponding Individuals ID"].apply(len)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(
        hh,
        x="Household members",
        hue="Population",
        discrete=True,
        stat="percent",
        common_norm=False,
        multiple="dodge",
        shrink=0.8,
        ax=ax,
    )
    ax.set_ylabel("Share of households (%)")
    return fig


def _plot_household_distributions(hh: pd.DataFrame, unit: str) -> plt.Figure:
    """Overlaid log-scale densities of stacked household Income, Wealth and Net Wealth (positives only)."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, column in zip(axes, ["Income", "Wealth", "Net Wealth"]):
        sns.histplot(
            hh[hh[column] > 0],
            x=column,
            hue="Population",
            bins=50,
            log_scale=True,
            stat="density",
            common_norm=False,
            element="step",
            ax=ax,
        )
        ax.set(title=column, xlabel=f"{column} ({unit}, log scale)")
    return fig


def compare_relative_distributions(countries: dict) -> plt.Figure:
    """Household Income, Wealth and Net Wealth divided by each population's own median."""
    hh = stack(countries, "household_data")
    columns = ["Income", "Wealth", "Net Wealth"]
    hh[columns] = hh[columns] / hh.groupby("Population")[columns].transform("median")
    return _plot_household_distributions(hh, "ratio to median")


def compare_lorenz_curves(countries: dict) -> plt.Figure:
    """Lorenz curves and Gini coefficients of each population, one panel per variable."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for ax, column in zip(axes, ["Income", "Wealth", "Net Wealth"]):
        for label, country in countries.items():
            values = country.population.household_data[column]
            ax.plot(*lorenz(values), label=f"{label} (Gini {gini(values):.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(title=column, xlabel="Cumulative share of households", ylabel="Cumulative share of total")
        ax.legend()
    return fig


def _plot_grouped_shares(shares: pd.DataFrame, ylabel: str) -> plt.Figure:
    """Grouped bar chart of ``shares`` (rows = populations, columns = categories)."""
    fig, ax = plt.subplots(figsize=(11, 5))
    shares.T.plot.bar(ax=ax, rot=20)
    ax.set(ylabel=ylabel)
    return fig


def compare_income_sources(countries: dict) -> plt.Figure:
    """Share of aggregate household income coming from each source."""
    totals = stack(countries, "household_data").groupby("Population", sort=False)[INCOME_SOURCES].sum()
    return _plot_grouped_shares(totals.div(totals.sum(axis=1), axis=0), "Share of aggregate household income")


def compare_balance_sheet(countries: dict) -> plt.Figure:
    """Composition of aggregate household assets, and aggregate debt, as shares of aggregate assets."""
    totals = stack(countries, "household_data").groupby("Population", sort=False)[[*ASSETS, "Debt"]].sum()
    return _plot_grouped_shares(totals.div(totals[ASSETS].sum(axis=1), axis=0), "Share of aggregate household assets")


def compare_tenure(countries: dict) -> plt.Figure:
    """Share of households in each housing tenure status."""
    hh = stack(countries, "household_data")
    shares = pd.crosstab(hh["Population"], hh["Tenure Status of the Main Residence"].map(TENURE), normalize="index")
    shares = shares.reindex(index=list(countries), columns=[c for c in TENURE.values() if c in shares])
    return _plot_grouped_shares(shares, "Share of households")


def compare_debt_composition(countries: dict) -> plt.Figure:
    """Share of aggregate household debt of each type."""
    totals = stack(countries, "household_data").groupby("Population", sort=False)[DEBTS].sum()
    return _plot_grouped_shares(totals.div(totals.sum(axis=1), axis=0), "Share of aggregate household debt")


def per_population(countries: dict, summarise: Callable, rescale: bool = False) -> dict[str, pd.DataFrame]:
    """Apply ``summarise`` (e.g. ``landlords_by_decile``) to each population's household data."""
    hh = stack(countries, "household_data", rescale=rescale)
    return {label: summarise(group) for label, group in hh.groupby("Population", sort=False)}


def compare_housing_costs(countries: dict) -> plt.Figure:
    """Owners' price-to-income and renters' rent-to-income ratios by tenure, side by side per population."""
    return _plot_housing_ratios(stack(countries, "household_data"), hue="Population")


def compare_landlords_by_decile(countries: dict) -> plt.Figure:
    """Ownership of properties besides the main residence per net-wealth decile, one line per population."""
    return plot_decile_lines(per_population(countries, landlords_by_decile), "Net wealth decile")


COMPARISON_PLOTS: dict[str, Callable] = {
    "Age distribution": compare_age,
    "Labour market by age": compare_labour_market_by_age,
    "Household size": compare_household_size,
    "Income and wealth relative to median": compare_relative_distributions,
    "Lorenz curves": compare_lorenz_curves,
    "Income sources": compare_income_sources,
    "Balance sheet composition": compare_balance_sheet,
    "Debt composition": compare_debt_composition,
    "Housing tenure": compare_tenure,
    "Housing costs by tenure": compare_housing_costs,
    "Other property ownership by net wealth decile": compare_landlords_by_decile,
    "Industry structure": compare_industry_structure,
    "Industry wages and finance": compare_industry_costs,
}
FIRM_DEMOGRAPHY_COMPARISON_PLOTS: dict[str, Callable] = {"Firm size distribution": compare_firm_sizes}


# ---------------------------------------------------------------------------
# Common-currency comparison figures (every population models the same country)
# ---------------------------------------------------------------------------
def compare_income_wealth_levels(countries: dict) -> plt.Figure:
    """Household Income, Wealth and Net Wealth in LCU, rescaled to a common household count."""
    return _plot_household_distributions(stack(countries, "household_data", rescale=True), "LCU, rescaled")


def compare_employee_income_levels(countries: dict) -> plt.Figure:
    """Employee income of employed individuals in LCU (rescaled): overall distribution and by gender."""
    ind = stack(countries, "individual_data", rescale=True).query("`Activity Status` == 1 and `Employee Income` > 0")
    ind = ind.assign(Gender=ind["Gender"].map(GENDER))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(
        ind,
        x="Employee Income",
        hue="Population",
        bins=50,
        log_scale=True,
        stat="density",
        common_norm=False,
        element="step",
        ax=axes[0],
    )
    sns.boxplot(
        ind,
        x="Gender",
        y="Employee Income",
        hue="Population",
        order=list(GENDER.values()),
        log_scale=True,
        fliersize=1,
        ax=axes[1],
    )
    axes[0].set_xlabel("Employee income (LCU, rescaled, log scale)")
    axes[1].set_ylabel("Employee income (LCU, rescaled, log scale)")
    return fig


def compare_decile_means(countries: dict) -> plt.Figure:
    """Mean household Income, Consumption, Net Wealth and Debt within each income decile (LCU, rescaled)."""
    hh = stack(countries, "household_data", rescale=True)
    hh["Income decile"] = hh.groupby("Population")["Income"].transform(lambda s: deciles(s).astype(int))
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    for ax, column in zip(axes, ["Income", "Consumption", "Net Wealth", "Debt"]):
        sns.lineplot(hh, x="Income decile", y=column, hue="Population", errorbar=None, marker="o", ax=ax)
        ax.set(title=column, ylabel=f"Mean {column.lower()} (LCU, rescaled, log scale)", yscale="log")
    return fig


def compare_income_sources_by_decile(countries: dict) -> plt.Figure:
    """Mean household income by source per income decile, one panel per population on a shared LCU axis."""
    tables = per_population(countries, income_sources_by_decile, rescale=True)
    return plot_decile_bars(tables, "Income decile", "Mean income (LCU, rescaled)")


def compare_balance_sheet_by_decile(countries: dict) -> plt.Figure:
    """Mean household assets and debt per net-wealth decile, one panel per population on a shared LCU axis."""
    tables = per_population(countries, balance_sheet_by_decile, rescale=True)
    return plot_decile_bars(tables, "Net wealth decile", "Mean value (LCU, rescaled)")


def compare_debt_by_decile(countries: dict) -> plt.Figure:
    """Mean outstanding debt by type per income decile, one panel per population on a shared LCU axis."""
    return plot_decile_bars(
        per_population(countries, debt_by_decile, rescale=True), "Income decile", "Mean debt (LCU, rescaled)"
    )


COMMON_CURRENCY_PLOTS: dict[str, Callable] = {
    "Income and wealth levels": compare_income_wealth_levels,
    "Employee income levels": compare_employee_income_levels,
    "Means by income decile": compare_decile_means,
    "Income sources by income decile": compare_income_sources_by_decile,
    "Balance sheet by net wealth decile": compare_balance_sheet_by_decile,
    "Debt by income decile": compare_debt_by_decile,
}


ALL_COMPARISON_PLOTS = COMPARISON_PLOTS | FIRM_DEMOGRAPHY_COMPARISON_PLOTS | COMMON_CURRENCY_PLOTS


def comparison_plots(countries: dict) -> dict[str, Callable]:
    """The scale-free ``COMPARISON_PLOTS``, plus ``FIRM_DEMOGRAPHY_COMPARISON_PLOTS`` when every population has
    several firms per industry and ``COMMON_CURRENCY_PLOTS`` when every population models one country."""
    demography = all(has_firm_demography(country.firms) for country in countries.values())
    return (
        COMPARISON_PLOTS
        | (FIRM_DEMOGRAPHY_COMPARISON_PLOTS if demography else {})
        | (COMMON_CURRENCY_PLOTS if common_currency(countries) else {})
    )


def summary_table(countries: dict) -> pd.DataFrame:
    """Headline demographic, labour-market, distributional and firm statistics, one column per population.

    With a common currency, national aggregates (comparable as-is) and rescaled medians are added.
    """
    medians = stack(countries, "household_data", rescale=True).groupby("Population")[["Income", "Net Wealth"]].median()
    rows = {}
    for label, country in countries.items():
        ind, hh, fd = country.population.individual_data, country.population.household_data, country.firms.firm_data
        status, age = ind["Activity Status"], ind["Age"]
        rows[label] = {
            "Individuals": len(ind),
            "Households": len(hh),
            "Mean household size": household_size(hh).mean(),
            "Share aged under 18": (age < 18).mean(),
            "Share aged 65+": (age >= 65).mean(),
            "Employment rate (aged 15-64)": status[age.between(15, 64)].eq(1).mean(),
            "Unemployment rate": status.eq(2).sum() / status.lt(3).sum(),
            "Gini: income": gini(hh["Income"]),
            "Gini: wealth": gini(hh["Wealth"]),
            "Gini: net wealth": gini(hh["Net Wealth"]),
            "Top 10% share of net wealth": hh["Net Wealth"].nlargest(len(hh) // 10).sum() / hh["Net Wealth"].sum(),
            "Home-ownership rate": hh["Tenure Status of the Main Residence"].isin([1, 2]).mean(),
            "Median consumption / income": (hh["Consumption"] / hh["Income"]).median(),
            "Aggregate debt / income": hh["Debt"].sum() / hh["Income"].sum(),
            "Firms": len(fd),
            "Mean employees per firm": fd["Number of Employees"].mean(),
            "Gini: employment across firms": gini(fd["Number of Employees"]),
            "Firm labour share (wages / output)": fd["Total Wages"].sum() / fd["Production"].sum(),
            "Firm debt / equity": fd["Debt"].sum() / fd["Equity"].sum(),
        }
        if common_currency(countries):
            rows[label] |= {
                "Aggregate household income (bn LCU)": hh["Income"].sum() / 1e9,
                "Aggregate employee income (bn LCU)": hh["Employee Income"].sum() / 1e9,
                "Aggregate consumption (bn LCU)": hh["Consumption"].sum() / 1e9,
                "Aggregate net wealth (bn LCU)": hh["Net Wealth"].sum() / 1e9,
                "Aggregate debt (bn LCU)": hh["Debt"].sum() / 1e9,
                "Median household income (LCU, rescaled)": medians.loc[label, "Income"],
                "Median household net wealth (LCU, rescaled)": medians.loc[label, "Net Wealth"],
            }
    return pd.DataFrame(rows)


def format_table(table: pd.DataFrame) -> str:
    """Render ``summary_table`` with 3 decimals for small values and thousands separators for large ones."""
    return table.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 1e3 else f"{v:,.0f}")


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def save_figure(fig: plt.Figure, title: str, output_path: Path) -> Path:
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_plot(plot: Callable, subject, label: str, title: str, output_dir: Path, category: str) -> Path:
    """Render ``plot(subject)`` and save it under ``output_dir/<pickle>/<category>/``."""
    return save_figure(
        plot(subject),
        f"{label}: {title}",
        output_dir / pickle_stem(label) / category / f"{slug(title)}.png",
    )


def save_country_plots(country, label: str, output_dir: Path) -> list[Path]:
    """Render every applicable population and firm figure for one synthetic country."""
    return [
        save_plot(plot, country.population, label, title, output_dir, "households")
        for title, plot in POPULATION_PLOTS.items()
    ] + [
        save_plot(plot, country.firms, label, title, output_dir, "firms")
        for title, plot in firm_plots(country.firms).items()
    ]


def comparison_dir(countries: dict, output_dir: Path) -> Path:
    return output_dir / comparison_name(countries) / "comparisons"


def save_comparison_plot(countries: dict, title: str, output_dir: Path) -> Path:
    """Render ``comparison_plots(countries)[title]`` and save it under ``comparison_dir``."""
    fig = comparison_plots(countries)[title](countries)
    return save_figure(
        fig, f"{' vs '.join(countries)}: {title}", comparison_dir(countries, output_dir) / f"{slug(title)}.png"
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not DATA_PATH.exists(), reason=f"No processed data.pkl found at {DATA_PATH}")
class TestProcessedDataSummary:
    @pytest.fixture(scope="class")
    def data_wrapper(self) -> DataWrapper:
        return DataWrapper.init_from_pickle(DATA_PATH)

    def test_agent_counts(self, data_wrapper):
        """Report, and sanity-check, the number of agents of each class per country."""
        for country_name, country in data_wrapper.synthetic_countries.items():
            for agent_name, accessor in AGENT_TABLES.items():
                n_agents = len(accessor(country))
                print(f"{country_name} - {agent_name}: {n_agents} agents")
                assert n_agents > 0, f"{country_name} has no {agent_name} agents"

    def test_key_variable_summary(self, data_wrapper):
        """Report mean, range, NA count and zero count for every numeric column."""
        for country_name, country in data_wrapper.synthetic_countries.items():
            for agent_name, accessor in AGENT_TABLES.items():
                df = accessor(country)
                summary = summarise_columns(df)
                print(f"\n{country_name} - {agent_name} ({len(df)} agents)")
                print(summary.to_string())

                fully_na = summary.index[summary["n_na"] == len(df)]
                assert fully_na.empty, f"{country_name} {agent_name} has fully-NaN columns: {list(fully_na)}"

    def test_employed_with_zero_income(self, data_wrapper):
        """Report how many individuals are employed (Activity Status == 1) but have zero Employee Income."""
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

    def test_firm_employment_links(self, data_wrapper):
        """Check every employed individual is linked to exactly one firm, in their own industry, and vice versa."""
        for country_name, country in data_wrapper.synthetic_countries.items():
            firms, ind = country.firms.firm_data, country.population.individual_data
            employees = firms["Employees ID"].explode().dropna().astype(int)
            employed = ind.index[ind["Activity Status"] == 1]
            print(f"{country_name}: {len(firms)} firms, {len(employees)} firm employees, {len(employed)} employed")
            assert employees.is_unique and set(employees) == set(employed)
            assert (firms["Number of Employees"] == firms["Employees ID"].apply(len)).all()
            assert (ind.loc[employees, "Corresponding Firm ID"].to_numpy() == employees.index).all()
            assert (
                ind.loc[employees, "Employment Industry"].to_numpy() == firms.loc[employees.index, "Industry"]
            ).all()

    @pytest.mark.parametrize("title", POPULATION_PLOTS)
    def test_population_plots(self, data_wrapper, title):
        """Render each synthetic-population figure, saved as PNGs under ``PLOT_DIR``."""
        for name, country in data_wrapper.synthetic_countries.items():
            output_path = save_plot(
                POPULATION_PLOTS[title],
                country.population,
                country_label(name, country, DATA_PATH),
                title,
                PLOT_DIR,
                "households",
            )
            print(f"Saved {output_path}")
            assert output_path.exists()

    @pytest.mark.parametrize("title", FIRM_PLOTS | FIRM_DEMOGRAPHY_PLOTS)
    def test_firm_plots(self, data_wrapper, title):
        """Render each applicable firm figure, saved as PNGs under ``PLOT_DIR``."""
        for name, country in data_wrapper.synthetic_countries.items():
            if title not in firm_plots(country.firms):
                pytest.skip("Requires several firms per industry (single_firm_per_industry=False)")
            output_path = save_plot(
                firm_plots(country.firms)[title],
                country.firms,
                country_label(name, country, DATA_PATH),
                title,
                PLOT_DIR,
                "firms",
            )
            print(f"Saved {output_path}")
            assert output_path.exists()


class TestPopulationComparison:
    """Runs once per entry in ``COMPARISONS``; common-currency figures are skipped for cross-country pairs."""

    @pytest.fixture(scope="class", params=COMPARISONS.values(), ids=COMPARISONS.keys())
    def countries(self, request) -> dict:
        if not all(path.exists() for path in request.param):
            pytest.skip(f"Comparison pickles missing: {request.param}")
        return load_countries(request.param)

    def test_summary_table(self, countries):
        """Report headline statistics side by side and check every population has a full column."""
        table = summary_table(countries)
        print(f"\n{format_table(table)}")
        assert list(table.columns) == list(countries)
        assert table.notna().all().all(), f"Missing statistics:\n{table[table.isna().any(axis=1)]}"

    @pytest.mark.parametrize("title", ALL_COMPARISON_PLOTS)
    def test_comparison_plots(self, countries, title):
        """Render each applicable comparison figure, saved as PNGs under ``PLOT_DIR``."""
        if title not in comparison_plots(countries):
            pytest.skip("Requires a common currency, or several firms per industry, in every population")
        output_path = save_comparison_plot(countries, title, PLOT_DIR)
        print(f"Saved {output_path}")
        assert output_path.exists()


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot and compare macro_data synthetic populations.")
    parser.add_argument(
        "pkl",
        nargs="*",
        type=Path,
        default=[DATA_PATH],
        help="One or more processed DataWrapper pickles; two or more populations also produce comparisons.",
    )
    parser.add_argument("--out", type=Path, default=PLOT_DIR, help="Directory in which to save figures.")
    parser.add_argument("--compare-only", action="store_true", help="Skip the single-population figures.")
    args = parser.parse_args()

    countries = load_countries(args.pkl)
    if not args.compare_only:
        for label, country in countries.items():
            for path in save_country_plots(country, label, args.out):
                print(f"Saved {path}")

    if len(countries) > 1:
        for title in comparison_plots(countries):
            print(f"Saved {save_comparison_plot(countries, title, args.out)}")
        table = summary_table(countries)
        table.to_csv(comparison_dir(countries, args.out) / "summary.csv")
        print(format_table(table))
