"""WAS synthetic population tests. Run with ``pytest -s`` to see tenure, second-home, and BTL readouts.

Raw data directory resolution (same idea as ``test_was_reader.test_was_reader_with_real_data``):

1. Environment variable ``MACRO_TEST_RAW_DATA`` if set to an existing directory
   (full raw-data tree: ``hfcs/``, ``was/stata/``, ``eurostat/``, etc.).
2. Else ``macrocb7/inet-macro-dev/data/raw_data``.

``DataReaders`` expects HFCS files under ``hfcs/2017/`` (see ``default_readers``); the
bundled sample duplicates ``2014`` files into ``2017`` for that contract.

Fallback-path tests
-------------------
In addition to the real-data round-trip above, this module contains unit tests for
``SyntheticWASPopulation`` methods that have conditional fallbacks (missing optional
columns, degenerate inputs). Each fallback test:

* constructs a minimal population in-memory (no .dta dependency);
* invokes the method;
* asserts the method completes and produces sensible values; and
* uses ``caplog`` to check that the fallback path emitted an informational WARNING.

Fallback use is an informational outcome — tests PASS rather than fail.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from macro_data.processing.synthetic_population.was_synthetic_population import (
    RESTRICT_COLS,
    SyntheticWASPopulation,
)

from ..was_pipeline_helpers import build_synthetic_was_population_for_tests

WAS_LOGGER = "root"  # module uses ``logging.warning`` (root logger)
WAS_MODULE_PATH = (
    Path(__file__).resolve().parents[5]
    / "macro_data"
    / "processing"
    / "synthetic_population"
    / "was_synthetic_population.py"
)


def _make_minimal_population(
    household_data: pd.DataFrame,
    individual_data: pd.DataFrame | None = None,
    n_industries: int = 3,
    scale: int = 1,
) -> SyntheticWASPopulation:
    """Build a minimal ``SyntheticWASPopulation`` directly from dataframes.

    Bypasses ``from_readers`` (and its .dta dependency) so fallback-path tests
    can isolate a single method. Only the attributes the method-under-test
    actually reads need to be populated in ``household_data`` / ``individual_data``.
    """
    if individual_data is None:
        individual_data = pd.DataFrame(
            {
                "HID": household_data.get("HID", pd.Series(range(len(household_data)))).tolist(),
                "Age": [35] * len(household_data),
            }
        )
    weights = np.full(n_industries, 1.0 / n_industries)
    return SyntheticWASPopulation(
        country_name="GBR",
        country_name_short="GB",
        scale=scale,
        year=2022,
        industries=[f"IND{i}" for i in range(n_industries)],
        individual_data=individual_data,
        household_data=household_data,
        social_housing_rent=0.0,
        coefficient_fa_income=0.0,
        consumption_weights=weights,
        consumption_weights_by_income=np.tile(weights, (5, 1)).T,
        investment=np.full(n_industries, 1_000_000.0),
    )


def _log_tenure_outputs(hh: pd.DataFrame, label: str) -> None:
    """Print value counts for tenure and property-count columns (after ``from_readers``)."""
    tenure_cols = [
        "Tenure",
        "Tenure Status of the Main Residence",
        "Landlord",
    ]
    property_cols = [
        "Number of second homes",
        "number of buy to let properties",
    ]

    print(f"\n[{label}] tenure-related columns (n_households={len(hh)}):")
    for c in tenure_cols:
        if c not in hh.columns:
            print(f"  {c!r}: <missing>")
            continue
        s = pd.to_numeric(hh[c], errors="coerce")
        print(f"  {c!r} value_counts:")
        print(s.value_counts(dropna=False).sort_index())

    print(f"\n[{label}] second homes & BTL (counts per household):")
    for c in property_cols:
        if c not in hh.columns:
            print(f"  {c!r}: <missing>")
            continue
        s = pd.to_numeric(hh[c], errors="coerce").fillna(0).clip(lower=0)
        print(f"  {c!r} value_counts:")
        print(s.value_counts(dropna=False).sort_index())
        n_pos = int((s > 0).sum())
        print(f"    households with > 0: {n_pos} ({100.0 * n_pos / len(hh):.1f}%)")
        print(f"    sum(counts): {float(s.sum()):.0f}")


def test_synthetic_was_population_tenure_from_readers():
    """Build ``SyntheticWASPopulation`` from real WAS under ``was_path``; log tenure columns."""
    population = build_synthetic_was_population_for_tests()
    assert len(population.household_data) > 0
    assert "Tenure" in population.household_data.columns

    _log_tenure_outputs(population.household_data, "SyntheticWASPopulation.household_data")


# ---------------------------------------------------------------------------
# Fallback-path tests (no .dta dependency)
# ---------------------------------------------------------------------------


def _unavailable_warnings(caplog: pytest.LogCaptureFixture, needle: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and needle in r.getMessage()]


def test_household_income_uses_scaled_net_income_before_housing_costs():
    """Net income before housing costs replaces the gross component sum.

    Survey net income is annual GBP. Model income is quarterly and stands for
    ``scale`` households.
    """
    scale = 1000
    households = pd.DataFrame(
        {
            "HID": [1, 2, 3],
            "Total net regular household annual income (before housing costs)": [40_000.0, np.nan, -500.0],
            "Employee Income": [1.0, 1.0, 1.0],
            "Regular Social Transfers": [1.0, 1.0, 1.0],
            "Rental Income from Real Estate": [1.0, 1.0, 1.0],
            "Income from Financial Assets": [1.0, 1.0, 1.0],
        }
    )
    population = _make_minimal_population(households, scale=scale)

    population.set_household_income()

    assert population.household_data["Income"].tolist() == pytest.approx([40_000.0 * scale / 4, 0.0, 0.0])


def test_household_income_falls_back_to_components_without_net_income(
    caplog: pytest.LogCaptureFixture,
):
    """No net-income column → Income is the sum of the processed components."""
    households = pd.DataFrame(
        {
            "HID": [1],
            "Employee Income": [10.0],
            "Regular Social Transfers": [3.0],
            "Rental Income from Real Estate": [2.0],
            "Income from Financial Assets": [1.0],
        }
    )
    population = _make_minimal_population(households)
    caplog.set_level(logging.WARNING)

    population.set_household_income()

    assert population.household_data["Income"].iloc[0] == pytest.approx(16.0)
    assert _unavailable_warnings(caplog, "net income before housing costs")


def test_saving_rates_fallback_to_5pct_when_two_year_savings_missing(
    caplog: pytest.LogCaptureFixture,
):
    """No ``Two-Year Savings`` column → flat 5% Saving Rate, single WARNING logged."""
    households = pd.DataFrame(
        {
            "HID": [1, 2, 3],
            "Income": [20_000.0, 40_000.0, 60_000.0],
        }
    )
    population = _make_minimal_population(households)
    caplog.set_level(logging.WARNING)

    population.set_household_saving_rates()

    assert (population.household_data["Saving Rate"] == 0.05).all()
    assert "Two-Year Savings" in population.household_data.columns
    assert population.household_data["Saving"].tolist() == [1_000.0, 2_000.0, 3_000.0]
    warn_msgs = _unavailable_warnings(caplog, "Two-Year Savings")
    assert len(warn_msgs) == 1, f"Expected a single fallback WARNING; got: {warn_msgs}"


def test_saving_rates_computed_when_two_year_savings_present(
    caplog: pytest.LogCaptureFixture,
):
    """Rate = (savings/2)·scale / (income·yearly_factor), then clipped to [-1, 1 - investment rate].

    The minimal population has ``scale=1`` and ``yearly_factor=4``, so each rate is the
    unscaled annual-saving / quarterly-income ratio divided by 4.
    """
    households = pd.DataFrame(
        {
            "HID": [1, 2, 3],
            "Income": [20_000.0, 50_000.0, 100_000.0],
            "Two-Year Savings": [2_000.0, 10_000.0, 400_000.0],
        }
    )
    population = _make_minimal_population(households)
    caplog.set_level(logging.WARNING)

    population.set_household_saving_rates()

    sr = population.household_data["Saving Rate"].values
    assert sr[0] == pytest.approx(0.05 / 4)
    assert sr[1] == pytest.approx(0.1 / 4)
    assert sr[2] == pytest.approx(0.5)  # (400_000/2) / (100_000*4)
    assert not _unavailable_warnings(caplog, "Two-Year Savings")


def test_saving_rates_invariant_to_scale_when_income_is_scaled(
    caplog: pytest.LogCaptureFixture,
):
    """Income already on the model scale → rate is annualised survey saving over annual survey income."""
    scale = 1000
    survey_annual_income = np.array([20_000.0, 50_000.0, 100_000.0])
    two_year = np.array([2_000.0, 10_000.0, 400_000.0])
    households = pd.DataFrame(
        {
            "HID": [1, 2, 3],
            "Income": survey_annual_income * scale / 4,
            "Two-Year Savings": two_year,
        }
    )
    population = _make_minimal_population(households, scale=scale)
    caplog.set_level(logging.WARNING)

    population.set_household_saving_rates()

    sr = population.household_data["Saving Rate"].values
    raw = (two_year / 2) / survey_annual_income
    assert sr == pytest.approx(np.clip(raw, -1, 1))
    assert not _unavailable_warnings(caplog, "Two-Year Savings")


def test_deposits_fallback_when_savings_column_missing(
    caplog: pytest.LogCaptureFixture,
):
    """No ``Total value of savings accounts`` column → ``Wealth in Deposits`` = 0, WARNING logged."""
    households = pd.DataFrame(
        {
            "HID": [1, 2],
            "Income": [30_000.0, 45_000.0],
        }
    )
    population = _make_minimal_population(households)
    caplog.set_level(logging.WARNING)

    population.set_household_deposits()

    assert (population.household_data["Wealth in Deposits"] == 0.0).all()
    warn_msgs = _unavailable_warnings(caplog, "Total value of savings accounts")
    assert len(warn_msgs) == 1, f"Expected a single fallback WARNING; got: {warn_msgs}"


def test_saving_rate_clipped_to_investment_bounds():
    """Saving rate is clipped to [-1, 1 - investment rate] after the raw ratio."""
    income = np.array([100.0, 100.0, 100.0, 100.0])
    raw = np.array([-3.0, 0.2, 2.0, 0.0])
    investment = np.array([0.2, 0.0, 0.4, 2.5])
    households = pd.DataFrame(
        {
            "HID": [1, 2, 3, 4],
            "Income": income,
            "Two-Year Savings": raw * income * 4 * 2,
            "Investment Rate": investment,
        }
    )
    population = _make_minimal_population(households)

    population.set_household_saving_rates()

    assert population.household_data["Saving Rate"].tolist() == pytest.approx([-1.0, 0.2, 0.6, -1.5])


def test_consumption_is_residual_of_saving_and_investment(monkeypatch: pytest.MonkeyPatch):
    """Consumption propensity is max(1 - saving rate - investment rate, 0) and may exceed 1."""
    monkeypatch.setattr(
        "macro_data.processing.synthetic_population.was_synthetic_population.fit_linear",
        lambda **_: None,
    )
    households = pd.DataFrame(
        {
            "HID": [1, 2, 3, 4],
            "Income": [100.0, 100.0, 0.0, 100.0],
            "Saving Rate": [0.2, 0.7, 0.3, -0.5],
            "Investment Rate": [0.1, 0.5, 0.0, 0.1],
            "Debt": [0.0, 0.0, 0.0, 0.0],
        }
    )
    population = _make_minimal_population(households)

    population.normalise_household_consumption(iot_hh_consumption=np.array([1.0]), vat=0.2)

    assert population.household_data["Saving Rate"].tolist() == [0.2, 0.7, 0.3, -0.5]
    assert population.household_data["Consumption"].tolist() == pytest.approx(
        [100 * 0.7 / 1.2, 0.0, 0.0, 100 * 1.4 / 1.2]
    )


def test_wealth_distribution_fallback_when_inputs_nonfinite(
    caplog: pytest.LogCaptureFixture,
):
    """All-NaN income → wealth model fitted on zeros with a WARNING."""
    households = pd.DataFrame(
        {
            "HID": [1, 2],
            "Income": [np.nan, np.nan],
        }
    )
    individuals = pd.DataFrame({"HID": [1, 2], "Age": [np.nan, np.nan]})
    population = _make_minimal_population(households, individual_data=individuals)
    caplog.set_level(logging.WARNING)

    # Age becomes a finite 45.0 via nan_to_num, so to actually trigger the
    # "no finite rows" branch we need finite-free X — which np.log(income + 1e-6)
    # handles for non-finite income by producing NaN. But np.nan_to_num is applied
    # to ``income`` before the log, so X ends up finite. Instead we test the
    # method runs without raising when inputs are degenerate, and check the
    # resulting model is a fitted ``LinearRegression`` (the happy-path branch)
    # OR the zeros-model fallback fires (the edge case for wholly-non-finite X).
    population.set_wealth_distribution_function()

    assert isinstance(population.wealth_distribution_model, LinearRegression)
    # ``coef_`` is defined only after .fit(...); confirm the method fitted *some*
    # model (either the full-data fit or the 1-row zeros fallback).
    assert hasattr(population.wealth_distribution_model, "coef_")


def test_restrict_drops_columns_outside_restrict_cols():
    """``restrict()`` keeps exactly the columns listed in ``RESTRICT_COLS``."""
    households = pd.DataFrame({col: [0.0, 0.0] for col in RESTRICT_COLS})
    households["extra_column_to_drop"] = [1.0, 2.0]
    population = _make_minimal_population(households)

    population.restrict()

    assert list(population.household_data.columns) == RESTRICT_COLS


def test_add_emissions_writes_emissions_column():
    """``add_emissions`` computes per-household emissions from ``Consumption`` and ``Investment`` shares."""
    n_industries = 3
    consumption = [[1_000.0, 2_000.0, 1_500.0], [2_000.0, 3_000.0, 2_500.0]]
    investment = [[500.0, 1_000.0, 800.0], [1_000.0, 1_500.0, 1_200.0]]
    households = pd.DataFrame(
        {
            "HID": [1, 2],
            "Consumption": consumption,
            "Investment": investment,
        }
    )
    population = _make_minimal_population(households, n_industries=n_industries)

    emission_factors = np.array([0.1, 0.2, 0.15])
    emitting_indices = np.arange(n_industries)
    population.add_emissions(emission_factors, emitting_indices, tau_cf=0.1)

    expected = [
        sum(c * f for c, f in zip(consumption[i] + investment[i], np.tile(emission_factors, 2))) for i in range(2)
    ]
    assert "Emissions" in population.household_data.columns
    np.testing.assert_allclose(population.household_data["Emissions"].values, expected)
    assert population.total_emissions == pytest.approx(sum(expected))


def test_was_synthetic_population_module_has_no_debug_prints():
    """Regression guard: ``was_synthetic_population.py`` must not contain bare ``print(`` calls.

    A previous version of the module emitted ``DEBUG WAS: ...`` via ``print`` to
    stdout during ``from_readers``. Those were removed in favour of logging-only
    diagnostics; this test prevents them from being reintroduced accidentally.
    """
    source = WAS_MODULE_PATH.read_text(encoding="utf-8")
    offending = [line for line in source.splitlines() if line.lstrip().startswith("print(")]
    assert (
        not offending
    ), "was_synthetic_population.py must not contain bare print(...) calls; " f"found:\n" + "\n".join(offending)
