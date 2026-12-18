import numpy as np
import pandas as pd
import pytest

from macromodel.agents.firms import firm_ts
from macromodel.agents.firms.firm_ts import FirmTimeSeries, create_firms_timeseries

N_FIRMS = 200
N_INDUSTRIES = 2
CONSTRUCTORS = [FirmTimeSeries.from_data, create_firms_timeseries]


@pytest.fixture(autouse=True)
def _restore_global_numpy_state():
    # The switch-on test seeds numpy's global stream; restore it so later tests are unaffected.
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _firm_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    employees = np.maximum(1.0, np.floor(rng.pareto(1.5, N_FIRMS) * 5.0))
    production = employees * rng.lognormal(3.0, 0.5, N_FIRMS)
    columns = [
        "Price",
        "Inventory",
        "Total Wages Paid",
        "Taxes paid on Production",
        "Demand",
        "Unit Costs",
        "Debt",
        "Deposits",
        "Debt Installments",
        "Interest paid on deposits",
        "Interest paid on loans",
        "Interest paid",
        "Labour Inputs",
        "Labour Productivity",
        "Price in USD",
        "Profits",
        "Equity",
        "Corporate Taxes Paid",
    ]
    data = pd.DataFrame({column: np.ones(N_FIRMS) for column in columns})
    data["Production"] = production
    data["Number of Employees"] = employees
    data["Industry"] = np.arange(N_FIRMS) % N_INDUSTRIES
    return data


def _build(constructor, data: pd.DataFrame, calculate_hill_exponent: bool):
    inputs = np.ones((N_FIRMS, N_INDUSTRIES))
    return constructor(
        data=data,
        intermediate_inputs_stock=inputs,
        used_intermediate_inputs=inputs,
        capital_inputs_stock=inputs,
        used_capital_inputs=inputs,
        initial_good_prices=np.ones(N_INDUSTRIES),
        n_industries=N_INDUSTRIES,
        calculate_hill_exponent=calculate_hill_exponent,
    )


@pytest.mark.parametrize("constructor", CONSTRUCTORS)
def test_employee_hill_estimate_is_tail_exponent_of_headcounts(constructor, monkeypatch):
    data = _firm_data()
    headcounts = data["Number of Employees"].values.astype(int)
    calls = []
    real_calculate_tail_exponent = firm_ts.calculate_tail_exponent

    def recording_calculate_tail_exponent(values, *args, **kwargs):
        values_before_call = np.array(values, copy=True)
        result = real_calculate_tail_exponent(values, *args, **kwargs)
        calls.append((values_before_call, result))
        return result

    monkeypatch.setattr(firm_ts, "calculate_tail_exponent", recording_calculate_tail_exponent)
    np.random.seed(0)
    ts = _build(constructor, data, calculate_hill_exponent=True)

    # Like the production and output-by-employee series, the initial entry is a one-element list.
    initial = ts.initial("total_hill_tail_estimate_number_of_employees")
    assert len(initial) == 1
    value = initial[0]
    assert np.ndim(value) == 0
    assert np.isfinite(value)
    headcount_results = [result for values, result in calls if np.array_equal(values, headcounts)]
    assert len(headcount_results) == 1
    assert value == headcount_results[0]


@pytest.mark.parametrize("constructor", CONSTRUCTORS)
def test_employee_hill_estimate_is_zero_when_switched_off(constructor):
    ts = _build(constructor, _firm_data(), calculate_hill_exponent=False)

    assert ts.initial("total_hill_tail_estimate_number_of_employees") == [0.0]
