from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ScenarioKey = Literal["baseline", "energy"]


@dataclass(frozen=True)
class Scenario:
    key: ScenarioKey
    label: str
    folder: Path


MACRO_VARS = {
    "GDP": "GDP",
    "Employment": "Employment Rate",
    "CPI": "CPI",
}

INDUSTRY_VARS = [
    "total_intermediate_inputs_bought_costs",
    "used_intermediate_inputs",
    "demand",
    "production",
    "nominal_amount_sold_in_lcu",
    "price",
]

SIM_START_QUARTER = "2014Q1"


def _time_index_to_quarter_axis(time_index: pd.Index, *, start_quarter: str = SIM_START_QUARTER) -> pd.DatetimeIndex:
    """
    Convert an integer time-step index (0,1,2,...) to quarterly timestamps aligned to the
    simulation start quarter.

    If the index already looks like datetime/period, we keep it.
    """
    if isinstance(time_index, (pd.DatetimeIndex, pd.PeriodIndex)):
        return time_index.to_timestamp() if isinstance(time_index, pd.PeriodIndex) else time_index

    # common case for these outputs: 0..T integers (sometimes read as strings)
    try:
        t = pd.Index(pd.to_numeric(time_index, errors="raise").astype(int))
    except Exception:
        # fallback: leave as-is (Plotly can still plot categorical x)
        return pd.DatetimeIndex([])

    start = pd.Period(start_quarter, freq="Q")
    periods = (t.max() + 1) if len(t) else 0
    axis = pd.period_range(start=start, periods=periods, freq="Q").to_timestamp(how="start")
    return pd.DatetimeIndex(axis[t.to_numpy()])


def _read_shallow_output_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index.name = "time"
    return df


def _read_industry_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Time" in df.columns:
        df = df.set_index("Time")
    df.index.name = "time"
    return df


@st.cache_data(show_spinner=False)
def load_macro_runs(folder: str) -> pd.DataFrame:
    """Returns MultiIndex DF indexed by (run, time)."""
    p = Path(folder).resolve()
    files = sorted(p.glob("*_shallow_output_*.csv"))
    if not files:
        raise FileNotFoundError(f"No shallow output CSVs found in {p}")

    runs: list[pd.DataFrame] = []
    for f in files:
        runs.append(_read_shallow_output_csv(f))

    return pd.concat(runs, keys=range(len(runs)), names=["run", "time"])


@st.cache_data(show_spinner=False)
def load_industry_runs(folder: str, output_id: str, var: str) -> pd.DataFrame:
    """Returns MultiIndex DF indexed by (run, time), columns=industry codes."""
    p = Path(folder).resolve()
    files = sorted(p.glob(f"*_{var}_{output_id}_*.csv"))
    if not files:
        raise FileNotFoundError(f"No industry CSVs for var={var}, output_id={output_id} in {p}")

    runs: list[pd.DataFrame] = []
    for f in files:
        runs.append(_read_industry_csv(f))

    return pd.concat(runs, keys=range(len(runs)), names=["run", "time"])


def compute_median_ci(
    runs: pd.DataFrame,
    column: str,
    ci: float,
) -> pd.DataFrame:
    """
    runs: MultiIndex (run, time)
    column: column in runs
    ci: e.g. 0.9 for a 90% interval (q_low=0.05, q_high=0.95)
    """
    if ci <= 0 or ci >= 1:
        raise ValueError("ci must be between 0 and 1 (exclusive)")
    q_low = (1.0 - ci) / 2.0
    q_high = 1.0 - q_low

    g = runs[column].groupby(level="time")
    out = pd.DataFrame(
        {
            "median": g.median(),
            "low": g.quantile(q_low),
            "high": g.quantile(q_high),
        }
    )
    out.index.name = "time"
    return out


def compute_median_ci_industry(
    runs: pd.DataFrame,
    industry: str,
    ci: float,
) -> pd.DataFrame:
    if industry not in runs.columns:
        raise KeyError(f"Industry {industry} not found in columns")
    return compute_median_ci(runs, industry, ci)


def _banded_line(
    stats: pd.DataFrame,
    *,
    name: str,
    color: str,
    opacity: float = 0.18,
) -> list[go.Scatter]:
    xq = _time_index_to_quarter_axis(stats.index)
    x = xq.to_numpy() if len(xq) else stats.index.to_numpy()
    return [
        go.Scatter(x=x, y=stats["high"], mode="lines", line=dict(color=color, width=0), showlegend=False, hoverinfo="skip"),
        go.Scatter(
            x=x,
            y=stats["low"],
            mode="lines",
            line=dict(color=color, width=0),
            fill="tonexty",
            fillcolor=f"rgba{_hex_to_rgba(color, opacity)}",
            name=f"{name} CI",
            showlegend=False,
            hoverinfo="skip",
        ),
        go.Scatter(x=x, y=stats["median"], mode="lines", line=dict(color=color, width=3), name=name),
    ]


def _hex_to_rgba(hex_color: str, a: float) -> tuple[int, int, int, float]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0, 0, 0, a)
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return (r, g, b, a)


def make_two_scenario_figure(
    baseline_stats: pd.DataFrame,
    energy_stats: pd.DataFrame,
    *,
    title: str,
    y_title: str,
) -> go.Figure:
    fig = go.Figure()
    for tr in _banded_line(baseline_stats, name="Baseline", color="#1f77b4"):
        fig.add_trace(tr)
    for tr in _banded_line(energy_stats, name="Energy transition", color="#ff7f0e"):
        fig.add_trace(tr)

    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title=y_title,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(tickformat="%Y-Q%q"),
        margin=dict(l=20, r=20, t=50, b=20),
        height=420,
    )
    return fig


def _get_industry_list(sample_runs: pd.DataFrame) -> list[str]:
    cols = [c for c in sample_runs.columns if c not in ("time",)]
    return sorted(cols)


def main() -> None:
    st.set_page_config(page_title="MC Output Comparison", layout="wide", initial_sidebar_state="expanded")
    st.title("Monte Carlo output comparison (baseline vs energy)")

    with st.sidebar:
        st.header("Folders")
        baseline_folder = st.text_input("Baseline folder", value=str(Path("dev/output/baseline_test")))
        energy_folder = st.text_input("Energy folder", value=str(Path("dev/output/firm_energy_transition_test")))

        st.header("Confidence interval")
        ci = st.slider("CI width", min_value=0.5, max_value=0.99, value=0.9, step=0.01)

        st.header("Industry drilldown")
        industry_var = st.selectbox("Industry variable", INDUSTRY_VARS, index=3)

    # ---- Macro plots ----
    st.subheader("Macro series")
    try:
        baseline_macro = load_macro_runs(baseline_folder)
        energy_macro = load_macro_runs(energy_folder)
    except Exception as e:
        st.error(str(e))
        st.stop()

    cols = st.columns(3)
    for i, (label, colname) in enumerate(MACRO_VARS.items()):
        with cols[i]:
            if colname not in baseline_macro.columns or colname not in energy_macro.columns:
                st.warning(f"Missing column for {label}: expected `{colname}` in shallow output.")
                continue
            b_stats = compute_median_ci(baseline_macro, colname, ci)
            e_stats = compute_median_ci(energy_macro, colname, ci)
            fig = make_two_scenario_figure(b_stats, e_stats, title=label, y_title=colname)
            st.plotly_chart(fig, use_container_width=True)

    # ---- Industry plots ----
    st.subheader("Industry series comparison")
    try:
        baseline_ind = load_industry_runs(baseline_folder, "baseline", industry_var)
        energy_ind = load_industry_runs(energy_folder, "energy", industry_var)
    except Exception as e:
        st.error(str(e))
        st.stop()

    common_industries = sorted(set(baseline_ind.columns).intersection(set(energy_ind.columns)))
    if not common_industries:
        st.error("No overlapping industry codes between baseline and energy outputs for this variable.")
        st.stop()

    industry = st.selectbox("Industry", common_industries, index=0)

    b_stats = compute_median_ci_industry(baseline_ind, industry, ci)
    e_stats = compute_median_ci_industry(energy_ind, industry, ci)
    fig = make_two_scenario_figure(
        b_stats,
        e_stats,
        title=f"{industry_var} — {industry}",
        y_title=f"{industry_var} (industry {industry})",
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Data notes"):
        st.markdown(
            """
            - Macro series come from `*_shallow_output_*.csv` in each folder.
            - Industry series come from `*_{var}_{output_id}_*.csv` where `output_id` is:
              - baseline folder: `baseline`
              - energy folder: `energy`
            - CI bands are computed across Monte Carlo runs using quantiles around the median.
            """
        )


if __name__ == "__main__":
    main()

