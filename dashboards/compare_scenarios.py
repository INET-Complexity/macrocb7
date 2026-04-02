from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Set page config
st.set_page_config(page_title="Scenario Comparison Dashboard", layout="wide", initial_sidebar_state="expanded")

# Color scheme for scenarios
SCENARIO_COLORS = {
    "baseline": "#1f77b4",  # Blue
    "shocked": "#ff7f0e",  # Orange
    "subsidised": "#2ca02c",  # Green
}

SCENARIO_LABELS = {"baseline": "Baseline", "shocked": "Shocked", "subsidised": "Subsidised"}

# Variable name mapping for display
VARIABLE_DISPLAY_NAMES = {
    "target_long_term_credit": "Target long-term credit",
    "target_capital_inputs": "Target capital inputs",
    "deposits": "Deposits",
    "nominal_amount_spent_in_lcu": "Total expenditure",
    "real_amount_bought_as_capital_goods": "Capital expenditure",
    "demand": "Demand",
    "production": "Production",
    "nominal_amount_sold_in_lcu": "Total sales",
}


@st.cache_data
def _discover_industry_codes_from_outputs(base_dir: str | Path, scenario_id: str | None, variable: str) -> list[str]:
    """Infer available industry codes from the first matching industry timeseries CSV.

    Supports both legacy naming:
      GBR_{variable}_{scenario_id}_{timestamp}.csv
    and CCC Monte Carlo naming:
      {ExperimentName}_exp{seed:03d}_{variable}.csv
    """
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return []

    csvs: list[Path] = []
    if scenario_id:
        csvs.extend(sorted(output_dir.glob(f"GBR_{variable}_{scenario_id}_*.csv")))
    # CCC MC output (no country code, no scenario_id in filename)
    if not csvs:
        csvs.extend(sorted(output_dir.glob(f"*_exp*_{variable}.csv")))
    if not csvs:
        return []

    try:
        df = pd.read_csv(csvs[0], index_col=0)
    except Exception:
        return []

    cols = [str(c) for c in df.columns]
    # Keep stable ordering: alphabetical, but push common "headline" industries first if present.
    return sorted(set(cols))


@st.cache_data
def _discover_sales_pairs_from_outputs(base_dir: str | Path, scenario_id: str | None) -> list[tuple[str, str]]:
    """
    Infer available (seller, buyer) industry pairs from filenames:
      GBR_{seller}_to_{buyer}_sales_{scenario_id}_{timestamp}.csv
    and CCC Monte Carlo naming:
      {ExperimentName}_exp{seed:03d}_{seller}_to_{buyer}_sales.csv
    """
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return []

    pairs: set[tuple[str, str]] = set()
    if scenario_id:
        suffix = f"_sales_{scenario_id}_"
        for file in output_dir.glob("GBR_*_sales_*.csv"):
            stem = file.stem  # without .csv
            if suffix not in stem:
                continue
            # Example stem: GBR_c28_to_a01_sales_baseline_1774439464074
            body = stem[4:] if stem.startswith("GBR_") else stem
            sales_split = body.split(f"_sales_{scenario_id}_", 1)[0]
            if "_to_" not in sales_split:
                continue
            seller, buyer = sales_split.split("_to_", 1)
            if seller and buyer:
                pairs.add((seller.upper(), buyer.upper()))

    # CCC MC output
    # Example: CB7_exp012_C27_to_D_sales.csv
    for file in output_dir.glob("*_exp*_to_*_sales.csv"):
        stem = file.stem
        # take suffix after expXXX_
        if "_exp" not in stem:
            continue
        try:
            after = stem.split("_exp", 1)[1]
            # exp012_C27_to_D_sales
            if "_" not in after:
                continue
            after = after.split("_", 1)[1]
            if not after.endswith("_sales"):
                continue
            pair_part = after[: -len("_sales")]
            if "_to_" not in pair_part:
                continue
            seller, buyer = pair_part.split("_to_", 1)
            if seller and buyer:
                pairs.add((seller.upper(), buyer.upper()))
        except Exception:
            continue

    return sorted(pairs)


def _pick_reference_scenario_for_discovery(
    base_dir: str | Path,
    scenario_ids: list[str],
    *,
    variable: str | None = None,
    for_sales_pairs: bool = False,
) -> str | None:
    """
    Pick the first scenario_id that actually has discoverable outputs in base_dir.

    This prevents the UI from appearing "empty" when the user lists multiple scenario IDs
    but only a subset of them have output files on disk.
    """
    if not scenario_ids:
        return None

    for scenario_id in scenario_ids:
        if for_sales_pairs:
            if _discover_sales_pairs_from_outputs(base_dir, scenario_id):
                return scenario_id
        else:
            if variable is None:
                continue
            if _discover_industry_codes_from_outputs(base_dir, scenario_id, variable):
                return scenario_id

    return scenario_ids[0]


@st.cache_data
def load_shallow_output(base_dir: str | Path, scenario_id: str | None):
    """Load shallow output CSV files for a scenario from a single output folder.

    Supports:
    - legacy inet-macro naming:
        GBR_shallow_output_{scenario_id}_{timestamp}.csv
        GBR_shallow_output_{scenario_id}.csv
        GBR_shallow_output_{timestamp}.csv (when each scenario is in its own folder)
    - CCC Monte Carlo naming:
        {ExperimentName}_exp{seed:03d}_shallow_output.csv
      (note: saved with index=False)
    """
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return None

    all_runs = []
    # Preferred: GBR_shallow_output_{scenario_id}_{timestamp}.csv; also allow exact
    # GBR_shallow_output_{scenario_id}.csv with no timestamp.
    for file in sorted(output_dir.glob(f"GBR_shallow_output_{scenario_id}_*.csv")):
        try:
            run_data = pd.read_csv(file, index_col=0)
            all_runs.append(run_data)
        except Exception as e:
            st.warning(f"Error loading {file}: {str(e)}")
            continue
    if not all_runs:
        for file in sorted(output_dir.glob(f"GBR_shallow_output_{scenario_id}.csv")):
            try:
                run_data = pd.read_csv(file, index_col=0)
                all_runs.append(run_data)
            except Exception as e:
                st.warning(f"Error loading {file}: {str(e)}")
                continue

    # Legacy inet-macro naming: GBR_shallow_output_{timestamp}.csv (no scenario segment).
    # Safe when each scenario uses its own folder; avoid mixing multiple scenarios in one folder.
    if not all_runs:
        for file in sorted(output_dir.glob("GBR_shallow_output_*.csv")):
            try:
                run_data = pd.read_csv(file, index_col=0)
                all_runs.append(run_data)
            except Exception as e:
                st.warning(f"Error loading {file}: {str(e)}")
                continue

    # CCC Monte Carlo naming: {ExperimentName}_exp{seed}_shallow_output.csv (index=False)
    if not all_runs:
        for file in sorted(output_dir.glob("*_exp*_shallow_output.csv")):
            try:
                run_data = pd.read_csv(file)
                # If a time-like column exists, prefer it as index; otherwise use row number.
                time_col = None
                for cand in ["time", "Time", "Timestep", "Date"]:
                    if cand in run_data.columns:
                        time_col = cand
                        break
                if time_col is not None:
                    run_data = run_data.set_index(time_col)
                else:
                    run_data.index = pd.RangeIndex(start=0, stop=len(run_data), name="time")
                all_runs.append(run_data)
            except Exception as e:
                st.warning(f"Error loading {file}: {str(e)}")
                continue

    if not all_runs:
        return None

    combined_runs = pd.concat(all_runs, keys=range(len(all_runs)), names=["run", "time"])
    return combined_runs


@st.cache_data
def load_industry_timeseries(base_dir: str | Path, scenario_id: str | None, variable: str = "production"):
    """Load industry time series CSV files for a scenario from a single output folder.

    Supports both legacy and CCC MC filenames (see _discover_industry_codes_from_outputs).
    """
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return None

    all_runs = []
    patterns: list[str] = []
    if scenario_id:
        patterns.append(f"GBR_{variable}_{scenario_id}_*.csv")
    patterns.append(f"*_exp*_{variable}.csv")

    for pat in patterns:
        for file in sorted(output_dir.glob(pat)):
            try:
                # Read CSV with Time as index (first column)
                run_data = pd.read_csv(file, index_col=0)
                # Ensure index is named 'time' for consistency
                run_data.index.name = "time"
                all_runs.append(run_data)
            except Exception as e:
                st.warning(f"Error loading {file}: {str(e)}")
                continue

    if not all_runs:
        return None

    combined_runs = pd.concat(all_runs, keys=range(len(all_runs)), names=["run", "time"])
    return combined_runs


@st.cache_data
def load_industry_sales(
    base_dir: str | Path,
    scenario_id: str | None,
    seller_industry: str = "C28",
    buyer_industry: str = "A01",
):
    """Load industry-to-industry sales CSV files for a scenario from a single output folder.

    Supports:
    - legacy: GBR_{seller}_to_{buyer}_sales_{scenario_id}_{timestamp}.csv
    - CCC MC: {ExperimentName}_exp{seed:03d}_{seller}_to_{buyer}_sales.csv
    """
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return None

    all_runs = []
    col_name = f"{seller_industry}_to_{buyer_industry}_sales_LCU"

    patterns: list[str] = []
    if scenario_id:
        patterns.append(f"GBR_{seller_industry.lower()}_to_{buyer_industry.lower()}_sales_{scenario_id}_*.csv")
    patterns.append(f"*_exp*_{seller_industry}_to_{buyer_industry}_sales.csv")

    for pat in patterns:
        for file in sorted(output_dir.glob(pat)):
            try:
                run_data = pd.read_csv(file, index_col=0)

                # Handle Date column - convert to proper datetime index
                if run_data.index.name == "Date" or (
                    isinstance(run_data.index, pd.Index) and run_data.index.dtype == "object"
                ):
                    # Parse dates like "2014-Q1"
                    def parse_quarterly_date(date_str):
                        try:
                            year, quarter = date_str.split("-Q")
                            month = (int(quarter) - 1) * 3 + 1
                            return pd.Timestamp(year=int(year), month=month, day=1)
                        except Exception:
                            return pd.NaT

                    parsed_dates = [parse_quarterly_date(str(d)) for d in run_data.index]
                    run_data.index = pd.DatetimeIndex(parsed_dates)

                all_runs.append(run_data)
            except Exception as e:
                st.warning(f"Error loading {file}: {str(e)}")
                continue

    if not all_runs:
        return None

    combined_runs = pd.concat(all_runs, keys=range(len(all_runs)), names=["run", "time"])
    return combined_runs


def calculate_statistics(runs_df, variable_name):
    """Calculate mean and confidence intervals for a variable"""
    if runs_df is None:
        return None

    # Handle both single column and multi-column DataFrames
    if isinstance(runs_df, pd.Series):
        var_data = runs_df
    elif variable_name in runs_df.columns:
        var_data = runs_df[variable_name]
    else:
        # If variable_name not found, try to use the first column
        var_data = runs_df.iloc[:, 0]

    stats = var_data.groupby(level="time").agg(
        [
            ("mean", "mean"),
            ("median", "median"),
            ("q10", lambda x: x.quantile(0.1)),
            ("q25", lambda x: x.quantile(0.25)),
            ("q75", lambda x: x.quantile(0.75)),
            ("q90", lambda x: x.quantile(0.9)),
        ]
    )

    return stats


def _dates_for_stats(stats: pd.DataFrame | None) -> pd.DatetimeIndex | None:
    """Build quarterly dates aligned to stats index (same rules as create_comparison_plot)."""
    if stats is None or len(stats) == 0:
        return None
    time_index = stats.index
    if isinstance(time_index, pd.RangeIndex) or (
        isinstance(time_index, pd.Index) and time_index.dtype in [np.int64, np.int32, np.int16]
    ):
        sim_start = pd.Timestamp("2014-01-01")
        return pd.date_range(start=sim_start, periods=len(time_index), freq="QE")
    if isinstance(time_index, pd.DatetimeIndex):
        return time_index
    try:
        return pd.to_datetime(time_index)
    except Exception:
        sim_start = pd.Timestamp("2014-01-01")
        return pd.date_range(start=sim_start, periods=len(time_index), freq="QE")


def _pct_change_vs_baseline(
    baseline_stats: pd.DataFrame | None,
    compared_stats: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """
    Percentage change vs baseline at each time. The mean line uses baseline mean:
    100 * (comp_mean - baseline_mean) / baseline_mean. Median line and CI bands (q10–q90,
    q25–q75) use baseline median: 100 * (comp_* - baseline_median) / baseline_median.
    """
    if baseline_stats is None or compared_stats is None:
        return None
    if len(baseline_stats) <= 1 or len(compared_stats) <= 1:
        return None

    b = baseline_stats.iloc[1:].copy()
    c = compared_stats.iloc[1:].copy()
    idx = b.index.intersection(c.index)
    if len(idx) == 0:
        return None

    b = b.loc[idx]
    c = c.loc[idx]
    denom_mean = b["mean"].replace(0, np.nan)
    denom_median = b["median"].replace(0, np.nan)
    out = pd.DataFrame(index=idx)
    out["mean"] = 100.0 * (c["mean"] - b["mean"]) / denom_mean
    out["median"] = 100.0 * (c["median"] - b["median"]) / denom_median
    for col in ["q10", "q25", "q75", "q90"]:
        out[col] = 100.0 * (c[col] - b["median"]) / denom_median
    return out


def create_relative_change_plot(
    scenario_stats: dict,
    baseline_key: str,
    title: str,
    *,
    show_mean: bool = True,
    show_median: bool = False,
    show_ci: bool = True,
    shock_start=None,
    shock_end=None,
):
    """
    Plot % change vs baseline for each non-baseline scenario. Mean line uses baseline mean;
    median line and shaded bands use baseline median (see _pct_change_vs_baseline).
    """
    base = scenario_stats.get(baseline_key)
    if base is None:
        return None

    dates_full = _dates_for_stats(base)
    if dates_full is None or len(dates_full) != len(base):
        return None
    baseline_dates = pd.Series(dates_full[1 : len(base)], index=base.iloc[1:].index)

    fig = go.Figure()
    any_trace = False
    for scenario, stats in scenario_stats.items():
        if scenario == baseline_key or stats is None:
            continue
        pct = _pct_change_vs_baseline(base, stats)
        if pct is None or len(pct) == 0:
            continue

        scenario_dates = pd.DatetimeIndex(baseline_dates.loc[pct.index].values)

        color = SCENARIO_COLORS.get(scenario, "#000000")
        label = SCENARIO_LABELS.get(scenario, scenario)
        any_trace = True

        if show_ci:
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=pct["q90"],
                    fill=None,
                    mode="lines",
                    line_color="rgba(0,0,0,0)",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=pct["q10"],
                    fill="tonexty",
                    mode="lines",
                    line_color="rgba(0,0,0,0)",
                    fillcolor=f"rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, {int(color[5:7], 16)}, 0.2)",
                    name=f"{label} 90% band (vs baseline median)",
                    showlegend=True,
                    legendgroup=scenario,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=pct["q75"],
                    fill=None,
                    mode="lines",
                    line_color="rgba(0,0,0,0)",
                    showlegend=False,
                    hoverinfo="skip",
                    legendgroup=scenario,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=pct["q25"],
                    fill="tonexty",
                    mode="lines",
                    line_color="rgba(0,0,0,0)",
                    fillcolor=f"rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, {int(color[5:7], 16)}, 0.1)",
                    name=f"{label} 75% band (vs baseline median)",
                    showlegend=True,
                    legendgroup=scenario,
                )
            )

        if show_mean:
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=pct["mean"],
                    mode="lines",
                    name=f"{label} mean Δ% (vs baseline mean)",
                    line=dict(color=color, width=2),
                    legendgroup=scenario,
                )
            )
        if show_median:
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=pct["median"],
                    mode="lines",
                    name=f"{label} median Δ% (vs baseline median)",
                    line=dict(color=color, width=2, dash="dash"),
                    legendgroup=scenario,
                )
            )

    if not any_trace:
        return None

    fig.add_hline(
        y=0,
        line_dash="dot",
        line_color="gray",
        line_width=1,
        annotation_text="Baseline (0%)",
        annotation_position="right",
        showlegend=False,
    )

    if shock_start is not None and shock_end is not None:
        if isinstance(shock_start, pd.Timestamp) and isinstance(shock_end, pd.Timestamp):
            fig.add_shape(
                type="rect",
                x0=shock_start,
                x1=shock_end,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                fillcolor="rgba(200,200,200,0.3)",
                layer="below",
                line_width=0,
            )
            fig.add_annotation(
                x=shock_start,
                y=1.02,
                xref="x",
                yref="paper",
                text="Shock Period",
                showarrow=False,
                font=dict(size=14, color="gray"),
                align="left",
                bgcolor="rgba(200,200,200,0.5)",
                bordercolor="rgba(200,200,200,0.5)",
                xanchor="left",
            )

    fig.update_layout(
        title=dict(text=title, font=dict(size=18)),
        xaxis_title=dict(text="Time", font=dict(size=16)),
        yaxis_title=dict(text="% change vs baseline", font=dict(size=16)),
        showlegend=True,
        legend=dict(font=dict(size=14)),
        hovermode="x unified",
        xaxis=dict(
            tickformat="%Y-Q%q", showgrid=True, gridcolor="rgba(200,200,200,0.3)", gridwidth=1, tickfont=dict(size=14)
        ),
        yaxis=dict(
            ticksuffix="%",
            showgrid=True,
            gridcolor="rgba(200,200,200,0.3)",
            gridwidth=1,
            tickfont=dict(size=14),
        ),
        height=500,
    )
    return fig


def create_comparison_plot(
    scenario_stats,
    variable_name,
    title,
    ylabel=None,
    show_mean=True,
    show_median=False,
    show_ci=True,
    shock_start=None,
    shock_end=None,
):
    """Create a comparison plot with mean, median, and/or confidence intervals for all scenarios"""
    fig = go.Figure()

    # Determine time index from first available scenario
    time_index = None
    for scenario, stats in scenario_stats.items():
        if stats is not None:
            time_index = stats.index
            break

    if time_index is None:
        return None

    # Create date range if time_index is numeric
    if isinstance(time_index, pd.RangeIndex) or (
        isinstance(time_index, pd.Index) and time_index.dtype in [np.int64, np.int32, np.int16]
    ):
        sim_start = pd.Timestamp("2014-01-01")
        dates = pd.date_range(start=sim_start, periods=len(time_index), freq="QE")
    elif isinstance(time_index, pd.DatetimeIndex):
        dates = time_index
    else:
        # Try to convert to datetime if possible
        try:
            dates = pd.to_datetime(time_index)
        except:
            # Fallback to numeric range
            sim_start = pd.Timestamp("2014-01-01")
            dates = pd.date_range(start=sim_start, periods=len(time_index), freq="QE")

    # Add grey background for shock period if specified
    # This will be added after we determine the actual date range from the data

    # Plot each scenario
    for scenario, stats in scenario_stats.items():
        if stats is None:
            continue

        # Skip first time step from stats
        if len(stats) <= 1:
            continue  # Not enough data points for this scenario

        # Store original length before slicing
        original_length = len(stats)
        stats = stats.iloc[1:]

        # Slice dates to match stats length (skip first time step)
        if len(dates) > 1:
            scenario_dates = dates[1:original_length]
        else:
            continue  # Not enough dates

        color = SCENARIO_COLORS.get(scenario, "#000000")
        label = SCENARIO_LABELS.get(scenario, scenario)

        # Add confidence intervals if requested
        if show_ci:
            # Add 90% confidence interval (shaded area)
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=stats["q90"],
                    fill=None,
                    mode="lines",
                    line_color="rgba(0,0,0,0)",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=stats["q10"],
                    fill="tonexty",
                    mode="lines",
                    line_color="rgba(0,0,0,0)",
                    fillcolor=f"rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, {int(color[5:7], 16)}, 0.2)",
                    name=f"{label} 90% CI",
                    showlegend=True,
                    legendgroup=scenario,
                )
            )

            # Add 75% confidence interval (more transparent)
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=stats["q75"],
                    fill=None,
                    mode="lines",
                    line_color="rgba(0,0,0,0)",
                    showlegend=False,
                    hoverinfo="skip",
                    legendgroup=scenario,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=stats["q25"],
                    fill="tonexty",
                    mode="lines",
                    line_color="rgba(0,0,0,0)",
                    fillcolor=f"rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, {int(color[5:7], 16)}, 0.1)",
                    name=f"{label} 75% CI",
                    showlegend=True,
                    legendgroup=scenario,
                )
            )

        # Add mean line if requested
        if show_mean:
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=stats["mean"],
                    mode="lines",
                    name=f"{label} Mean",
                    line=dict(color=color, width=2),
                    legendgroup=scenario,
                )
            )

        # Add median line if requested
        if show_median:
            fig.add_trace(
                go.Scatter(
                    x=scenario_dates,
                    y=stats["median"],
                    mode="lines",
                    name=f"{label} Median",
                    line=dict(color=color, width=2),
                    legendgroup=scenario,
                )
            )

    # Add grey background for shock period if specified
    if shock_start is not None and shock_end is not None:
        # Ensure shock dates are Timestamps
        if isinstance(shock_start, pd.Timestamp) and isinstance(shock_end, pd.Timestamp):
            # Add vertical rectangle for shock period using add_shape for better visibility
            fig.add_shape(
                type="rect",
                x0=shock_start,
                x1=shock_end,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                fillcolor="rgba(200,200,200,0.3)",
                layer="below",
                line_width=0,
            )
            # Add annotation for shock period
            fig.add_annotation(
                x=shock_start,
                y=1.02,
                xref="x",
                yref="paper",
                text="Shock Period",
                showarrow=False,
                font=dict(size=14, color="gray"),
                align="left",
                bgcolor="rgba(200,200,200,0.5)",
                bordercolor="rgba(200,200,200,0.5)",
                xanchor="left",
            )

    fig.update_layout(
        title=dict(text=title, font=dict(size=18)),
        xaxis_title=dict(text="Time", font=dict(size=16)),
        yaxis_title=dict(text=ylabel or variable_name, font=dict(size=16)),
        showlegend=True,
        legend=dict(font=dict(size=14)),
        hovermode="x unified",
        xaxis=dict(
            tickformat="%Y-Q%q", showgrid=True, gridcolor="rgba(200,200,200,0.3)", gridwidth=1, tickfont=dict(size=14)
        ),
        yaxis=dict(showgrid=True, gridcolor="rgba(200,200,200,0.3)", gridwidth=1, tickfont=dict(size=14)),
        height=500,
    )

    return fig


def main():
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1rem !important; }
        .css-18e3th9 { padding-top: 1rem !important; }
        .css-1d391kg { padding-top: 1rem !important; }
        </style>
    """,
        unsafe_allow_html=True,
    )

    st.title("Scenario Comparison Dashboard")

    # Allow setting defaults via URL, e.g.:
    #   http://localhost:8501/?base_dir=dev/output/run_2026_03_25
    # Streamlit's query param API differs across versions, so support both.
    query_params: dict[str, list[str] | str] = {}
    try:
        query_params = dict(st.query_params)  # type: ignore[attr-defined]
    except Exception:
        try:
            query_params = st.experimental_get_query_params()  # type: ignore[assignment]
        except Exception:
            query_params = {}

    def _get_query_param(name: str) -> str | None:
        val = query_params.get(name)
        if val is None:
            return None
        if isinstance(val, list):
            return val[0] if val else None
        return str(val)

    with st.sidebar:
        st.header("Scenario folders")

        root_dir_default = _get_query_param("root_results_dir") or _get_query_param("results_dir") or ""
        root_results_dir = st.text_input(
            "Root results folder (optional)",
            value=root_dir_default,
            help="If provided, the dashboard will try to auto-detect scenario subfolders (e.g. Baseline, CB7_firms_..._households_...).",
        )

        baseline_dir_default = _get_query_param("baseline_dir") or ""
        shocked_dir_default = _get_query_param("shocked_dir") or ""
        subsidised_dir_default = _get_query_param("subsidised_dir") or ""

        baseline_dir = st.text_input("Baseline folder", value=baseline_dir_default)
        shocked_dir = st.text_input("Shocked folder", value=shocked_dir_default)
        subsidised_dir = st.text_input("Subsidised folder", value=subsidised_dir_default)

        def _norm_dir(s: str) -> str | None:
            s2 = s.strip()
            return s2 if s2 else None

        def _autodetect_from_root(root_dir: str | None) -> dict[str, str]:
            if not root_dir:
                return {}
            root = Path(root_dir).expanduser()
            if not root.exists() or not root.is_dir():
                return {}
            out: dict[str, str] = {}
            # Prefer the CCC Monte Carlo folder names if present
            baseline = root / "Baseline"
            if baseline.exists() and baseline.is_dir():
                out["baseline"] = str(baseline)
            for d in sorted(root.glob("CB7_firms_*_households_*")):
                if not d.is_dir():
                    continue
                # Make a stable scenario key from the folder name, but keep it readable.
                # Example:
                #   CB7_firms_subsidised_households_unsubsidised -> firms_subsidised_households_unsubsidised
                key = d.name.replace("CB7_", "").replace("CB7", "cb7").replace(" ", "_").lower()
                out[key] = str(d)
            return out

        autodetected = _autodetect_from_root(_norm_dir(root_results_dir))

        scenario_dirs_raw: dict[str, str | None] = {
            "baseline": _norm_dir(baseline_dir),
            "shocked": _norm_dir(shocked_dir),
            "subsidised": _norm_dir(subsidised_dir),
        }
        scenario_dirs: dict[str, str | None] = {}
        for k, v in scenario_dirs_raw.items():
            scenario_dirs[k] = v

        # Merge in auto-detected scenarios, but don't override explicit inputs.
        for k, v in autodetected.items():
            if k not in scenario_dirs or scenario_dirs.get(k) in [None, ""]:
                scenario_dirs[k] = v

        default_sids = [k for k, v in scenario_dirs.items() if v] or ["baseline", "shocked", "subsidised"]
        scenario_ids_csv = st.text_input("Scenario keys", value=",".join(default_sids))
        scenario_ids = [s.strip() for s in scenario_ids_csv.split(",") if s.strip()]
        if not scenario_ids:
            scenario_ids = default_sids

        active_scenario_ids = [sid for sid in scenario_ids if scenario_dirs.get(sid)]
        if not active_scenario_ids:
            st.warning("No scenario folders are configured. Provide at least one scenario folder path.")

        st.markdown("---")
        st.subheader("Display Options")
        show_mean = st.checkbox("Show Mean", value=True)
        show_median = st.checkbox("Show Median", value=False)
        show_ci = st.checkbox("Show Confidence Intervals", value=True)
        show_pct_vs_baseline = st.checkbox("Show % change vs baseline", value=True)

        st.markdown("---")
        st.subheader("Shock Period")
        show_shock_period = st.checkbox("Show Shock Period Background", value=True)
        shock_start_year = st.number_input("Shock Start Year", value=2016, min_value=2014, max_value=2030)
        shock_start_quarter = st.number_input("Shock Start Quarter", value=2, min_value=1, max_value=4)
        shock_end_year = st.number_input("Shock End Year", value=2017, min_value=2014, max_value=2030)
        shock_end_quarter = st.number_input("Shock End Quarter", value=2, min_value=1, max_value=4)

        # Convert to Timestamp - use end of quarter for proper coverage
        shock_start = None
        shock_end = None
        if show_shock_period:
            shock_start_month = (shock_start_quarter - 1) * 3 + 1
            shock_end_month = (shock_end_quarter - 1) * 3 + 1
            # Use first day of start quarter and last day of end quarter
            shock_start = pd.Timestamp(year=int(shock_start_year), month=shock_start_month, day=1)
            # End date should be the last day of the end quarter
            if shock_end_quarter == 4:
                shock_end = pd.Timestamp(year=int(shock_end_year), month=12, day=31)
            elif shock_end_quarter == 3:
                shock_end = pd.Timestamp(year=int(shock_end_year), month=9, day=30)
            elif shock_end_quarter == 2:
                shock_end = pd.Timestamp(year=int(shock_end_year), month=6, day=30)
            else:  # Q1
                shock_end = pd.Timestamp(year=int(shock_end_year), month=3, day=31)

        st.markdown("---")
        st.subheader("Shallow Output Variables")
        shallow_vars = st.multiselect(
            "Select variables to compare:",
            [
                "GDP",
                "Gross Output",
                "CPI",
                "Unemployment Rate",
                "Employment Rate",
                "Production",
                "Sales",
                "Wages",
                "Profits",
                "Household Consumption",
            ],
            default=["GDP", "Gross Output", "CPI"],
        )

        st.markdown("---")
        st.subheader("Industry Time Series")
        # Create display options with mapped names
        industry_variable_options = [
            "production",
            "demand",
            "deposits",
            "nominal_amount_sold_in_lcu",
            "nominal_amount_spent_in_lcu",
            "target_capital_inputs",
            "target_long_term_credit",
            "real_amount_bought_as_capital_goods",
        ]
        industry_variable_display = [VARIABLE_DISPLAY_NAMES.get(v, v.title()) for v in industry_variable_options]
        selected_display = st.selectbox("Select industry variable:", industry_variable_display, index=0)
        # Get the actual variable name from the display name
        industry_variable = industry_variable_options[industry_variable_display.index(selected_display)]
        # Pick a scenario that has outputs in its configured folder (prevents empty dropdowns).
        reference_scenario = None
        for sid in active_scenario_ids:
            d = scenario_dirs.get(sid)
            if d and _discover_industry_codes_from_outputs(d, sid if sid in ["baseline", "shocked", "subsidised"] else None, industry_variable):
                reference_scenario = sid
                break
        if reference_scenario is None and active_scenario_ids:
            reference_scenario = active_scenario_ids[0]
        discovered_industries = (
            _discover_industry_codes_from_outputs(
                scenario_dirs.get(reference_scenario) or "",
                reference_scenario if reference_scenario in ["baseline", "shocked", "subsidised"] else None,
                industry_variable,
            )
            if reference_scenario is not None
            else []
        )
        if discovered_industries:
            default_inds = [c for c in ["C28", "A01"] if c in discovered_industries]
            if not default_inds:
                default_inds = discovered_industries[: min(2, len(discovered_industries))]
            industry_codes = st.multiselect(
                "Select industries to compare:",
                discovered_industries,
                default=default_inds,
            )
        else:
            st.info(
                "No industry time series outputs found yet for the selected variable. "
                "Run the model or check the Base Output Directory."
            )
            industry_codes = []

        st.markdown("---")
        st.subheader("Industry-to-Industry Sales")
        reference_scenario_for_sales = None
        for sid in active_scenario_ids:
            d = scenario_dirs.get(sid)
            if d and _discover_sales_pairs_from_outputs(d, sid if sid in ["baseline", "shocked", "subsidised"] else None):
                reference_scenario_for_sales = sid
                break
        if reference_scenario_for_sales is None and active_scenario_ids:
            reference_scenario_for_sales = active_scenario_ids[0]
        discovered_pairs = (
            _discover_sales_pairs_from_outputs(
                scenario_dirs.get(reference_scenario_for_sales) or "",
                reference_scenario_for_sales if reference_scenario_for_sales in ["baseline", "shocked", "subsidised"] else None,
            )
            if reference_scenario_for_sales is not None
            else []
        )
        if discovered_pairs:
            sellers = sorted({s for s, _ in discovered_pairs})
            buyers = sorted({b for _, b in discovered_pairs})
            default_seller = "C28" if "C28" in sellers else sellers[0]
            default_buyer = "A01" if "A01" in buyers else buyers[0]
            seller_industry = st.selectbox("Seller Industry:", sellers, index=sellers.index(default_seller))
            buyer_industry = st.selectbox("Buyer Industry:", buyers, index=buyers.index(default_buyer))
        else:
            st.info(
                "No industry-to-industry sales outputs found yet. "
                "Those plots appear once your runs generate "
                "`GBR_<seller>_to_<buyer>_sales_<scenario_id>_<timestamp>.csv` files."
            )
            seller_industry = st.selectbox("Seller Industry:", ["A01", "C25", "C26", "C27", "C28", "C29"], index=0)
            buyer_industry = st.selectbox("Buyer Industry:", ["A01", "C25", "C26", "C27", "C28", "C29"], index=4)

    # Define scenarios by file IDs (only include scenarios with a configured folder)
    scenarios = {scenario_id: scenario_id for scenario_id in scenario_ids if scenario_dirs.get(scenario_id)}

    # Load shallow output data
    st.header("Shallow Output Variables Comparison")

    if shallow_vars:
        shallow_data = {}
        for scenario in scenarios.keys():
            legacy_id = scenario if scenario in ["baseline", "shocked", "subsidised"] else None
            shallow_data[scenario] = load_shallow_output(scenario_dirs.get(scenario) or "", legacy_id)

        if show_pct_vs_baseline and ("baseline" not in scenarios or shallow_data.get("baseline") is None):
            st.info("Add a **Baseline** folder to compare % change for shocked/subsidised runs.")

        # Create tabs for each variable
        tabs = st.tabs(shallow_vars)
        for i, var in enumerate(shallow_vars):
            with tabs[i]:
                scenario_stats = {}
                for scenario in scenarios.keys():
                    if shallow_data[scenario] is not None:
                        stats = calculate_statistics(shallow_data[scenario], var)
                        scenario_stats[scenario] = stats
                    else:
                        scenario_stats[scenario] = None

                fig = create_comparison_plot(
                    scenario_stats,
                    var,
                    title=f"{var} Comparison Across Scenarios",
                    ylabel=var,
                    show_mean=show_mean,
                    show_median=show_median,
                    show_ci=show_ci,
                    shock_start=shock_start if show_shock_period else None,
                    shock_end=shock_end if show_shock_period else None,
                )
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning(f"Could not create plot for {var}. Check if data is available.")

                if show_pct_vs_baseline and "baseline" in scenarios and scenario_stats.get("baseline") is not None:
                    fig_rel = create_relative_change_plot(
                        scenario_stats,
                        "baseline",
                        title=f"{var} — % change vs baseline",
                        show_mean=show_mean,
                        show_median=show_median,
                        show_ci=show_ci,
                        shock_start=shock_start if show_shock_period else None,
                        shock_end=shock_end if show_shock_period else None,
                    )
                    if fig_rel:
                        st.plotly_chart(fig_rel, use_container_width=True)
                    elif len(scenarios) > 1:
                        st.caption("No relative-change series to plot (check baseline and comparison outputs).")
    else:
        st.info("Please select at least one shallow output variable from the sidebar.")

    # Load industry time series data
    st.header("Industry Time Series Comparison")

    if industry_codes:
        industry_data = {}
        for scenario in scenarios.keys():
            legacy_id = scenario if scenario in ["baseline", "shocked", "subsidised"] else None
            industry_data[scenario] = load_industry_timeseries(
                scenario_dirs.get(scenario) or "", legacy_id, industry_variable
            )

        if show_pct_vs_baseline and ("baseline" not in scenarios or industry_data.get("baseline") is None):
            st.info("Add a **Baseline** folder to compare % change for shocked/subsidised runs.")

        # Create tabs for each industry
        tabs = st.tabs(industry_codes)
        for i, industry in enumerate(industry_codes):
            with tabs[i]:
                scenario_stats = {}
                for scenario in scenarios.keys():
                    if industry_data[scenario] is not None:
                        stats = calculate_statistics(industry_data[scenario], industry)
                        scenario_stats[scenario] = stats
                    else:
                        scenario_stats[scenario] = None

                # Get display name for the variable
                var_display_name = VARIABLE_DISPLAY_NAMES.get(industry_variable, industry_variable.title())
                fig = create_comparison_plot(
                    scenario_stats,
                    industry,
                    title=f"{industry} {var_display_name} Comparison Across Scenarios",
                    ylabel=f"{industry} {var_display_name}",
                    show_mean=show_mean,
                    show_median=show_median,
                    show_ci=show_ci,
                    shock_start=shock_start if show_shock_period else None,
                    shock_end=shock_end if show_shock_period else None,
                )
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning(f"Could not create plot for {industry}. Check if data is available.")

                if show_pct_vs_baseline and "baseline" in scenarios and scenario_stats.get("baseline") is not None:
                    fig_rel = create_relative_change_plot(
                        scenario_stats,
                        "baseline",
                        title=f"{industry} {var_display_name} — % change vs baseline",
                        show_mean=show_mean,
                        show_median=show_median,
                        show_ci=show_ci,
                        shock_start=shock_start if show_shock_period else None,
                        shock_end=shock_end if show_shock_period else None,
                    )
                    if fig_rel:
                        st.plotly_chart(fig_rel, use_container_width=True)
                    elif len(scenarios) > 1:
                        st.caption("No relative-change series to plot (check baseline and comparison outputs).")
    else:
        st.info("Please select at least one industry from the sidebar.")

    # Load industry-to-industry sales data
    st.header("Industry-to-Industry Sales Comparison")

    sales_data = {}
    for scenario in scenarios.keys():
        legacy_id = scenario if scenario in ["baseline", "shocked", "subsidised"] else None
        sales_data[scenario] = load_industry_sales(
            scenario_dirs.get(scenario) or "", legacy_id, seller_industry, buyer_industry
        )

    scenario_stats = {}
    col_name = f"{seller_industry}_to_{buyer_industry}_sales_LCU"
    for scenario in scenarios.keys():
        if sales_data[scenario] is not None:
            # Find the actual column name (might have different case)
            actual_col = None
            for col in sales_data[scenario].columns:
                if col.lower() == col_name.lower():
                    actual_col = col
                    break
            if actual_col is None and len(sales_data[scenario].columns) > 0:
                # Use first column if exact match not found
                actual_col = sales_data[scenario].columns[0]

            if actual_col:
                stats = calculate_statistics(sales_data[scenario], actual_col)
                scenario_stats[scenario] = stats
            else:
                scenario_stats[scenario] = None
        else:
            scenario_stats[scenario] = None

    if show_pct_vs_baseline and ("baseline" not in scenarios or sales_data.get("baseline") is None):
        st.info("Add a **Baseline** folder to compare % change for shocked/subsidised runs.")

    fig = create_comparison_plot(
        scenario_stats,
        col_name,
        title=f"{seller_industry} to {buyer_industry} Sales Comparison Across Scenarios",
        ylabel=f"Sales (LCU)",
        show_mean=show_mean,
        show_median=show_median,
        show_ci=show_ci,
        shock_start=shock_start if show_shock_period else None,
        shock_end=shock_end if show_shock_period else None,
    )
    if fig:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(
            f"Could not create plot for {seller_industry} to {buyer_industry} sales. Check if data is available."
        )

    if show_pct_vs_baseline and "baseline" in scenarios and scenario_stats.get("baseline") is not None:
        fig_rel = create_relative_change_plot(
            scenario_stats,
            "baseline",
            title=f"{seller_industry} to {buyer_industry} sales — % change vs baseline",
            show_mean=show_mean,
            show_median=show_median,
            show_ci=show_ci,
            shock_start=shock_start if show_shock_period else None,
            shock_end=shock_end if show_shock_period else None,
        )
        if fig_rel:
            st.plotly_chart(fig_rel, use_container_width=True)
        elif len(scenarios) > 1:
            st.caption("No relative-change series to plot (check baseline and comparison outputs).")


if __name__ == "__main__":
    main()
