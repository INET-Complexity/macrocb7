"""

Streamlit dashboard to visualise where domestic B05/C19 production is sold to:
firms (capital or intermediate inputs), households, the government, or abroad (exports)?

Both the output files from ccc_runs.py and mc_runs.py can be used.

Run from the terminal:
    streamlit run dashboards/domestic_production_destination_mc.py

"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SIM_START_QUARTER = "2014Q1"

DESTINATION_CHANNELS = [
    "households",
    "government",
    "firms_intermediate",
    "firms_capital",
    "exports",
]

CHANNEL_LABELS = {
    "production": "Production",
    "inventory_change": "Inventory change",
    "sold": "Sold",
    "sold_to_domestic": "Sold to domestic buyers",
    "households": "Households",
    "government": "Government",
    "firms_intermediate": "Firms (intermediate)",
    "firms_capital": "Firms (capital)",
    "exports": "Exports",
    "accounted": "Accounted destinations",
    "residual": "Residual (sold − accounted)",
}

CHANNEL_COLORS = {
    "households": "#1f77b4",
    "government": "#ff7f0e",
    "firms_intermediate": "#2ca02c",
    "firms_capital": "#8c564b",
    "exports": "#9467bd",
    "production": "#111111",
    "sold": "#4c4c4c",
    "accounted": "#17becf",
    "residual": "#d62728",
    "sold_to_domestic": "#7f7f7f",
    "inventory_change": "#bcbd22",
}

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FOLDER = str(REPO_ROOT / "dev" / "results" / "test" / "raw_results" / "CB7_firms_unsub_hh_unsub")
DEFAULT_GLOB = "exp*_combined_data.csv"
FALLBACK_GLOBS = (
    "exp*_combined_data.csv",
    "GBR_domestic_production_destination_*.csv",
    "*domestic_production_destination*.csv",
)


def _time_index_to_quarter_axis(time_index: pd.Index, *, start_quarter: str = SIM_START_QUARTER) -> pd.DatetimeIndex:
    if isinstance(time_index, (pd.DatetimeIndex, pd.PeriodIndex)):
        return time_index.to_timestamp() if isinstance(time_index, pd.PeriodIndex) else time_index
    try:
        t = pd.Index(pd.to_numeric(time_index, errors="raise").astype(int))
    except Exception:
        return pd.DatetimeIndex([])
    start = pd.Period(start_quarter, freq="Q")
    periods = int(t.max() + 1) if len(t) else 0
    axis = pd.period_range(start=start, periods=periods, freq="Q").to_timestamp(how="start")
    return pd.DatetimeIndex(axis[t.to_numpy()])


def _resolve_folder(folder: str) -> Path:
    p = Path(folder)
    if not p.is_absolute():
        repo_rel = (REPO_ROOT / p).resolve()
        cwd_rel = (Path.cwd() / p).resolve()
        p = repo_rel if repo_rel.is_dir() else cwd_rel
    return p.resolve()


def _run_sort_key(path: Path) -> tuple:
    match = re.search(r"exp(\d+)", path.name)
    if match:
        return (0, int(match.group(1)), path.name)
    return (1, path.stat().st_mtime, path.name)


def _find_run_files(folder: Path, glob_pat: str) -> list[Path]:
    files = sorted(folder.glob(glob_pat), key=_run_sort_key)
    if files:
        return files
    for pat in FALLBACK_GLOBS:
        if pat == glob_pat:
            continue
        files = sorted(folder.glob(pat), key=_run_sort_key)
        if files:
            return files
    return []


def _looks_like_combined(path: Path, df: pd.DataFrame) -> bool:
    if "combined_data" in path.name:
        return True
    levels = {str(v) for v in df.columns.get_level_values(0)}
    return "Global" in levels


def _normalise_time_index(df: pd.DataFrame) -> pd.DataFrame:
    labels = df.index.astype(str).str.strip()
    df = df.loc[~labels.str.lower().isin(["", "nan", "date", "time", "var_level", "var_name"])].copy()
    looks_like_date = df.index.astype(str).str.contains(r"[-/T]|Q\d", regex=True).mean() > 0.5
    if looks_like_date:
        dates = pd.to_datetime(df.index, errors="coerce")
        df = df.loc[dates.notna()].copy()
        df.index = pd.DatetimeIndex(dates[dates.notna()], name="time")
        return df
    numeric = pd.to_numeric(df.index, errors="coerce")
    df = df.loc[numeric.notna()].copy()
    df.index = pd.Index(numeric[numeric.notna()].astype(int), name="time")
    return df


def _read_destination_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=[0, 1], index_col=0)
    df.columns = pd.MultiIndex.from_tuples([(str(a), str(b)) for a, b in df.columns])
    df = _normalise_time_index(df)

    dest_cols = [(a, b) for a, b in df.columns if b.startswith("dest_")]
    if dest_cols:
        out = df.loc[:, dest_cols].copy()
        out.columns = pd.MultiIndex.from_tuples(
            [(a, b.removeprefix("dest_")) for a, b in dest_cols],
            names=["industry", "channel"],
        )
    else:
        if _looks_like_combined(path, df):
            raise ValueError(
                f"{path.name} is a combined_data file but has no dest_* columns. "
                "Re-run ccc_mc after extract_domestic_production_destination was added."
            )
        keep = [(a, b) for a, b in df.columns if b in CHANNEL_LABELS]
        if not keep:
            raise ValueError(f"No destination columns in {path.name}")
        out = df.loc[:, keep].copy()
        out.columns = pd.MultiIndex.from_tuples(keep, names=["industry", "channel"])
    return out.apply(pd.to_numeric, errors="coerce")


@st.cache_data(show_spinner=False)
def load_destination_runs(folder: str, glob_pat: str) -> pd.DataFrame:
    p = _resolve_folder(folder)
    files = _find_run_files(p, glob_pat)
    if not files:
        tried = ", ".join([f"`{glob_pat}`"] + [f"`{g}`" for g in FALLBACK_GLOBS if g != glob_pat])
        raise FileNotFoundError(f"No destination or combined_data CSVs in {p} (tried {tried})")
    runs = [_read_destination_csv(f) for f in files]
    stacked = pd.concat(runs, keys=range(len(runs)), names=["run", "time"])
    return stacked


def compute_median_ci(series: pd.Series, ci: float) -> pd.DataFrame:
    if ci <= 0 or ci >= 1:
        raise ValueError("ci must be between 0 and 1 (exclusive)")
    q_low = (1.0 - ci) / 2.0
    q_high = 1.0 - q_low
    g = series.groupby(level="time")
    out = pd.DataFrame({"median": g.median(), "low": g.quantile(q_low), "high": g.quantile(q_high)})
    out.index.name = "time"
    return out


def _hex_to_rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{a})"


def _x_axis(stats: pd.DataFrame):
    xq = _time_index_to_quarter_axis(stats.index)
    return xq.to_numpy() if len(xq) else stats.index.to_numpy()


def add_median_ci_trace(fig: go.Figure, stats: pd.DataFrame, *, name: str, color: str, width: int = 2) -> None:
    x = _x_axis(stats)
    fig.add_trace(
        go.Scatter(
            x=x, y=stats["high"], mode="lines", line=dict(color=color, width=0), showlegend=False, hoverinfo="skip"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=stats["low"],
            mode="lines",
            line=dict(color=color, width=0),
            fill="tonexty",
            fillcolor=_hex_to_rgba(color, 0.18),
            name=f"{name} CI",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(go.Scatter(x=x, y=stats["median"], mode="lines", line=dict(color=color, width=width), name=name))


def make_stacked_destination_figure(runs: pd.DataFrame, industry: str, ci: float) -> go.Figure:
    fig = go.Figure()
    x = None
    stacked = None
    for channel in DESTINATION_CHANNELS:
        stats = compute_median_ci(runs[(industry, channel)], ci)
        if x is None:
            x = _x_axis(stats)
            stacked = pd.Series(0.0, index=stats.index)
        y = stacked + stats["median"]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line=dict(width=0.5, color=CHANNEL_COLORS[channel]),
                fill="tonexty" if channel != DESTINATION_CHANNELS[0] else "tozeroy",
                fillcolor=_hex_to_rgba(CHANNEL_COLORS[channel], 0.55),
                name=CHANNEL_LABELS[channel],
                hovertemplate=f"{CHANNEL_LABELS[channel]} median: %{{customdata:.3e}}<extra></extra>",
                customdata=stats["median"].to_numpy(),
            )
        )
        stacked = y

    prod = compute_median_ci(runs[(industry, "production")], ci)
    fig.add_trace(
        go.Scatter(
            x=_x_axis(prod),
            y=prod["median"],
            mode="lines",
            line=dict(color=CHANNEL_COLORS["production"], width=2, dash="dash"),
            name="Production (median)",
        )
    )
    fig.update_layout(
        title=dict(text=f"{industry}: median destinations (stacked) vs production", y=0.98, pad=dict(b=8)),
        xaxis_title="Time",
        yaxis_title="Real quantity",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
        xaxis=dict(tickformat="%Y-Q%q"),
        height=520,
        margin=dict(l=40, r=20, t=50, b=100),
    )
    return fig


def make_ci_figure(runs: pd.DataFrame, industry: str, channels: list[str], ci: float, title: str) -> go.Figure:
    fig = go.Figure()
    for channel in channels:
        stats = compute_median_ci(runs[(industry, channel)], ci)
        add_median_ci_trace(
            fig,
            stats,
            name=CHANNEL_LABELS.get(channel, channel),
            color=CHANNEL_COLORS.get(channel, "#333333"),
        )
    fig.update_layout(
        title=dict(text=title, y=0.98, pad=dict(b=8)),
        xaxis_title="Time",
        yaxis_title="Real quantity",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
        xaxis=dict(tickformat="%Y-Q%q"),
        height=480,
        margin=dict(l=40, r=20, t=50, b=100),
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="Domestic B05/C19 destinations (MC)", layout="wide")
    st.title("Domestic production destinations")
    st.caption(
        "Median and quantile bands across Monte Carlo runs. Accepts "
        "`exp*_combined_data.csv` (ccc_mc) or `GBR_domestic_production_destination_*.csv`. "
        "Quantities are real purchases of domestic B05/C19 output (imports excluded)."
    )

    with st.sidebar:
        st.header("Data")
        folder = st.text_input("Output folder", value=DEFAULT_FOLDER)
        glob_pat = st.text_input("File glob", value=DEFAULT_GLOB)
        drop_t0 = st.checkbox("Drop timestep 0 (initialisation)", value=True)

        st.header("Confidence interval")
        ci = st.slider("CI width", min_value=0.50, max_value=0.99, value=0.90, step=0.01)
        st.caption(f"Bands are the {(1 - ci) / 2:.1%} and {1 - (1 - ci) / 2:.1%} quantiles around the median.")

    try:
        runs = load_destination_runs(folder, glob_pat)
    except Exception as e:
        st.error(str(e))
        st.stop()

    n_runs = runs.index.get_level_values("run").nunique()
    industries = [c for c in runs.columns.get_level_values("industry").unique() if c in ("B05", "C19")]
    if not industries:
        industries = list(runs.columns.get_level_values("industry").unique())

    with st.sidebar:
        industry = st.selectbox("Industry", industries, index=0)
        st.metric("Runs loaded", n_runs)

    if drop_t0:
        times = runs.index.get_level_values("time")
        if pd.api.types.is_datetime64_any_dtype(times):
            runs = runs.loc[times != times.min()]
        else:
            runs = runs.loc[times != 0]

    st.subheader(f"{industry} — who buys domestic output")
    st.plotly_chart(make_stacked_destination_figure(runs, industry, ci), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            make_ci_figure(
                runs,
                industry,
                DESTINATION_CHANNELS,
                ci,
                title=f"{industry}: destination series (median ± {ci:.0%} CI)",
            ),
            use_container_width=True,
        )
    with right:
        st.plotly_chart(
            make_ci_figure(
                runs,
                industry,
                ["production", "sold", "accounted"],
                ci,
                title=f"{industry}: production vs sales vs accounted (median ± {ci:.0%} CI)",
            ),
            use_container_width=True,
        )

    st.plotly_chart(
        make_ci_figure(
            runs,
            industry,
            ["residual"],
            ci,
            title=f"{industry}: residual sold − accounted (median ± {ci:.0%} CI)",
        ),
        use_container_width=True,
    )

    with st.expander("Data notes"):
        st.markdown(
            f"""
- Folder: `{folder}`
- Pattern: `{glob_pat}` (falls back to `exp*_combined_data.csv` or dedicated destination CSVs)
- Combined files contribute only `(industry, dest_*)` columns; the `dest_` prefix is stripped.
- Files stacked as Monte Carlo runs; bands are cross-run quantiles, not time smoothing.
- `households`, `government`, `firms_*`, and `exports` are purchases **from {industry} producers in the modelled country**.
- Stacked medians need not equal the median of the sum; compare the dashed production line and the production/accounted panel.
- Timestep 0 / the first date is the initialised state before goods-market clearing.
            """
        )


if __name__ == "__main__":
    main()
