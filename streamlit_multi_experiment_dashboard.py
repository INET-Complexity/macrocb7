"""
Streamlit dashboard to compare multiple model experiments stored in HDF5 files.

This is designed in the same spirit as a "comparison dashboard" and
Monte Carlo dashboard: show several runs at once, with focus on
relative / qualitative differences between experiments rather than
absolute levels.

DATA EXPECTATIONS
-----------------
The dashboard operates directly on the *full* HDF5 output produced by
`Simulation.save(..., file_name="something.h5")`, not on the shallow
summary CSV/HDF outputs.

It assumes that:
  - Each experiment is one `.h5` file (e.g. in an `output/` directory).
  - Each file contains one or more **country** groups (e.g. "CAN", "USA").
  - Inside each country group, there are **agent** subgroups
    (`"households"`, `"firms"`, `"banks"`, etc.) and **market** subgroups
    (`"labour_market"`, `"credit_market"`, `"housing_market"`, etc.).
  - Within each agent/market subgroup there are HDF5 datasets, each
    representing a time series variable.  For 2D datasets we interpret
    the last axis as time and aggregate across the first axis.

USAGE
-----
1. Run from the repository root with:

       streamlit run streamlit_multi_experiment_dashboard.py

2. Make sure your simulation `.h5` files are in `./output/` (or adjust
   `DEFAULT_OUTPUT_DIR` below).

3. In the app:
   - Use the sidebar to choose Agents vs Markets, country, experiments,
     and baseline, and whether to see absolute levels or % differences.
   - Within each page, pick an agent/market type and then a variable
     (dataset) from that group.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import h5py
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# Configuration – adjust to where you store the HDF5 outputs
# ---------------------------------------------------------------------------

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE / "output"


# ---------------------------------------------------------------------------
# HDF5 introspection helpers
# ---------------------------------------------------------------------------

# All entity groups we want to expose in the UI (agents + markets + economy)
ENTITY_GROUP_NAMES = {
    "households",
    "firms",
    "banks",
    "central_bank",
    "government_entities",
    "central_government",
    "individuals",
    "labour_market",
    "credit_market",
    "housing_market",
    "goods_market",
    "economy",
}


@dataclass
class H5Experiment:
    """Lightweight wrapper around a simulation HDF5 file."""

    label: str
    path: pathlib.Path


@st.cache_data
def discover_experiments(output_dir: pathlib.Path) -> List[H5Experiment]:
    """Find all `.h5` files in the given directory and wrap them as experiments."""
    experiments: List[H5Experiment] = []
    if not output_dir.exists():
        return experiments

    for path in sorted(output_dir.glob("*.h5")):
        experiments.append(H5Experiment(label=path.stem, path=path))
    return experiments


@st.cache_data
def list_countries(experiment_path: pathlib.Path) -> List[str]:
    """List top-level groups (countries) in an experiment file."""
    with h5py.File(experiment_path, "r") as f:
        # Filter out any non-group items just in case.
        return sorted(
            name for name, obj in f.items() if isinstance(obj, h5py.Group)
        )


@st.cache_data
def list_entity_groups(
    experiment_path: pathlib.Path,
    country: str,
) -> List[str]:
    """List all recognised entity subgroups (agents + markets + economy) under a country."""
    with h5py.File(experiment_path, "r") as f:
        if country not in f:
            return []
        country_group = f[country]
        return sorted(
            name
            for name, obj in country_group.items()
            if isinstance(obj, h5py.Group) and name in ENTITY_GROUP_NAMES
        )


@st.cache_data
def list_variables_in_group(
    experiment_path: pathlib.Path,
    country: str,
    group_name: str,
) -> List[str]:
    """List dataset names (variables) within a given agent/market group."""
    with h5py.File(experiment_path, "r") as f:
        try:
            group = f[country][group_name]
        except KeyError:
            return []

        return sorted(
            name
            for name, obj in group.items()
            if isinstance(obj, h5py.Dataset) and not name.endswith("_columns")
        )


def _read_aggregated_timeseries(
    experiment_path: pathlib.Path,
    country: str,
    group_name: str,
    variable: str,
) -> np.ndarray:
    """Read a dataset and collapse over non-time dimensions to a 1D series.

    Assumptions:
        - The dataset is at f[country][group_name][variable]
        - It is either 1D or 2D (or higher), and the *last* axis is time.
        - We aggregate across all non-time axes using a simple mean.
    """
    with h5py.File(experiment_path, "r") as f:
        data = np.array(f[country][group_name][variable])

    if data.ndim == 1:
        # Already a 1D time series.
        return data

    # Treat the last axis as time and average across all other dimensions.
    # This gives a single representative series per variable.
    axes_to_mean = tuple(range(data.ndim - 1))
    series = data.mean(axis=axes_to_mean)
    return series


def build_comparison_frame(
    experiments: List[H5Experiment],
    *,
    country: str,
    group_name: str,
    variable: str,
) -> pd.DataFrame:
    """Build a tidy frame of {time, experiment, value} from several HDF5 files."""
    records: List[Dict[str, float | int | str]] = []

    for exp in experiments:
        try:
            series = _read_aggregated_timeseries(
                exp.path, country=country, group_name=group_name, variable=variable
            )
        except (KeyError, OSError):
            # Skip experiments that don't have this variable / group / country.
            continue

        T = series.shape[0]
        for t in range(T):
            records.append(
                {
                    "time": t,
                    "experiment": exp.label,
                    "value": float(series[t]),
                }
            )

    if not records:
        return pd.DataFrame(columns=["time", "experiment", "value"])

    return pd.DataFrame.from_records(records)


def percent_difference_vs_baseline(
    df: pd.DataFrame, *, baseline: str, experiments: Iterable[str]
) -> pd.DataFrame:
    """Return a DataFrame of % differences vs baseline.

    Parameters
    ----------
    df
        Tidy frame with columns: time, experiment, value.
        (Assumed already filtered to a single agent/market and variable.)
    baseline
        Name of baseline experiment.
    experiments
        Iterable of experiment names to include in the comparison.

    Returns
    -------
    DataFrame indexed by time, with one column per experiment, containing
    the percent difference relative to the baseline, i.e.

        (value_exp / value_baseline - 1) * 100

    The baseline itself is shown as 0% (a flat line).
    """
    # Filter to required experiments only
    df = df[df["experiment"].isin(list(experiments))]

    # Pivot to wide format: index=time, columns=experiment, values=value
    wide = (
        df.pivot_table(
            index="time",
            columns="experiment",
            values="value",
            aggfunc="mean",
        )
        .sort_index()
    )

    if baseline not in wide.columns:
        raise ValueError(f"Baseline experiment '{baseline}' not found in data.")

    baseline_series = wide[baseline]

    # Avoid divide-by-zero: where baseline is zero, define difference as NaN
    with pd.option_context("mode.use_inf_as_na", True):
        rel = (wide.divide(baseline_series, axis=0) - 1.0) * 100.0

    # Force baseline itself to be zero (by definition of "vs baseline")
    rel[baseline] = 0.0
    return rel


def absolute_levels(
    df: pd.DataFrame, *, experiments: Iterable[str]
) -> pd.DataFrame:
    """Return a wide DataFrame of absolute levels with one column per experiment."""
    df = df[df["experiment"].isin(list(experiments))]
    wide = (
        df.pivot_table(
            index="time",
            columns="experiment",
            values="value",
            aggfunc="mean",
        )
        .sort_index()
    )
    return wide


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def sidebar_global_controls(
    available_experiments: List[H5Experiment],
) -> Tuple[List[H5Experiment], H5Experiment | None, str, pathlib.Path, str]:
    """Render controls common to all pages and return the selections."""
    st.sidebar.title("Model comparison dashboard")

    # Allow the user to change where we look for `.h5` files.
    default_dir_str = str(DEFAULT_OUTPUT_DIR)
    output_dir_str = st.sidebar.text_input(
        "Output directory containing .h5 experiments",
        value=default_dir_str,
        help="Directory where simulation HDF5 files are stored.",
    )
    output_dir = pathlib.Path(output_dir_str)

    experiments = discover_experiments(output_dir)
    if not experiments:
        st.sidebar.error(
            f"No HDF5 experiment files found in {output_dir}. "
            "Run some simulations or adjust the directory path."
        )
        return [], None, "% difference vs baseline", output_dir, ""

    selected_exps = st.sidebar.multiselect(
        "Experiments to show",
        options=[e.label for e in experiments],
        default=[e.label for e in experiments],
        help="Select which model runs to compare on the charts.",
    )
    if not selected_exps:
        st.sidebar.warning("Select at least one experiment to display.")

    selected_experiments = [e for e in experiments if e.label in selected_exps]

    baseline_label = st.sidebar.selectbox(
        "Baseline experiment",
        options=selected_exps or [e.label for e in experiments],
        help="Used as reference for % difference calculations.",
    )
    baseline = next((e for e in experiments if e.label == baseline_label), None)

    view_mode = st.sidebar.radio(
        "View mode",
        options=["Absolute levels", "% difference vs baseline"],
        index=1,
        help="Emphasise qualitative differences by using percent changes.",
    )

    # Country selection is shared across pages and experiments; we look at the
    # first available experiment to discover country groups.
    country = ""
    if experiments:
        candidate_countries = list_countries(experiments[0].path)
        if candidate_countries:
            country = st.sidebar.selectbox(
                "Country",
                options=candidate_countries,
                help="Country group to read from within each HDF5 file.",
            )

    return selected_experiments, baseline, view_mode, output_dir, country


def render_entity_page(
    experiments: List[H5Experiment],
    baseline: H5Experiment | None,
    view_mode: str,
    country: str,
) -> None:
    """Render a single page where the user selects from all entity types."""
    if not experiments or not country:
        st.info("No experiments or country selected.")
        return

    entity_types = list_entity_groups(
        experiments[0].path,
        country=country,
    )
    if not entity_types:
        st.info("No recognised entity groups found for the selected country.")
        return

    entity_type = st.selectbox(
        "Entity type",
        options=entity_types,
        help=(
            "Choose from agents, markets, or the economy. "
            "Each entity type effectively acts as its own page."
        ),
    )

    variables = list_variables_in_group(
        experiments[0].path, country=country, group_name=entity_type
    )

    variable = st.selectbox(
        "Variable",
        options=variables,
        help="Choose which variable to compare across experiments for this entity.",
    )

    st.subheader(f"{country} / {entity_type} – {variable}")

    df_sel = build_comparison_frame(
        experiments, country=country, group_name=entity_type, variable=variable
    )

    _render_main_chart(
        df_sel,
        experiments=experiments,
        baseline=baseline,
        view_mode=view_mode,
    )


def _render_main_chart(
    df_sel: pd.DataFrame,
    *,
    experiments: List[H5Experiment],
    baseline: H5Experiment | None,
    view_mode: str,
) -> None:
    """Render the core comparison chart for a specific entity + variable."""
    if not experiments:
        st.warning("Please select at least one experiment in the sidebar.")
        return

    # If the selected experiments are not all present, warn but continue.
    missing_exps = set(experiments).difference(df_sel["experiment"].unique())
    if missing_exps:
        st.warning(
            f"No data found for experiments: {', '.join(sorted(missing_exps))}. "
            "They will be omitted from the plot."
        )

    if view_mode == "% difference vs baseline":
        wide = percent_difference_vs_baseline(
            df_sel, baseline=baseline, experiments=experiments
        )
        y_label = "Percent difference vs baseline (%)"
    else:
        wide = absolute_levels(df_sel, experiments=experiments)
        y_label = "Level"

    if wide.empty:
        st.info("No data available for the selected combination.")
        return

    st.line_chart(wide)
    st.caption(
        f"Y-axis: {y_label}. Each line is an experiment; "
        "time runs along the horizontal axis."
    )


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Macro model – experiment comparison dashboard",
        layout="wide",
    )

    experiments, baseline, view_mode, _output_dir, country = sidebar_global_controls(
        []
    )

    if not experiments or baseline is None or not country:
        st.info(
            "Select an output directory with `.h5` files, at least one experiment, "
            "a baseline, and a country to begin."
        )
        return

    # Single unified page where you select any entity type (agents, markets, economy)
    render_entity_page(
        experiments=experiments,
        baseline=baseline,
        view_mode=view_mode,
        country=country,
    )


if __name__ == "__main__":
    main()

