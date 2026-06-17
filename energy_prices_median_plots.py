# This file has been written using Github Copilot and has not been QAed
# Input data and outputs can be found in the Model section of Sharepoint

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SCENARIOS = [
    "Baseline",
    "CB7_firms_subsidised_households_subsidised",
]

TARGET_COLUMNS = {
    "Global_CPI": ("Global", "CPI"),
    "D_prices": ("D", "prices"),
    "B05_prices": ("B05", "prices"),
    "C19_prices": ("C19", "prices"),
}

PRICE_BASE = 0.607729627


def _resolve_column_positions(csv_path: Path) -> list[int]:
    """Find positional indices for Date + target columns from the first two header rows."""
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        row0 = next(reader)
        row1 = next(reader)

    if len(row0) != len(row1):
        raise ValueError(f"Header rows have different lengths in {csv_path}")

    pairs = list(zip((c.strip() for c in row0), (c.strip() for c in row1)))
    wanted = [("var_level", "var_name"), *TARGET_COLUMNS.values()]
    positions: list[int] = []
    for pair in wanted:
        try:
            positions.append(pairs.index(pair))
        except ValueError as exc:
            raise KeyError(f"Missing column {pair} in {csv_path.name}") from exc

    return positions


def _fallback_output_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_normalized{path.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load energy price CSV runs, compute median time series across runs, " "and save presentation-ready plots."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"C:\Users\smit0300\Documents\git_projects\macroCB7\dev\data\raw_data\energy_prices"),
        help="Parent folder containing Baseline and CB7_firms_subsidised_households_subsidised.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("energy_prices_outputs"),
        help="Directory for output CSVs and PNG plots.",
    )
    parser.add_argument(
        "--desnz-path",
        type=Path,
        default=Path(
            r"C:\Users\smit0300\Documents\git_projects\macroCB7\dev\data\raw_data\energy_prices\desnz_energy_prices_commercial_central.csv"
        ),
        help="Path to desnz_energy_prices_commercial_central.csv.",
    )
    return parser.parse_args()


def _read_single_run(csv_path: Path) -> pd.DataFrame:
    usecols = _resolve_column_positions(csv_path)
    out = pd.read_csv(
        csv_path,
        header=None,
        skiprows=2,
        usecols=usecols,
        names=["Date", "Global_CPI", "D_prices", "B05_prices", "C19_prices"],
    )
    out = out[out["Date"].astype(str).str.lower() != "date"]
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out = out.dropna(subset=["Date"])

    for col in ["Global_CPI", "D_prices", "B05_prices", "C19_prices"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in ["D_prices", "B05_prices", "C19_prices"]:
        out[col] = out[col] / PRICE_BASE

    out = out.set_index("Date").sort_index()
    return out


def build_scenario_median_dataframe(scenario_dir: Path) -> pd.DataFrame:
    csv_files = sorted(scenario_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {scenario_dir}")

    runs: list[pd.DataFrame] = []
    run_ids: list[str] = []

    total = len(csv_files)
    for i, csv_path in enumerate(csv_files, start=1):
        if i == 1 or i % 25 == 0 or i == total:
            print(f"Reading {scenario_dir.name}: {i}/{total} ({csv_path.name})")
        run_df = _read_single_run(csv_path)
        runs.append(run_df)
        run_ids.append(csv_path.stem)

    stacked = pd.concat(runs, keys=run_ids, names=["run", "Date"])
    median_df = stacked.groupby(level="Date").median(numeric_only=True).sort_index()
    return median_df


def save_plot(df: pd.DataFrame, scenario_name: str, output_dir: Path, suffix: str = "") -> Path:
    plot_cols = ["D_prices", "B05_prices", "C19_prices"]
    label_map = {
        "D_prices": "Electricity",
        "B05_prices": "Gas",
        "C19_prices": "Oil",
    }
    colors = {
        "D_prices": "#1f77b4",
        "B05_prices": "#ff7f0e",
        "C19_prices": "#2ca02c",
    }
    fig, ax = plt.subplots(figsize=(12, 7), dpi=150)

    for col in plot_cols:
        ax.plot(df.index, df[col], linewidth=2.6, label=label_map[col], color=colors[col])

    if suffix == "_cpi_relative":
        title = f"Median Price / Median CPI - {scenario_name}"
        ylabel = "Median Price / Median CPI"
    else:
        title = f"Median Industry Prices Over Time - {scenario_name}"
        ylabel = "Median Price"

    ax.set_title(title, fontsize=16, pad=14)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax.legend(frameon=False, fontsize=12)
    fig.autofmt_xdate()
    fig.tight_layout()

    png_path = output_dir / f"{scenario_name}_median_prices_timeseries{suffix}.png"
    try:
        fig.savefig(png_path, bbox_inches="tight")
        final_path = png_path
    except PermissionError:
        final_path = _fallback_output_path(png_path)
        fig.savefig(final_path, bbox_inches="tight")
        print(f"Output file was locked, wrote plot to fallback path: {final_path}")

    plt.close(fig)
    return final_path


def save_combined_cpi_plot(cpi_by_scenario: dict[str, pd.DataFrame], output_dir: Path) -> Path:
    label_map = {
        "D_prices": "Electricity",
        "B05_prices": "Gas",
        "C19_prices": "Oil",
    }
    color_map = {
        "D_prices": "#1f77b4",
        "B05_prices": "#ff7f0e",
        "C19_prices": "#2ca02c",
    }

    scenario_styles = {
        "CB7_firms_subsidised_households_subsidised": "-",
        "Baseline": "--",
    }
    scenario_names = {
        "Baseline": "Baseline",
        "CB7_firms_subsidised_households_subsidised": "CB7",
    }
    scenario_order = ["CB7_firms_subsidised_households_subsidised", "Baseline"]

    fig, ax = plt.subplots(figsize=(13, 8), dpi=150)
    for scenario in scenario_order:
        if scenario not in cpi_by_scenario:
            continue
        df = cpi_by_scenario[scenario]
        for col in ["D_prices", "B05_prices", "C19_prices"]:
            line_style = scenario_styles.get(scenario, "-")
            scenario_label = scenario_names.get(scenario, scenario)
            ax.plot(
                df.index,
                df[col],
                linewidth=2.5,
                linestyle=line_style,
                color=color_map[col],
                label=f"{scenario_label} - {label_map[col]}",
            )

    ax.set_title("Median Price / Median CPI - Baseline vs CB7", fontsize=16, pad=14)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Median Price / Median CPI", fontsize=12)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax.legend(frameon=False, fontsize=11, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()

    png_path = output_dir / "combined_median_prices_timeseries_cpi_relative.png"
    try:
        fig.savefig(png_path, bbox_inches="tight")
        final_path = png_path
    except PermissionError:
        final_path = _fallback_output_path(png_path)
        fig.savefig(final_path, bbox_inches="tight")
        print(f"Output file was locked, wrote plot to fallback path: {final_path}")

    plt.close(fig)
    return final_path


def save_combined_cpi_yearly_ma_plot(cpi_by_scenario: dict[str, pd.DataFrame], output_dir: Path) -> Path:
    label_map = {
        "D_prices": "Electricity",
        "B05_prices": "Gas",
        "C19_prices": "Oil",
    }
    color_map = {
        "D_prices": "#1f77b4",
        "B05_prices": "#ff7f0e",
        "C19_prices": "#2ca02c",
    }

    scenario_styles = {
        "CB7_firms_subsidised_households_subsidised": "-",
        "Baseline": "--",
    }
    scenario_names = {
        "Baseline": "Baseline",
        "CB7_firms_subsidised_households_subsidised": "CB7",
    }
    scenario_order = ["CB7_firms_subsidised_households_subsidised", "Baseline"]

    fig, ax = plt.subplots(figsize=(13, 8), dpi=150)
    for scenario in scenario_order:
        if scenario not in cpi_by_scenario:
            continue
        df = cpi_by_scenario[scenario]
        yearly_ma = df[["D_prices", "B05_prices", "C19_prices"]].rolling(window=4, min_periods=4).mean()
        for col in ["D_prices", "B05_prices", "C19_prices"]:
            line_style = scenario_styles.get(scenario, "-")
            scenario_label = scenario_names.get(scenario, scenario)
            ax.plot(
                yearly_ma.index,
                yearly_ma[col],
                linewidth=2.5,
                linestyle=line_style,
                color=color_map[col],
                label=f"{scenario_label} - {label_map[col]}",
            )

    ax.set_title("Median Price / Median CPI - Baseline vs CB7 (Yearly Moving Average)", fontsize=16, pad=14)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Median Price / Median CPI", fontsize=12)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax.legend(frameon=False, fontsize=11, ncol=2)
    ax.text(
        0.01,
        0.02,
        "Yearly moving average (4 data points)",
        transform=ax.transAxes,
        fontsize=11,
        color="#333333",
        bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.85, boxstyle="round,pad=0.3"),
    )
    fig.autofmt_xdate()
    fig.tight_layout()

    png_path = output_dir / "combined_median_prices_timeseries_cpi_relative_yearly_ma.png"
    try:
        fig.savefig(png_path, bbox_inches="tight")
        final_path = png_path
    except PermissionError:
        final_path = _fallback_output_path(png_path)
        fig.savefig(final_path, bbox_inches="tight")
        print(f"Output file was locked, wrote plot to fallback path: {final_path}")

    plt.close(fig)
    return final_path


def load_desnz_normalized(desnz_path: Path) -> pd.DataFrame:
    df = pd.read_csv(desnz_path)
    needed = ["Year", "electricity", "gas", "oil"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing DESNZ columns {missing} in {desnz_path}")

    out = df[needed].copy()
    out["Year"] = pd.to_numeric(out["Year"], errors="coerce")
    out = out.dropna(subset=["Year"])
    out["Year"] = out["Year"].astype(int)

    for col in ["electricity", "gas", "oil"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    base_year = 2014
    base = out.loc[out["Year"] == base_year, ["electricity", "gas", "oil"]]
    if base.empty:
        raise ValueError(f"DESNZ data does not contain base year {base_year}")
    base_vals = base.iloc[0]

    for col in ["electricity", "gas", "oil"]:
        out[col] = out[col] / base_vals[col]

    out["Date"] = pd.to_datetime(out["Year"].astype(str) + "-01-01", errors="coerce")
    out = out.dropna(subset=["Date"]).set_index("Date").sort_index()
    return out[["electricity", "gas", "oil"]]


def save_cb7_vs_desnz_plot(cb7_cpi: pd.DataFrame, desnz_norm: pd.DataFrame, output_dir: Path) -> Path:
    cb7_yearly = cb7_cpi[["D_prices", "B05_prices", "C19_prices"]].resample("YS").mean()
    cb7_yearly = cb7_yearly[(cb7_yearly.index.year >= 2014) & (cb7_yearly.index.year <= 2050)]
    desnz_yearly = desnz_norm[(desnz_norm.index.year >= 2014) & (desnz_norm.index.year <= 2050)]

    fig, ax = plt.subplots(figsize=(13, 8), dpi=150)
    color_map = {
        "electricity": "#1f77b4",
        "gas": "#ff7f0e",
        "oil": "#2ca02c",
    }
    cb7_map = {
        "electricity": "D_prices",
        "gas": "B05_prices",
        "oil": "C19_prices",
    }
    label_map = {
        "electricity": "Electricity",
        "gas": "Gas",
        "oil": "Oil",
    }

    for commodity in ["electricity", "gas", "oil"]:
        ax.plot(
            cb7_yearly.index,
            cb7_yearly[cb7_map[commodity]],
            linewidth=2.7,
            linestyle="-",
            color=color_map[commodity],
            label=f"CB7 - {label_map[commodity]}",
        )
        ax.plot(
            desnz_yearly.index,
            desnz_yearly[commodity],
            linewidth=2.7,
            linestyle=":",
            color=color_map[commodity],
            label=f"DESNZ - {label_map[commodity]}",
        )

    ax.set_title("CB7 vs DESNZ (CPI-relative, normalized to 2014) - 2014 to 2050", fontsize=16, pad=14)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Index (2014 = 1)", fontsize=12)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax.legend(frameon=False, fontsize=11, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()

    png_path = output_dir / "cb7_vs_desnz_prices_2014_2050.png"
    try:
        fig.savefig(png_path, bbox_inches="tight")
        final_path = png_path
    except PermissionError:
        final_path = _fallback_output_path(png_path)
        fig.savefig(final_path, bbox_inches="tight")
        print(f"Output file was locked, wrote plot to fallback path: {final_path}")

    plt.close(fig)
    return final_path


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cpi_relative_by_scenario: dict[str, pd.DataFrame] = {}

    for scenario in SCENARIOS:
        scenario_dir = args.data_root / scenario
        if not scenario_dir.exists():
            raise FileNotFoundError(f"Scenario folder not found: {scenario_dir}")

        median_df = build_scenario_median_dataframe(scenario_dir)

        # Save absolute-normalized CSV and plot
        csv_out = args.output_dir / f"{scenario}_median_prices.csv"
        try:
            median_df.to_csv(csv_out, index_label="Date")
            csv_final = csv_out
        except PermissionError:
            csv_final = _fallback_output_path(csv_out)
            median_df.to_csv(csv_final, index_label="Date")
            print(f"Output file was locked, wrote CSV to fallback path: {csv_final}")

        png_final = save_plot(median_df, scenario, args.output_dir)
        print(f"Created median dataframe: {csv_final}")
        print(f"Created plot: {png_final}")

        # Compute and save CPI-relative chart and CSV
        cpi_relative = median_df[["D_prices", "B05_prices", "C19_prices"]].div(median_df["Global_CPI"], axis=0)
        cpi_csv_out = args.output_dir / f"{scenario}_median_prices_cpi_relative.csv"
        try:
            cpi_relative.to_csv(cpi_csv_out, index_label="Date")
            cpi_csv_final = cpi_csv_out
        except PermissionError:
            cpi_csv_final = _fallback_output_path(cpi_csv_out)
            cpi_relative.to_csv(cpi_csv_final, index_label="Date")
            print(f"Output file was locked, wrote CPI-relative CSV to fallback path: {cpi_csv_final}")

        cpi_png_final = save_plot(cpi_relative, scenario, args.output_dir, suffix="_cpi_relative")
        print(f"Created CPI-relative dataframe: {cpi_csv_final}")
        print(f"Created CPI-relative plot: {cpi_png_final}")
        cpi_relative_by_scenario[scenario] = cpi_relative

    if len(cpi_relative_by_scenario) >= 2:
        combined_plot = save_combined_cpi_plot(cpi_relative_by_scenario, args.output_dir)
        print(f"Created combined CPI-relative plot: {combined_plot}")
        combined_ma_plot = save_combined_cpi_yearly_ma_plot(cpi_relative_by_scenario, args.output_dir)
        print(f"Created combined CPI-relative yearly moving-average plot: {combined_ma_plot}")

    if "CB7_firms_subsidised_households_subsidised" in cpi_relative_by_scenario:
        if not args.desnz_path.exists():
            raise FileNotFoundError(f"DESNZ file not found: {args.desnz_path}")
        desnz_norm = load_desnz_normalized(args.desnz_path)
        cb7_vs_desnz_plot = save_cb7_vs_desnz_plot(
            cpi_relative_by_scenario["CB7_firms_subsidised_households_subsidised"],
            desnz_norm,
            args.output_dir,
        )
        print(f"Created CB7 vs DESNZ comparison plot: {cb7_vs_desnz_plot}")

    print(f"All outputs written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
