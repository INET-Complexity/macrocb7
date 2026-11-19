"""Generate summary tables for the scenario-comparison bar charts.

The tables use the same data preparation as ``results_processing_plot.py``:
each seed is averaged within a carbon-budget period, then the median, 10th
percentile, and 90th percentile are calculated across seeds.

Usage:
    python -m macromodel.utils_cb7.results_processing_tables RESULTS_FOLDER
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from macromodel.utils_cb7.results_processing_plot import (
    agg_by_cb_periods,
    plot_filename,
    read_all_experiments,
    readable_scenario_name,
    relative_runs_by_scenario,
    resolve_results_dirs,
)


def _summary_table(scenarios_data: dict[str, pd.DataFrame], var_name: str) -> pd.DataFrame:
    """Return one summary table in the same order as the comparison chart."""
    scenario_order = list(scenarios_data)
    combined = pd.concat(
        [
            data.loc[:, [("Global", var_name)]]
            for data in scenarios_data.values()
        ],
        keys=[readable_scenario_name(scenario) for scenario in scenario_order],
        names=["Scenario", "Seed", "Carbon Budget Period"],
    )
    combined.columns = pd.Index(["value"])
    values = combined.reset_index()

    return (
        values.groupby(["Scenario", "Carbon Budget Period"], sort=False)["value"]
        .agg(
            median="median",
            q10=lambda values: values.quantile(0.10),
            q90=lambda values: values.quantile(0.90),
        )
        .reset_index()
    )


def _comparison_groups(
    relative_scenarios_by_period: dict[str, pd.DataFrame],
) -> dict[str, dict[str, pd.DataFrame]]:
    """Return the three scenario groups used by ``produce_plots``."""
    return {
        "CB7_ff_export_phaseout": {
            scenario: data
            for scenario, data in relative_scenarios_by_period.items()
            if scenario.startswith("CB7") and scenario.endswith("_ff_export_phaseout")
        },
        "CB7_no_ff_export_phaseout": {
            scenario: data
            for scenario, data in relative_scenarios_by_period.items()
            if scenario.startswith("CB7") and not scenario.endswith("_ff_export_phaseout")
        },
        "all_scenarios": relative_scenarios_by_period,
    }


def generate_summary_tables(results_folder: str | Path, output_folder: str | Path | None = None) -> int:
    """Write one CSV table for every scenario-comparison variable."""
    results_folder = Path(results_folder)
    data_folder, plot_root = resolve_results_dirs(results_folder)
    if not data_folder.exists():
        raise FileNotFoundError(f"Could not find results folder: {data_folder}")

    scenario_data = read_all_experiments(data_folder)
    if not scenario_data:
        raise ValueError(f"No experiment data found in {data_folder}")

    relative_scenarios = relative_runs_by_scenario(scenario_data)
    relative_scenarios_by_period = {
        scenario: agg_by_cb_periods(data)
        for scenario, data in relative_scenarios.items()
    }
    if not relative_scenarios_by_period:
        raise ValueError(f"No relative scenario data found in {data_folder}")

    global_cols = [
        var_name
        for var_level, var_name in next(iter(relative_scenarios_by_period.values())).columns
        if var_level == "Global"
    ]
    output_root = (
        Path(output_folder)
        if output_folder is not None
        else plot_root / "tables" / "scenario_comparison_bars"
    )

    tables_written = 0
    for group_name, scenarios_data in _comparison_groups(relative_scenarios_by_period).items():
        if not scenarios_data:
            continue
        group_folder = output_root / group_name
        group_folder.mkdir(parents=True, exist_ok=True)
        for var_name in global_cols:
            table = _summary_table(scenarios_data, var_name)
            table.to_csv(group_folder / plot_filename(var_name).replace(".png", ".csv"), index=False)
            tables_written += 1

    print(f"Wrote {tables_written} summary tables to {output_root}")
    return tables_written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_folder", help="Results root or raw_results directory")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory (default: <results root>/tables/scenario_comparison_bars)",
    )
    args = parser.parse_args()
    generate_summary_tables(args.results_folder, args.output)


if __name__ == "__main__":
    main()
