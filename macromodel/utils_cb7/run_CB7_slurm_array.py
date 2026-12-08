"""Run one CB7 experiment selected by a SLURM array task index."""

import argparse
from pathlib import Path

from macromodel import parallel_run

EXPERIMENTS = [
    ######### Baseline #########
    {
        "name": "Baseline",
        "ccc": False,
        "firms_CAPEX": None,
        "firms_energy": None,
        "firms_subsidy": None,
        "hh_CAPEX": None,
        "hh_energy": None,
        "hh_subsidy": None,
    },
    ######### All CB7 hooks #########
    {
        "name": "CB7_firms_unsub_hh_unsub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": False,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": False,
    },
    {
        "name": "CB7_firms_unsub_hh_sub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": False,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": True,
    },
    {
        "name": "CB7_firms_sub_hh_unsub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": True,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": False,
    },
    {
        "name": "CB7_firms_sub_hh_sub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": True,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": True,
    },
    ######### Exports sensitivity #########
    {
        "name": "CB7_unsub_ff_export_phaseout",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": False,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": False,
        "fossil_fuel_export_phaseout": True,
    },
    {
        "name": "CB7_firms_unsub_hh_sub_ff_export_phaseout",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": False,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": True,
        "fossil_fuel_export_phaseout": True,
    },
    {
        "name": "CB7_firms_sub_hh_unsub_ff_export_phaseout",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": True,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": False,
        "fossil_fuel_export_phaseout": True,
    },
    {
        "name": "CB7_sub_ff_export_phaseout",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": True,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": True,
        "fossil_fuel_export_phaseout": True,
    },
    ######### Individual hooks #########
    {
        "name": "firms_CAPEX_unsub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": False,
        "firms_subsidy": False,
        "hh_CAPEX": False,
        "hh_energy": False,
        "hh_subsidy": False,
    },
    {
        "name": "firms_CAPEX_sub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": False,
        "firms_subsidy": True,
        "hh_CAPEX": False,
        "hh_energy": False,
        "hh_subsidy": False,
    },
    {
        "name": "hh_CAPEX_unsub",
        "ccc": True,
        "firms_CAPEX": False,
        "firms_energy": False,
        "firms_subsidy": False,
        "hh_CAPEX": True,
        "hh_energy": False,
        "hh_subsidy": False,
    },
    {
        "name": "hh_CAPEX_sub",
        "ccc": True,
        "firms_CAPEX": False,
        "firms_energy": False,
        "firms_subsidy": False,
        "hh_CAPEX": True,
        "hh_energy": False,
        "hh_subsidy": True,
    },
    {
        "name": "firms_energy",
        "ccc": True,
        "firms_CAPEX": False,
        "firms_energy": True,
        "firms_subsidy": False,
        "hh_CAPEX": False,
        "hh_energy": False,
        "hh_subsidy": False,
    },
    {
        "name": "hh_energy",
        "ccc": True,
        "firms_CAPEX": False,
        "firms_energy": False,
        "firms_subsidy": False,
        "hh_CAPEX": False,
        "hh_energy": True,
        "hh_subsidy": False,
    },
    {
        "name": "fossil_fuel_export_phaseout",
        "ccc": True,
        "firms_CAPEX": False,
        "firms_energy": False,
        "firms_subsidy": False,
        "hh_CAPEX": False,
        "hh_energy": False,
        "hh_subsidy": False,
        "fossil_fuel_export_phaseout": True,
    },
    ######### Pairwise #########
    {
        "name": "firms_shocks_sub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": True,
        "hh_CAPEX": False,
        "hh_energy": False,
        "hh_subsidy": False,
    },
    {
        "name": "firms_shocks_unsub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": False,
        "hh_CAPEX": False,
        "hh_energy": False,
        "hh_subsidy": False,
    },
    {
        "name": "hh_shocks_sub",
        "ccc": True,
        "firms_CAPEX": False,
        "firms_energy": False,
        "firms_subsidy": False,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": True,
    },
    {
        "name": "hh_shocks_unsub",
        "ccc": True,
        "firms_CAPEX": False,
        "firms_energy": False,
        "firms_subsidy": False,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": False,
    },
    {
        "name": "CAPEX_shocks_firms_sub_hh_sub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": False,
        "firms_subsidy": True,
        "hh_CAPEX": True,
        "hh_energy": False,
        "hh_subsidy": True,
    },
    {
        "name": "CAPEX_shocks_firms_unsub_hh_unsub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": False,
        "firms_subsidy": False,
        "hh_CAPEX": True,
        "hh_energy": False,
        "hh_subsidy": False,
    },
    {
        "name": "energy_shocks",
        "ccc": True,
        "firms_CAPEX": False,
        "firms_energy": True,
        "firms_subsidy": False,
        "hh_CAPEX": False,
        "hh_energy": True,
        "hh_subsidy": False,
    },
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_FOLDER = PROJECT_ROOT / "inet-macro-dev" / "output" / "WAS_CB7_saving"  # Update this path as needed
DATA_PATH = PROJECT_ROOT / "inet-macro-dev" / "data"
PKL_NAME = "data_GBR_2019_sav.pkl"
RUNS = 20  # Number of runs for each experiment


def run_experiment(
    experiment_index: int,
    results_folder: Path = RESULTS_FOLDER,
    data_path: Path = DATA_PATH,
    pkl_name: str = PKL_NAME,
    runs: int = RUNS,
) -> None:
    if not 0 <= experiment_index < len(EXPERIMENTS):
        raise ValueError(
            f"Experiment index {experiment_index} is out of range " f"(expected 0-{len(EXPERIMENTS) - 1})."
        )

    experiment = EXPERIMENTS[experiment_index]
    experiment_name = experiment["name"]
    experiment_kwargs = {key: value for key, value in experiment.items() if key != "name"}

    print(f"Running experiment {experiment_index}: {experiment_name}", flush=True)
    parallel_run(
        runs=runs,
        t_max=128,
        results_path=results_folder,
        data_path=data_path,
        pkl_name=pkl_name,
        **experiment_kwargs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CB7 experiment selected by a SLURM array task.")
    parser.add_argument(
        "experiment_index",
        type=int,
        help=f"Experiment index, from 0 to {len(EXPERIMENTS) - 1}.",
    )
    parser.add_argument(
        "--results-folder",
        type=Path,
        default=RESULTS_FOLDER,
        help=f"Folder for simulation results (default: {RESULTS_FOLDER}).",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DATA_PATH,
        help=f"Folder containing the input data (default: {DATA_PATH}).",
    )
    parser.add_argument(
        "--pkl-name",
        default=PKL_NAME,
        help=f"Input pickle filename (default: {PKL_NAME}).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=RUNS,
        help=f"Number of runs for the experiment (default: {RUNS}).",
    )
    args = parser.parse_args()
    run_experiment(
        args.experiment_index,
        results_folder=args.results_folder,
        data_path=args.data_path,
        pkl_name=args.pkl_name,
        runs=args.runs,
    )


if __name__ == "__main__":
    main()
