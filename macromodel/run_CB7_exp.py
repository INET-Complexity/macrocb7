"""
Script to run Baseline & CB7 scenarios with 4 different subsidy set ups.
Must have up to date firms_energy_linear_transition_v1.csv for generating firms_energy shock.
Update with own results folder & data path
If data already generated give pkl name that can be found in data_path / processed_data
"""

from macromodel import parallel_run, produce_plots

experiments = [
    {"ccc": False, "firms_subsidy": None, "hh_subsidy": None},  # Baseline
    {"ccc": True, "firms_subsidy": False, "hh_subsidy": False},  # CB7 unsubsidised
    {"ccc": True, "firms_subsidy": False, "hh_subsidy": True},  # CB7 fully subsidised
    {"ccc": True, "firms_subsidy": True, "hh_subsidy": False},  # CB7 firms subsidised
    {"ccc": True, "firms_subsidy": True, "hh_subsidy": True},  # CB7 hh subsidised
]

# UPDATE:
results_folder = "dev/results/CCC"
data_path = "dev/data"

if __name__ == "__main__":
    for exp in experiments:
        parallel_run(
            runs=500,
            t_max=148,  # 2014 Q1 - 2050 Q4
            results_path=results_folder,
            data_path=data_path,
            **exp,
        )

    produce_plots(results_folder)
