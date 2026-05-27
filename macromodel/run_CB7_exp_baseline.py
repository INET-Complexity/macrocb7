"""
Script to run CCC shock experiments:
    - Baseline
    - mechanism-by-mechanism: A1, A2, B1, B2, C, D
    - mechanism pairs:
        - CAPEX only (with subsidy options): A<1|2> & B<1|2>
        - energy only: C & D
        - firms only (with subsidy options): A<1|2> & C
        - households only (with subsidy options): B<1|2> & D
    - CB7 full scenario with different subsidy arrangements: A<1|2> & B<1|2> & C & D

MUST HAVE: up to date firms_energy_linear_transition_v1.csv for generating firms_energy shock.

Update with own results folder & data path
If data already generated give pkl name that can be found in data_path / processed_data
"""

from pathlib import Path

from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration
from macromodel import parallel_run, plot_results

################################### Experiment kwargs ###################################

original_experiments = [
    ######### Baseline #########
    {
        "ccc": False,
        "firms_CAPEX": None,
        "firms_energy": None,
        "firms_subsidy": None,
        "hh_CAPEX": None,
        "hh_energy": None,
        "hh_subsidy": None,
    }
]


################################### Folders ###################################
# New folder location where raw_results, processed_results, plots will be saved
results_folder = "dev/results/test"

# Existing folder containing raw_data folder and optional processed_data folder with pkl
# <data_path>/raw_data must contain CCC data folder with up to date firms_energy_linear_transition_v1.csv

################################### Pickle file name ###################################
# Either reference an existing pkl file in data_path / processed_data
# pkl_name = "GBR.pkl"

# Or generate a new pkl file and save to data_path / processed_data

data_path = "/"
pkl_name = "GBR_ONS.pkl"

################################### Run Experiments ###################################

if __name__ == "__main__":

    for exp in original_experiments:
        parallel_run(
            runs=1,
            t_max=10,  # 2014 Q1 - 2050 Q4
            results_path=results_folder,
            data_path=data_path,
            pkl_name=pkl_name,
            **exp,
        )

    # plot_results(results_folder)
