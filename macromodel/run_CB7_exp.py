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
    # {
    #     "ccc": False,
    #     "firms_CAPEX": None,
    #     "firms_energy": None,
    #     "firms_subsidy": None,
    #     "hh_CAPEX": None,
    #     "hh_energy": None,
    #     "hh_subsidy": None,
    # },
    ######### All CB7 hooks #########
    # CB7_firms_unsub_hh_unsub
    {
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": True,
        "firms_subsidy": True,
        "hh_CAPEX": True,
        "hh_energy": True,
        "hh_subsidy": True,
    },
    # CB7_firms_unsub_hh_sub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": True,
    #     "firms_energy": True,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": True,
    #     "hh_energy": True,
    #     "hh_subsidy": True,
    # },
    # # CB7_firms_sub_hh_unsub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": True,
    #     "firms_energy": True,
    #     "firms_subsidy": True,
    #     "hh_CAPEX": True,
    #     "hh_energy": True,
    #     "hh_subsidy": False,
    # },
    # # CB7_firms_sub_hh_sub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": True,
    #     "firms_energy": True,
    #     "firms_subsidy": True,
    #     "hh_CAPEX": True,
    #     "hh_energy": True,
    #     "hh_subsidy": True,
    # },
]
new_experiments = [
    ######### Individual Mechanisms #########
    # # firm_CAPEX_unsub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": True,
    #     "firms_energy": False,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": False,
    #     "hh_energy": False,
    #     "hh_subsidy": False,
    # },
    # # firm_CAPEX_sub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": True,
    #     "firms_energy": False,
    #     "firms_subsidy": True,
    #     "hh_CAPEX": False,
    #     "hh_energy": False,
    #     "hh_subsidy": False,
    # },
    # # hh_CAPEX_unsub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": False,
    #     "firms_energy": False,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": True,
    #     "hh_energy": False,
    #     "hh_subsidy": False,
    # },
    # # hh_CAPEX_sub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": False,
    #     "firms_energy": False,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": True,
    #     "hh_energy": False,
    #     "hh_subsidy": True,
    # },
    # # firms_energy
    # {
    #     "ccc": True,
    #     "firms_CAPEX": False,
    #     "firms_energy": True,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": False,
    #     "hh_energy": False,
    #     "hh_subsidy": False,
    # },
    # # hh_energy
    # {
    #     "ccc": True,
    #     "firms_CAPEX": False,
    #     "firms_energy": False,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": False,
    #     "hh_energy": True,
    #     "hh_subsidy": False,
    # },
    # ######### Pairwise #########
    # # firms_shocks_sub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": True,
    #     "firms_energy": True,
    #     "firms_subsidy": True,
    #     "hh_CAPEX": False,
    #     "hh_energy": False,
    #     "hh_subsidy": False,
    # },
    # # firms_shocks_unsub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": True,
    #     "firms_energy": True,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": False,
    #     "hh_energy": False,
    #     "hh_subsidy": False,
    # },
    # # hh_shocks_sub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": False,
    #     "firms_energy": False,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": True,
    #     "hh_energy": True,
    #     "hh_subsidy": True,
    # },
    # # hh_shocks_unsub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": False,
    #     "firms_energy": False,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": True,
    #     "hh_energy": True,
    #     "hh_subsidy": False,
    # },
    # # CAPEX_shocks_sub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": True,
    #     "firms_energy": False,
    #     "firms_subsidy": True,
    #     "hh_CAPEX": True,
    #     "hh_energy": False,
    #     "hh_subsidy": True,
    # },
    # # CAPEX_shocks_unsub
    # {
    #     "ccc": True,
    #     "firms_CAPEX": True,
    #     "firms_energy": False,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": True,
    #     "hh_energy": False,
    #     "hh_subsidy": False,
    # },
    # # energy_shocks
    # {
    #     "ccc": True,
    #     "firms_CAPEX": False,
    #     "firms_energy": True,
    #     "firms_subsidy": False,
    #     "hh_CAPEX": False,
    #     "hh_energy": True,
    #     "hh_subsidy": False,
    # },
]

################################### Folders ###################################
# New folder location where raw_results, processed_results, plots will be saved
results_folder = "dev/results/test"


################################### Pickle file name ###################################
# Either reference an existing pkl file in data_path / processed_data
# pkl_name = "GBR.pkl"
data_path = ""
pkl_name = "GBR_ONS.pkl"

################################### Run Experiments ###################################

if __name__ == "__main__":
    for exp in original_experiments:
        parallel_run(
            runs=900,
            t_max=125,  # 2014 Q1 - 2050 Q4
            results_path=results_folder,
            data_path=data_path,
            pkl_name=pkl_name,
            **exp,
        )
    # for exp in new_experiments:
    #     parallel_run(
    #         runs=500,
    #         t_max=148,  # 2014 Q1 - 2050 Q4
    #         results_path=results_folder,
    #         data_path=data_path,
    #         pkl_name=pkl_name,
    #         **exp,
    #     )

    # plot_results(results_folder)
