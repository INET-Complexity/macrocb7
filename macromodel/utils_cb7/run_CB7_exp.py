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

MUST HAVE: up to date firms_energy_transition_updated.csv for generating firms_energy shock.

Update with own results folder & data path
If data already generated give pkl name that can be found in data_path / processed_data
"""

from pathlib import Path

from macro_data import DataWrapper
from macro_data.configuration_utils_cb7 import default_data_configuration
from macromodel import parallel_run

################################### Experiment kwargs ###################################

experiments = [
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
    {
        "name": "firm_CAPEX_unsub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": False,
        "firms_subsidy": False,
        "hh_CAPEX": False,
        "hh_energy": False,
        "hh_subsidy": False,
    },
    {
        "name": "firm_CAPEX_sub",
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
        "name": "CAPEX_shocks_sub",
        "ccc": True,
        "firms_CAPEX": True,
        "firms_energy": False,
        "firms_subsidy": True,
        "hh_CAPEX": True,
        "hh_energy": False,
        "hh_subsidy": True,
    },
    {
        "name": "CAPEX_shocks_unsub",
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

################################### Folders ###################################
# New folder location where raw_results, processed_results, plots will be saved
results_folder = "dev/results/test"

# Existing folder containing raw_data folder and optional processed_data folder with pkl
# <data_path>/raw_data must contain CCC data folder with up to date firms_energy_transition_updated.csv
data_path = ""

pkl_name = "proxy_GBR.pkl"


if __name__ == "__main__":
    for exp in experiments:
        parallel_run(
            runs=500,
            t_max=148,  # 2014 Q1 - 2050 Q4
            results_path=results_folder,
            data_path=data_path,
            pkl_name=pkl_name,
            **exp,
        )
