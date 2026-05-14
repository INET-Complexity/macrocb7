"""
Script to run Baseline & CB7 scenarios with 4 different subsidy set ups.
Must have up to date firms_energy_linear_transition_v1.csv for generating firms_energy shock.
Update with own results folder & data path
If data already generated give pkl name that can be found in data_path / processed_data
"""

from pathlib import Path

from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration
from macromodel import parallel_run

################################### Experiment kwargs ###################################

experiments = [
    {"ccc": False, "firms_subsidy": None, "hh_subsidy": None},  # Baseline
    {"ccc": True, "firms_subsidy": False, "hh_subsidy": False},  # CB7 unsubsidised
    {"ccc": True, "firms_subsidy": False, "hh_subsidy": True},  # CB7 fully subsidised
    {"ccc": True, "firms_subsidy": True, "hh_subsidy": False},  # CB7 firms subsidised
    {"ccc": True, "firms_subsidy": True, "hh_subsidy": True},  # CB7 hh subsidised
]

################################### Folders ###################################
# New folder location where raw_results, processed_results, plots will be saved
results_folder = "dev/results/test"

# Existing folder containing raw_data folder and optional processed_data folder with pkl
# <data_path>/raw_data must contain CCC data folder with up to date firms_energy_linear_transition_v1.csv
data_path = "dev/data"

################################### Pickle file name ###################################
# Either reference an existing pkl file in data_path / processed_data
# pkl_name = "GBR.pkl"

# Or generate a new pkl file and save to data_path / processed_data
data_config = default_data_configuration(
    seed=42, time_unit=3, countries=["GBR"], proxy_country_dict={"GBR": "FRA"}, aggregate_industries=False
)

datawrapper = DataWrapper.from_config(configuration=data_config, raw_data_path=Path(data_path) / "raw_data")

pkl_name = "GBR.pkl"

datawrapper.save(path=Path(data_path) / "processed_data" / pkl_name)

################################### Run Experiments ###################################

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
