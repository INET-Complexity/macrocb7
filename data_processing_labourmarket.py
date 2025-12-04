import os

from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration

synthetic_data = True
# Path to raw data
local_raw_data_path = os.path.expandvars("/media/marves/ABM_DATA/oxford/inet/raw_data")
local_save_path = os.path.expandvars("/home/marves/code/oxford/MACROABM/dev/output/processed_data_labourmarket.pkl")

# Specify dataset information
dataset_info = {
    "dataset_name": "simulation",
    "use_compustat": False,
    "use_disagg_can_2014_reader": False,
    "single_hfcs_survey": True,  # Whether to use a single Household Finance and Consumption Survey.
    "single_icio_survey": True,  #  Whether to use a single Inter-Country Input-Output table
}

configuration_info = {"purpose": "simulation", "author": "INET"}

# Configure data preprocessing
data_config = default_data_configuration(
    countries=["FRA", "GBR"],
    proxy_country_dict={"GBR": "FRA"},  # Use France as proxy for non-EU countries
    dataset_info=dataset_info,
    configuration_info=configuration_info,
    seed=2024
)

# Create DataWrapper instance
creator = DataWrapper.from_config(
    configuration=data_config, raw_data_path=local_raw_data_path, dataset_info=dataset_info
)
# Save processed data
creator.save(local_save_path)
