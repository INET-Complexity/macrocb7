import os

from macro_data.configuration_utils import default_data_configuration
from macro_data import DataWrapper

#Path to raw data
local_raw_data_path = os.path.expandvars("/media/marves/ABM_DATA/oxford/inet/raw_data")
local_save_path = os.path.expandvars("/home/marves/code/oxford/MACROABM/dev/output/processed_data_main.pkl")

data_config = default_data_configuration(
    countries=["FRA", "GBR"],
    proxy_country_dict={"GBR": "FRA"}  # Use France as proxy for non-EU countries
) #replace with the desired countries
 
# the data_config can be modified
 
creator = DataWrapper.from_config(
        configuration=data_config, raw_data_path=local_raw_data_path, single_hfcs_survey=False
    )
# Save processed data
creator.save(local_save_path)