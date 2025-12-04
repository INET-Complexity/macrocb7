import os

from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration
from macromodel.configurations import CountryConfiguration, SimulationConfiguration
from macromodel.simulation import Simulation

#Path to raw data
local_raw_data_path = os.path.expandvars("/media/marves/ImgBackup/oxford/inet/raw_data")
local_save_path = os.path.expandvars("/home/$USER/code/oxford/MACROABM/dev/output/processed_data_main_seed.pkl")

# Configure data preprocessing
data_config = default_data_configuration(
    countries=["FRA", "GBR"],
    proxy_country_dict={"GBR": "FRA"} ,  # Use France as proxy for non-EU countries
    seed=2024
)

# Create DataWrapper instance
creator = DataWrapper.from_config(
    configuration=data_config,
    raw_data_path=local_raw_data_path,
    single_hfcs_survey=True  # Use single survey for household finance data
)

# Save processed data
creator.save(local_save_path)
