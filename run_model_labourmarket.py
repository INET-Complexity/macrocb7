import os

from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration
from macromodel.configurations import SimulationConfiguration, CountryConfiguration
from macromodel.simulation import Simulation

synthetic_data = True
# Path to data
local_save_path = os.path.expandvars("/home/marves/code/oxford/MACROABM/dev/output/")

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
)

# Load preprocessed data
data = DataWrapper.init_from_pickle(os.path.join(local_save_path, "processed_data_labourmarket.pkl"))

# Configure country-specific parameters
country_configurations = {"GBR": CountryConfiguration(), "FRA": CountryConfiguration()}

# Create simulation configuration
configuration = SimulationConfiguration(country_configurations=country_configurations, t_max=20, seed=2024)  # Number of time steps

# Initialize simulation
model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)

# Run simulation and save results
model.run()

model.save(local_save_path, "model_branch_labourmarket.h5")  # Save full model
