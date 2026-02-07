import os
from pathlib import Path

from macro_data import DataWrapper
from macromodel.configurations import CountryConfiguration, SimulationConfiguration
# from macromodel.mc_runs import run_parallel_simulations
from macromodel.simulation import Simulation
from macromodel.utils.prehooks import create_cons_weights_shock_hook

# Path to data
local_save_path = os.path.expandvars("/home/marves/code/oxford/MACROABM/dev/output/")


# Load preprocessed data
data = DataWrapper.init_from_pickle(os.path.join(local_save_path, "processed_data_aggregate_industries_false.pkl"))

# Configure country-specific parameters
n_industries = data.n_industries
print(f"Number of industries: {n_industries}")

# configurations for CAN
country_configurations = {
    "GBR": CountryConfiguration.n_industry_default(n_industries=n_industries),
    "FRA": CountryConfiguration.n_industry_default(n_industries=n_industries),
}

# Create simulation configuration
configuration = SimulationConfiguration(country_configurations=country_configurations, t_max=20)  # Number of time steps

local_save_path = Path("/home/marves/code/oxford/MACROABM/dev/output/")
model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)
hook = create_cons_weights_shock_hook(
    country_codes=["FRA"],
    industry_up_list=["D"],
    industry_down_list=["C16"],
    up_magnitude=0.1,
    down_magnitude=0.1,
    target_year=2015,
    target_month=1,
)

model.prehooks.append(hook)

model.run()
# model.shallow_hdf_save(save_dir=local_save_path, file_name="X-simulation_results_main_seed_x")

# n_runs = 2  # Number of parallel runs
# run_parallel_simulations(data, configuration, local_save_path, target_country="GBR", n_runs=n_runs)
