import logging

from macro_data import DataWrapper
from macromodel.configurations import CountryConfiguration, SimulationConfiguration
from macromodel.simulation import Simulation
from macromodel.util.shallow_output import LabourMarketRecorder

logger = logging.getLogger(__name__)

data = DataWrapper.init_from_pickle("/processed_data/GBR_initial_data_2014.pkl")

# Get the number of industries from the data
n_industries = data.n_industries

# Configure country-specific parameters with correct number of industries
country_configurations = {
    "FRA": CountryConfiguration.n_industry_default(n_industries=n_industries),
    "GBR": CountryConfiguration.n_industry_default(n_industries=n_industries)
}
# Create simulation configuration
configuration = SimulationConfiguration(
    country_configurations=country_configurations,
    t_max=10,  # Number of time steps
    # seed=2
)

# Initialize simulation
model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)

recorder = LabourMarketRecorder(
    country_code="FRA",
    output_path="FRA_ABM_labour_market.npy",
)

model.posthooks.append(recorder)



model.run()
logger.info("Labour market simulation completed. Saved to %s", recorder.saved_path)
