import pickle
from pathlib import Path

import numpy as np
import torch

from macro_data import DataWrapper
from macrocalib.sampler import Sampler
from macrocalib.sampler.sampler import process_runs
from macromodel.configurations import SimulationConfiguration, CountryConfiguration
from macromodel.simulation import Simulation


def prior_sampler(n_samples: int):
    return prior_distribution.sample((n_samples,)).numpy()  # type: ignore

def configuration_updater(configuration: SimulationConfiguration, theta: np.ndarray) -> SimulationConfiguration:
    return configuration

def observer(model: Simulation) -> np.ndarray:
    return np.array([0, 0, 0, 0, 0])

from sbi.utils import BoxUniform

if __name__ == "__main__":
    # Parameters:
    # hiring_speed
    # firing_speed 
    # random_firing_probability 
    # chi_H (consider_labour_inputs on target production) 

    prior_distribution = BoxUniform(
        low=torch.tensor([0, 0, 0, -4, -4]),
        high=torch.tensor([1, 1, 1, -1, -1]),
    )

# Load preprocessed data
data = DataWrapper.init_from_pickle("")

# Configure country-specific parameters
country_configurations = {
    "FRA": CountryConfiguration(),
    "GBR": CountryConfiguration()
}

# Create simulation configuration
configuration = SimulationConfiguration(
    country_configurations=country_configurations,
    t_max=  5 # Number of time steps
)

# Initialize simulation
model = Simulation.from_datawrapper(
    datawrapper=data,
    simulation_configuration=configuration
)

sampler = Sampler(
    simulation_configuration=configuration,
    datawrapper=data,
    n_cores=4,
    configuration_updater=configuration_updater,
    observer=observer,
)

runs_dict = sampler.core_run(n_runs=5, prior=prior_sampler)

process_runs(runs_dict)

save_path = Path("")
with open(save_path, "wb") as f:
    pickle.dump(runs_dict, f)