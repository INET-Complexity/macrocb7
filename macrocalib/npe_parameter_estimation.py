"""
According to the paper, the parameters to estimate are:
  "Demand adjustment speed on firm growth (phi_F_Q)",
  "Influence of demand-pull inflation on prices (phi_DP)",
  "Influence of cost-push inflation on prices (phi_CP)",
  "Target inventory-to-production fraction (phi_StY)",
  "Influence of labour inputs on target production (chi_H)",
  "Influence of intermediate inputs on target production (chi_M)",
  "Influence of capital inputs on target production (chi_K)",
"""
from pathlib import Path

import numpy as np
import torch
from sbi.analysis import pairplot
from sbi.analysis.plot import plt
from sbi.utils import BoxUniform

from macro_data.data_wrapper import DataWrapper
from macro_data.util.timeseries_generation import create_observed_data
from macrocalib.configuration_updater import PAPER_PARAMETER_NAMES, configuration_updater
from macrocalib.observers import observer_all_markets
from macrocalib.sampler import Sampler, PriorSampler
from macrocalib.training.train import training_pipeline
from macromodel.configurations import SimulationConfiguration, CountryConfiguration

# 1. Define:
# List of parameters to estimate
# Countries to include in the simulation
# Proxy dictionary for countries without data
# Reference year
# Data paths
# Number of runs for training

paper_parameters = list(PAPER_PARAMETER_NAMES)

countries=["GBR"]  # Countries to include in the simulation
#France is the proxy for the UK, as it has more complete data. The UK is the main country of interest, but we use France as a proxy to fill in missing data.
proxy = {"GBR": "FRA"}  # Proxy dictionary for countries without data
reference_abm_start = 2017  # Reference year for the simulation
reference_abm_end = 2018  # End year for the simulation

#2. Define the prior distributions for each parameter


prior_low = torch.tensor([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
prior_high = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
prior_distributions = [BoxUniform(low=prior_low, high=prior_high)]
prior_limits = torch.stack((prior_low, prior_high), dim=1)

base = ""
raw_data_path = Path(base) / "raw_data"
processed_data_path = Path(base) / "processed_data"
output_path = Path(base) / "output"


#3. Set the ABM initialisation path

abm_initialisation_file = processed_data_path / f"{countries[0]}_abm_initialisation_{reference_abm_start}.pkl"
# if not os.path.exists(abm_initialisation_file):
#     abm_initialisation_file = run_preprocessing(
#         reference_year=reference_abm_start,
#         raw_data_path=raw_data_path,
#         output_path=abm_initialisation_file,
#         countries=countries,
#         proxy=proxy
#     )
#     print(f"ABM initialisation file created at: {abm_initialisation_file}")

# # #
# # # # 4. Define the model configuration
def calculate_num_quarterly_steps(start_year: int, end_year: int) -> int:
    """Calculate the number of quarterly steps between two years."""
    return (end_year - start_year + 1) * 4

t_max = calculate_num_quarterly_steps(reference_abm_start, reference_abm_end)

data = DataWrapper.init_from_pickle(abm_initialisation_file)

# Get the number of industries from the data`
n_industries = data.n_industries

# Configure country-specific parameters with correct number of industries
country_configurations = {
    "GBR": CountryConfiguration.n_industry_default(n_industries=n_industries),
}
# Create simulation configuration
configuration = SimulationConfiguration(
    country_configurations=country_configurations,
    t_max=t_max,  # Number of time steps
    seed=42
)


# 5. Create a Sampler and a PriorSampler
simulation_configuration = configuration
datawrapper = data
n_cores = 2
configuration_updater = configuration_updater
observer = observer_all_markets.observe

def sample_prior(n_samples: int) -> np.ndarray:
    """Draw parameter vectors from the paper-parameter prior."""
    if n_samples < 0:
        raise ValueError("n_samples must be non-negative.")
    return prior_distributions[0].sample((n_samples,)).detach().cpu().numpy()


prior_sampler: PriorSampler = sample_prior


sampler = Sampler(
    simulation_configuration=simulation_configuration,
    datawrapper=datawrapper,
    n_cores=n_cores,
    configuration_updater=configuration_updater,
    observer=observer
)


# 6. Run the sampler to generate training data
n_training_runs = 5  # Number of runs for training

run = sampler.core_run(n_runs=n_training_runs, prior=prior_sampler)
simulations = torch.tensor(run["simulations"])
data_simulated = simulations.reshape(n_training_runs, -1)  # Flatten the simulations for training
thetas = torch.tensor(run["thetas"])

posterior = training_pipeline(data_simulated,thetas)

data_obs = torch.tensor(
    create_observed_data(
        datawrapper=datawrapper,
        start_date=reference_abm_start,
        n_quarters=t_max,
        country=countries[0],
    )
)

samples = posterior.sample((10000,), x=data_obs)

_ = pairplot(
    samples,
    limits=prior_limits,
    figsize=(5, 5),
    labels=[
        r"$\phi_{F_Q}$",
        r"$\phi_{DP}$",
        r"$\phi_{CP}$",
        r"$\phi_{StY}$",
        r"$\chi_{H}$",
        r"$\chi_{M}$",
        r"$\chi_{K}$"
    ]
)

plt.savefig(output_path / f"{countries[0]}_npe_parameter_estimation.png")
plt.close()