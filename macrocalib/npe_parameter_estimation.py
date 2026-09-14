"""
  The parameters to estimate are:
  CONTINUOUS_PARAMETERS
  "Target inventory-to-production fraction (phi_StY)",
  "Influence of labour inputs on target production (chi_H)",
  "Influence of intermediate inputs on target production (chi_M)",
  "Influence of capital inputs on target production (chi_K)",
  BINARY_PARAMETERS
  "Demand adjustment speed on firm growth (phi_F_Q)",
  "Influence of demand-pull inflation on prices (phi_DP)",
  "Influence of cost-push inflation on prices (phi_CP)",

"""
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from sbi.analysis import pairplot
from sbi.utils import BoxUniform

from macro_data.data_wrapper import DataWrapper
from macro_data.pre_processing import run_preprocessing
from macrocalib.configuration_updater import CONTINUOUS_PARAMETERS, configuration_updater, \
    extract_calibration_data_from_init_file
from macrocalib.observers import observer_all_markets
from macrocalib.sampler import Sampler
from macrocalib.training.train import training_pipeline
from macromodel.configurations import SimulationConfiguration, CountryConfiguration
from macromodel.simulation import Simulation
from macromodel.util.aux import count_quarters

countries=["GBR"]  # Countries to include in the simulation
#France is the proxy for the UK, as it has more complete data.
# proxy = {"GBR": "FRA"}  # Proxy dictionary for countries without data
inference_start = 2014  # Reference year for the simulation
inference_end = 2017  # End year for the simulation
extract_observed_data = False  # Flag to create observed data from raw data
create_abm_initialisation = False  # Flag to create ABM initialisation file from raw data

continuous_params =  CONTINUOUS_PARAMETERS
# Define the prior distributions for each parameter
prior_low = torch.tensor([ 0.0, 0.0,  0.0, 0.0])
prior_high = torch.tensor([1.0, 1.0, 1.0, 1.0])
prior_distributions = [BoxUniform(low=prior_low, high=prior_high)]
prior_limits = torch.stack((prior_low, prior_high), dim=1)

base = ""
raw_data_path = Path(base) / "raw_data"
processed_data_path = Path(base) / "processed_data"
output_path = Path(base) / "output"

# Path to observed data
observed_data_file = processed_data_path / f"{countries[0]}_observed_data_{inference_start}_{inference_end}.npy"
# Path to ABM initialisation file
abm_initialisation_file = processed_data_path / f"{countries[0]}_abm_initialisation_{inference_start}.pkl"

t_max = count_quarters(inference_start, inference_end)


# # Create the ABM initialisation file from the raw_data folder
if create_abm_initialisation:
    abm_initialisation_file = run_preprocessing(
        reference_year=inference_start,
        raw_data_path=raw_data_path,
        output_path=abm_initialisation_file,
        countries=countries,
        proxy=None)
    print(f"ABM initialisation file created at: {abm_initialisation_file}")


if extract_observed_data:
    # Create y dataset from the ABM initialisation pickle file
    observed_data = extract_calibration_data_from_init_file(abm_init_pkl_file=abm_initialisation_file,start_year=inference_start, n_quarters=t_max, country=countries[0])

    # Save the observed data to the observed_data_file
    np.save(observed_data_file, observed_data)
    print(f"Observed data created at: {observed_data_file}")


# ### NPE PARAMETER ESTIMATION PIPELINE
# Define the model configuration
datawrapper = DataWrapper.init_from_pickle(abm_initialisation_file)

# Get the number of industries from the data`
n_industries = datawrapper.n_industries

# Configure country-specific parameters with correct number of industries
country_configurations = {
    country: CountryConfiguration().n_industry_default(n_industries=n_industries)
    for country in countries
}

# Create simulation configuration
simulation_configuration = SimulationConfiguration(
    country_configurations=country_configurations,
    t_max=t_max
)

model =  Simulation.from_datawrapper(
    datawrapper=datawrapper,
    simulation_configuration=simulation_configuration,
)


n_cores = 2
# Method to update the simulation configuration with sampled parameters. It receives a base configuration and a parameter vector, and returns a new configuration with the parameters applied.
configuration_updater = configuration_updater
# Summary observer
observer = observer_all_markets.observe

# Create a Sampler and a PriorSampler
def sample_prior(n_samples: int) -> np.ndarray:
    """Draw parameter vectors from the paper-parameter prior."""
    if n_samples < 0:
        raise ValueError("n_samples must be non-negative.")
    return prior_distributions[0].sample((n_samples,)).detach().cpu().numpy()

sampler = Sampler(
    simulation_configuration=simulation_configuration,
    datawrapper=datawrapper,
    n_cores=n_cores,
    configuration_updater=configuration_updater,
    observer=observer
)

# Run the sampler to generate training data
n_training_runs = 500  # Number of runs for training
run = sampler.core_run(n_runs=n_training_runs, prior=sample_prior)

# Separate the simulations and thetas from the run output
simulations = torch.tensor(run["simulations"])
thetas = torch.tensor(run["thetas"])

# Dimensionality reduction of the simulated data. The observer already returns
# log growth per quarter, so averaging over the window gives the first moment of
# each observable, one row per run.
simulated_data_summary = simulations.mean(dim=1)

# Dimensionality reduction of the observed data. The calibration columns hold
# quarter-on-quarter rates already, so only the window average is needed. The
# rates are simple growth while the observer differences logs, so log1p puts
# both on the same basis before averaging.
observed_data_summary = torch.as_tensor(
    np.log1p(np.load(observed_data_file)).mean(axis=0, keepdims=True),
    dtype=simulated_data_summary.dtype,
)

# Train the posterior using the training data
posterior = training_pipeline(simulated_data_summary,thetas)

# Condition the posterior on the observed data to get samples from the posterior distribution
samples = posterior.sample((1000,), x=observed_data_summary)



# # Summarise the posterior as in Table 4 of the paper. The variance matters as
# # much as the mean: a parameter with a wide posterior is not identified by the
# # calibration targets, so its mean is not a value to rely on.
# posterior_mean = samples.mean(dim=0).detach().cpu().numpy()
# posterior_variance = samples.var(dim=0).detach().cpu().numpy()
# for name, mean, variance in zip(continuous_params, posterior_mean, posterior_variance):
#     print(f"{name}: posterior mean {mean:.4f}, posterior variance {variance:.4f}")


# # 7. Posterior predictive distribution
# # The paper does not run the ABM at a single point estimate. Forecasts are the
# # average over simulations whose parameters are drawn from the estimated
# # posterior, which carries parameter uncertainty into the prediction.
# n_posterior_runs = 1000  # The paper averages 1000 runs.


# def sample_posterior(n_samples: int) -> np.ndarray:
#     """Draw parameter vectors from the posterior conditioned on the observed data."""
#     if n_samples < 0:
#         raise ValueError("n_samples must be non-negative.")
#     return posterior.sample((n_samples,), x=x).detach().cpu().numpy()


# # The sampler accepts any callable returning parameter vectors, so the same
# # machinery that generated the training runs can be driven by the posterior.
# posterior_run = sampler.core_run(n_runs=n_posterior_runs, prior=sample_posterior)
# posterior_simulations = torch.tensor(np.stack(posterior_run["simulations"]))

# # Mean trajectory over posterior draws, one row per quarter, as plotted in the
# # paper's forecast figures.
# posterior_predictive_trajectory = posterior_simulations.mean(dim=0)

# # Averaging over time as well gives the posterior predictive summary statistic,
# # which is directly comparable to the calibration targets in x.
# posterior_predictive_summary = posterior_simulations.mean(dim=(0, 1))

# print("\nPosterior predictive check (mean growth per observable):")
# for name, observed, predicted in zip(
#     OBSERVED_DATA_COLUMNS, x.flatten().tolist(), posterior_predictive_summary.tolist()
# ):
#     print(f"{name}: observed {observed:+.5f}, predicted {predicted:+.5f}")
# np.save(output_path / f"{countries[0]}_npe_parameter_estimation_posterior_predictive_summary.npy", posterior_predictive_summary)

# Uncomment to generate a pairplot of the posterior samples
_ = pairplot(
    samples,
    limits=prior_limits,
    figsize=(5, 5),
    labels=[
        r"$\phi_{StY}$",
        r"$\chi_{H}$",
        r"$\chi_{M}$",
        r"$\chi_{K}$"
    ]
)

plt.savefig(output_path / f"{countries[0]}_npe_parameter_estimation.png")
plt.close()