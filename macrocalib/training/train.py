from typing import TypeAlias, Union

import torch
from sbi.inference import (
    SNPE,
    DirectPosterior,
    MCMCPosterior,
    RejectionPosterior,
    VIPosterior,
)
from torch import nn

# Define the type of posterior
Posterior: TypeAlias = Union[MCMCPosterior, RejectionPosterior, VIPosterior, DirectPosterior]


def train_model(simulation_data: torch.Tensor, theta: torch.Tensor) -> tuple[SNPE, nn.Module]:
    """
    Train the model using the SNPE algorithm.

    Parameters:
    -----------
    simulation_data: torch.Tensor
        The observed data. Number of rows should be equal to the number of observations.
    theta: torch.Tensor
        The parameters that generated the data. Number of rows should be equal to the number of observations.

    Returns:
    --------
    inference: SNPE
        The trained Sequential Neural Prior Estimation (SNPE) model.
    density_estimator: nn.Module
        The trained density estimator.
    """
    inference = SNPE()
    inference = inference.append_simulations(theta.to(dtype=torch.float32), simulation_data.to(dtype=torch.float32))
    density_estimator = inference.train()

    return inference, density_estimator


def build_posterior(inference: SNPE, density_estimator: nn.Module, **kwargs: dict) -> Posterior:
    """
    Build the posterior distribution.

    Parameters:
    -----------
    inference: SNPE
        The trained Sequential Neural Prior Estimation (SNPE) model.
    density_estimator: nn.Module
        The trained density estimator.
    kwargs: dict
        Additional keyword arguments to pass to the posterior builder.

    Returns:
    --------
    posterior: Posterior
        The posterior distribution.
    """
    posterior = inference.build_posterior(density_estimator, **kwargs)
    return posterior


def training_pipeline(simulation_data: torch.Tensor, theta: torch.Tensor, **kwargs: dict) -> Posterior:
    """
    Train the model and build the posterior distribution, in a single function.

    Parameters:
    -----------
    simulation_data: torch.Tensor
        The observed data. Number of rows should be equal to the number of observations.
    theta: torch.Tensor
        The parameters that generated the data. Number of rows should be equal to the number of observations.
    kwargs: dict
        Additional keyword arguments to pass to the posterior builder.

    Returns:
    --------
    posterior: Posterior
        The posterior distribution.
    """
    inference, density_estimator = train_model(simulation_data, theta)
    posterior = build_posterior(inference, density_estimator, **kwargs)
    return posterior

import pickle
import numpy as np
from sbi.analysis import pairplot
import matplotlib.pyplot as plt

def plot_posterior(posterior: Posterior, real_data: torch.Tensor) -> None:
    """
    Plot the posterior distribution.
    """
    parameter_samples = posterior.sample((100,), x=real_data)
    _  = pairplot(parameter_samples, points= real_data, figsize=(6, 6))
    plt.show()

if __name__ == "__main__":
    # Read pickle file with thetas and simulations
    with open("/home/marves/code/oxford/MACROABM/dev/output/runs_dict_v0.pkl", "rb") as f:
        runs_dict = pickle.load(f)
    simulation_data = torch.tensor(np.stack([runs_dict["simulations"] for runs_dict in runs_dict]))
    theta = torch.tensor(np.stack([runs_dict["thetas"] for runs_dict in runs_dict]))

    real_data = torch.tensor([0, 0, 0, 0, 0])

    posterior = training_pipeline(simulation_data, theta)

    parameter_samples = posterior.sample((100,), x=real_data)

    plot_posterior(posterior, real_data)
    

