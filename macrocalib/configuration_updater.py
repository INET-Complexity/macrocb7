"""Configuration updates for the parameters estimated in the paper."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from macromodel.configurations import SimulationConfiguration


PAPER_PARAMETER_NAMES = (
    "phi_F_Q",
    "phi_DP",
    "phi_CP",
    "phi_StY",
    "chi_H",
    "chi_M",
    "chi_K",
)


def configuration_updater(
    base_configuration: SimulationConfiguration,
    params: np.ndarray,
) -> SimulationConfiguration:
    """Apply the paper's seven parameters to every configured country.

    Parameters are ordered as ``(phi_F_Q, phi_DP, phi_CP, phi_StY, chi_H,
    chi_M, chi_K)``. The same seven estimated parameters are applied to every
    country in the configuration.

    The paper parameters map to the model configuration as follows:

    * ``phi_F_Q`` -> firm demand-estimator growth-adjustment speed
    * ``phi_DP`` -> firm demand-pull price-setting speed
    * ``phi_CP`` -> firm cost-push price-setting speed
    * ``phi_StY`` -> target inventory-to-production fraction
    * ``chi_H``, ``chi_M``, ``chi_K`` -> labour, intermediate-input, and
      capital-input weights in the constrained excess-demand setter

    The input configuration is not modified.
    """
    parameter_vector = np.asarray(params, dtype=float)
    expected_size = len(PAPER_PARAMETER_NAMES)
    if parameter_vector.ndim != 1 or parameter_vector.size != expected_size:
        raise ValueError(
            f"Expected {expected_size} parameters; "
            f"received an array with shape {parameter_vector.shape}."
        )

    new_configuration = deepcopy(base_configuration)
    phi_f_q, phi_dp, phi_cp, phi_st_y, chi_h, chi_m, chi_k = parameter_vector
    for country_configuration in new_configuration.country_configurations.values():
        firms = country_configuration.firms.functions
        firms.demand_estimator.parameters["firm_growth_adjustment_speed"] = phi_f_q
        firms.prices.parameters["price_setting_speed_dp"] = phi_dp
        firms.prices.parameters["price_setting_speed_cp"] = phi_cp
        firms.target_production.parameters["target_inventory_to_production_fraction"] = phi_st_y
        firms.excess_demand.parameters["consider_labour_inputs"] = chi_h
        firms.excess_demand.parameters["consider_intermediate_inputs"] = chi_m
        firms.excess_demand.parameters["consider_capital_inputs"] = chi_k

    return new_configuration
