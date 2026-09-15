"""Configuration updates for the parameters estimated in the paper."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from macro_data import DataWrapper
from macro_data.configuration.countries import Country
from macro_data.configuration_utils import default_data_configuration
from macro_data.readers import DataReaders
from macro_data.util.auxi import add_n_quarters_to_year, add_n_quarters_to_quarter
from macro_data.util.timeseries_generation import OBSERVED_DATA_COLUMNS, CALIBRATION_GROWTH_SUFFIX, \
    _find_country_columns

if TYPE_CHECKING:
    from macromodel.configurations import SimulationConfiguration

CONTINUOUS_PARAMETERS = ["phi_st_y", "chi_h", "chi_m", "chi_k"]

BINARY_PARAMETERS = [
    "phi_f_q",
    "phi_dp",
    "phi_cp",
]


def extract_calibration_data_for_inference(
        raw_data_path: Path,
        country_names: list[Country],
        year: int,
        n_quarters: int,
):
    start_year = year
    start_quarter = 0

    end_year = add_n_quarters_to_year(year, n_quarters) # Set the year after adding n_quarters to the start year
    end_quarter = add_n_quarters_to_quarter(n_quarters) # Set the quarter after adding n_quarters to the start quarter (always Q1)

    data_config = default_data_configuration(
        countries=country_names,
        year=end_year,  # Initial year for the simulation (defaults to 2014 if not specified)
        aggregate_industries=False
    )

    # Create DataWrapper instance
    data = DataWrapper.from_config(
        configuration=data_config,
        raw_data_path=raw_data_path
    )

    columns = _find_country_columns(
        data.calibration_data,
        country_names[0]
    )

    return columns.loc[f"{start_year}-Q{start_quarter + 1}": f"{end_year}-Q{end_quarter + 1}"]



def configuration_updater(
    base_configuration: SimulationConfiguration,
    params: np.ndarray,
) -> SimulationConfiguration:
    """Apply the continuous parameters to every configured country.

    The continuous parameters map to the model configuration as follows:
    * ``phi_StY`` -> target inventory-to-production fraction
    * ``chi_H``, ``chi_M``, ``chi_K`` -> labour, intermediate-input, and
      capital-input weights in the constrained excess-demand setter

    The input configuration is not modified.
    """
    parameter_vector = np.asarray(params, dtype=float)
    expected_size = len(CONTINUOUS_PARAMETERS)
    if parameter_vector.ndim != 1 or parameter_vector.size != expected_size:
        raise ValueError(
            f"Expected {expected_size} parameters; " f"received an array with shape {parameter_vector.shape}."
        )

    new_configuration = deepcopy(base_configuration)
    phi_st_y, chi_h, chi_m, chi_k = parameter_vector
    for country_configuration in new_configuration.country_configurations.values():
        firms = country_configuration.firms.functions
        firms.target_production.parameters["target_inventory_to_production_fraction"] = phi_st_y
        firms.excess_demand.parameters["consider_labour_inputs"] = chi_h
        firms.excess_demand.parameters["consider_intermediate_inputs"] = chi_m
        firms.excess_demand.parameters["consider_capital_inputs"] = chi_k

    return new_configuration
