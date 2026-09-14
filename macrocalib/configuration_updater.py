"""Configuration updates for the parameters estimated in the paper."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from macro_data import DataWrapper
from macro_data.util.timeseries_generation import _period_index, _find_country_columns

if TYPE_CHECKING:
    from macromodel.configurations import SimulationConfiguration

CONTINUOUS_PARAMETERS = [
 "phi_st_y", "chi_h", "chi_m", "chi_k"
]

BINARY_PARAMETERS = [
   "phi_f_q", "phi_dp", "phi_cp",
]

def extract_calibration_data_from_init_file(
        abm_init_pkl_file,
        country: str,
        start_year: int,
        n_quarters: int
) -> np.ndarray:
    """Read the OBSERVED_DATA_COLUMNS rows from an ABM initialisation pickle.

    ``DataWrapper.save`` pickles the wrapper's attribute dictionary, so the
    calibration frame inside carries ``(country, observable)`` column levels and
    a ``"YYYY-QN"`` index. Only the requested country's five observables over the
    inference window are returned.

    Args:
        abm_init_pkl_file: Initialisation pickle written by ``run_preprocessing``.
        country: Country code to extract.
        start_year: First year of the window. Its first quarter is the start.
        n_quarters: Number of consecutive quarters to return.

    Returns:
        Array of shape ``(n_quarters, len(OBSERVED_DATA_COLUMNS))``, with columns
        in ``OBSERVED_DATA_COLUMNS`` order and rows in chronological order.

    Raises:
        ValueError: If the window, the country, or any observable is absent, or
            if the window holds non-finite values.
    """
    calibration_data = DataWrapper.init_from_pickle(abm_init_pkl_file).calibration_data

    window = pd.period_range(start=pd.Period(f"{start_year}-Q1", freq="Q"), periods=n_quarters, freq="Q")
    positions = {period: position for position, period in enumerate(_period_index(calibration_data.index))}
    missing_periods = [period for period in window if period not in positions]
    if missing_periods:
        raise ValueError(f"{Path(abm_init_pkl_file).name} is missing quarters {missing_periods}.")

    columns = _find_country_columns(calibration_data, country)
    values = calibration_data.iloc[[positions[period] for period in window]].loc[:, columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{Path(abm_init_pkl_file).name} holds non-finite observables for {country!r}.")

    return values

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
            f"Expected {expected_size} parameters; "
            f"received an array with shape {parameter_vector.shape}."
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
