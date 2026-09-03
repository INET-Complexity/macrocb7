"""Prepare empirical data targets and initialisation pickles for parameter estimation.

For estimation only, y and x share the pre-forecast window:
* y: real series from y_inference_start to y_inference_end
* x: ABM output from y_inference_start to y_inference_end, with initialisation at y_inference_start
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from macromodel.experiments.labour_market.run_cb7_labour_market_with_params import run_labour_market_with_params

# ``examples`` is not an installed package; put the repo root on sys.path when
# this file is run as a script (sys.path[0] would otherwise be this directory).
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.experiments.labour_market.data_extractor import (  # noqa: E402
    extract_labour_market_data,
)
from macro_data.configuration_utils import default_data_configuration  # noqa: E402
from macro_data.data_wrapper import DataWrapper  # noqa: E402

# COUNTRY = "AUT"
# ToDo: Requires having WIOD_SEA_READER available
# y_inference_start = "2010-01-01"
# y_inference_end = "2017-10-01"
# y_out_of_sample_start = "2018-01-01"
# y_out_of_sample_end = "2019-10-01"


COUNTRY = "GBR"
y_inference_start = "2005-01-01"
y_inference_end = "2014-10-01"
y_out_of_sample_start = "2017-10-01"
y_out_of_sample_end = "2019-01-01"
#
# COUNTRY = "FRA"
# # 1995-01-01 and 2013-01-01
# y_inference_start = "2017-01-01"
# y_inference_end = "2019-10-01"
# y_out_of_sample_start = "2018-01-01"
# y_out_of_sample_end = "2019-10-01"

reference_abm_start = y_inference_start  # estimation pickle = start of y/x window

# Paths
base = Path("")
output_path = Path("")
raw_data_path = base / "raw_data"
processed_data_path = base / "processed_data"
simulation_output_path = base / "simulations"

reference_abm_start = y_inference_start  # estimation pickle = start of y/x window
abm_initialisation_path = output_path / f"{COUNTRY}_abm_initialisation_{y_inference_start}.pkl"
#
# # 1. Extract the real data to be the y for estimation
y_filename = output_path / f"{COUNTRY}_real_labour_market_{y_inference_start}_{y_inference_end}.npy"
#
# y = extract_labour_market_data(
#     country=COUNTRY,
#     raw_data_path=raw_data_path,
#     start=y_inference_start,
#     end=y_inference_end,
#     store_in_path = y_filename)
#
# print(f"PASS 01 - Load empirical data for inference: Y from {y_inference_start} to {y_inference_end} extracted and stored in {y_filename}")

# 2. Create a pickle that initialises the ABM at the start of the estimation window
# 
print(f"PASS 02 - Initialise ABM: ABM initialisation in {reference_abm_start} data saved in {abm_initialisation_path}")

#
# 3 Run the ABM with default parameters to create the x for estimation

example_params = {
    "hiring_speed": 1.0,
    "firing_speed": 1.0,
    "labour_market_tightness_markup_scale": 0.5,
    "labour_inputs_increase_employed": 0.0,
    "labour_inputs_decrease_unemployed": 0.0,
    "unemployed_reservation_wage_timespan": 0.0,
}


def count_quarters(y_inference_start, y_inference_end):
    start = pd.Timestamp(y_inference_start)
    end = pd.Timestamp(y_inference_end)
    return (end - start).days // 90 + 1


inference_time_horizon = count_quarters(y_inference_start, y_inference_end)
print(f"Simulation time horizon: {inference_time_horizon} quarters")

abm_x = run_labour_market_with_params(
    example_params,
    country_code=COUNTRY,
    countries=(COUNTRY, "FRA"),
    init_pickle_path=abm_initialisation_path,
    t_max=inference_time_horizon,
    output_path= simulation_output_path
)

abm_x_path = simulation_output_path
#
# print(f"PASS 03 - Run ABM for inference: ABM run with default parameters from {y_inference_start} to {y_inference_end} saved in {abm_x_path}")
# # 4. Load real data and ABM data and check dimensions
# # y real
# y_data = np.load(y_filename, allow_pickle=True).item()
# #x abm
# abm_x_data = np.load(abm_x_path, allow_pickle=True).item()
# print(abm_x_data["data"].shape)

# if y_data["data"].shape != abm_x_data["data"].shape:
#     raise ValueError(
#         f"Dimension mismatch: y shape {y_data['data'].shape} vs x shape {abm_x_data['data'].shape}"
#     )

# print(f"PASS: Dimension check passed: y shape {y_data['data'].shape} matches x shape {abm_x_data['data'].shape}")

# # 5.  Extract the real data  to the read data for out of sample evaluation

# y_out_of_sample_data = output_path / f"{COUNTRY}_real_labour_market_{y_out_of_sample_start}_{y_out_of_sample_end}.npy"
# y_out_of_sample = extract_labour_market_data(
#     country=COUNTRY,
#     raw_data_path=raw_data_path,
#     start=y_out_of_sample_start,
#     end=y_out_of_sample_end,
#     store_in_path=y_out_of_sample_data,
# )

# print(f"PASS: Y out of sample from {y_out_of_sample_start} to {y_out_of_sample_end} extracted and stored in {y_out_of_sample_data}")

# # 6. Create a pickle that initialises the ABM at the start of the out of sample evaluation
# abm_initialisation_path_out_of_sample = processed_data_path / f"{COUNTRY}_processed_data_{y_out_of_sample_start}_out_of_sample.pkl"
# data_config = default_data_configuration(
#     countries=[COUNTRY],
#     year=int(y_out_of_sample_start.split("-")[0]),
#     aggregate_industries=False,
#     time_unit=3,
# )
# creator = DataWrapper.from_config(
#     configuration=data_config,
#     raw_data_path=raw_data_path,
# )
# creator.save(abm_initialisation_path_out_of_sample)

# print(f"PASS: ABM initialisation in {y_out_of_sample_start} data saved in {abm_initialisation_path_out_of_sample}")

# # 7. Run the ABM with default parameters to create the x for out of sample evaluation
# simulation_time_horizon_out_of_sample = count_quarters(y_out_of_sample_start, y_out_of_sample_end)
# print(f"Simulation time horizon: {simulation_time_horizon_out_of_sample} quarters")
# abm_x_out_of_sample = run_labour_market_with_params(
#     example_params,
#     country_code=COUNTRY,
#     countries=(COUNTRY,),
#     init_pickle_path=abm_initialisation_path_out_of_sample,
#     t_max=simulation_time_horizon_out_of_sample,
#     output_path= simulation_output_path
# )

# abm_x_out_of_sample_path = abm_x_out_of_sample["saved_path"]

# print(f"PASS: ABM run for out of sample data with default parameters from {y_out_of_sample_start} to {y_out_of_sample_end} saved in {abm_x_out_of_sample_path}")

# # 8. Load the real data and the ABM data for out of sample evaluation and check dimensions
# y_out_of_sample_data = np.load(y_out_of_sample_data, allow_pickle=True).item()
# abm_x_out_of_sample_data = np.load(abm_x_out_of_sample_path  , allow_pickle=True).item()

# if y_out_of_sample_data["data"].shape != abm_x_out_of_sample_data["data"].shape:
#     raise ValueError(
#         f"Dimension mismatch: y shape {y_out_of_sample_data['data'].shape} vs x shape {abm_x_out_of_sample_data['data'].shape}"
#     )

# print(f"PASS: Dimension check passed: y shape {y_out_of_sample_data['data'].shape} matches x shape {abm_x_out_of_sample_data['data'].shape}")