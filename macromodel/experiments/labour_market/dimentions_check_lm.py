"""Prepare empirical data targets and initialisation pickles for parameter estimation.

For estimation only, y and x share the pre-forecast window:
* y: real series from y_inference_start to y_inference_end
* x: ABM output from y_inference_start to y_inference_end, with initialisation at y_inference_start
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from examples.experiments.labour_market.data_extractor import extract_labour_market_data
from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration
from macromodel.experiments.labour_market.run_cb7_labour_market_with_params import run_labour_market_with_params
from macromodel.util.aux import count_quarters

COUNTRY = "AUT"
y_inference_start = "2014-01-01"
y_inference_end = "2017-10-01"
y_out_of_sample_start = "2018-01-01"
y_out_of_sample_end = "2019-10-01"

reference_abm_start = y_inference_start  # estimation pickle = start of y/x window

# Paths
base = Path("/media/marves/MARCELA128/oxford_data")
output_path = base / "output"
raw_data_path = base / "raw_data"
processed_data_path = base / "processed_data"
simulation_output_path = base / "simulations"

reference_abm_start = y_inference_start  # estimation pickle = start of y/x window
abm_initialisation_path = processed_data_path / f"{COUNTRY}_abm_initialisation_{y_inference_start}.pkl"

# # 0. Create a pickle that initialises the ABM at the start of the estimation window
data_config = default_data_configuration(
    countries=[COUNTRY],
    year=int(y_inference_start.split("-")[0]),
    aggregate_industries=False,
    time_unit=3,
)
creator = DataWrapper.from_config(
    configuration=data_config,
    raw_data_path=raw_data_path,
)
creator.save(abm_initialisation_path)



# 1. Extract the real data to be the y for estimation
y_filename = processed_data_path / f"{COUNTRY}_real_labour_market_{y_inference_start}_{y_inference_end}.npy"

extract_labour_market_data(
    country=COUNTRY,
    raw_data_path=raw_data_path,
    start=y_inference_start,
    end=y_inference_end,
    store_in_path=y_filename,
)

print(f"PASS 01 - Load empirical data for inference: Y from {y_inference_start} to {y_inference_end} extracted and stored in {y_filename}")


# 2. Run the ABM with default parameters to create the x for estimation

example_params = np.array([
    1.0,  # hiring_speed, γ^H
    1.0,  # firing_speed, γ^F
    0.0,  # labour_inputs_increase_employed, h^E
    0.0,  # labour_inputs_decrease_unemployed, h^U (over T^RW)
])


inference_time_horizon = count_quarters(y_inference_start, y_inference_end)
print(f"Simulation time horizon: {inference_time_horizon} quarters")

datawrapper = DataWrapper.init_from_pickle(abm_initialisation_path)

abm_x = run_labour_market_with_params(
    example_params,
    datawrapper= datawrapper,
    country_code=COUNTRY,
    countries=(COUNTRY, "FRA"),
    t_max=inference_time_horizon
)

y_data = np.load(y_filename, allow_pickle=True).item()
if y_data["data"].shape != abm_x["data"].shape:
    raise ValueError(
        f"Dimension mismatch: y shape {y_data['data'].shape} vs abm_x shape {abm_x['data'].shape}"
    )
if tuple(y_data["names"]) != tuple(abm_x["names"]):
    raise ValueError("Observable name mismatch between empirical y and simulated abm_x")
if y_data["auxiliary_data"].shape != abm_x["auxiliary_data"].shape:
    raise ValueError(
        "Auxiliary series shape mismatch: "
        f"y {y_data['auxiliary_data'].shape} vs abm_x {abm_x['auxiliary_data'].shape}"
    )

print(
    f"PASS 03 - Dimension check passed: y and abm_x both have shape "
    f"{y_data['data'].shape} with observables {list(abm_x['names'])}"
)

print("PASS: Labour market dimension check passed")