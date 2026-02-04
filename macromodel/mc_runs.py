import os.path
import time

from joblib import Parallel, delayed

from macromodel.simulation import Simulation
from macromodel.utils.prehooks import create_capital_depreciation_subsidy_hook


def run_simulation(data, configuration, local_save_path, target_country="GBR") -> None:
    """Run a single simulation and save the output to a CSV file."""
    model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)

    # Define a pre-hook
    capex_shock = create_capital_depreciation_subsidy_hook(
        country_code="FRA",
        industry_code="C29",
        total_additional_depreciation=500000000.0,  # Total additional depreciation for the industry
        start_year=2014,
        start_month=4,
        end_year=2016,
        end_month=4)

    # Add the pre-hook to the simulation
    model.prehooks.append(capex_shock)

    model.run()
    # Save values in a csv file
    time_in_millis = int(round(time.time() * 1000))
    time_in_string = str(time_in_millis)
    shallow_output = model.get_country_shallow_output(target_country)
    shallow_output.to_csv(os.path.join(local_save_path, f"{target_country}_shallow_output_{time_in_string}.csv"))


def run_parallel_simulations(data, configuration, local_save_path, target_country="GBR", n_runs=5) -> None:
    """Run multiple simulations in parallel."""
    Parallel(n_jobs=n_runs)(
        delayed(run_simulation)(data, configuration, local_save_path, target_country) for _ in range(n_runs)
    )
