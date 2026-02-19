import os.path
import time

from joblib import Parallel, delayed

from macromodel.simulation import Simulation


def run_simulation(data, configuration, local_save_path, target_country="GBR", hook=None) -> None:
    """Run a single simulation and save the output to a CSV file."""
    model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)
    if hook is not None:
        model.prehooks.append(hook)
    model.run()
    # Save values in a csv file
    time_in_millis = int(round(time.time() * 1000))
    time_in_string = str(time_in_millis)
    shallow_output = model.get_country_shallow_output(target_country)
    shallow_output.to_csv(os.path.join(local_save_path, f"{target_country}_shallow_output_{time_in_string}.csv"))


def run_parallel_simulations(data, configuration, local_save_path, target_country="GBR", n_runs=5, hook=None) -> None:
    """Run multiple simulations in parallel."""
    Parallel(n_jobs=n_runs)(
        delayed(run_simulation)(data, configuration, local_save_path, target_country, hook) for _ in range(n_runs)
    )
