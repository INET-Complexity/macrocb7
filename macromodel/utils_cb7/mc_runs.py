"""This module implements Monte Carlo runs of the macroeconomic model. The model outputs are saved as csv files.

Specific functionalities include:
- Save the shallow output of a single simulation run into a csv file.
- Save industry-level aggregated variables of a single simulation run into a csv file.
- Save industry-to-industry sales of a single simulation run into a csv file.
- Apply an optional capital depreciation pre-hook.

"""

import time
from pathlib import Path

from joblib import Parallel, delayed

from macromodel.simulation import Simulation
from macromodel.utils_cb7.extract_domestic_production_destination import (
    extract_domestic_production_destination,
)
from macromodel.utils_cb7.extract_industry_to_industry_sales import (
    extract_industry_sales,
)
from macromodel.utils_cb7.save_firm_timeseries_by_industry import (
    extract_from_simulation,
)


# Run the model
def run_simulation(
    data,
    configuration,
    local_save_path,
    output_id,
    seller_industry,
    buyer_industry,
    target_country="GBR",
    hook=None,
) -> None:
    """Run a single simulation and save the output to a CSV file."""
    model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)
    if hook is not None:
        model.prehooks.append(hook)
    model.run()

    # Define a way to ID each output file
    time_millis = int(round(time.time() * 1000))
    time_string = str(time_millis)

    # Save the shallow output as a CSV file
    shallow_output = model.get_country_shallow_output(target_country)
    shallow_output.to_csv(local_save_path / f"{target_country}_shallow_output_{time_string}.csv")

    # Save the industry-level aggregated timeseries
    for i in [
        "total_intermediate_inputs_bought_costs",
        "used_intermediate_inputs",
        "demand",
        "production",
        "nominal_amount_sold_in_lcu",
        "price",
    ]:
        extract_from_simulation(
            model, target_country, i, local_save_path / f"{target_country}_{i}_{output_id}_{time_string}.csv"
        )

    # Save industry-to-industry sales into a CSV file
    if seller_industry is not None and buyer_industry is not None:
        try:
            # Create an output folder if it does not exist
            industry_pair = f"{seller_industry.lower()}_to_{buyer_industry.lower()}"
            extract_industry_sales(
                simulation=model,
                country_name=target_country,
                seller_industry=seller_industry,
                buyer_industry=buyer_industry,
                output_path=local_save_path / f"{target_country}_{industry_pair}_sales_{output_id}_{time_string}.csv",
            )
        except Exception as e:
            print(f"Warning: Could not extract {seller_industry} to {buyer_industry} sales: {e}")

    try:
        extract_domestic_production_destination(
            simulation=model,
            country_name=target_country,
            output_path=local_save_path
            / f"{target_country}_domestic_production_destination_{output_id}_{time_string}.csv",
        )
    except Exception as e:
        print(f"Warning: Could not extract domestic B05/C19 production destination: {e}")


def run_parallel_simulations(
    n_runs,
    data,
    configuration,
    local_save_path,
    target_country,
    output_id=None,
    seller_industry=None,
    buyer_industry=None,
    hook=None,
) -> None:
    """Run multiple simulations in parallel.

    Args:
        data: DataWrapper instance
        configuration: SimulationConfiguration instance
        local_save_path: Path where outputs will be saved
        target_country: Country code (e.g., "GBR")
        n_runs: Number of parallel simulations to run
        output_id: ID for the output file (e.g., "subsidised")
        hook: Optional hook.
        seller_industry: Optional industry code for seller (e.g., "C25"). If provided along with
            buyer_industry, will extract industry-to-industry sales.
        buyer_industry: Optional industry code for buyer (e.g., "C29"). If provided along with
            seller_industry, will extract industry-to-industry sales.
    """
    if output_id is None:
        output_id = "baseline"

    Parallel(n_jobs=n_runs)(
        delayed(run_simulation)(
            data,
            configuration,
            local_save_path,
            output_id,
            seller_industry,
            buyer_industry,
            target_country,
            hook,
        )
        for _ in range(n_runs)
    )
