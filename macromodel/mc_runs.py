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
from macromodel.utils.extract_industry_to_industry_sales import extract_industry_sales
from macromodel.utils.save_firm_timeseries_by_industry import extract_from_simulation


# Run the model
def run_simulation(
    data,
    configuration,
    local_save_path,
    output_folder_name,
    industry_file_id,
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

    # Create an output folder if it does not exist
    local_save_path = Path(local_save_path)
    local_save_path.mkdir(parents=True, exist_ok=True)

    # Save the shallow output as a CSV file
    shallow_output = model.get_country_shallow_output(target_country)
    shallow_output.to_csv(local_save_path / f"{target_country}_shallow_output_{time_string}.csv")

    # Save the industry-level aggregated timeseries
    for i in [
        "target_long_term_credit",
        "target_capital_inputs",
        "deposits",
        "nominal_amount_spent_in_lcu",
        "real_amount_bought_as_capital_goods",
        "demand",
        "production",
        "nominal_amount_sold_in_lcu",
    ]:
        output_dir = Path(f"dev/output/{output_folder_name}/mc_{industry_file_id}_{i}")
        output_dir.mkdir(parents=True, exist_ok=True)  # Create an output folder if it does not exist
        extract_from_simulation(
            model, target_country, i, output_dir / f"{target_country}_{i}_{industry_file_id}_{time_string}.csv"
        )

    # Save industry-to-industry sales into a CSV file
    if seller_industry is not None and buyer_industry is not None:
        try:
            # Create an output folder if it does not exist
            industry_pair = f"{seller_industry.lower()}_to_{buyer_industry.lower()}"
            output_dir = Path(f"dev/output/{output_folder_name}/mc_{industry_file_id}_{industry_pair}_sales")
            output_dir.mkdir(parents=True, exist_ok=True)
            extract_industry_sales(
                simulation=model,
                country_name=target_country,
                seller_industry=seller_industry,
                buyer_industry=buyer_industry,
                output_path=output_dir / f"{target_country}_{industry_pair}_sales_{industry_file_id}_{time_string}.csv",
            )
        except Exception as e:
            print(f"Warning: Could not extract {seller_industry} to {buyer_industry} sales: {e}")


def run_parallel_simulations(
    n_runs,
    data,
    configuration,
    local_save_path,
    target_country,
    output_folder_name=None,
    industry_file_id=None,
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
        industry_file_id: Identifier for the output file and folder naming
        hook: Optional hook.
        output_folder_name: Name of the output folder (e.g., "no_subsidy", "with_subsidy"). Defaults to "no_subsidy".
        seller_industry: Optional industry code for seller (e.g., "C25"). If provided along with
            buyer_industry, will extract industry-to-industry sales.
        buyer_industry: Optional industry code for buyer (e.g., "C29"). If provided along with
            seller_industry, will extract industry-to-industry sales.
    """
    if industry_file_id is None:
        industry_file_id = "baseline"

    Parallel(n_jobs=n_runs)(
        delayed(run_simulation)(
            data,
            configuration,
            local_save_path,
            output_folder_name,
            industry_file_id,
            seller_industry,
            buyer_industry,
            target_country,
            hook,
        )
        for _ in range(n_runs)
    )
