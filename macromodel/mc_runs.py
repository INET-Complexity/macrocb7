"""This module implements Monte Carlo runs of the macroeconomic model. The model outputs are saved as csv files.

Specific functionalities include:
- Save the shallow output of a single simulation run into a csv file.
- Save industry-level aggregated variables of a single simulation run into a csv file.
- Save industry-to-industry sales of a single simulation run into a csv file.
- Apply an optional capital depreciation pre-hook.

"""

import time
from joblib import Parallel, delayed
from macromodel.utils.save_firm_timeseries_by_industry import extract_from_simulation
from macromodel.simulation import Simulation
from macromodel.utils.prehooks import create_capital_depreciation_subsidy_hook
from pathlib import Path
import sys

# Add parent directory to path to import extract_industry_to_industry_sales
_script_dir = Path(__file__).parent.parent
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))
from extract_industry_to_industry_sales import extract_industry_sales


def run_simulation(data, configuration, industry_file_id, local_save_path="dev/output/", target_country="GBR",
                   capex_shock_params=None, output_folder_name="no_subsidy",
                   seller_industry=None, buyer_industry=None) -> None:
    """Run a single simulation and save the outputs to CSV files.
    
    Args:
        data: DataWrapper instance
        configuration: SimulationConfiguration instance
        industry_file_id: Identifier for the industry/file naming
        local_save_path: Path where outputs will be saved
        target_country: Country code (e.g., "GBR")
        capex_shock_params: Optional dict with parameters for capital depreciation subsidy hook.
            If provided, should contain: country_code, industry_code, total_additional_depreciation,
            start_year, start_month, end_year (optional), end_month (optional)
        output_folder_name: Name of the output folder (e.g., "no_subsidy", "with_subsidy"). Defaults to "no_subsidy".
        seller_industry: Optional industry code for seller (e.g., "C25"). If provided along with
            buyer_industry, will extract industry-to-industry sales.
        buyer_industry: Optional industry code for buyer (e.g., "C29"). If provided along with
            seller_industry, will extract industry-to-industry sales.
    """
    model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)

    # Define a pre-hook
    if capex_shock_params is not None:
        capex_shock = create_capital_depreciation_subsidy_hook(
            country_code=capex_shock_params.get("country_code", target_country),
            industry_code=capex_shock_params.get("industry_code", "C29"),
            total_additional_depreciation=capex_shock_params.get("total_additional_depreciation", 500000000.0),
            start_year=capex_shock_params.get("start_year", 2016),
            start_month=capex_shock_params.get("start_month", 4),
            end_year=capex_shock_params.get("end_year", 2017),
            end_month=capex_shock_params.get("end_month", 4),
            provide_subsidy=capex_shock_params.get("provide_subsidy", True))
        
        # Add the pre-hook to the simulation
        model.prehooks.append(capex_shock)

    # Run the model
    model.run()

    # Define a way to ID each output file
    time_in_millis = int(round(time.time() * 1000))
    time_in_string = str(time_in_millis)

    # Create an output folder if it does not exist
    local_save_path = Path(local_save_path)
    local_save_path.mkdir(parents=True, exist_ok=True)

    # Save the shallow output as a CSV file
    shallow_output = model.get_country_shallow_output(target_country)
    shallow_output.to_csv(local_save_path / f"{target_country}_shallow_output_{time_in_string}.csv")

    # Save the industry-level aggregated timeseries
    for i in ["target_long_term_credit", "target_capital_inputs", "deposits", "nominal_amount_spent_in_lcu",
              "real_amount_bought_as_capital_goods", "demand", "production", "nominal_amount_sold_in_lcu"]:
        output_dir = Path(f"dev/output/{output_folder_name}/mc_{industry_file_id}_{i}")
        output_dir.mkdir(parents=True, exist_ok=True)  # Create an output folder if it does not exist
        extract_from_simulation(model,
                                target_country,
                                i,
                                output_dir / f"{target_country}_{i}_{industry_file_id}_{time_in_string}.csv")
    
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
                output_path=output_dir / f"{target_country}_{industry_pair}_sales_{industry_file_id}_{time_in_string}.csv"
            )
        except Exception as e:
            print(f"Warning: Could not extract {seller_industry} to {buyer_industry} sales: {e}")


def run_parallel_simulations(data, configuration, local_save_path, target_country, n_runs, 
                             industry_file_id=None, capex_shock_params=None, output_folder_name="no_subsidy",
                             seller_industry=None, buyer_industry=None) -> None:
    """Run multiple simulations in parallel.
    
    Args:
        data: DataWrapper instance
        configuration: SimulationConfiguration instance
        local_save_path: Path where outputs will be saved
        target_country: Country code (e.g., "GBR")
        n_runs: Number of parallel simulations to run
        industry_file_id: Identifier for the output file and folder naming
        capex_shock_params: Optional dict with parameters for capital depreciation subsidy hook. Defaults to "baseline".
        output_folder_name: Name of the output folder (e.g., "no_subsidy", "with_subsidy"). Defaults to "no_subsidy".
        seller_industry: Optional industry code for seller (e.g., "C25"). If provided along with
            buyer_industry, will extract industry-to-industry sales.
        buyer_industry: Optional industry code for buyer (e.g., "C29"). If provided along with
            seller_industry, will extract industry-to-industry sales.
    """
    if industry_file_id is None:
        industry_file_id = "baseline"
    
    Parallel(n_jobs=n_runs)(
        delayed(run_simulation)(data, configuration, industry_file_id, local_save_path, target_country,
                                capex_shock_params, output_folder_name, seller_industry, buyer_industry)
        for _ in range(n_runs)
    )
