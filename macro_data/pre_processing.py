from pathlib import Path

from macro_data import DataWrapper
from macro_data.configuration.countries import Country
from macro_data.configuration_utils import default_data_configuration

def is_data_complete(reference_year: int, raw_data_path: Path, countries: list[str]) -> bool:
    """Check if the data is complete for the specified reference year and countries.

    Args:
        reference_year: The reference year for the simulation.
        countries: The countries to check.
    Returns:
        True if the data is complete, False otherwise.
    """
    if not raw_data_path.exists():
        raise FileNotFoundError(f"Raw data path {raw_data_path} does not exist")

    if not countries:
        raise ValueError("Countries list is empty")

    if reference_year < 1990:
        raise ValueError("Reference year is before 1990")
    
    return False


def run_preprocessing(reference_year: int, raw_data_path: Path, output_path: Path, countries: list[str] = None,
                      proxy: dict[str, str] = None):
    # Configure data preprocessing
    if countries is None:
        countries = ["FRA"]

    data_config = default_data_configuration(
        countries=countries,
        year=reference_year,  # Initial year for the simulation (defaults to 2014 if not specified)
        aggregate_industries=False,
        proxy_country_dict=proxy
        # proxy_country_dict={"CAN": "FRA", "USA": "FRA"}  # Use France as proxy for non-EU countries
    )

    # Create DataWrapper instance
    creator = DataWrapper.from_config(
        configuration=data_config,
        raw_data_path=raw_data_path
        # single_hfcs_survey=True  # Use single survey for household finance data
    )

    creator.save(output_path)
    return output_path
