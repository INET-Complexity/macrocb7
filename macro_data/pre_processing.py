from pathlib import Path

from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration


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



base_path = #ADD YOUR PATH
reference_year = 2017
raw_data_path = base_path / "raw_data"
#Store the preprocessed data in the current working directory
output_path = Path.cwd() / "GBR2017Eurostat.pkl" 
print(f"Preprocessed data will be stored in: {output_path}")
proxy = {"GBR": "FRA"}  # Use France as proxy for non-EU countries


if __name__ == "__main__":
    run_preprocessing(reference_year, raw_data_path, output_path,  countries=["FRA", "GBR"], proxy=proxy)