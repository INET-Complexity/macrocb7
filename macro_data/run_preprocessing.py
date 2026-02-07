import os

from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration

# Path to raw data
local_raw_data_path = os.path.expandvars("/media/marves/ABM_DATA/oxford/inet/raw_data")
local_save_path = os.path.expandvars("/home/$USER/code/oxford/MACROABM/dev/output/processed_data_aggregate_industries_false.pkl")


country_configurations = {
    "FRA": {
        "name": "France",
        "currency": "EUR",
        "hfcs_survey_year": 2014,
        "use_hfcs_weights": True,
    },
    "GBR": {
        "name": "United Kingdom",
        "currency": "GBP",
        "hfcs_survey_year": 2017,
        "use_hfcs_weights": True,
    },
}
# Configure data preprocessing
data_config = default_data_configuration(
    countries=["FRA", "GBR"], proxy_country_dict={"GBR": "FRA"}, seed=1000, aggregate_industries=False  # Use France as proxy for non-EU countries
)



# Create DataWrapper instance
creator = DataWrapper.from_config(
    configuration=data_config,
    raw_data_path=local_raw_data_path,
    single_hfcs_survey=True,  # Use single survey for household finance data
)

# Save processed data
creator.save(local_save_path)
