from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration



# Configure data preprocessing
data_config = default_data_configuration(
    countries=["GBR"],
    year=2017,  # Initial year for the simulation (defaults to 2014 if not specified)
    aggregate_industries=False,  # Aggregate industries into broader categories (defaults to True)
    proxy_country_dict={"GBR": "FRA"}  # Use France as proxy for non-EU countries
)

# Create DataWrapper instance
wrapper = DataWrapper.from_config(
    configuration=data_config,
    raw_data_path=DATA_PATH,
    single_hfcs_survey=False,
)

wrapper.save("/media/marves/MARCELA128/oxford_data/processed_data/data_init2017_GBR.pkl")