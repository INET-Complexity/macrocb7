import os
from pathlib import Path

from macro_data.configuration_utils import default_data_configuration
from macro_data import DataWrapper

#Structure should be
#raw_data/
#processed_data/
path_base = Path("")

raw_data_path = os.path.join(path_base, "raw_data")

output_path = os.path.join(path_base, "processed_data")

# Configure data preprocessing
data_config = default_data_configuration(
    countries=["AUT"],
    year=2010,  # Initial year for the simulation (defaults to 2014 if not specified)
    aggregate_industries=False
)

# Create DataWrapper instance
creator = DataWrapper.from_config(
    configuration=data_config,
    raw_data_path=raw_data_path
    # single_hfcs_survey=True  # Use single survey for household finance data
)

creator.save(os.path.join(output_path, f"AUT_processed_data_{data_config.year}.pkl"))