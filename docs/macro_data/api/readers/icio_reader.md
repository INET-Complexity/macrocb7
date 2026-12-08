# ICIOReader

`ICIOReader` processes OECD Inter-Country Input-Output (ICIO) tables for use in the model.

## Data source and download

Download ICIO tables from the OECD dataset page:

- **OECD ICIO dataset page:** `https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html`

`ICIOReader` reads a local CSV extract (it does not call the OECD website directly at runtime).

## Expected input files

`ICIOReader.agg_from_csv(...)` uses:

- `path`: raw ICIO CSV file
- `pivot_path`: cached pivoted CSV written/read by the reader for faster reloads

The raw CSV is expected to contain row and column identifiers in the first column/header in the form:

```text
COUNTRY_INDUSTRY
```

for example `FRA_C10T12`, which `read_df` splits into country/industry levels before building the multi-index table.

## Example

```python
from pathlib import Path
from macro_data.readers.io_tables.icio_reader import ICIOReader

reader = ICIOReader.agg_from_csv(
    path=Path("icio_data.csv"),
    pivot_path=Path("icio_pivoted.csv"),
    considered_countries=["FRA", "DEU"],
    industries=["C10T12", "C13T15"],
    year=2018,
    exchange_rates=exchange_rates_reader,
    imputed_rent_fraction={"FRA": 0.2, "DEU": 0.18},
    investment_fractions=investment_fractions,
)
```

::: macro_data.readers.io_tables.icio_reader
    options:
        members:
            - ICIOReader
            - agg_from_csv
            - read_df
            - aggregate_io
            - column_allc
            - get_total_output
            - get_total_output_series
            - get_output_shares_dict
            - get_consumption_shares_series
            - get_intermediate_inputs_use
            - get_intermediate_inputs_supply
            - get_intermediate_inputs_domestic
            - get_capital_inputs
            - get_firm_capital_inputs
            - get_household_capital_inputs
            - get_gfcf_column
            - get_capital_inputs_domestic
            - get_value_added
            - get_value_added_series
            - get_taxes_less_subsidies
            - get_taxes_less_subsidies_rates
            - get_hh_consumption
            - get_hh_consumption_series
            - get_hh_consumption_domestic
            - get_hh_consumption_weights
            - get_govt_consumption
            - get_govt_consumption_domestic
            - govt_consumption_weights
            - get_imports
            - get_exports
            - get_trade
            - get_origin_trade_proportions
            - get_destination_trade_proportions
            - get_intermediate_inputs_matrix
            - get_capital_inputs_matrix
            - get_capital_inputs_depreciation
            - get_updated_dictionary
            - get_inverse_updated_dictionary
