# ONSReader

The `ONSReader` loads and processes United Kingdom data published by the Office for National Statistics (ONS). It provides UK firm-size distributions and structural economic data for supply-use and capital-stock calibration.

## Purpose

Use `ONSReader` for:

- fitting Zeta distributions to UK firm-size distributions;
- mapping UK SIC07 firm-size sectors to 21 ISIC-style sector indices;
- extracting compensation, gross operating surplus, gross value added, and capital stock for Great Britain;
- allocating ONS capital totals to the model's industry codes.

## Constructor

```python
from pathlib import Path
from macro_data.readers.economic_data.ons_reader import ONSReader

reader = ONSReader(Path("path/to/ons_data"))
```

The supplied directory must contain the ONS input files described below.

## Input files

The reader automatically loads tab-separated CSV files declared by `get_files_with_codes()`:

- `UKCompSizes.csv` — UK firm-size distributions;
- `UKSec_map.csv` — mapping between SIC07 sections and ONS sectors.

- `ons_input_output_supply_use_tables.xlsx` — Input-output supply and use tables. 
Available at: https://www.ons.gov.uk/economy/nationalaccounts/supplyandusetables/datasets/inputoutputsupplyandusetables

- `ons_capstk.csv` —  Capital stocks and fixed capital consumption time series.
Available at: https://www.ons.gov.uk/economy/nationalaccounts/uksectoraccounts/datasets/capitalstock


## Firm-size distributions

`get_firm_size_zetas()` reads `UKCompSizes.csv`, converts the firm-count ranges to mean firm sizes, normalizes frequencies, and fits a Zeta distribution for each available SIC07 row.

```python
shape_parameters = reader.get_firm_size_zetas()
```

The result is a dictionary mapping ISIC-style sector indices `0` through `20` to mean fitted Zeta shape parameters:

```python
{
    0: 1.12,
    1: 1.08,
    # ...,
    20: 1.16,
}
```

If several SIC07 sectors map to the same sector letter, the reader averages their fitted shape parameters. A zero or negative shape parameter is not normally expected for valid input data.

## Structural country data

`get_structural_country_rows(country, requested_year, output_country=None)` extracts the UK's supply-use and capital-stock rows for a requested year.

```python
from macro_data.configuration.countries import Country

rows, available_years = reader.get_structural_country_rows(
    Country("GBR"),
    requested_year=2022,
)
```

This method:

- rejects countries other than Great Britain (`GBR`);
- accepts a `Country` or `Region` and resolves a region to its parent country;
- selects the latest available supply-use year no later than the requested year;
- selects the latest available capital-stock year no later than the requested year;
- allocates aggregate ONS capital totals across mapped model industry codes;
- uses output-country code `GBR` unless `output_country` is supplied.

The return value is `(rows, available_years)`:

- `rows` is a list of dictionaries with `country`, `code`, `variable`, and `Value` fields;
- `available_years` maps `CAP`, `COMP`, `K`, and `VA` to the selected ONS years.

Example:

```python
rows, years = reader.get_structural_country_rows(Country("GBR"), 2022)

# rows:
# [
#     {"country": "GBR", "code": "C10T12", "variable": "COMP", "Value": ...},
#     {"country": "GBR", "code": "C10T12", "variable": "CAP", "Value": ...},
# ]

print(years)
# {"CAP": 2021, "COMP": 2021, "K": 2021, "VA": 2021}
```

The model-facing variables include:

- `COMP` — compensation of employees;
- `CAP` — gross operating surplus and mixed income;
- `VA` — gross value added at basic prices;
- `K` — allocated gross capital stock.

## Year selection

Supply-use and capital-stock sources may not cover the requested simulation year. The reader uses `select_latest_year()` to select the latest available observation whose year is not greater than `requested_year`. This prevents use of future observations when calibrating an earlier simulation period.

## Example

```python
from pathlib import Path
from macro_data.configuration.countries import Country
from macro_data.readers.economic_data.ons_reader import ONSReader

reader = ONSReader(Path("data/ons"))
firm_shape_parameters = reader.get_firm_size_zetas()
uk_rows, source_years = reader.get_structural_country_rows(
    Country("GBR"),
    requested_year=2022,
)
```

## API reference

::: macro_data.readers.economic_data.ons_reader
    options:
        members:
            - ONSReader
            - get_files_with_codes
            - zeta_dist
            - get_firm_size_zetas
            - get_structural_country_rows
