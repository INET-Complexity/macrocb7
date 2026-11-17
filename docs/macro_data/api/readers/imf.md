# IMFReader

The `IMFReader` provides macroeconomic data from the IMF for the model. It reads banking and macro-financial series and turns them into the quarterly time series and country-level statistics used during calibration and exogenous-data preparation.

## Purpose

This reader is used to obtain:

- banking-sector size and structure
- inflation rates from CPI and PPI series
- quarterly national accounts growth rates
- labour-market levels and unemployment rates

It sits alongside the other economic readers (Eurostat, World Bank, OECD, etc.) and is especially useful when those sources are incomplete or when the model needs IMF-backed macro variables for a country.

## Data sources

`IMFReader.from_data()` expects to find the following files in the IMF data directory:

- `imf_fas_bank_demographics.csv`
- `IFS.csv`

These are loaded into `self.data` under the keys:

- `bank_demography`
- `international_financial_statistics`

## What the reader returns

### Banking data

The bank-demography dataset is used to retrieve:

- number of institutions of commercial banks
- number of commercial bank depositors
- number of commercial bank borrowers
- total outstanding deposits
- total outstanding loans

These are exposed through methods such as:

- `number_of_commercial_banks()`
- `number_of_commercial_depositors()`
- `number_of_commercial_borrowers()`
- `total_commercial_deposits()`
- `total_commercial_loans()`

### Inflation data

`get_inflation(country)` extracts CPI and PPI inflation series from the IMF IFS data, converts them into quarterly timestamps, and returns a DataFrame with:

- `CPI Inflation`
- `PPI Inflation`

The values are period-over-period growth rates, returned as decimals.

### National accounts growth

`get_na_growth_rates(country)` builds a quarterly DataFrame containing growth rates for macroeconomic components such as:

- GDP
- household and NPISH consumption
- government consumption
- gross fixed capital formation
- inventories
- exports and imports of goods and services

The method combines the IMF series into a consistent quarterly growth table and adds `Gross Output` and `Intermediate Consumption` placeholders to match the model’s expected structure.

### Labour market data

`get_labour_stats(country)` extracts quarterly labour-force indicators:

- labour force
- employment number
- unemployment number
- unemployment rate

The unemployment rate is returned as a decimal (for example, 0.05 for 5%), while the other series are scaled by region-level value-added ratios where relevant.

## Example usage

```python
from pathlib import Path
from macro_data.readers.economic_data.imf_reader import IMFReader
from macro_data.configuration.countries import Country

scale_dict = {Country.FRANCE: 1000, Country.GERMANY: 1000}
reader = IMFReader.from_data(
    data_path=Path("path/to/imf/data"),
    scale_dict=scale_dict,
)

inflation = reader.get_inflation("FRA")
na_growth = reader.get_na_growth_rates("DEU")
labour = reader.get_labour_stats("FRA")

n_banks = reader.number_of_commercial_banks(2020, "FRA")
loans = reader.total_commercial_loans(2020, "FRA")
```

## Data conventions

- Monetary banking series are returned in domestic currency units and are scaled according to `scale_dict`.
- Growth rates are returned as decimals.
- Inflation and labour statistics are quarterly time series with a `DatetimeIndex`.
- For Argentina, the reader deliberately skips IMF inflation data and relies on central-bank data instead.
- `prune()` can be used to remove data after a specified date.

## API reference

::: macro_data.readers.economic_data.imf_reader
    options:
        members:
            - IMFReader
            - from_data
            - get_files_with_codes
            - get_value
            - number_of_commercial_banks
            - number_of_commercial_depositors
            - number_of_commercial_borrowers
            - total_commercial_deposits
            - total_commercial_loans
            - get_inflation
            - get_na_growth_rates
            - get_labour_stats
            - prune
