# IMFReader

The `IMFReader` loads macroeconomic inputs from the IMF International Financial Statistics (IFS)
series and the Financial Access Survey (FAS) banking dataset. It is used to provide country-level
inflation, quarterly national accounts growth, and labour-market indicators for the synthetic data
pipeline.

## What it reads

The reader expects two CSV files in the IMF data directory:

- `imf_fas_bank_demographics.csv` — commercial banking structure and counts. Data available in https://data.imf.org/en/Data-Explorer. API  - https://api.imf.org/external/sdmx/3.0/structure/dataflow/IMF.STA/FAS/9.0.0? 
- `IFS.csv` — macroeconomic time series for inflation, national accounts, and labour-market indicators from the IMF. Data available in https://fgeerolf.com/data/imf/IFS_Q.html. API - [IMF International Financial Statistics (IFS) database](https://data.imf.org/en/Resource-Pages/IMF-API).


The data is loaded in `IMFReader.from_data()` and stored in `self.data` keyed by:

- `bank_demography`
- `international_financial_statistics`

## Typical uses

`IMFReader` is mainly used to supply:

- banking sector counts and volumes (commercial banks, depositors, borrowers, deposits, loans)
- inflation time series from CPI and PPI data
- quarterly growth rates for national accounts components
- labour market statistics (labour force, employment, unemployment)

These are consumed by the higher-level data readers and model calibration pipeline, especially when
Eurostat or World Bank data is incomplete or unavailable.

## Example

```python
from pathlib import Path
from macro_data.readers.economic_data.imf_reader import IMFReader
from macro_data.configuration.countries import Country

scale_dict = {Country.FRANCE: 1_000, Country.GERMANY: 1_000}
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

- Monetary banking values are returned in domestic currency units, generally scaled to the model.
- Growth rates are returned as decimals (for example, 0.02 for 2%).
- Inflation series are quarterly and are expressed as period-over-period changes.
- Labour-market unemployment is returned as a decimal rate, not a percentage.
- For Argentina, inflation data is intentionally skipped and replaced by central-bank data elsewhere in the pipeline.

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
