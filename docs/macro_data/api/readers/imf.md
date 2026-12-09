# IMFReader

`IMFReader` loads IMF Financial Access Survey (FAS) and International Financial Statistics (IFS) extracts used by the model.

## IMF API source

The FAS downloader uses the IMF SDMX 3.0 API:

- **Base URL:** `https://api.imf.org/external/sdmx/3.0`
- **Data endpoint pattern:** `https://api.imf.org/external/sdmx/3.0/data/dataflow/IMF.STA/FAS/+/{key}`

The request is made with `format=csvfile` and optional `startPeriod` / `endPeriod` filters.

The default FAS key template is:

```text
A.{country}.{indicator}
```

where:
- `A` is annual frequency
- `{country}` is an IMF country code (for example `FRA`, `DEU`)
- `{indicator}` is a verified FAS indicator code

## Required local files for `IMFReader.from_data`

`IMFReader` expects these files in the IMF data folder:

- `imf_fas_bank_demographics.csv`
- `IFS.csv`

The helper script in this task (`download_imf_fas.py`) produces the FAS file after indicator-code discovery and download.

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
