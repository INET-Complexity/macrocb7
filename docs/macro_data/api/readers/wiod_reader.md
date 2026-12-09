# WIODReader

Legacy World Input-Output Database (WIOD) table reader.

`WIODReader` loads WIOD input-output tables from CSV, supports optional country/industry aggregation, and exposes helpers for capital formation, consumption, intermediate inputs, and trade totals.

[The original project has been archived.](https://www.rug.nl/ggdc/valuechain/wiod/)

## API reference

::: macro_data.readers.io_tables.wiod_reader
    options:
        members:
            - WIODReader
            - from_csv
            - read_csv
            - agg_from_csv
            - aggregate_io
            - column_allc
            - capital_formation
            - capital_weights
            - hh_consumption
            - hh_consumption_weights
            - govt_consumption
            - govt_cons_weights
            - intermediate_inputs
            - intermediate_input_weights
            - total_exports
            - total_imports
