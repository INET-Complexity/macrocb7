# ExchangeRatesReader

A class for reading and manipulating World Bank exchange rate data. It is a .csv file with the exchange rate starting in 1960. 

Source: [World Bank Exchange Rate Data](https://data.worldbank.org/indicator/PA.NUS.FCRF?most_recent_value_desc=false)

::: macro_data.readers.economic_data.exchange_rates
    options:
        members:
            - ExchangeRatesReader
            - from_csv
            - from_usd_to_lcu
            - from_lcu_to_usd
            - prune
