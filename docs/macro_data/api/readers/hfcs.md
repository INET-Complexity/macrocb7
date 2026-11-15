# HFCSReader

[Household Finance and Consumption Survey](https://www.ecb.europa.eu/stats/ecb_surveys/hfcs/html/index.en.html)

Per wave: 

| Files               | Description                       |
| ------------------- | --------------------------------- |
| `d1.csv`–`d5.csv`   | Derived household-level variables |
| `h1.csv`–`h5.csv`   | Household-level variables         |
| `hn1.csv`–`hn5.csv` | Non-core household variables      |
| `p1.csv`–`p5.csv`   | Person-level variables            |
| `pn1.csv`–`pn5.csv` | Non-core person-level variables   |
| `labels_*.csv`      | Variable descriptions and labels  |
| `valuelabels_*.csv` | Definitions of categorical values |
| `w.csv`             | Survey weights                    |



[A new request is needed if a new wave is to be added.](https://www.ecb.europa.eu/stats/ecb_surveys/hfcs/html/index.en.html#data)


::: macro_data.readers.population_data.hfcs_reader
    options:
        members:
            - HFCSReader
            - from_csv
