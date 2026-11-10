# DataConfiguration

The `DataConfiguration` class is the top-level Pydantic model for synthetic data generation in `macro_data`. It fixes the simulation calendar, the set of countries to build, rest-of-world trade settings, industry aggregation, and optional regional aggregation.

Each country is described by a nested `CountryDataConfiguration`, which in turn holds firm, bank, and central-bank settings. The usual way to construct a valid instance is `default_data_configuration` in `macro_data.configuration_utils`.

## Role

`DataConfiguration` is the object passed into `DataWrapper.from_config`. It controls:

- The start date of the synthetic dataset (`year`, `quarter`, `time_unit`)
- Which countries are generated (`country_configs`)
- How countries without household microdata borrow a proxy (`eu_proxy_country` on each country config)
- Whether industries are aggregated, and whether Canada's energy-sector disaggregation is enabled
- Optional mapping from parent countries/regions to components (`aggregation_structure`)
- Reproducibility (`seed`) and provenance (`purpose`, `author`)

## DataConfiguration attributes

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `year` | `int` | required | Initial year of the synthetic dataset |
| `quarter` | `int` | `1` | Initial quarter (`1`–`4`) |
| `time_unit` | `int` | `3` | Simulation time step in months (`1`–`12`) |
| `prune_date` | `date` or `None` | `None` | Drop source data before this date when set |
| `country_configs` | `dict[Country, CountryDataConfiguration]` | required | Per-country configurations |
| `row_data_config` | `ROWDataConfiguration` | `ROWDataConfiguration()` | Rest-of-world settings |
| `purpose` | `str` | `""` | Free-text description of the run |
| `author` | `str` | `"INET"` | Author of the configuration |
| `aggregate_industries` | `bool` | `False` | Use aggregated industry classifications |
| `can_disaggregation` | `bool` | `False` | Enable Canadian energy-sector disaggregation |
| `seed` | `int` or `None` | `None` | Random seed for reproducibility |
| `aggregation_structure` | `dict[Country, list[Country \| Region]]` or `None` | `None` | Parent entity to component mapping |



## Nested configuration types

These models live in `macro_data.configuration.dataconfiguration` and are composed into `DataConfiguration`.


### CountryDataConfiguration

Per-country settings for agents, scaling, and microdata proxies.

| Field | Type | Default | Description | Overwritten by  |
| --- | --- | --- | --- | --- |
| `firms_configuration` | `FirmsDataConfiguration` | required | Firm construction settings |
| `banks_configuration` | `BanksDataConfiguration` | required | Bank construction settings |
| `central_bank_configuration` | `CentralBankDataConfiguration` | required | Central-bank settings |
| `single_bank` | `bool` | required | Use one synthetic bank for the country |  default_country_conf.yaml 
| `single_firm_per_industry` | `bool` | required | Use one firm per industry | default_country_conf.yaml 
| `single_government_entity` | `bool` | required | Use a single government entity | default_country_conf.yaml 
| `scale` | `int` | required | Number of real agents represented by each synthetic agent | default_data_configuration()
| `eu_proxy_country` | `Country` or `None` | `None` | Country whose household microdata is used as a proxy | default_data_configuration()
| `carbon_price` | `float` | `0.0` | Carbon price per tonne of CO2 in local currency |

Countries without native household microdata must set `eu_proxy_country` to a country that has microdata. This is enforced when the parent `DataConfiguration` is constructed.

### FirmsDataConfiguration

Controls how synthetic firm balance sheets and utilisation rates are built.

| Field | Type | Default | Description                                                                        | Overwritten by            |                              
| --- | --- | --- |------------------------------------------------------------------------------------|---------------------------|
| `constructor` | `"Compustat"` or `"Default"` | `"Compustat"` | Firm data constructor   |                           |
| `zero_initial_deposits` | `bool` | `True` | Firms start with zero deposits. | default_country_conf.yaml |
| `zero_initial_debt` | `bool` | `True` | Firms start with zero debt.| default_country_conf.yaml |
| `initial_inventory_to_input_fraction` | `float` | `0` | Initial inventory as a fraction of inputs|                           |
| `intermediate_inputs_utilisation_rate` | `float` | `1.0` | Utilisation of intermediate inputs  |                           |
| `capital_inputs_utilisation_rate` | `float` | `1.0` | Utilisation of capital inputs|                                                      


### ROWDataConfiguration

Rest-of-world trade modelling.

| Field | Type | Default | Description |Overwritten by  |
| --- | --- | --- | --- |--|
| `fit_imports` | `bool` | `False` | Fit a statistical model for imports | |
| `fit_exports` | `bool` | `False` | Fit a statistical model for exports | |
| `assume_one_exporter_by_industry` | `bool` | `True` | Assume one exporter per industry | |

### BanksDataConfiguration

Loan maturities (in months) and interest-rate markups for synthetic banks.

| Field | Type | Default | Description | Overwritten by            |
| --- | --- | --- | --- |---------------------------|
| `constructor` | `"Compustat"` or `"Default"` | `"Compustat"` | Bank data constructor | CountryDataConfiguration  |
| `long_term_firm_loan_maturity` | `int` | `60` | Maturity of long-term firm loans | default_country_conf.yaml |
| `consumption_exp_loan_maturity` | `int` | `12` | Maturity of consumption loans | default_country_conf.yaml |
| `mortgage_maturity` | `int` | `120` | Maturity of mortgages | default_country_conf.yaml |
| `interest_rates` | `InterestRates` | `InterestRates()` | Household credit markups | default_country_conf.yaml | 

### InterestRates

Markup rates that banks add to the base rate for household credit products.

| Field | Type | Default | Description | Overwritten by            |
| --- | --- | --- | --- |---------------------------|
| `consumption_loans_markup` | `float` | `0.01` | Markup on consumption loans | default_country_conf.yaml |
| `mortgage_markup` | `float` | `0.1` | Markup on mortgages | default_country_conf.yaml |
| `household_overdraft_markup` | `float` | `0.01` | Markup on household overdrafts | default_country_conf.yaml |

### CentralBankDataConfiguration

Monetary-policy parameters for the country central bank.

| Field | Type | Default | Description |Overwritten by            |
| --- | --- | --- | --- | --|
| `inflation_target` | `float` | `0.02` | Target inflation rate, constrained to `[0, 1]` | default_country_conf.yaml |


## Usage

Build nested country configs explicitly, or use the helper that loads `default_country_conf.yaml`:

```python
from macro_data.configuration_utils import default_data_configuration

# Equivalent entry point for typical runs, including proxy countries
config = default_data_configuration(
    countries=["FRA", "USA"],
    proxy_country_dict={"USA": "FRA"},
    year=2017,
    aggregate_industries=False
)
```

Pass the resulting object to `DataWrapper.from_config` as shown in the [macro_data overview](../../index.md).
