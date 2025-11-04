"""
This module defines the configuration classes for the macroeconomic model's data generation.
It provides a hierarchical configuration structure that controls how synthetic data is
generated for different economic agents (firms, banks, central banks) across countries.

The configuration system is built using Pydantic models for validation and type safety,
with support for:
- Country-specific configurations
- Financial institution parameters
- Interest rate settings
- Industry aggregation options
- Emissions and carbon pricing

Example:
    ```python
    from macro_data.configuration import DataConfiguration
    from macro_data.configuration.countries import Country

    # Create configurations for different components
    firms_config = FirmsDataConfiguration(
        zero_initial_deposits=True,
        zero_initial_debt=True,
        initial_inventory_to_input_fraction=0.1
    )

    banks_config = BanksDataConfiguration(
        long_term_firm_loan_maturity=60,
        mortgage_maturity=120
    )

    # Create country configuration
    france_config = CountryDataConfiguration(
        firms_configuration=firms_config,
        banks_configuration=banks_config,
        central_bank_configuration=CentralBankDataConfiguration(),
        single_bank=True,
        single_firm_per_industry=True,
        single_government_entity=True,
        scale=1000
    )

    # Create main configuration
    config = DataConfiguration(
        year=2023,
        quarter=1,
        country_configs={Country.FRANCE: france_config},
        aggregate_industries=False
    )
    ```
"""
