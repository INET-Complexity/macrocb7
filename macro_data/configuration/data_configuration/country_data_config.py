from typing import Optional

from pydantic import BaseModel

from macro_data.configuration.countries import Country
from macro_data.configuration.data_configuration.banks_data_config import (
    BanksDataConfiguration,
)
from macro_data.configuration.data_configuration.central_bank_data_config import (
    CentralBankDataConfiguration,
)
from macro_data.configuration.data_configuration.firms_data_config import (
    FirmsDataConfiguration,
)


class CountryDataConfiguration(BaseModel):
    """
    Comprehensive configuration for a single country's economic agents and parameters.

    This class combines configurations for all major economic agents (firms, banks,
    central bank) along with country-specific settings.

    Attributes:
        firms_configuration (FirmsDataConfiguration): Configuration for firms
        banks_configuration (BanksDataConfiguration): Configuration for banks
        central_bank_configuration (CentralBankDataConfiguration): Configuration for central bank
        single_bank (bool): Whether to use a single bank for the country
        single_firm_per_industry (bool): Whether to use one firm per industry
        single_government_entity (bool): Whether to use a single government entity
        scale (int): Number of agents represented by each synthetic agent
        eu_proxy_country (Country, optional): EU country to use as proxy for non-EU countries
        carbon_price (float): Carbon price per tonne of CO2 in local currency units
    """

    firms_configuration: FirmsDataConfiguration
    banks_configuration: BanksDataConfiguration
    central_bank_configuration: CentralBankDataConfiguration
    single_bank: bool
    single_firm_per_industry: bool
    single_government_entity: bool
    scale: int
    eu_proxy_country: Optional[Country] = None
    carbon_price: float = 0.0
