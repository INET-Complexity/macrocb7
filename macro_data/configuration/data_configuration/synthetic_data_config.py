from datetime import date
from typing import Any, Optional

from pydantic import BaseModel, Field

from macro_data.configuration import CountryDataConfiguration
from macro_data.configuration.countries import Country
from macro_data.configuration.data_configuration.row_data_config import (
    ROWDataConfiguration,
)
from macro_data.configuration.region import Region


class DataConfiguration(BaseModel):
    """
    Master configuration class for the entire data generation process.

    This class is the top-level configuration that controls all aspects of
    synthetic data generation for the macroeconomic model.

    Attributes:
        year (int): Initial year for the simulation
        quarter (int): Initial quarter (1-4) for the simulation
        time_unit (int): Time unit for the simulation (1-12), in months
        prune_date (date, optional): Date to prune data before
        country_configs (dict[Country, CountryDataConfiguration]): Per-country configurations
        row_data_config (ROWDataConfiguration): Rest of world configuration
        purpose (str): Description of the simulation's purpose
        author (str): Author of the simulation configuration
        aggregate_industries (bool): Whether to aggregate industries
        can_disaggregation (bool): Whether to enable Canadian industry disaggregation
        seed (int, optional): Random seed for reproducibility
        aggregation_structure (dict[Country, list[Country | Region]], optional):
            Maps parent entities to their components (regions/countries)

    Example:
        ```python
        config = DataConfiguration(
            year=2023,
            quarter=1,
            country_configs={
                Country.FRANCE: CountryDataConfiguration(...),
                Country.GERMANY: CountryDataConfiguration(...)
            },
            aggregate_industries=False,
            seed=42
        )
        ```
    """

    year: int
    quarter: int = 1
    time_unit: int = Field(4, ge=1, le=12)
    prune_date: Optional[date] = None
    country_configs: dict[Country, CountryDataConfiguration]
    row_data_config: ROWDataConfiguration = ROWDataConfiguration()
    purpose: str = ""
    author: str = "INET"
    aggregate_industries: bool = False
    can_disaggregation: bool = False
    seed: Optional[int] = None
    aggregation_structure: Optional[dict[Country, list[Country | Region]]] = None

    def model_post_init(self, __context: Any) -> None:
        """
        Validate the configuration after initialization.

        This method ensures that:
        1. Non-EU countries have proxy EU countries specified
        2. All components in aggregation_structure have corresponding configs
        3. No component appears in multiple parent entities

        Args:
            __context (Any): Pydantic initialization context

        Raises:
            ValueError: If validation fails
        """
        # Check EU proxy countries
        for country, country_config in self.country_configs.items():
            if country_config.eu_proxy_country is None and not country.is_eu_country:
                raise ValueError(f"{country} is not in EU: please set an EU proxy country.")

        # Validate aggregation structure if present
        if self.aggregation_structure:
            # Check that all components have configs
            all_components = set()
            for components in self.aggregation_structure.values():
                all_components.update(components)

            missing_configs = all_components - set(self.country_configs.keys())
            if missing_configs:
                raise ValueError(f"Missing configurations for components: {missing_configs}")

            # Check for duplicate components
            component_counts = {}
            for components in self.aggregation_structure.values():
                for component in components:
                    component_counts[component] = component_counts.get(component, 0) + 1

            duplicates = {comp: count for comp, count in component_counts.items() if count > 1}
            if duplicates:
                raise ValueError(f"Components appear in multiple parent entities: {duplicates}")

    @property
    def countries(self) -> list[Country]:
        """
        Get the list of countries in the configuration.

        Returns:
            list[Country]: List of configured countries
        """
        return list(self.country_configs.keys())

    def get_components(self, entity: Country | Region) -> list[Country | Region]:
        """
        Get all components (regions/countries) for a given entity.

        Args:
            entity (Country | Region): The parent entity to get components for

        Returns:
            list[Country | Region]: List of components, or empty list if not found
        """
        if self.aggregation_structure and entity in self.aggregation_structure:
            return self.aggregation_structure[entity]
        return []

    def is_aggregated(self, entity: Country | Region) -> bool:
        """
        Check if an entity is disaggregated into components.

        Args:
            entity (Country | Region): The entity to check

        Returns:
            bool: True if the entity has components, False otherwise
        """
        return bool(self.get_components(entity))

    def get_parent(self, component: Country | Region) -> Optional[Country]:
        """
        Get the parent entity for a component.

        Args:
            component (Country | Region): The component to find the parent for

        Returns:
            Optional[Country]: The parent entity if found, None otherwise
        """
        if not self.aggregation_structure:
            return None
        for parent, components in self.aggregation_structure.items():
            if component in components:
                return parent
        return None
