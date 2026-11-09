"""Unit tests for proxy-override routing in ``create_country_configurations``.

The dispatch rule under test: if the caller supplies an entry in
``proxy_country_dict`` for a country, that proxy is honoured on the resulting
``CountryDataConfiguration.eu_proxy_country`` regardless of whether the country
has its own native microdata. Countries without native microdata still require
a proxy entry.
"""

from __future__ import annotations

import pytest

from macro_data.configuration.countries import Country
from macro_data.configuration_utils import create_country_configurations


class TestProxyOverride:
    """Tests for the proxy-override behaviour of ``create_country_configurations``."""

    def test_no_proxy_keeps_eu_proxy_country_unset_for_native_microdata(self):
        """A country with native microdata and no proxy should have eu_proxy_country=None."""
        configs = create_country_configurations(countries=["GBR"], scale=10_000)

        gbr_config = configs[Country.UNITED_KINGDOM]
        assert gbr_config.eu_proxy_country is None

    def test_explicit_proxy_overrides_native_microdata(self):
        """An explicit proxy entry must be honoured even when the country has
        native microdata (this is the GBR→FRA use case)."""
        configs = create_country_configurations(
            countries=["GBR"],
            scale=10_000,
            proxy_country_dict={"GBR": "FRA"},
        )

        gbr_config = configs[Country.UNITED_KINGDOM]
        assert gbr_config.eu_proxy_country == Country.FRANCE

    def test_proxy_accepts_country_enum_keys_and_values(self):
        """The proxy dict should accept Country enums as well as strings."""
        configs = create_country_configurations(
            countries=[Country.UNITED_KINGDOM],
            scale=10_000,
            proxy_country_dict={Country.UNITED_KINGDOM: Country.FRANCE},
        )

        assert configs[Country.UNITED_KINGDOM].eu_proxy_country == Country.FRANCE

    def test_non_microdata_country_requires_proxy(self):
        """Countries without native microdata still error if no proxy is supplied."""
        with pytest.raises(ValueError, match="has no household microdata"):
            create_country_configurations(countries=["USA"], scale=10_000)

    def test_non_microdata_country_with_proxy_sets_eu_proxy_country(self):
        """The pre-existing proxy-required path still works as before."""
        configs = create_country_configurations(
            countries=["USA"],
            scale=10_000,
            proxy_country_dict={"USA": "FRA"},
        )

        assert configs[Country.UNITED_STATES].eu_proxy_country == Country.FRANCE

    def test_proxy_without_microdata_rejected(self):
        """A proxy country that itself lacks microdata must be rejected."""
        with pytest.raises(ValueError, match="has no household microdata"):
            create_country_configurations(
                countries=["GBR"],
                scale=10_000,
                proxy_country_dict={"GBR": "USA"},
            )

    def test_mixed_countries_with_and_without_proxy(self):
        """Mixing native, proxy-override, and proxy-required countries in one call."""
        configs = create_country_configurations(
            countries=["FRA", "GBR", "USA"],
            scale=10_000,
            proxy_country_dict={"GBR": "FRA", "USA": "FRA"},
        )

        assert configs[Country.FRANCE].eu_proxy_country is None
        assert configs[Country.UNITED_KINGDOM].eu_proxy_country == Country.FRANCE
        assert configs[Country.UNITED_STATES].eu_proxy_country == Country.FRANCE
