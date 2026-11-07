from pathlib import Path

import pandas as pd
import pytest

from macro_data.configuration.countries import Country
from macro_data.configuration.dataconfiguration import DataConfiguration
from macro_data.configuration_utils import default_data_configuration
from macro_data.readers.economic_data.exchange_rates import ExchangeRatesReader
from macro_data.readers.io_tables.ons_io_reader import ONSIOReader

SAMPLE_ROOT = Path(__file__).parents[2] / "sample_raw_data"
WORKBOOK = SAMPLE_ROOT / "ons" / "ons_input_output_supply_use_tables.xlsx"
SHARES = {Country("GBR"): {"Firm": 0.6, "Household": 0.25, "Government": 0.15}}


def _exchange_rates() -> ExchangeRatesReader:
    return ExchangeRatesReader.from_csv(SAMPLE_ROOT / "exchange_rates" / "exchange_rates.csv")


def _supply_imports(year: int) -> float:
    frame = pd.read_excel(WORKBOOK, sheet_name=f"Table 1 - Supply {year}", header=None)
    header = next(
        index
        for index, row in frame.iterrows()
        if any(
            pd.notna(value) and "Total imports of goods and services" in " ".join(str(value).split())
            for value in row.tolist()
        )
    )
    column = next(
        int(col)
        for col, value in frame.loc[header].items()
        if pd.notna(value) and "Total imports of goods and services" in " ".join(str(value).split())
    )
    total = 0.0
    for index, code in frame.iloc[:, 0].items():
        if not (isinstance(code, str) and code.startswith("CPA_")):
            continue
        value = pd.to_numeric(frame.iat[int(index), column], errors="coerce")
        if pd.notna(value):
            total += max(float(value), 0.0)
    return total


def test_ons_supply_use_reader_matches_supply_imports():
    exchange_rates = _exchange_rates()
    reader = ONSIOReader.from_supply_use(
        path=WORKBOOK,
        year=2014,
        exchange_rates=exchange_rates,
        investment_fractions=SHARES,
        considered_countries=[Country("GBR")],
    )

    assert len(reader.industries) == 103
    assert "L68A" not in reader.industries
    assert reader.imputed_rents[Country("GBR")] > 0
    assert reader.considered_countries == [Country("GBR")]
    assert "ROW" in set(reader.iot.index.get_level_values(0))
    assert reader.get_value_added("GBR").min() >= 0

    gbp_per_usd = exchange_rates.from_usd_to_lcu("GBR", 2014)
    imports_gbp_million = reader.get_imports("GBR").sum() * reader.yearly_factor / 1e6 * gbp_per_usd
    assert imports_gbp_million == pytest.approx(_supply_imports(2014))


def test_ons_reader_rejects_other_countries():
    with pytest.raises(ValueError, match="only modelled country"):
        ONSIOReader.from_supply_use(
            path=WORKBOOK,
            year=2014,
            exchange_rates=_exchange_rates(),
            investment_fractions={Country("FRA"): {"Firm": 1.0, "Household": 0.0, "Government": 0.0}},
            considered_countries=[Country("FRA")],
        )


def test_ons_io_config_is_gbr_only():
    config = default_data_configuration(countries=["GBR"], use_ons_io=True)
    assert config.use_ons_io
    assert config.aggregate_industries is False

    with pytest.raises(ValueError, match="only modelled country"):
        default_data_configuration(countries=["FRA"], use_ons_io=True)

    with pytest.raises(ValueError, match="proxy country"):
        default_data_configuration(
            countries=["GBR"],
            proxy_country_dict={"GBR": "FRA"},
            use_ons_io=True,
        )

    dumped = config.model_dump()
    dumped["aggregate_industries"] = True
    with pytest.raises(ValueError, match="aggregate_industries"):
        DataConfiguration(**dumped)
