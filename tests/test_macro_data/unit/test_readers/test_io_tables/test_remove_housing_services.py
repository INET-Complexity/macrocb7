import pandas as pd
import pytest

from macro_data.readers.io_tables.icio_reader import remove_housing_services


def test_rent_leaves_goods_market_with_its_share_of_inputs():
    rows = pd.MultiIndex.from_tuples([("GBR", "F"), ("GBR", "L"), ("TOTAL", "Value Added")])
    columns = pd.MultiIndex.from_tuples([("GBR", "F"), ("GBR", "L"), ("GBR", "Household Consumption")])
    iot = pd.DataFrame([[0.0, 20.0, 80.0], [0.0, 0.0, 100.0], [100.0, 80.0, float("nan")]], index=rows, columns=columns)

    removed = remove_housing_services(iot, "GBR", "L", 75.0)

    assert removed == 75.0
    # L sells 100, so 75% of its inputs and value added go with the rent.
    assert iot[("GBR", "L")].tolist() == pytest.approx([5.0, 0.0, 20.0])
    assert iot.at[("GBR", "F"), ("GBR", "Household Consumption")] == pytest.approx(95.0)
    assert iot.loc[("GBR", "L")].sum() == pytest.approx(iot[("GBR", "L")].sum())
