from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from macromodel.utils_cb7.extract_domestic_production_destination import (
    extract_domestic_production_destination,
)


class _FakeTS:
    def __init__(self, **kwargs):
        self.dicts = {key: value if isinstance(value, list) else [value] for key, value in kwargs.items()}

    def get_keys(self):
        return list(self.dicts)

    def historic(self, item):
        return self.dicts[item]


def test_extract_domestic_production_destination(tmp_path):
    n_t = 2
    n_firms = 2
    n_ind = 2
    firm_industry = np.array([0, 1])

    production = np.array([[10.0, 40.0], [12.0, 44.0]])
    sold = np.array([[9.0, 30.0], [11.0, 33.0]])
    inventory = np.array([[5.0, 20.0], [6.0, 21.0]])
    sold_to_gbr = np.array([[8.0, 20.0], [9.0, 22.0]])
    sold_to_row = np.array([[1.0, 10.0], [2.0, 11.0]])

    from_gbr_firms = np.zeros((n_t, n_firms, n_ind))
    from_gbr_firms[0, 0, 0] = 3.0
    from_gbr_firms[0, 1, 0] = 1.0
    from_gbr_firms[1, 0, 0] = 4.0
    from_gbr_firms[1, 1, 0] = 1.0
    from_gbr_firms[:, :, 1] = 5.0

    ii = np.zeros((n_t, n_firms, n_ind))
    cap = np.zeros((n_t, n_firms, n_ind))
    ii[:, :, 0] = 2.0
    cap[:, :, 0] = 2.0
    ii[:, :, 1] = 4.0
    cap[:, :, 1] = 1.0

    hh_from_gbr = np.zeros((n_t, 1, n_ind))
    hh_from_gbr[0, 0, 0] = 2.0
    hh_from_gbr[1, 0, 0] = 2.5
    hh_from_gbr[:, 0, 1] = 8.0

    gov_from_gbr = np.zeros((n_t, 1, n_ind))
    gov_from_gbr[0, 0, 0] = 2.0
    gov_from_gbr[1, 0, 0] = 1.5
    gov_from_gbr[:, 0, 1] = 1.0

    row_from_gbr = np.zeros((n_t, 1, n_ind))
    row_from_gbr[0, 0, 0] = 1.0
    row_from_gbr[1, 0, 0] = 2.0
    row_from_gbr[0, 0, 1] = 10.0
    row_from_gbr[1, 0, 1] = 11.0

    firms = SimpleNamespace(
        industries=["B05", "C19"],
        states={"Industry": firm_industry},
        ts=_FakeTS(
            production=[production[0], production[1]],
            real_amount_sold=[sold[0], sold[1]],
            inventory=[inventory[0], inventory[1]],
            real_amount_sold_to_GBR=[sold_to_gbr[0], sold_to_gbr[1]],
            real_amount_sold_to_ROW=[sold_to_row[0], sold_to_row[1]],
            real_amount_bought_from_GBR=[from_gbr_firms[0], from_gbr_firms[1]],
            real_amount_bought_as_intermediate_inputs=[ii[0], ii[1]],
            real_amount_bought_as_capital_goods=[cap[0], cap[1]],
        ),
    )
    country = SimpleNamespace(
        firms=firms,
        households=SimpleNamespace(ts=_FakeTS(real_amount_bought_from_GBR=[hh_from_gbr[0], hh_from_gbr[1]])),
        government_entities=SimpleNamespace(ts=_FakeTS(real_amount_bought_from_GBR=[gov_from_gbr[0], gov_from_gbr[1]])),
    )
    simulation = SimpleNamespace(
        countries={"GBR": country},
        rest_of_the_world=SimpleNamespace(
            country_name="ROW",
            ts=_FakeTS(real_amount_bought_from_GBR=[row_from_gbr[0], row_from_gbr[1]]),
        ),
    )

    out_path = tmp_path / "dest.csv"
    df = extract_domestic_production_destination(simulation, "GBR", output_path=out_path)

    assert out_path.exists()
    assert list(df.columns.get_level_values("industry").unique()) == ["B05", "C19"]
    assert df[("B05", "production")].tolist() == [10.0, 12.0]
    assert df[("B05", "inventory_change")].tolist() == [0.0, 1.0]
    assert df[("B05", "households")].tolist() == [2.0, 2.5]
    assert df[("B05", "government")].tolist() == [2.0, 1.5]
    assert df[("B05", "exports")].tolist() == [1.0, 2.0]
    # Firm B05 purchases from GBR total 4 then 5; II share 0.5 so 2 then 2.5
    assert df[("B05", "firms_intermediate")].tolist() == pytest.approx([2.0, 2.5])
    assert df[("B05", "firms_capital")].tolist() == pytest.approx([2.0, 2.5])
    assert df[("B05", "accounted")].tolist() == pytest.approx([9.0, 11.0])
    assert df[("B05", "residual")].tolist() == pytest.approx([0.0, 0.0])

    loaded = pd.read_csv(out_path, header=[0, 1], index_col=0)
    assert loaded.shape[0] == 2


def test_extract_domestic_production_destination_unknown_country():
    simulation = SimpleNamespace(countries={})
    with pytest.raises(ValueError, match="not found"):
        extract_domestic_production_destination(simulation, "GBR")
