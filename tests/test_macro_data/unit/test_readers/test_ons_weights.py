import numpy as np
import pandas as pd

from macro_data.readers.default_readers import ons_household_quantile_weights
from macro_data.readers.io_tables.icio_reader import intermediate_column_shares
from macro_data.readers.io_tables.industries import AGGREGATED_INDUSTRIES


def test_ons_quantile_weights_follow_the_household_column():
    household = pd.Series({"A01": 30.0, "A02": 10.0, "C101": 40.0})
    sections = pd.DataFrame(0.0, index=AGGREGATED_INDUSTRIES, columns=["Q1", "Q2"])
    sections.loc["A", ["Q1", "Q2"]] = [0.8, 0.2]
    sections.loc["C", ["Q1", "Q2"]] = [0.2, 0.8]

    weights = ons_household_quantile_weights(household, sections)

    assert list(weights.columns) == ["Q1", "Q2"]
    assert np.allclose(weights.sum(axis=0), 1.0)
    # Within agriculture the ONS column is 3:1, in both quintiles.
    assert np.isclose(weights.loc[0, "Q1"] / weights.loc[1, "Q1"], 3.0)
    assert np.isclose(weights.loc[0, "Q2"] / weights.loc[1, "Q2"], 3.0)
    # The poorer quintile puts more of its spending on agriculture.
    assert weights.loc[0, "Q1"] + weights.loc[1, "Q1"] > weights.loc[0, "Q2"] + weights.loc[1, "Q2"]


def test_intermediate_column_shares_use_each_buyers_purchases():
    use = pd.DataFrame(
        [[2.0, 0.0], [2.0, 0.0], [0.0, 5.0]],
        index=["A01", "C101", "D351"],
        columns=["C101", "D351"],
    )

    shares = intermediate_column_shares(use)

    assert np.allclose(shares["C101"], [0.5, 0.5, 0.0])
    assert np.allclose(shares["D351"], [0.0, 0.0, 1.0])
    assert shares.sum().tolist() == [1.0, 1.0]
