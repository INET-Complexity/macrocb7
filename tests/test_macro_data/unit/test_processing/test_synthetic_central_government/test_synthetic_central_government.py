import pathlib

import numpy as np
import pandas as pd
import pytest

from macro_data.configuration.countries import Country
from macro_data.processing.synthetic_central_government.default_synthetic_central_government import (
    GBP_PER_MN,
    DefaultSyntheticCGovernment,
    compute_maturity_weights,
    process_gilts_in_issue,
)
from macro_data.readers.economic_data.dmo_reader import DMOReader

PARENT = pathlib.Path(__file__).parent.parent.parent.parent.resolve()


class TestSyntheticCentralGovernment:
    def test__create(self, readers):
        central_gov = DefaultSyntheticCGovernment.from_readers(readers=readers, country_name=Country("FRA"), year=2014)
        # Check if we have all the necessary fields
        for central_gov_field in [
            "Debt",
            "Total Unemployment Benefits",
            "Other Social Benefits",
        ]:
            assert central_gov_field in central_gov.central_gov_data.columns

        # Check if there are any missing values
        assert not np.any(pd.isna(central_gov.central_gov_data))

    def test_non_gbr_skips_dmo(self, readers):
        central_gov = DefaultSyntheticCGovernment.from_readers(
            readers=readers,
            country_name=Country("FRA"),
            year=2014,
        )

        assert central_gov.gilts_in_issue is None
        assert central_gov.gilt_holders is None
        assert central_gov.maturity_weights is None

    def test_process_gilts_in_issue(self, data_path):
        reader = DMOReader(path=data_path / "DMO", year=2019, quarter=1)
        gilts = process_gilts_in_issue(reader.gilts_in_issue, year=2019, quarter=1)

        assert "coupon_dates" not in gilts.columns
        assert "maturity_date" not in gilts.columns
        assert gilts.loc[gilts["name"].str.startswith("1¾%"), "interest_rate"].iloc[0] == pytest.approx(1.75)

        jan_jul = gilts[gilts["name"] == "2% Treasury Gilt 2020"].iloc[0]
        assert jan_jul["coupon_q1q3"] == 1
        assert jan_jul["coupon_q2q4"] == 0

        jun_dec = gilts[gilts["name"] == "8% Treasury Stock 2021"].iloc[0]
        assert jun_dec["coupon_q1q3"] == 0
        assert jun_dec["coupon_q2q4"] == 1

        assert gilts.loc[gilts["name"] == "1¾% Treasury Gilt 2019", "maturity_year"].iloc[0] == 2019
        assert gilts.loc[gilts["name"] == "1¾% Treasury Gilt 2019", "maturity_quarter"].iloc[0] == 3
        assert gilts.loc[gilts["name"] == "1¾% Treasury Gilt 2019", "quarters_til_maturity"].iloc[0] == 2
        assert gilts.loc[gilts["name"] == "1¾% Treasury Gilt 2019", "coupon_due"].iloc[0] == pytest.approx(
            0.5 * (1.75 / 100) * 36504.8 * GBP_PER_MN
        )
        assert (
            gilts.loc[gilts["name"] == "1¾% Treasury Gilt 2019", "coupon_due"].iloc[0]
            < gilts.loc[gilts["name"] == "1¾% Treasury Gilt 2019", "amount_in_issue"].iloc[0]
        )
        assert gilts.loc[gilts["name"] == "2% Treasury Gilt 2020", "quarters_til_maturity"].iloc[0] == 6

        ilg = gilts[gilts["gilt_type"] == "index-linked"].iloc[0]
        assert ilg["index_ratio"] == pytest.approx(1.13288, rel=1e-4)
        assert ilg["uplifted_amount"] == pytest.approx(8182.9 * 1.13288 * GBP_PER_MN, rel=1e-4)

        gilt_2071 = gilts[gilts["name"] == "1⅝% Treasury Gilt 2071"].iloc[0]
        assert gilt_2071["maturity_year"] == 2071
        assert gilt_2071["quarters_til_maturity"] == 211

        maturity_weights = compute_maturity_weights(gilts)
        assert min(maturity_weights) >= 0
        weight_at_2q = (
            gilts.loc[gilts["quarters_til_maturity"] == 2, "amount_in_issue"].sum() / gilts["amount_in_issue"].sum()
        )
        assert maturity_weights[2] == pytest.approx(weight_at_2q)
        assert sum(maturity_weights.values()) == pytest.approx(1.0)

        gilts_display = gilts[
            [
                "name",
                "interest_rate",
                "coupon_q1q3",
                "coupon_q2q4",
                "maturity_year",
                "maturity_quarter",
                "quarters_til_maturity",
                "coupon_due",
                "amount_in_issue",
            ]
        ]

        print("\nProcessed gilts in issue:")
        print(gilts_display.to_string(index=False))
        print("\nMaturity weights:")
        print(pd.Series(maturity_weights, name="weight").sort_index().to_string())
