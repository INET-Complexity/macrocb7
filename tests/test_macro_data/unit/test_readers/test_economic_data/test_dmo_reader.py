import pytest

from macro_data.readers.economic_data.dmo_reader import DMOReader


class TestDMOReader:
    def test_loads_initialisation_quarter(self, data_path):
        reader = DMOReader(path=data_path / "DMO", year=2019, quarter=1)

        assert reader.as_of_date.isoformat() == "2019-03-31"
        assert len(reader.gilts_in_issue) == 74
        assert len(reader.gilt_holders) == 8
        assert reader.gilts_in_issue["amount_in_issue_mn"].sum() == pytest.approx(1_484_727.7)
        assert reader.gilt_holders.loc[
            reader.gilt_holders["holder"] == "overseas", "amount_mn"
        ].iloc[0] == pytest.approx(556_491.0)

        gilts_display = reader.gilts_in_issue[
            ["name", "gilt_type", "maturity_date", "amount_in_issue_mn"]
        ]
        holdings_display = reader.gilt_holders[
            ["holder", "holder_label_raw", "amount_mn", "share_pct"]
        ]

        print("\nGilts in issue:")
        print(gilts_display.to_string(index=False))
        print("\nGilt holdings:")
        print(holdings_display.to_string(index=False))
