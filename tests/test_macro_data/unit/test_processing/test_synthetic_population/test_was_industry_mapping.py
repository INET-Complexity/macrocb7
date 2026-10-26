import pandas as pd

from macro_data.processing.synthetic_population.was_individual_tools import (
    sic_to_industry,
)
from macro_data.readers import AGGREGATED_INDUSTRIES, ALL_INDUSTRIES


def test_sic_to_industry_detailed():
    """5-digit codes (leading zero lost), 2-digit divisions and WAS missing codes map to industry positions."""
    sic = pd.Series([1110, 2, 18129, 47110, 62, 86101, 97000, -9, -8, 4])
    expected = ["A01", "A01", "C17", "G", "J62", "Q", "R_S", None, None, None]  # division 04 does not exist
    mapped = sic_to_industry(sic, ALL_INDUSTRIES)
    assert [ALL_INDUSTRIES[int(i)] if pd.notna(i) else None for i in mapped] == expected


def test_sic_to_industry_aggregate_fallback():
    """Detailed industries fall back to their section when the model runs on aggregate sectors."""
    mapped = sic_to_industry(pd.Series([1110, 25110, 49100, 94110]), AGGREGATED_INDUSTRIES)
    assert [AGGREGATED_INDUSTRIES[int(i)] for i in mapped] == ["A", "C", "H", "R_S"]
