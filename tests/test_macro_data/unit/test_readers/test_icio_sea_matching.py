import numpy as np
import pandas as pd

from macro_data.readers.icio_sea_matching import get_sea
from macro_data.readers.socioeconomic_data.structural_data_reader import (
    StructuralDataReader,
)


def test_get_sea_follows_the_reader_industry_order():
    # ONS lists L68BXL683 before L683, while the structural table is sorted alphabetically.
    industries = ["L68BXL683", "L68A", "L683"]
    index = pd.MultiIndex.from_product([["GBR"], sorted(industries)], names=["Country", "Industry"])
    df = pd.DataFrame({"Value Added": [1.0, 2.0, 3.0]}, index=index)
    reader = StructuralDataReader(df=df, year=2019, industries=industries, exchange_rates=None)
    np.testing.assert_allclose(get_sea("GBR", "Value Added", reader), [3.0, 2.0, 1.0])
