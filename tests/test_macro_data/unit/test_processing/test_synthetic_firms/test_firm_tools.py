import numpy as np
import pandas as pd

from macro_data.processing.synthetic_firms.firm_tools import (
    add_number_employees_compustat,
)


def test_negative_compustat_headcounts_still_give_every_firm_an_employee():
    firm_data = pd.DataFrame({"Industry": [0, 0, 0]})
    compustat = pd.DataFrame({"Number of Employees": [-60.0, 1.0, np.nan]})

    firm_data = add_number_employees_compustat(firm_data, compustat, [10], [3], n_industries=1)

    assert (firm_data["Number of Employees"] >= 1).all()
    assert firm_data["Number of Employees"].sum() == 10
