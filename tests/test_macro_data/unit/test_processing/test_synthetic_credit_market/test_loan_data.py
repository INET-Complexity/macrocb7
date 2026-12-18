import numpy as np
import pandas as pd

from macro_data.processing.synthetic_credit_market.loan_data import MortgageLoans


def test_mortgage_principal_is_hmr_plus_other_property_mortgages():
    bank_data = pd.DataFrame({"Interest Rates on Mortgages": [0.03, 0.035]})
    household_data = pd.DataFrame(
        {
            "Outstanding Balance of HMR Mortgages": [50.0, np.nan, 25.0, 0.0],
            "Outstanding Balance of Mortgages on other Properties": [5.0, 40.0, np.nan, 0.0],
            "Corresponding Bank ID": [0, 1, 1, 0],
        }
    )

    mortgages = MortgageLoans.from_agent_data(bank_data, household_data, mortgage_maturity=120)

    # NaN counts as zero debt
    expected_principal = np.array(
        [
            [55.0, 0.0, 0.0, 0.0],
            [0.0, 40.0, 25.0, 0.0],
        ]
    )
    np.testing.assert_allclose(mortgages.principal, expected_principal)
