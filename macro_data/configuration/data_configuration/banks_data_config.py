from typing import Literal

from pydantic import BaseModel


class InterestRates(BaseModel):
    """
    Configuration for interest rate markups on different types of loans.

    This class defines the markup rates that banks add to the base interest rate
    for different types of loans.

    Attributes:
        consumption_loans_markup (float): Additional markup for consumption loans
        mortgage_markup (float): Additional markup for mortgages
        household_overdraft_markup (float): Additional markup for household overdrafts
    """

    consumption_loans_markup: float = 0.01
    mortgage_markup: float = 0.1
    household_overdraft_markup: float = 0.01


class BanksDataConfiguration(BaseModel):
    """
    Configuration for bank behavior and loan parameters.

    This class controls how synthetic bank data is generated, including loan
    maturities and interest rate settings.

    Attributes:
        constructor (Literal["Compustat", "Default"]): The data constructor to use
        long_term_firm_loan_maturity (int): Maturity period (months) for long-term firm loans
        consumption_exp_loan_maturity (int): Maturity period (months) for consumption loans
        mortgage_maturity (int): Maturity period (months) for mortgages
        interest_rates (InterestRates): Interest rate markup configuration
    """

    constructor: Literal["Compustat", "Default"] = "Compustat"
    long_term_firm_loan_maturity: int = 60
    consumption_exp_loan_maturity: int = 12
    mortgage_maturity: int = 120
    interest_rates: InterestRates = InterestRates()
