from typing import Literal

from pydantic import BaseModel


class FirmsDataConfiguration(BaseModel):
    """
    Configuration settings for firm behavior and initial conditions.

    This class controls how synthetic firm data is generated, including initial
    financial conditions and operational parameters.

    Attributes:
        constructor (Literal["Compustat", "Default"]): The data constructor to use
        zero_initial_deposits (bool): Whether firms start with zero deposits
        zero_initial_debt (bool): Whether firms start with zero debt
        initial_inventory_to_input_fraction (float): Ratio of initial inventory to inputs
        intermediate_inputs_utilisation_rate (float): Rate at which intermediate inputs are used
        capital_inputs_utilisation_rate (float): Rate at which capital inputs are used
    """

    constructor: Literal["Compustat", "Default"] = "Compustat"
    zero_initial_deposits: bool = True
    zero_initial_debt: bool = True
    initial_inventory_to_input_fraction: float = 0
    intermediate_inputs_utilisation_rate: float = 1.0
    capital_inputs_utilisation_rate: float = 1.0

