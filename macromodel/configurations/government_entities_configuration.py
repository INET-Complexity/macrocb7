from typing import Literal

from pydantic import BaseModel


class Consumption(BaseModel):
    name: Literal[
        "AutoregressiveGovernmentConsumptionSetter",
        "ConstantGrowthGovernmentConsumptionSetter",
        "ExogenousGovernmentConsumptionSetter",
        "AutoregressiveGrowthGovernmentConsumptionSetter",
        "RevenueGrowthGovernmentConsumptionSetter",
    ] = "RevenueGrowthGovernmentConsumptionSetter"
    path_name: str = "consumption"
    parameters: dict = {"consistency": 1.0}


class GovernmentFunctions(BaseModel):
    consumption: Consumption = Consumption()


class GovernmentEntitiesConfiguration(BaseModel):
    functions: GovernmentFunctions = GovernmentFunctions()
