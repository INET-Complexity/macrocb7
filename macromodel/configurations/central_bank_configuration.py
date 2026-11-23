from typing import Literal, Optional

from pydantic import BaseModel, Field


class CentralBankPolicy(BaseModel):
    """Central bank policy rate determination configuration.

    Defines the mechanism for setting monetary policy through:
    - Interest rate determination
    - Policy rule implementation
    - Rate adjustment mechanisms

    The configuration supports:
    - Constant policy rates: Fixed interest rates
    - Inflation-only policy rates: Rate adjustment based solely on inflation
    - Poledna policy rates: Dynamic rate adjustment based on economic conditions

    Attributes:
        path_name (str): Module path for policy rate functions
        name (Literal): Selected policy mechanism ("ConstantPolicyRate", "InflationOnlyPolicyRate", "PolednaPolicyRate")
        parameters (dict): Configuration parameters for policy implementation
    """

    path_name: str = "policy_rate"
    name: Literal["ConstantPolicyRate", "PolednaPolicyRate", "InflationOnlyPolicyRate"] = "InflationOnlyPolicyRate"
    parameters: dict = {}


class CentralBankFunctions(BaseModel):
    """Collection of central bank function configurations.

    Aggregates the various functional components that define
    central bank operations through:
    - Monetary policy implementation
    - Interest rate management
    - Policy rule execution

    Attributes:
        policy_rate (CentralBankPolicy): Policy rate determination configuration
    """

    policy_rate: CentralBankPolicy = CentralBankPolicy()


class CentralBankRuleParameters(BaseModel):
    """Calibrated Taylor-rule parameters overriding the estimates in the synthetic data.

    Rates are annual; smoothing is per quarter. Set a field to ``None`` to use the
    data estimate instead. Defaults are standard calibrations: an inflation response
    above 1 (Taylor principle), quarterly smoothing of 0.8, and a UK natural real rate
    of 0.75% a year.

    Attributes:
        rho (Optional[float]): Interest rate smoothing per quarter
        r_star (Optional[float]): Natural real interest rate (annual)
        xi_pi (Optional[float]): Response to inflation gap
        xi_gamma (Optional[float]): Response to growth (PolednaPolicyRate only)
    """

    rho: Optional[float] = Field(0.8, ge=0.0, lt=1.0)
    r_star: Optional[float] = 0.0075
    xi_pi: Optional[float] = Field(1.5, ge=0.0)
    xi_gamma: Optional[float] = None


class CentralBankConfiguration(BaseModel):
    """Complete central bank behavior configuration.

    Defines the overall configuration for central bank operations through:
    - Policy frameworks
    - Operational procedures
    - Monetary tools
    - Implementation mechanisms

    The configuration determines how the central bank:
    - Sets interest rates
    - Implements monetary policy
    - Responds to economic conditions
    - Manages policy transmission

    Attributes:
        functions (CentralBankFunctions): Collection of function configurations
            that define central bank behavior
        rule_parameters (CentralBankRuleParameters): Calibrated policy-rule
            parameters overriding the data estimates
    """

    functions: CentralBankFunctions = CentralBankFunctions()
    rule_parameters: CentralBankRuleParameters = CentralBankRuleParameters()
