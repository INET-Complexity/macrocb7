from pydantic import BaseModel, Field


class CentralBankDataConfiguration(BaseModel):
    """
    Configuration for central bank parameters.

    This class defines the monetary policy parameters for the central bank.

    Attributes:
        inflation_target (float): Target inflation rate (between 0 and 1)
    """

    inflation_target: float = Field(0.02, ge=0.0, le=1.0)
