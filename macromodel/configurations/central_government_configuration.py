from typing import Literal

from pydantic import BaseModel


class SocialBenefits(BaseModel):
    name: Literal[
        "ConstantSocialBenefitsSetter",
        "CPISocialBenefitsSetter",
        "DefaultSocialBenefitsSetter",
        "GrowthSocialBenefitsSetter",
    ] = "CPISocialBenefitsSetter"
    path_name: str = "social_benefits"
    parameters: dict = {}


class SocialHousing(BaseModel):
    name: Literal["DefaultSocialHousing"] = "DefaultSocialHousing"
    path_name: str = "social_housing"
    parameters: dict = {"rent_as_fraction_of_unemployment_rate": 0.25}


class GiltPricing(BaseModel):
    """Gilt auction pricing.

    ``ScalarPremia`` adds a stock-implied term premium per year of maturity to the policy
    rate; ``PolicyRatePlusRiskPremium`` prices all maturities at the policy rate and takes
    only ``deficit_risk_premium_scale``.

    Parameters:
        default_term_premium_per_year: Annual term premium over the policy rate used
            when no gilt in issue has a positive maturity (``ScalarPremia`` only).
        deficit_risk_premium_scale: Percentage points added to realised auction yields
            per unit of the quarterly deficit-to-debt ratio.
    """

    name: Literal["ScalarPremia", "PolicyRatePlusRiskPremium"] = "PolicyRatePlusRiskPremium"
    path_name: str = "gilt_pricing"
    parameters: dict = {"deficit_risk_premium_scale": 3.0}


class CentralGovernmentFunctions(BaseModel):
    social_benefits: SocialBenefits = SocialBenefits()
    social_housing: SocialHousing = SocialHousing()
    gilt_pricing: GiltPricing = GiltPricing()


class CentralGovernmentConfiguration(BaseModel):
    functions: CentralGovernmentFunctions = CentralGovernmentFunctions()
