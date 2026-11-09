from typing import Literal

from pydantic import BaseModel


class SocialBenefits(BaseModel):
    name: Literal["ConstantSocialBenefitsSetter", "DefaultSocialBenefitsSetter", "GrowthSocialBenefitsSetter"] = (
        "GrowthSocialBenefitsSetter"
    )
    path_name: str = "social_benefits"
    parameters: dict = {}


class SocialHousing(BaseModel):
    name: Literal["DefaultSocialHousing"] = "DefaultSocialHousing"
    path_name: str = "social_housing"
    parameters: dict = {"rent_as_fraction_of_unemployment_rate": 0.25}


class GiltPricing(BaseModel):
    """Gilt auction pricing.

    Parameters:
        default_term_premium_per_year: Annual term premium over the policy rate used
            when no gilt in issue has a positive maturity.
        deficit_risk_premium_scale: Percentage points added to realised auction yields
            per unit of the quarterly deficit-to-debt ratio.
    """

    name: Literal["ScalarPremia"] = "ScalarPremia"
    path_name: str = "gilt_pricing"
    parameters: dict = {"default_term_premium_per_year": 0.001, "deficit_risk_premium_scale": 1.0}


class CentralGovernmentFunctions(BaseModel):
    social_benefits: SocialBenefits = SocialBenefits()
    social_housing: SocialHousing = SocialHousing()
    gilt_pricing: GiltPricing = GiltPricing()


class CentralGovernmentConfiguration(BaseModel):
    functions: CentralGovernmentFunctions = CentralGovernmentFunctions()
