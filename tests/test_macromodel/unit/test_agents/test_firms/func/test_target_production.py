from macromodel.agents.firms.func.target_production import (
    GrowthSeekingTargetProductionSetter,
)
from macromodel.configurations.firms_configuration import (
    FirmsFunctions,
    TargetProduction,
)
from macromodel.util.function_mapping import functions_from_model


def test_growth_seeking_target_production_resolves_via_functions_from_model():
    functions = functions_from_model(
        FirmsFunctions(target_production=TargetProduction(name="GrowthSeekingTargetProductionSetter")),
        "macromodel.agents.firms",
    )
    assert isinstance(functions["target_production"], GrowthSeekingTargetProductionSetter)
