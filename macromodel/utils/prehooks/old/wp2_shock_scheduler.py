"""Shock scheduler pre-hook for Work Package 2 of the MacroCB7 project.

This module provides a function to create a single pre-hook that runs multiple
shock hooks (consumption weights, subsidies, etc.) at a common timestep.
"""

from typing import Callable

from macrocb7.macromodel.utils.prehooks.old.cons_weights_shock import (
    create_cons_weights_shock_hook,
)
from macrocb7.macromodel.utils.prehooks.old.firms_intermediate_inputs import (
    create_firms_intermediate_inputs_shock_hook,
)
from macromodel.simulation import Simulation


def create_wp2_shock_scheduler(
    target_year: int,
    target_month: int,
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook that runs all WP2 shock hooks at the given timestep.

    The returned hook invokes each shock (consumption weights, etc.) in sequence
    when (year, month) matches (target_year, target_month). Each shock runs
    only once; the scheduler and each child hook guard against re-running.

    Args:
        target_year: Year when the shocks are applied.
        target_month: Month when the shocks are applied.

    Returns:
        A single pre-hook callable with signature (simulation, year, month) -> None.

    Example:
        >>> from macromodel.utils.prehooks.wp2_shock_scheduler import create_wp2_shock_scheduler
        >>> hook = create_wp2_shock_scheduler(
        ...     target_year=2016,
        ...     target_month=7,
        ... )
        >>> simulation.prehooks.append(hook)
        >>> simulation.run()

    """
    applied = [False]

    shocks = [
        create_cons_weights_shock_hook(
            country_codes=["GBR"],
            industry_up_list=["C27"],
            industry_down_list=["B05", "C19"],
            up_magnitude=0.5,
            down_magnitude=0.5,
            target_year=target_year,
            target_month=target_month,
        ),
        create_firms_intermediate_inputs_shock_hook(
            country_code="GBR",
            target_year=target_year,
            target_month=target_month,
            up_firms_codes=["C27"],
            down_firms_codes=["B05", "C19"],
            up_shock_percentages=[0.5],
            down_shock_percentages=[0.5, 0.5],
        ),
        # Pending: add further shock hooks to the list.
    ]

    def wp2_shock_scheduler_hook(simulation: Simulation, year: int, month: int) -> None:
        if applied[0]:
            return
        if year != target_year or month != target_month:
            return
        for shock in shocks:
            shock(simulation, year, month)
        applied[0] = True

    return wp2_shock_scheduler_hook
