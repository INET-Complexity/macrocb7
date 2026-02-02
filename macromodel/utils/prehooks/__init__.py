"""Pre-hooks for simulation interventions.

This module provides factory functions to create pre-hooks that can be registered
with a Simulation object to perform interventions at specific timesteps.
"""

from macromodel.utils.prehooks.cons_weights_shock import create_cons_weights_shock_hook

from macromodel.utils.prehooks.firms_intermediate_inputs import create_firms_intermediate_inputs_shock_hook

from macromodel.utils.prehooks.hh_investment import create_hh_investment_prehook
    
from macromodel.utils.prehooks.productivity_subsidy import create_productivity_subsidy_hook

from macromodel.utils.prehooks.wp2_shock_scheduler import create_wp2_shock_scheduler


__all__ = ["create_productivity_subsidy_hook", 
           "create_firms_intermediate_inputs_shock_hook",
           "create_hh_investment_prehook",
           "create_cons_weights_shock_hook", 
           "create_wp2_shock_scheduler"]
