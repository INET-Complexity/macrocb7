"""Pre-hooks for simulation interventions.

This module provides factory functions to create pre-hooks that can be registered
with a Simulation object to perform interventions at specific timesteps.
"""

from macromodel.utils.prehooks.capital_depreciation_subsidy import (
    create_capital_depreciation_subsidy_hook,
)
from macromodel.utils.prehooks.cons_weights_shock import create_cons_weights_shock_hook
from macromodel.utils.prehooks.firm_capex_shock import create_firm_capex_shock_hook
from macromodel.utils.prehooks.firms_energy_transition import (
    create_firms_energy_transition_hook,
)
from macromodel.utils.prehooks.hh_ccc_consumption_weights_shock import (
    create_hh_consumption_weights_prehook,
)
from macromodel.utils.prehooks.hh_targeted_investment_shock import (
    create_targeted_hh_inv_prehook,
)
from macromodel.utils.prehooks.productivity_subsidy import (
    create_productivity_subsidy_hook,
)
from macromodel.utils.prehooks.wp2_shock_scheduler import create_wp2_shock_scheduler

__all__ = [
    "create_capital_depreciation_subsidy_hook",
    "create_firm_capex_shock_hook",
    "create_productivity_subsidy_hook",
    "create_cons_weights_shock_hook",
    "create_wp2_shock_scheduler",
]
