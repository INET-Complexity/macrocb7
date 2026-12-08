"""Pre-hooks for simulation interventions.

This module provides factory functions to create pre-hooks that can be registered
with a Simulation object to perform interventions at specific timesteps.
"""

from macromodel.utils_cb7.prehooks.CCC_hooks.firm_capex_shock import (
    create_firm_capex_shock_hook,
)
from macromodel.utils_cb7.prehooks.CCC_hooks.firms_energy_transition import (
    create_firms_energy_transition_hook,
)
from macromodel.utils_cb7.prehooks.CCC_hooks.fossil_fuel_export_phaseout import (
    create_fossil_fuel_export_phaseout_hook,
)
from macromodel.utils_cb7.prehooks.CCC_hooks.hh_ccc_consumption_weights_shock import (
    create_hh_consumption_weights_prehook,
)
from macromodel.utils_cb7.prehooks.CCC_hooks.hh_targeted_investment_shock import (
    create_targeted_hh_inv_prehook,
)
from macromodel.utils_cb7.prehooks.old.capital_depreciation_subsidy import (
    create_capital_depreciation_subsidy_hook,
)
from macromodel.utils_cb7.prehooks.old.cons_weights_shock import (
    create_cons_weights_shock_hook,
)
from macromodel.utils_cb7.prehooks.old.productivity_subsidy import (
    create_productivity_subsidy_hook,
)
from macromodel.utils_cb7.prehooks.old.wp2_shock_scheduler import (
    create_wp2_shock_scheduler,
)

__all__ = [
    # older
    "create_capital_depreciation_subsidy_hook",
    "create_productivity_subsidy_hook",
    "create_cons_weights_shock_hook",
    "create_wp2_shock_scheduler",
    # CCC
    "create_firm_capex_shock_hook",
    "create_fossil_fuel_export_phaseout_hook",
    "create_firms_energy_transition_hook",
    "create_targeted_hh_inv_prehook",
    "create_hh_consumption_weights_prehook",
]
