"""
Pre-hook to running a shock to intermediate inputs by the firms.
"""

import logging
from typing import Callable

from macromodel.simulation import Simulation

"""
In the python scrip where you run the simulation, you can create the hook and add it to the simulation prehooks list as follows:
``` python
... code-block:: python
model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)
firms_intermediate_inputs_shock_hook = create_firms_intermediate_inputs_shock_hook(country_code="FRA",      # target country
                                                                                   target_year=2020,        # target year (prehook will be applied at this year)
                                                                                   target_month=1,          # target month (prehook will be applied at this month)
                                                                                   up_firms_codes=["B"],    # list of industries to apply positive shock
                                                                                   down_firms_codes=["D"],  # list of industries to apply negative shock
                                                                                   up_shock_percentages=[0.2],  # list of shock percentages for positive shock industries
                                                                                   down_shock_percentages=[0.15]) # list of shock percentages for negative shock industries

model.prehooks.append(firms_intermediate_inputs_shock_hook)
```
"""


def create_firms_intermediate_inputs_shock_hook(
    country_code: str,
    target_year: int,
    target_month: int,
    up_firms_codes: list[str],
    down_firms_codes: list[str],
    up_shock_percentages: list[float],
    down_shock_percentages: list[float],
) -> Callable[[Simulation, int, int], None]:
    """Create a pre-hook that runs a shock to intermediate inputs by the firms.

    This factory function creates a pre-hook callable that:
    1. Checks if the current timestep matches the target year and month
    2. Identifies firms in the specified country and industry
    3. Adds the shock percentage to the intermediate inputs stock
    4. Records the shock as government expenditure
    """

    def firms_intermediate_inputs_shock_hook(
        simulation: Simulation, year: int, month: int
    ) -> Callable[[Simulation, int, int], None]:
        """Pre-hook that runs a shock to intermediate inputs by the firms."""

        # Check if this is the target timestep
        if year != target_year or month != target_month:
            return

        # Check if the country exists in the simulation
        if country_code not in simulation.countries:
            logging.warning(
                f"Productivity subsidy hook: Country '{country_code}' not found in simulation. "
                f"Available countries: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms

        # Get the industry index
        industries = firms.industries
        # Check that all industry codes are in the industries
        if not all(code in industries for code in up_firms_codes + down_firms_codes):
            logging.warning(
                f"Firms intermediate inputs shock hook: Some industry codes not found in firms industries. "
                f"Available industries: {industries}"
            )
            return

        up_indices = [industries.index(code) for code in up_firms_codes]
        for up_industries in up_indices:
            shock_percentage = up_shock_percentages[up_indices.index(up_industries)]
            # affect all corresponding industries in that ROW in the firms base productivity matrix
            current_values = firms.base_intermediate_inputs_productivity_matrix[up_industries, :]
            firms.base_intermediate_inputs_productivity_matrix[up_industries, :] += current_values * shock_percentage

        down_indices = [industries.index(code) for code in down_firms_codes]
        for down_industries in down_indices:
            shock_percentage = down_shock_percentages[down_indices.index(down_industries)]
            # affect all corresponding industries in that ROW in the firms base productivity matrix
            current_values = firms.base_intermediate_inputs_productivity_matrix[down_industries, :]
            firms.base_intermediate_inputs_productivity_matrix[down_industries, :] -= current_values * shock_percentage

    return firms_intermediate_inputs_shock_hook
