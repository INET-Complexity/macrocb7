"""Household Investment prehook for forcing investment from households.

This module provides a factory function to create a pre-hook that implements a new investment rate for households from a start date, for a set period of time, or the rest of the simulation; with an optional subsidy from government.
"""

import datetime as dt
import logging
from typing import Callable

from dateutil.relativedelta import relativedelta

from macromodel.simulation import Simulation


def create_hh_investment_prehook(
    new_investment_rate: float,
    subsidy: bool,
    country_code: str,
    target_year: int,
    target_month: int,
    shock_length: int = None,
    # TODO: add new investment weights argument
) -> Callable[[Simulation, int, int, int], None]:
    """Create a pre-hook that changes household investment rate for a period of time, with optional subsidy.

    This factory function creates a pre-hook callable that:
    1. Checks if the current timestep matches the target year and month
    2. If the shock is temporary, saves the original household investment rate as a temporary household state variable 'default_investment_rate'
    3. Updates household state variable 'investment_rate'
    4. If subsidised:
        a) Adds excess spending (new investment rate - savings rate)*income to household wealth deposits (from goverment transfer),
        b) Continues to add this transfer every time step the shock is applied,
        c) Records the subsidy as government expenditure
    5. If the shock is temporary, returns household investment rate to default at end date (calculated from start date & shock length)


    Args:
        new_investment_rate (float): Exogenous rate of invesment for households
        subsidy (bool): Boolean for whether goverment subsidises excess spending
        country_code (str): Country code (e.g., "GBR")
        target_year (int): Year when hook is first applied
        target_month (int): Month when hook first applied
        shock_length (int): Optional argument - How many time steps after start date until hook stops being applied

    Returns:
        Callable: A pre-hook function with signature (simulation, t, year, month) -> None

    Example:
        >>> hook = create_hh_investment_prehook(
        ...     new_investment_rate=0.3,
        ...     subsidy=True,
        ...     country_code="GBR",
        ...     target_year=2014,
        ...     target_month=7,
        ...     shock_length=None # Hook is applied from start date until simulation end
        ... )
        >>> simulation.prehooks.append(hook)
        >>> simulation.run()
    """

    applied = [False]

    end_date = None
    if shock_length:
        end_date = dt.datetime(target_year, target_month, 1) + relativedelta(months=3 * shock_length)

    def hh_investment_prehook(simulation: Simulation, t: int, year: int, month: int) -> None:

        # Check if the country exists in the simulation
        if country_code not in simulation.countries:
            logging.warning(
                f"Household Investment hook: Country '{country_code}' not found in simulation. "
                f"Available countries: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        households = country.households

        # TODO: add some initial change of investment_weights OR change this with the target year
        # if t==0:
        #     households.investment_weights = new_investment_weights

        # Save initial investment rate for later reference
        if (end_date is not None) & (t == 0):
            # create temporary variable
            households.states["default_investment_rate"] = households.states["investment_rate"]

        if applied[0]:
            if (end_date is not None) & (year == end_date.year) & (month == end_date.month):
                # end shock
                households.states["investment_rate"] = households.states["default_investment_rate"]
                applied[0] = False
            else:
                if subsidy:
                    excess_spending_rate = max(
                        0, (households.states["investment_rate"] - households.states["average_saving_rate"])
                    )
                    # estimate excess spending based on historical income
                    excess_spending = excess_spending_rate * households.ts.prev("income")

                    # add subsidy to current household depostits to cover excess spending
                    households.ts.wealth_deposits[-1] += excess_spending

                    # add total household subsidies to government debt
                    country.central_government.ts.debt[-1] += excess_spending.sum()
            return

        # Check if target date
        if year != target_year or month != target_month:
            return

        # Update investment rate
        households.states["investment_rate"] = new_investment_rate

        # TODO: add change of investment_weights at target_year OR change at beginining
        # households.investment_weights = new_investment_weights

        if subsidy:
            excess_spending_rate = max(
                0, (households.states["investment_rate"] - households.states["average_saving_rate"])
            )

            # estimate excess spending based on historical income
            excess_spending = excess_spending_rate * households.ts.prev("income")

            # add subsidy to current household depostits to cover excess spending
            households.ts.wealth_deposits[-1] += excess_spending

            # add total household subsidies to government debt
            country.central_government.ts.debt[-1] += excess_spending.sum()

        applied[0] = True

    return hh_investment_prehook
