import logging
import datetime as dt
from dateutil.relativedelta import relativedelta
from typing import Callable
from macromodel.simulation import Simulation


def create_hh_investment_prehook(new_investment_rate: float,
                                 subsidy: bool,
                                 country_code: str,
                                 target_year: int, 
                                 target_month: int,
                                 shock_length: int = None
                                 )-> Callable[[Simulation, int, int, int], None]:
    
    applied = [False]
    
    end_date = None
    if shock_length:
        end_date = dt.datetime(target_year, target_month, 1) + relativedelta(months = 3*shock_length)


    def hh_investment_prehook(simulation: Simulation, t: int, year: int, month: int)->None:

        
        # Check if the country exists in the simulation
        if country_code not in simulation.countries:
            logging.warning(
                f"Household Investment hook: Country '{country_code}' not found in simulation. "
                f"Available countries: {list(simulation.countries.keys())}"
            )
            return
        
        country = simulation.countries[country_code]
        households = country.households
        
        # Save initial investment rate for later reference
        if (end_date is not None) & (t==0):
            # create temporary variable
            households.states["default_investment_rate"] = households.states["investment_rate"]

        if applied[0]:
            if end_date is None: 
                # Shock is applied and not changing
                # keep subsidy going
                if subsidy: 
                    excess_spending_rate = max(0, (households.states["investment_rate"] - households.states["average_saving_rate"]))
                    # estimate excess spending based on historical income
                    excess_spending = excess_spending_rate * households.ts.prev("income")

                    # add subsidy to current household depostits to cover excess spending
                    households.ts.wealth_deposits[-1] += excess_spending 

                    # add total household subsidies to government debt
                    country.central_government.ts.debt[-1] += excess_spending.sum()
                 
            
            else:
                # Shock end
                if year == end_date.year & month == end_date.month:
                    # reset investment rate to default
                    households.states["investment_rate"] = households.states["default_investment_rate"]
                
                # Still in shock...
                else: 
                    # keep subsidy going
                    if subsidy: 
                        excess_spending_rate = max(0, (households.states["investment_rate"] - households.states["average_saving_rate"]))
                        # estimate excess spending based on historical income
                        excess_spending = excess_spending_rate * households.ts.prev("income")

                        # add subsidy to current household depostits to cover excess spending
                        households.ts.wealth_deposits[-1] += excess_spending 

                        # add total household subsidies to government debt
                        country.central_government.ts.debt[-1] += excess_spending.sum()
        
        # Check if target date
        if year!=target_year or month!=target_month:
            return

        # Update investment rate
        households.states["investment_rate"]  = new_investment_rate

        if subsidy:
            excess_spending_rate = max(0, (households.states["investment_rate"] - households.states["average_saving_rate"]))
            
            # estimate excess spending based on historical income
            excess_spending = excess_spending_rate * households.ts.prev("income")

            # add subsidy to current household depostits to cover excess spending
            households.ts.wealth_deposits[-1] += excess_spending 

            # add total household subsidies to government debt
            country.central_government.ts.debt[-1] += excess_spending.sum()

        applied[0] = True
            
    return hh_investment_prehook