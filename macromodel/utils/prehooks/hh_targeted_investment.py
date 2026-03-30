from macromodel.simulation import Simulation
from typing import Callable, List
import logging
import numpy as np
import pandas as pd

def create_targeted_hh_inv_prehook(
        country_code: str,
        start_year: int, # rename to start_year?
        start_month: int, 
        CCC_data: pd.DataFrame,
        industry_weights_by_year: pd.DataFrame,
        industry_weights: dict = None
) -> Callable[[Simulation, int, int, int]]:
    
    applied = [False]

    # CCC_investment_amounts = CCC_data.loc[CCC_data['sector']=='Residential Buildings', ['year', 'CAPEX']].set_index('year')



    def targeted_hh_inv_prehook(simulation: Simulation,
                                t: int,
                                year: int, 
                                month: int) -> None:
        
        # Check if the country exists in the simulation
        if country_code not in simulation.countries:
            logging.warning(
                f"Household Targeted Investment Hook: Country '{country_code}' not found in simulation. "
                f"Available countries: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        n_households = country.households.ts.n_households[0]
        industries = country.firms.industries

        for industry_code in ['D','F']:
            if industry_code not in industries:
                logging.warning(
                f"Household Targeted Investment Hook: Industry '{industry_code}' not found in country '{country_code}'. "
                f"Available industries: {industries}"
            )
                return
            
        
        
        if year < start_year:
            return
        
        if year not in CCC_data.index:
            logging.warning(
                f"Household Targeted Investment Hook: Simulation year {year} is not in CCC CAPEX dataframe index. "
                f"CCC CAPEX data runs from {CCC_data.index.min()}-{CCC_data.index.max()}"
            )

        if industry_weights is None:

            if year not in industry_weights_by_year.index:
                logging.warning(
                    f"Household Targeted Investment Hook: Simulation year {year} is not in CCC investment weights dataframe index. "
                    f"CCC investment weights data runs from {industry_weights_by_year.index.min()}-{industry_weights_by_year.index.max()}"
                )

            industry_weights = industry_weights_by_year.loc[year]
        
        #TODO: update hardcoded split of heat pumps (SIC:D) and insulation (SIC:F) to be flexible to inputs
        investment_weights = np.zeros((len(industries), 1))
        investment_weights[industries.index['D'],0] = industry_weights['D']
        investment_weights[industries.index['F'],0] = industry_weights['F']

        hh_investment = np.full((n_households,1), 
                                (CCC_data.loc[year]
                                /4
                                /n_households))

        country.households.states['extra_investment'] = np.outer(investment_weights, hh_investment)
        