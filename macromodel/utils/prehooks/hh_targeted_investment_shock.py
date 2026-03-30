from macromodel.simulation import Simulation
from typing import Callable, List
import logging
import numpy as np
import pandas as pd

def create_targeted_hh_inv_prehook(
        country_code: str,
        start_year: int, # rename to start_year?
        start_month: int, 
        subsidy: bool,
        CCC_data: pd.DataFrame
        ) -> Callable[[Simulation, int, int, int], None]:
    
    applied = [False]

    yearly_capex = {
        year: grp.set_index("industry_code")["extra_capex_pounds"]
        for year, grp in CCC_data.groupby("year")
    }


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
        households = country.households
        n_households = country.households.ts.n_households[0]
        industries = country.firms.industries
        n_industries = country.firms.n_industries

        
        missing = set(CCC_data["industry_code"].unique()) - set(industries)
        if missing:
            logging.warning(
            f"Household Targeted Investment Hook: Industries {sorted(missing)} not found in country {country_code}. "
            f"Available industries: {industries}"
        )
            return
            
        if month not in [1,4,7,10]:
            logging.warning(
                f"Household Targeted Investment Hook: current month {month} not start of a quarter (months: 1,4,7,10)."
            ) 

        if year < start_year:
            households.states['extra_investment'] = np.zeros((n_industries, n_households)).T
            return
        
        if year not in yearly_capex:
            logging.warning(
                f"Household Targeted Investment Hook: Simulation year {year} is not in CCC CAPEX dataframe. "
                f"CCC CAPEX data runs from {CCC_data['year'].min()}-{CCC_data['year'].max()}"
            )

        current_capex = (
            yearly_capex[year]
            .reindex(industries, fill_value=0)
            .to_numpy(dtype=float) 
            / 4.0
        )

        extra_investment = np.outer(current_capex, (np.ones(n_households) / n_households)).T

        households.states['extra_investment'] = extra_investment

        if subsidy:
            
            households.ts.wealth_deposits[-1] += extra_investment.sum(axis=0)

            country.central_government.ts.debt[-1] += extra_investment.sum()
        
        applied[0] = True

    return targeted_hh_inv_prehook