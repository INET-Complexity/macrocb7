from macromodel.simulation import Simulation
from typing import Callable, List
import logging
import numpy as np
import pandas as pd

def create_hh_consumption_weights_prehook(
        country_code: str,
        start_year: int, # rename to start_year?
        start_month: int, 
        CCC_data: pd.DataFrame,
        energy_split: dict | None = None
        ) -> Callable[[Simulation, int, int, int], None]:
    
    applied = [False]

    if energy_split is None:
        energy_split = {'electricity':'D', 'fossil fuel + gas':'B05'}

    yearly_energy_updates = (
            CCC_data.loc[:, ["year", *energy_split.keys()]]
            .rename(columns=energy_split)
            .drop_duplicates(subset="year")
            .set_index("year")
            .sort_index()
    )

    def hh_consumption_weights_prehook(simulation: Simulation,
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
        industries = country.firms.industries

        for energy_code in yearly_energy_updates.columns:
            if energy_code not in industries:
                logging.warning(
                f"Household Consumption Weights Hook: Industry '{energy_code}' not found in country '{country_code}'. "
                f"Available industries: {industries}"
            )
                return
        
        if t==0:
            households.initial_consumption_weights = households.consumption_weights.copy()
            
        if month not in [1,4,7,10]:
            logging.warning(
                f"Household Targeted Investment Hook: current month {month} not start of a quarter (months: 1,4,7,10)."
            ) 
            
        if (year < start_year) | (month!=1):
            return
        
        if year not in yearly_energy_updates.index:
            logging.warning(
                f"Household Consumption Weights Hook: Simulation year {year} is not in CCC energy change dataframe. "
                f"CCC energy change data runs from {yearly_energy_updates.index.min()}-{yearly_energy_updates.index.max()}"
            )


        consumption_weights_updates = (
            yearly_energy_updates.loc[year]
            .reindex(industries, fill_value=1)
            .to_numpy(dtype=float)
            .reshape(-1, 1)
        )

        households.consumption_weights = households.initial_consumption_weights * consumption_weights_updates
        
        applied[0] = True

    return hh_consumption_weights_prehook