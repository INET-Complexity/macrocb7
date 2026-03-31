from macromodel.utils import process_ccc
from macromodel.utils.prehooks import create_firm_capex_shock_hook, create_targeted_hh_inv_prehook, create_hh_consumption_weights_prehook

def ccc_hooks(data_path, 
              subsidy:bool,
              country_code:str='GBR',):
    (
        firms_CAPEX, 
        firms_energy, 
        households_CAPEX, 
        households_energy
    ) = process_ccc(
        sector_path = f'{data_path}/raw_data/CCC/CCC_sector.csv',
        subsector_path = f'{data_path}/raw_data/CCC/CCC_subsector.csv', 
    )
    
    firms_CAPEX_hook = create_firm_capex_shock_hook(
        country_code,
        firms_CAPEX,
        subsidy
        )