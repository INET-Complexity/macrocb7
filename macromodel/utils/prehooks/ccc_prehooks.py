from macromodel.utils import process_ccc
from macromodel.utils.prehooks import create_firm_capex_shock_hook, create_targeted_hh_inv_prehook, create_hh_consumption_weights_prehook

_WORKER_DATA = None
_WORKER_HOOK = None
_WORKER_FOLDER = None
_WORKER_EXP_NAME = None
_WORKER_REP_VARS = None
_WORKER_T_MAX = None

def ccc_hooks(data_path, 
              energy_split:dict,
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
    
    # firms_energy = 

    households_CAPEX_hook = create_targeted_hh_inv_prehook(
        country_code,
        subsidy,
        households_CAPEX
    )

    households_energy_hook = create_hh_consumption_weights_prehook(
        country_code,
        households_energy,
        energy_split
    )

    return [firms_CAPEX_hook, 
            firms_energy_hook,
            households_CAPEX_hook,
            households_energy_hook]

def _worker_init(data_path,
                 results_path,
                 subsidy,
                 energy_split,
                 t_max):
    
    global _WORKER_DATA, _WORKER_HOOK, _WORKER_RESULTS_FOLDER, _WORKER_EXP_NAME, _WORKER_REP_VARS, _WORKER_T_MAX

    
    data_path = str(Path(data_path).resolve())
    results_path = str(
        Path(results_path / 
        f'{'' if subsidy else 'no_'}subsidy')
        .resolve())
    
