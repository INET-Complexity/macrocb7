from macromodel.utils import process_ccc, REPORTING_VARIABLES
from macromodel.configurations import SimulationConfiguration, CountryConfiguration
from macromodel.simulation import Simulation 
from macromodel.utils.prehooks import create_firm_capex_shock_hook, create_targeted_hh_inv_prehook, create_hh_consumption_weights_prehook
from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration

import multiprocessing
import os
from pathlib import Path
import traceback

_WORKER_DATA = None
_WORKER_HOOKS = None
_WORKER_RESULTS_FOLDER = None
_WORKER_REP_VARS = None
_WORKER_T_MAX = None

def ccc_hooks(ccc_data_path, 
              energy_split:dict,
              subsidy:bool,
              country_code:str='GBR',):
    (
        firms_CAPEX, 
        firms_energy, 
        households_CAPEX, 
        households_energy
    ) = process_ccc(
        sector_path = f'{ccc_data_path}/CCC_sector.csv',
        subsector_path = f'{ccc_data_path}/CCC_subsector.csv', 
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

def _worker_init(ccc_data_path,
                 pkl_path,
                 results_path,
                 subsidy,
                 energy_split,
                 t_max):
    
    global _WORKER_DATA, _WORKER_HOOKS, _WORKER_RESULTS_FOLDER, _WORKER_REP_VARS, _WORKER_T_MAX

    _WORKER_REP_VARS = REPORTING_VARIABLES

    _WORKER_T_MAX = t_max
    
    _WORKER_RESULTS_FOLDER = str(
        (Path(results_path) / 
              ("no_subsidy" if not subsidy else "subsidy")
        ).resolve())

    # Create CCC prehooks
    ccc_data_path = str(Path(ccc_data_path).resolve())
    
    _WORKER_HOOKS = ccc_hooks(ccc_data_path=ccc_data_path,
                             energy_split=energy_split,
                             subsidy=subsidy,
                             country_code='GBR')
    
    # Load processed data
    pkl_path = str(Path(pkl_path).resolve())
    
    _WORKER_DATA = DataWrapper.init_from_pickle(pkl_path)

def model_run_worker(seed):
    """Run one simulation and write shallow CSV for that seed."""
    try:
        config = SimulationConfiguration(
            seed=seed,
            t_max=_WORKER_T_MAX,
            country_configurations={
                "GBR": CountryConfiguration().n_industry_default(
                    n_industries=_WORKER_DATA.n_industries
                )
            }
        )
        sim = Simulation.from_datawrapper(
            datawrapper=_WORKER_DATA,
            simulation_configuration=config
        )
        
        if _WORKER_HOOKS is not None:
            sim.prehooks = _WORKER_HOOKS

        sim.run()

        df = sim.get_country_custom_shallow_output(
            country='GBR',
            custom_reporting_variables=_WORKER_REP_VARS,
            include_defualt_variables=False
        )

        csv_path = os.path.join(
            _WORKER_RESULTS_FOLDER, 
            f'CCC_exp{seed:03d}.csv'
        )
        df.to_csv(csv_path, index=False)

        return (seed, True, csv_path)
    
    except Exception:
        tb = traceback.format_exc()
        # attempt to write a per-seed log so you can inspect failures
        try:
            with open(os.path.join(_WORKER_RESULTS_FOLDER, f"seed_{seed:03d}.log"), "w", encoding="utf-8") as lf:
                lf.write(tb)
        except Exception:
            pass

        return (seed, False, tb)
    
def parallel_run(runs,
                 data_path,
                 results_path,
                 subsidy,
                 energy_split,
                 t_max,
                 pkl_name: str|None = None):
    
    data_path = Path(data_path).resolve()
    ccc_data_path = Path(data_path / 'raw_data' / 'CCC')

    ccc_files = os.listdir(ccc_data_path)

    if any(['CCC_sector.csv' not in ccc_files,
            'CCC_subsector.csv' not in ccc_files]):
        raise FileNotFoundError(
            f'CCC raw data files not found in {data_path}/raw_data/CCC.'
            f'Please ensure that CCC_sector.csv & CCC_subsector.csv are saved to {data_path}/raw_data/CCC.')
    
    if pkl_name is None:
        data_config = default_data_configuration(
            countries=['GBR'],
            proxy_country_dict={"GBR": "FRA"},
            aggregate_industries=False
        )

        creator = DataWrapper.from_config(
            configuration=data_config,
            raw_data_path=Path(data_path / 'raw_data')
        )
          
        pkl_path = Path(data_path / 'processed_data' / 'GBR.pkl')

        # Save processed data
        creator.save(path=pkl_path)
        
    else:
        pkl_path = Path(data_path / 'processed_data' /pkl_name)
        if not os.exists(pkl_path):
            raise FileNotFoundError(
                f'File {pkl_name} not found in {data_path}/proceesed_data'
                f'If data has not yet been processed, please leave pkl_path=None and a new GBR.pkl will be generated'
            )
    
    processes = multiprocessing.cpu_count()-1
    
    with multiprocessing.Pool(
        processes=processes,
        initializer=_worker_init,
        initargs=(
            ccc_data_path,
            pkl_path,
            results_path,
            subsidy,
            energy_split,
            t_max
        )
    ) as pool:
        pool.map(model_run_worker, range(runs))
    
