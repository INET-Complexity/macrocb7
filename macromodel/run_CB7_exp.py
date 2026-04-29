"""
Script to run CCC shock experiments:
    - Baseline
    - mechanism-by-mechanism: A1, A2, B1, B2, C, D
    - mechanism pairs: 
        - CAPEX only (with subsidy options): A<1|2> & B<1|2>
        - energy only: C & D
        - firms only (with subsidy options): A<1|2> & C
        - households only (with subsidy options): B<1|2> & D 
    - CB7 full scenario with different subsidy arrangements: A<1|2> & B<1|2> & C & D

MUST HAVE: up to date firms_energy_linear_transition_v1.csv for generating firms_energy shock.

Update with own results folder & data path
If data already generated give pkl name that can be found in data_path / processed_data
"""

from macromodel import parallel_run, plot_results

experiments = [
    ######### Baseline #########
    # {"ccc": False, 
    #  "firms_CAPEX": None, "firms_energy": None, "firms_subsidy": None, 
    #  "hh_CAPEX": None, "hh_energy": None, "hh_subsidy": None},

    ######### Individual Mechanisms #########
    # A1: CCC firm CAPEX unsubsidised
    {"ccc": True, 
     "firms_CAPEX": True, "firms_energy": False, "firms_subsidy": False, 
     "hh_CAPEX": False, "hh_energy": False, "hh_subsidy": False},
    # A2: CCC firm CAPEX subsidised
    {"ccc": True, 
     "firms_CAPEX": True, "firms_energy": False, "firms_subsidy": True, 
     "hh_CAPEX": False, "hh_energy": False, "hh_subsidy": False},
    # B1: CCC hh CAPEX unsubsidised
    {"ccc": True, 
     "firms_CAPEX": False, "firms_energy": False, "firms_subsidy": False, 
     "hh_CAPEX": True, "hh_energy": False, "hh_subsidy": False},
    # B2: CCC hh CAPEX subsidised
    {"ccc": True, 
     "firms_CAPEX": False, "firms_energy": False, "firms_subsidy": False, 
     "hh_CAPEX": True, "hh_energy": False, "hh_subsidy": True},
    # C: CCC firm energy
    {"ccc": True, 
     "firms_CAPEX": False, "firms_energy": True, "firms_subsidy": False, 
     "hh_CAPEX": False, "hh_energy": False, "hh_subsidy": False},
    # D: CCC hh energy
    {"ccc": True, 
     "firms_CAPEX": False, "firms_energy": False, "firms_subsidy": False, 
     "hh_CAPEX": False, "hh_energy": True, "hh_subsidy": False},


    ######### Pairwise ######### 
    # CCC firms subsidised
    {"ccc": True, 
     "firms_CAPEX": True, "firms_energy": True, "firms_subsidy": True, 
     "hh_CAPEX": False, "hh_energy": False, "hh_subsidy": False},
    # CCC firms unsubsidised
    {"ccc": True, 
     "firms_CAPEX": True, "firms_energy": True, "firms_subsidy": False, 
     "hh_CAPEX": False, "hh_energy": False, "hh_subsidy": False},
    # CCC hh subsidised
    {"ccc": True,
     "firms_CAPEX": False, "firms_energy": False, "firms_subsidy": False, 
     "hh_CAPEX": True, "hh_energy": True, "hh_subsidy": True},
    # CCC hh unsubsidised
    {"ccc": True,
     "firms_CAPEX": False, "firms_energy": False, "firms_subsidy": False, 
     "hh_CAPEX": True, "hh_energy": True, "hh_subsidy": False},
    # CCC CAPEX fully subsidised
    {"ccc": True,
     "firms_CAPEX": True, "firms_energy": False, "firms_subsidy": True, 
     "hh_CAPEX": True, "hh_energy": False, "hh_subsidy": True},
    # # CCC CAPEX hh subsidised
    # {"ccc": True,
    #  "firms_CAPEX": True, "firms_energy": False, "firms_subsidy": False, 
    #  "hh_CAPEX": True, "hh_energy": False, "hh_subsidy": True},
    # # CCC CAPEX firms subsidised
    # {"ccc": True,
    #  "firms_CAPEX": True, "firms_energy": False, "firms_subsidy": True, 
    #  "hh_CAPEX": True, "hh_energy": False, "hh_subsidy": False},
    # CCC CAPEX fully unsubsidised
    {"ccc": True,
     "firms_CAPEX": True, "firms_energy": False, "firms_subsidy": False, 
     "hh_CAPEX": True, "hh_energy": False, "hh_subsidy": False},
    # CCC energy
    {"ccc": True,
     "firms_CAPEX": False, "firms_energy": True, "firms_subsidy": False, 
     "hh_CAPEX": False, "hh_energy": True, "hh_subsidy": False},

    ######### All CB7 hooks #########
    # # CB7 unsubsidised
    # {"ccc": True, 
    #  "firms_CAPEX": True, "firms_energy": True, "firms_subsidy": False, 
    #  "hh_CAPEX": True, "hh_energy": True, "hh_subsidy": False},  
    # # CB7 fully subsidised
    # {"ccc": True, 
    #  "firms_CAPEX": True, "firms_energy": True, "firms_subsidy": False, 
    #  "hh_CAPEX": True, "hh_energy": True, "hh_subsidy": True}, 
    # # CB7 firms subsidised
    # {"ccc": True, 
    #  "firms_CAPEX": True, "firms_energy": True, "firms_subsidy": True, 
    #  "hh_CAPEX": True, "hh_energy": True, "hh_subsidy": False},
    # # CB7 hh subsidised
    # {"ccc": True,
    #  "firms_CAPEX": True, "firms_energy": True, "firms_subsidy": True, 
    #  "hh_CAPEX": True, "hh_energy": True, "hh_subsidy": True},
    
]

# New folder location where raw_results, processed_results, plots will be saved
results_folder = "dev/results/test"

# Existing folder containing raw_data folder and optional processed_data folder with pkl
# <data_path>/raw_data must contain CCC data folder with up to date firms_energy_linear_transition_v1.csv
data_path = "dev/data"  

# Optional, include if pkl file already generated & saved in <data_path>/processed_data
pkl_name = 'GBR_43ind.pkl'

if __name__ == "__main__":
    for exp in experiments:
        parallel_run(
            runs=500,
            t_max=148,  # 2014 Q1 - 2050 Q4
            results_path=results_folder,
            data_path=data_path,
            pkl_name=pkl_name,
            **exp,
        )

    # plot_results(results_folder)
