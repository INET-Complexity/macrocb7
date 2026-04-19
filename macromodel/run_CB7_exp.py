from macromodel import parallel_run, produce_plots

experiments = [
    {"ccc": False, "firms_subsidy": None, "hh_subsidy": None},  # Baseline
    {"ccc": True, "firms_subsidy": False, "hh_subsidy": False},  # CB7 unsubsidised
    {"ccc": True, "firms_subsidy": False, "hh_subsidy": True},  # CB7 fully subsidised
    {"ccc": True, "firms_subsidy": True, "hh_subsidy": False},  # CB7 firms subsidised
    {"ccc": True, "firms_subsidy": True, "hh_subsidy": True},  # CB7 hh subsidised
]

results_folder = "dev/results/CCC"  # replace

if __name__ == "__main__":
    for exp in experiments:
        parallel_run(
            runs=20,
            t_max=148,  # 2014 Q1 - 2050 Q4
            results_path=results_folder,
            data_path="dev/data",  # replace
            pkl_name="GBR_43ind.pkl",  # replace/remove - if not produced pkl yet remove
            **exp,
        )

    produce_plots(results_folder)
