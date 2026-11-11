import datetime as dt
import multiprocessing
import os
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil import relativedelta as rd
from tqdm import tqdm

from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration
from macromodel.configurations import CountryConfiguration, SimulationConfiguration
from macromodel.simulation import Simulation
from macromodel.utils_cb7 import (
    custom_shallow_output,
    process_ccc,
)
from macromodel.utils_cb7.custom_shallow_output import profits_by_industry
from macromodel.utils_cb7.extract_domestic_production_destination import (
    extract_domestic_production_destination,
)
from macromodel.utils_cb7.extract_industry_to_industry_sales import (
    extract_industry_sales,
)
from macromodel.utils_cb7.prehooks import (
    create_firm_capex_shock_hook,
    create_firms_energy_transition_hook,
    create_fossil_fuel_export_phaseout_hook,
    create_hh_consumption_weights_prehook,
    create_targeted_hh_inv_prehook,
)
from macromodel.utils_cb7.prehooks.CCC_hooks.firms_energy_transition import (
    build_firms_energy_transition_schedule,
    create_firms_energy_transition_hook,
)
from macromodel.utils_cb7.save_firm_timeseries_by_industry import (
    extract_from_simulation,
    extract_from_simulation_agent,
)

_WORKER_DATA = None
_WORKER_HOOKS = None
_WORKER_RESULTS_FOLDER = None
# _WORKER_REP_VARS = None
_WORKER_T_MAX = None
_WORKER_EXP_NAME = None
_WORKER_TARGET_PRODUCTION_SETTER = None
_WORKER_DESIRED_LABOUR_SETTER = None
_WORKER_LABOUR_PRODUCTIVITY_SETTER = None
_WORKER_TARGET_CAPITAL_INPUTS_SETTER = None
_WORKER_TARGET_INTERMEDIATE_INPUTS_SETTER = None


def ccc_hooks(
    ccc_data_path,
    firms_CAPEX: bool,
    firms_subsidy: bool,
    firms_energy: bool,
    hh_CAPEX: bool,
    hh_subsidy: bool,
    hh_energy: bool,
    country_code: str = "GBR",
    industries: list[str] | None = None,
    fossil_fuel_export_phaseout: bool = False,
):

    hooks = []

    data = process_ccc(
        firms_CAPEX=firms_CAPEX,
        firms_energy=False,  # The energy hook builds its schedule from the CCC sheets.
        hh_CAPEX=hh_CAPEX,
        hh_energy=hh_energy,
        sector_path=f"{ccc_data_path}/CCC_sector.csv",
        subsector_path=f"{ccc_data_path}/CCC_subsector.csv",
    )

    if firms_CAPEX:
        hooks.append(create_firm_capex_shock_hook(country_code, data["firms_CAPEX"], firms_subsidy))

    if firms_energy:
        if not industries:
            raise ValueError("Firm energy hook: the model industry list is required to build the CCC schedule.")
        schedule = build_firms_energy_transition_schedule(
            industries,
            sector_path=f"{ccc_data_path}/CCC_sector.csv",
            subsector_path=f"{ccc_data_path}/CCC_subsector.csv",
        )
        # OECD electricity is D. ONS electricity is D351. Gas stays D352_3, which
        # the hook skips when that code is not on the industry list.
        electricity_sector_code = "D351" if "D351" in industries else "D"
        hooks.append(
            create_firms_energy_transition_hook(
                country_code,
                schedule=schedule,
                electricity_sector_code=electricity_sector_code,
            )
        )

    # Retrofit pacing runs for CAPEX and/or energy experiments. Monetary CAPEX
    # (and subsidy) only apply when hh_CAPEX is True; hh_energy alone marks
    # houses retrofitted at zero cost so consumption multipliers can attach.
    if hh_CAPEX or hh_energy:
        hooks.append(
            create_targeted_hh_inv_prehook(
                country_code,
                subsidy=hh_subsidy if hh_CAPEX else False,
                yearly_CCC_data=data["households_CAPEX"],
                apply_costs=hh_CAPEX,
            )
        )

    if hh_energy:
        hooks.append(
            create_hh_consumption_weights_prehook(
                country_code,
                data["households_energy_multipliers"],
            )
        )

    if fossil_fuel_export_phaseout:
        hooks.append(create_fossil_fuel_export_phaseout_hook(country_code))

    return hooks


def _worker_init(
    ccc_data_path,
    pkl_path,
    results_path,
    firms_CAPEX: bool,
    firms_subsidy: bool,
    firms_energy: bool,
    hh_CAPEX: bool,
    hh_subsidy: bool,
    hh_energy: bool,
    fossil_fuel_export_phaseout: bool,
    t_max,
    target_production_setter: str | None = None,
    desired_labour_setter: str | None = None,
    labour_productivity_setter: str | None = None,
    target_capital_inputs_setter: str | None = None,
    target_intermediate_inputs_setter: str | None = None,
):

    global _WORKER_DATA, _WORKER_HOOKS, _WORKER_RESULTS_FOLDER, _WORKER_T_MAX
    global _WORKER_TARGET_PRODUCTION_SETTER, _WORKER_DESIRED_LABOUR_SETTER, _WORKER_LABOUR_PRODUCTIVITY_SETTER
    global _WORKER_TARGET_CAPITAL_INPUTS_SETTER, _WORKER_TARGET_INTERMEDIATE_INPUTS_SETTER

    # _WORKER_REP_VARS = REPORTING_VARIABLES

    _WORKER_RESULTS_FOLDER = results_path

    _WORKER_T_MAX = t_max
    _WORKER_TARGET_PRODUCTION_SETTER = target_production_setter
    _WORKER_DESIRED_LABOUR_SETTER = desired_labour_setter
    _WORKER_LABOUR_PRODUCTIVITY_SETTER = labour_productivity_setter
    _WORKER_TARGET_CAPITAL_INPUTS_SETTER = target_capital_inputs_setter
    _WORKER_TARGET_INTERMEDIATE_INPUTS_SETTER = target_intermediate_inputs_setter

    # Load processed data
    pkl_path = str(Path(pkl_path).resolve())

    _WORKER_DATA = DataWrapper.init_from_pickle(pkl_path)

    if ccc_data_path is not None:
        # Create CCC prehooks
        ccc_data_path = str(Path(ccc_data_path).resolve())

        _WORKER_HOOKS = ccc_hooks(
            ccc_data_path=ccc_data_path,
            firms_CAPEX=firms_CAPEX,
            firms_subsidy=firms_subsidy,
            firms_energy=firms_energy,
            hh_CAPEX=hh_CAPEX,
            hh_subsidy=hh_subsidy,
            hh_energy=hh_energy,
            country_code="GBR",
            industries=list(_WORKER_DATA.industries),
            fossil_fuel_export_phaseout=fossil_fuel_export_phaseout,
        )


def model_run_worker(seed):
    """Run one simulation and write shallow CSV for that seed."""
    try:
        country_config = CountryConfiguration.n_industry_default(n_industries=_WORKER_DATA.n_industries)
        if _WORKER_TARGET_PRODUCTION_SETTER is not None:
            country_config.firms.functions.target_production.name = _WORKER_TARGET_PRODUCTION_SETTER
        if _WORKER_DESIRED_LABOUR_SETTER is not None:
            country_config.firms.functions.desired_labour.name = _WORKER_DESIRED_LABOUR_SETTER
        if _WORKER_LABOUR_PRODUCTIVITY_SETTER is not None:
            country_config.firms.functions.labour_productivity.name = _WORKER_LABOUR_PRODUCTIVITY_SETTER
        if _WORKER_TARGET_CAPITAL_INPUTS_SETTER is not None:
            country_config.firms.functions.target_capital_inputs.name = _WORKER_TARGET_CAPITAL_INPUTS_SETTER
        if _WORKER_TARGET_INTERMEDIATE_INPUTS_SETTER is not None:
            country_config.firms.functions.target_intermediate_inputs.name = _WORKER_TARGET_INTERMEDIATE_INPUTS_SETTER
        if _WORKER_TARGET_PRODUCTION_SETTER == "CapitalAwareDemandTargetProductionSetter":
            # Labour demand is the updated target. Input shortfalls do not reduce it.
            labour_parameters = country_config.firms.functions.desired_labour.parameters
            labour_parameters["consider_intermediate_inputs"] = 0.0
            labour_parameters["consider_capital_inputs"] = 0.0
        config = SimulationConfiguration(
            seed=seed,
            t_max=_WORKER_T_MAX,
            country_configurations={"GBR": country_config},
        )
        sim = Simulation.from_datawrapper(datawrapper=_WORKER_DATA, simulation_configuration=config)

        if _WORKER_HOOKS is not None:
            sim.prehooks = _WORKER_HOOKS

        sim.run()

        # initialise list of data sources
        data = []

        # Extract simulation level ('global') variables to df with multiindex ('Global',variable)
        df_global = custom_shallow_output(sim, "GBR")
        df_global.columns = pd.MultiIndex.from_tuples(
            [("Global", col) for col in df_global.columns],
            names=["var_level", "var_name"],
        )
        data.append(df_global)  # add to list for combined df

        # For each key industry level variable extract firm data.
        # is_insolvent is a 0/1 flag for firms that go bankrupt this period:
        # the industry mean is the insolvency rate, and the sum is the count.
        industry_vars = [
            ("real_amount_bought_as_capital_goods", "sum", "real_amount_bought_as_capital_goods"),
            ("demand", "sum", "demand"),
            ("production", "sum", "production"),
            ("nominal_amount_sold_in_lcu", "sum", "nominal_amount_sold_in_lcu"),
            ("is_insolvent", "mean", "firm_insolvency_rate"),
            ("is_insolvent", "sum", "n_bankruptcies"),
        ]
        for var, aggregation, output_name in industry_vars:
            # Extract data for each variable with multiindex (industry, variable)
            df_var = extract_from_simulation(sim, "GBR", var, aggregation_method=aggregation)
            df_var.columns = pd.MultiIndex.from_tuples(
                [(ind, output_name) for ind in df_var.columns],
                names=["var_level", "var_name"],
            )
            data.append(df_var)  # add to list for combined df

        # Extract household consumption industry level data with multiindex (industry, variable)
        df_hh_cons = extract_from_simulation_agent(sim, "GBR", "households", "industry_consumption")
        df_hh_cons.columns = pd.MultiIndex.from_tuples(
            [(ind, "ind_hh_cons") for ind in df_hh_cons.columns],
            names=["var_level", "var_name"],
        )
        data.append(df_hh_cons)  # add to list for combined df

        # Extract prices industry level data with multiindex (industry, variable)
        df_prices = extract_from_simulation_agent(sim, "GBR", "economy", "good_prices")
        df_prices.columns = pd.MultiIndex.from_tuples(
            [(ind, "prices") for ind in df_prices.columns],
            names=["var_level", "var_name"],
        )
        data.append(df_prices)

        # Industry profits (sum of firm profits) with multiindex (industry, variable)
        df_profits = profits_by_industry(sim.countries["GBR"])
        df_profits.columns = pd.MultiIndex.from_tuples(
            [(ind, "profits") for ind in df_profits.columns],
            names=["var_level", "var_name"],
        )
        data.append(df_profits)

        # Calculate inflation industry level data with multiindex (industry, variable)
        initial_prices = df_prices.iloc[0].replace(0, np.nan)
        df_inflation = df_prices.div(initial_prices)
        df_inflation.columns = df_inflation.columns.set_levels(["inflation"], level=1)
        data.append(df_inflation)

        try:
            # Create an output folder if it does not exist
            industry_sales_C27_D351 = extract_industry_sales(
                simulation=sim, country_name="GBR", seller_industry="C27", buyer_industry="D351"
            )
            industry_sales_C27_D351.columns = pd.MultiIndex.from_tuples(
                [("Global", "C27_to_D351_sales_LCU")],
                names=["var_level", "var_name"],
            )
            data.append(industry_sales_C27_D351)

        except Exception as e:
            print(f"Warning: Could not extract C27 to D351 sales: {e}")

        try:
            df_dest = extract_domestic_production_destination(sim, "GBR")
            df_dest.columns = pd.MultiIndex.from_tuples(
                [(ind, f"dest_{channel}") for ind, channel in df_dest.columns],
                names=["var_level", "var_name"],
            )
            data.append(df_dest)
        except Exception as e:
            print(f"Warning: Could not extract domestic B05/C19 production destination: {e}")

        # Combine all datasources into one df
        df = pd.concat(data, axis=1)

        # adjust index from integer timestep to datetime
        step = sim.timestep.increment
        dates = {
            i: dt.date(sim.initial_year, 1, 1) + rd.relativedelta(months=i * step) for i in range(_WORKER_T_MAX + 1)
        }
        df.index = df.index.map(dates)
        df.index.name = "Date"

        csv_path = Path(_WORKER_RESULTS_FOLDER) / f"exp{seed:03d}_combined_data.csv"

        df.to_csv(csv_path)

        return (seed, True, csv_path)

    except Exception:
        tb = traceback.format_exc()
        # attempt to write a per-seed log so you can inspect failures
        try:
            with open(Path(_WORKER_RESULTS_FOLDER) / f"seed_{seed:03d}.log", "w", encoding="utf-8") as lf:
                lf.write(tb)
        except Exception:
            pass

        return (seed, False, tb)


def parallel_run(
    runs: int | tuple,
    t_max: int,
    results_path: str,
    data_path: str,
    pkl_name: str | None = None,
    ccc: bool = False,
    firms_CAPEX: bool | None = None,
    firms_subsidy: bool | None = None,
    firms_energy: bool | None = None,
    hh_CAPEX: bool | None = None,
    hh_subsidy: bool | None = None,
    hh_energy: bool | None = None,
    fossil_fuel_export_phaseout: bool = False,
    target_production_setter: str | None = None,
    desired_labour_setter: str | None = None,
    labour_productivity_setter: str | None = None,
    target_capital_inputs_setter: str | None = None,
    target_intermediate_inputs_setter: str | None = None,
):

    if isinstance(runs, int):
        total_runs = runs
        runs = (runs,)
    elif isinstance(runs, tuple):
        total_runs = max(runs) - min(runs)
    else:
        raise ValueError(f"runs should be an integer or tuple of integers")

    if pkl_name is None:
        data_config = default_data_configuration(
            time_unit=3, countries=["GBR"], proxy_country_dict={"GBR": "FRA"}, aggregate_industries=False
        )

        creator = DataWrapper.from_config(configuration=data_config, raw_data_path=Path(data_path) / "raw_data")

        pkl_path = Path(data_path) / "processed_data" / "data_GBR_2019.pkl"

        # Save processed data
        creator.save(path=pkl_path)

    else:
        pkl_path = Path(data_path).resolve() / "processed_data" / pkl_name
        if not Path.exists(pkl_path):
            raise FileNotFoundError(
                f"File {pkl_name} not found in {data_path}/processed_data. "
                f"If data has not yet been processed, please leave pkl_path=None and a new GBR.pkl will be generated"
            )

    if ccc:

        ccc_data_path = Path(data_path).resolve() / "raw_data" / "CCC"

        if not Path.exists(ccc_data_path):
            raise FileNotFoundError(
                f"CCC data not in {data_path}/raw_data, please download CCC_sector and CCC_subsector data."
            )

        ccc_files = os.listdir(ccc_data_path)

        if any(["CCC_sector.csv" not in ccc_files, "CCC_subsector.csv" not in ccc_files]):
            raise FileNotFoundError(
                f"CCC raw data files not found in {data_path}/raw_data/CCC."
                f"Please ensure that CCC_sector.csv & CCC_subsector.csv are saved to {data_path}/raw_data/CCC."
            )

        firms_str = "sub" if firms_subsidy else "unsub"

        hh_str = "sub" if hh_subsidy else "unsub"

        hook_combos = sum([firms_CAPEX, firms_energy, hh_CAPEX, hh_energy])

        if hook_combos == 4:
            exp_name = f"CB7_firms_{firms_str}_hh_{hh_str}"
        elif hook_combos == 1:
            exp_name = (
                f"firms_CAPEX_{firms_str}"
                if firms_CAPEX
                else f"firms_energy" if firms_energy else f"hh_CAPEX_{hh_str}" if hh_CAPEX else f"hh_energy"
            )
        elif hook_combos == 2:
            exp_name = (
                f"CAPEX_shocks_firms_{firms_str}_hh_{hh_str}"
                if all([firms_CAPEX, not firms_energy, hh_CAPEX, not hh_energy])
                else (
                    "energy_shocks"
                    if all([not firms_CAPEX, firms_energy, not hh_CAPEX, hh_energy])
                    else (
                        f"firms_shocks_{firms_str}"
                        if all([firms_CAPEX, firms_energy, not hh_CAPEX, not hh_energy])
                        else (
                            f"hh_shocks_{hh_str}"
                            if all([hh_CAPEX, hh_energy, not firms_CAPEX, not firms_energy])
                            else None
                        )
                    )
                )
            )
        else:
            exp_name = None

        if exp_name is None:
            if fossil_fuel_export_phaseout and hook_combos == 0:
                exp_name = "ff_export_phaseout"
            else:
                raise ValueError("Unexpected experiment type")
        elif fossil_fuel_export_phaseout:
            exp_name = f"{exp_name}_ff_export_phaseout"

        results_path = Path(results_path).resolve() / "raw_results" / exp_name

        os.makedirs(results_path, exist_ok=True)

    else:

        if fossil_fuel_export_phaseout:
            raise ValueError("fossil_fuel_export_phaseout=True requires ccc=True.")

        ccc_data_path = None

        exp_name = "Baseline"

        results_path = Path(results_path).resolve() / "raw_results" / exp_name

        os.makedirs(results_path, exist_ok=True)

    processes = 2

    with multiprocessing.Pool(
        processes=processes,
        initializer=_worker_init,
        initargs=(
            ccc_data_path,
            pkl_path,
            results_path,
            firms_CAPEX,
            firms_subsidy,
            firms_energy,
            hh_CAPEX,
            hh_subsidy,
            hh_energy,
            fossil_fuel_export_phaseout,
            t_max,
            target_production_setter,
            desired_labour_setter,
            labour_productivity_setter,
            target_capital_inputs_setter,
            target_intermediate_inputs_setter,
        ),
    ) as pool:
        list(tqdm(pool.imap_unordered(model_run_worker, range(*runs)), total=total_runs, desc=exp_name))
