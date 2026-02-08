"""Observer functions for labour market calibration.

This module defines observer functions that extract summary statistics from
a completed simulation. Each observer maps a Simulation object to a numpy
array of observables, as required by the macrocalib Sampler:

    observer: Simulation -> np.ndarray

The choice of observer directly determines parameter identifiability.
A minimal observer using only aggregate stocks (e.g., unemployment rate)
is vulnerable to Class I identifiability constraints, where multiple
distinct parameter configurations produce identical aggregate outcomes.

The flow_decomposition_observer addresses this by including internal
labour market flow statistics that distinguish between observationally
equivalent parameter regimes, without requiring any additional external data.

Usage:
    from macrocalib.observers.labour_market import flow_decomposition_observer
    from macrocalib.sampler import Sampler

    sampler = Sampler(
        simulation_configuration=config,
        datawrapper=data,
        n_cores=8,
        configuration_updater=my_updater,
        observer=flow_decomposition_observer,
    )

References:
    Goudet, O., Kant, J.-D. and Ballot, G. (2017). WorkSim: A calibrated
        agent-based model of the labor market accounting for workers' stocks
        and gross flows. Computational Economics, 50(1), pp.21-68.
    Fair, K.R. and Guerrero, O.A. (2025). Endogenous labour flow networks.
        EPJ Data Science, 14, 17.
"""

import numpy as np

from macromodel.simulation import Simulation


def baseline_observer(simulation: Simulation) -> np.ndarray:
    """Minimal observer using only aggregate stock variables.

    This observer extracts the standard macroeconomic aggregates used
    in conventional calibration. It is vulnerable to Class I
    identifiability constraints in the labour market parameters,
    as different micro-level mechanisms can produce identical
    aggregate outcomes.

    Parameters
    ----------
    simulation : Simulation
        A simulation that has been run to completion.

    Returns
    -------
    np.ndarray
        Vector of 4 aggregate observables:
        [unemployment_rate, vacancy_rate, total_growth, cpi_inflation]
    """
    country = next(iter(simulation.countries.values()))
    economy_ts = country.economy.ts

    return np.array([
        float(economy_ts.current("unemployment_rate")[0]),
        float(economy_ts.current("vacancy_rate")[0]),
        float(economy_ts.current("total_growth")[0]),
        float(economy_ts.current("cpi_inflation")[0]),
    ])


def flow_decomposition_observer(simulation: Simulation) -> np.ndarray:
    """Observer that includes labour market flow decomposition.

    This observer extracts both aggregate stocks AND internal labour
    market flow statistics. The flow statistics break observational
    equivalence between parameter configurations that produce
    identical unemployment rates but differ in their underlying
    micro-level dynamics.

    The key insight is that the ABM already generates flow-level
    data at every period (hires, quits, firings) via the
    LabourMarketClearer. These are stored in labour_market_ts but
    are not used in a baseline observer. Including them as summary
    statistics enables the SBI posterior to distinguish between
    parameter regimes that are indistinguishable from aggregate
    data alone.

    No external data is required. At inference time, the flow
    statistics serve as auxiliary variables that improve the
    geometry of the learned posterior.

    Parameters
    ----------
    simulation : Simulation
        A simulation that has been run to completion.

    Returns
    -------
    np.ndarray
        Vector of 13 observables:
        - [0] unemployment_rate: aggregate unemployment stock
        - [1] vacancy_rate: aggregate vacancy stock
        - [2] total_growth: real GDP growth
        - [3] cpi_inflation: consumer price inflation
        - [4] hiring_rate: gross hires / employed
        - [5] separation_rate: total separations / employed
        - [6] quit_rate: voluntary quits / employed
        - [7] random_firing_rate: exogenous firings / employed
        - [8] targeted_firing_rate: productivity-based firings / employed
        - [9] quit_fire_ratio: voluntary quits / random firings
        - [10] job_reallocation_rate: job reallocation measure
        - [11] total_compensation_of_employees: aggregate wage bill
        - [12] participation_rate: labour force participation

    Notes
    -----
    The quit_fire_ratio (index 9) is the single most diagnostic
    statistic for breaking the trade-off between
    random_firing_probability and individuals_quitting_temperature.
    In the observational equivalence experiment, configurations with
    identical unemployment rates (~5.5%) differed by 28% in this ratio.
    """
    country = next(iter(simulation.countries.values()))
    economy_ts = country.economy.ts
    labour_market_ts = country.labour_market.ts

    # --- Aggregate stocks (matched against real OECD data at inference) ---
    unemployment_rate = float(economy_ts.current("unemployment_rate")[0])
    vacancy_rate = float(economy_ts.current("vacancy_rate")[0])
    total_growth = float(economy_ts.current("total_growth")[0])
    cpi_inflation = float(economy_ts.current("cpi_inflation")[0])

    # --- Internal flow counts (computed by LabourMarketClearer.clear()) ---
    n_employed = float(
        labour_market_ts.current("num_employed_individuals_before_clearing")[0]
    )
    hires = float(
        labour_market_ts.current("num_individuals_newly_joining")[0]
    )
    random_firings = float(
        labour_market_ts.current("num_individuals_newly_randomly_fired")[0]
    )
    voluntary_quits = float(
        labour_market_ts.current("num_individuals_newly_randomly_quit")[0]
    )
    targeted_firings = float(
        labour_market_ts.current("num_individuals_newly_fired")[0]
    )
    total_separations = float(
        labour_market_ts.current("num_individuals_newly_leaving")[0]
    )

    # --- Convert to rates (scale-invariant across country sizes) ---
    n_emp = max(n_employed, 1.0)
    hiring_rate = hires / n_emp
    separation_rate = total_separations / n_emp
    quit_rate = voluntary_quits / n_emp
    random_firing_rate = random_firings / n_emp
    targeted_firing_rate = targeted_firings / n_emp

    # Quit-to-firing ratio: directly disentangles
    # individuals_quitting_temperature from random_firing_probability
    quit_fire_ratio = voluntary_quits / max(random_firings, 1.0)

    # --- Additional economy-level labour indicators ---
    job_reallocation = float(economy_ts.current("job_reallocation_rate")[0])
    total_compensation = float(
        economy_ts.current("total_compensation_of_employees")[0]
    )
    participation_rate = float(economy_ts.current("participation_rate")[0])

    return np.array([
        # Stocks (indices 0-3) — conditioned on real data at inference
        unemployment_rate,
        vacancy_rate,
        total_growth,
        cpi_inflation,
        # Flow rates (indices 4-8) — internal, break Class I degeneracy
        hiring_rate,
        separation_rate,
        quit_rate,
        random_firing_rate,
        targeted_firing_rate,
        # Diagnostic ratio (index 9)
        quit_fire_ratio,
        # Economy-level indicators (indices 10-12)
        job_reallocation,
        total_compensation,
        participation_rate,
    ])


# Mapping from observable index to human-readable name,
# useful for diagnostics and posterior analysis.
FLOW_OBSERVER_NAMES = [
    "unemployment_rate",
    "vacancy_rate",
    "total_growth",
    "cpi_inflation",
    "hiring_rate",
    "separation_rate",
    "quit_rate",
    "random_firing_rate",
    "targeted_firing_rate",
    "quit_fire_ratio",
    "job_reallocation_rate",
    "total_compensation",
    "participation_rate",
]

# Indices of observables that require real-world data at inference time.
# The remaining indices are auxiliary statistics that improve posterior
# geometry but can be marginalised over if external data is unavailable.
STOCK_INDICES = [0, 1, 2, 3]
FLOW_INDICES = [4, 5, 6, 7, 8, 9]
ECONOMY_INDICES = [10, 11, 12]
