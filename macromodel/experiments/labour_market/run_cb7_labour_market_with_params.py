"""Run the CB7 ABM with a chosen labour-market parameter vector.

The continuous scalars in ``LABOUR_MARKET_PARAMETERS`` are written onto the
country configuration before the simulation is built, so a single call:

    result = run_labour_market_with_params(
        [1.0, 1.0, 0.0, 0.0],  # γ^H, γ^F, h^E, h^U
        country_code="FRA",
    )

produces the shallow labour-market path that the inference pipeline compares
against the empirical French target.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from pathlib import Path
import time
from typing import Mapping, Optional, Sequence, Union

import numpy as np

from macro_data import DataWrapper
from macro_data.configuration.parameters.labour_market import LABOUR_MARKET_PARAMETERS
from macromodel.configurations import CountryConfiguration, SimulationConfiguration
from macromodel.simulation import Simulation
from macromodel.util.shallow_output import LabourMarketRecorder

logger = logging.getLogger(__name__)

DEFAULT_DATAWRAPPER_PATH = Path("processed_data/processed_data.pkl")
DEFAULT_OUTPUT_DIR = Path("output")

LabourMarketParams = Union[Mapping[str, float], Sequence[float], np.ndarray]

VECTOR_LABOUR_MARKET_PARAMETERS = (
    "hiring_speed",
    "firing_speed",
    "labour_inputs_increase_employed",
    "labour_inputs_decrease_unemployed",
)


def _as_param_dict(params: LabourMarketParams) -> dict[str, float]:
    """Normalise a dict or ordered vector into the named parameter mapping."""
    if isinstance(params, Mapping):
        unknown = set(params) - set(LABOUR_MARKET_PARAMETERS)
        if unknown:
            raise KeyError(f"Unknown labour-market parameters: {sorted(unknown)}")
        return {name: float(params[name]) for name in LABOUR_MARKET_PARAMETERS if name in params}

    values = np.asarray(params, dtype=float).ravel()
    if values.shape[0] == len(VECTOR_LABOUR_MARKET_PARAMETERS):
        names = VECTOR_LABOUR_MARKET_PARAMETERS
    elif values.shape[0] == len(LABOUR_MARKET_PARAMETERS):
        names = LABOUR_MARKET_PARAMETERS
    else:
        raise ValueError(
            f"Expected {len(VECTOR_LABOUR_MARKET_PARAMETERS)} parameters in order "
            f"{VECTOR_LABOUR_MARKET_PARAMETERS}, or {len(LABOUR_MARKET_PARAMETERS)} "
            f"in order {LABOUR_MARKET_PARAMETERS}, got {values.shape[0]}"
        )
    return {name: float(value) for name, value in zip(names, values)}


def apply_labour_market_parameters(
    country_configuration: CountryConfiguration,
    params: LabourMarketParams,
) -> CountryConfiguration:
    """Return a deep copy of ``country_configuration`` with labour parameters set.

    Accepts either a mapping keyed by names in ``LABOUR_MARKET_PARAMETERS`` or a
    vector in that same order. Omitted dict keys leave the configuration default
    in place.
    """
    values = _as_param_dict(params)
    cfg = deepcopy(country_configuration)
    clearing = cfg.labour_market.functions.clearing.parameters
    labour_inputs = cfg.individuals.functions.labour_inputs.parameters
    reservation = cfg.individuals.functions.reservation_wages.parameters
    wage_setter = cfg.firms.functions.wage_setter.parameters
    offered_wage = cfg.firms.functions.offered_wage_setter.parameters

    if "hiring_speed" in values:
        clearing["hiring_speed"] = values["hiring_speed"]
    if "firing_speed" in values:
        clearing["firing_speed"] = values["firing_speed"]
    if "labour_market_tightness_markup_scale" in values:
        scale = values["labour_market_tightness_markup_scale"]
        wage_setter["labour_market_tightness_markup_scale"] = scale
        offered_wage["labour_market_tightness_markup_scale"] = scale
    if "labour_inputs_increase_employed" in values:
        labour_inputs["increase_employed"] = values["labour_inputs_increase_employed"]
    if "labour_inputs_decrease_unemployed" in values:
        labour_inputs["decrease_unemployed"] = values["labour_inputs_decrease_unemployed"]
    if "unemployed_reservation_wage_timespan" in values:
        reservation["unemployed_reservation_wage_timespan"] = int(
            max(0, round(values["unemployed_reservation_wage_timespan"]))
        )

    return cfg


def run_labour_market_with_params(
    params: LabourMarketParams,
    *,
    country_code: str = "FRA",
    countries: Optional[Sequence[str]] = None,
    init_pickle_path: Path | str = DEFAULT_DATAWRAPPER_PATH,
    t_max: int = 10,
    seed: Optional[int] = None,
    output_path: Optional[Path | str] = None,
    datawrapper: Optional[DataWrapper] = None,
) -> dict:
    """Build and run the ABM with the given labour-market parameters.

    Args:
        params: Mapping keyed by ``LABOUR_MARKET_PARAMETERS``, or a vector in
            ``VECTOR_LABOUR_MARKET_PARAMETERS`` order (4 values) or full
            ``LABOUR_MARKET_PARAMETERS`` order (6 values).
        country_code: Country whose labour parameters are overwritten and whose
            shallow labour-market path is recorded.
        countries: Countries present in the simulation. Defaults to
            ``(country_code,)``.
        init_pickle_path: Pickled ``DataWrapper`` used when ``datawrapper`` is
            not passed. The wrapper's ``year`` / ``quarter`` / ``time_unit``
            fix the simulation calendar.
        datawrapper: Optional pre-loaded data wrapper.
        t_max: Number of simulation timesteps.
        seed: Optional random seed.
        output_path: Where the recorder writes the shallow path. Defaults to
            ``DEFAULT_OUTPUT_DIR / "{country}_ABM_labour_market_with_params.npy"``.

    Returns:
        dict matching the empirical labour-market target layout with keys
        ``data`` ``(t_max, 13)``, ``names``, ``observed_mask``, ``dates``,
        ``auxiliary_names`` and ``auxiliary_data`` ``(t_max, 2)``.
    """
    values = _as_param_dict(params)
    if countries is None:
        countries = (country_code,)
    if country_code not in countries:
        raise ValueError(f"country_code={country_code!r} is not in countries={list(countries)!r}")

    data = datawrapper if datawrapper is not None else DataWrapper.init_from_pickle(init_pickle_path)
    base = CountryConfiguration.n_industry_default(n_industries=data.n_industries)
    country_configurations = {
        name: (apply_labour_market_parameters(base, values) if name == country_code else deepcopy(base))
        for name in countries
    }
    configuration = SimulationConfiguration(
        country_configurations=country_configurations,
        t_max=t_max,
        seed=seed,
    )

    model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)

    if output_path is None:
        output_path = DEFAULT_OUTPUT_DIR / f"{country_code}_ABM_labour_market_with_params.npy"
    else:
        output_path = Path(output_path)
        if output_path.suffix == "":
            output_path = output_path / f"{country_code}_ABM_labour_market_with_params_{time.strftime("%Y%m%d_%H%M%S")}.npy"
            print(f"Saving output to {output_path}")
            output_path.parent.mkdir(parents=True, exist_ok=True)

    recorder = LabourMarketRecorder(country_code=country_code, output_path=output_path)
    model.posthooks.append(recorder)
    model.run()

    payload = recorder.to_payload()
    logger.info(
        "Labour-market run finished for %s with params %s. Saved to %s",
        country_code,
        values,
        recorder.saved_path,
    )
    return payload


# example_params = np.array([
#     1.0,  # hiring_speed, γ^H
#     1.0,  # firing_speed, γ^F
#     0.0,  # labour_inputs_increase_employed, h^E
#     0.0,  # labour_inputs_decrease_unemployed, h^U (over T^RW)
# ])

# abm_output = run_labour_market_with_params(
#     example_params,
#     country_code="FRA",
#     countries=("FRA", "GBR"),
#     init_pickle_path=Path("processed_data/processed_data.pkl"),
#     output_path=Path("/output/"),
# )
# print(abm_output.shape)
