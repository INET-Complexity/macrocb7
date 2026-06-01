#!/usr/bin/env python3
"""
Global sensitivity analysis for labour-market parameters using SALib.

This script wraps the macro ABM into SALib-compatible workflows (Sobol or Morris)
and ranks labour-market parameter influence for a chosen scalar indicator.

Example:
    PYTHONPATH=. python examples/experiments/labour_market_sensitivity_salib.py \
        --pickle-path /path/to/pre_data.pkl \
        --country FRA \
        --method sobol \
        --indicator mean_unemployment \
        --n-base 64 \
        --n-replications 3
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from macro_data import DataWrapper
from macromodel.configurations import CountryConfiguration, SimulationConfiguration
from macromodel.simulation import Simulation

try:
    from SALib.analyze import morris as morris_analyze
    from SALib.analyze import sobol as sobol_analyze
    from SALib.sample import morris as morris_sample
except Exception as exc:
    raise ImportError(
        "SALib is required. Install with `pip install SALib` in your environment."
    ) from exc

try:
    from SALib.sample import saltelli as saltelli_sample
except Exception:
    saltelli_sample = None
    from SALib.sample import sobol as sobol_sample


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    low: float
    high: float


DEFAULT_PARAMETER_SPECS: tuple[ParameterSpec, ...] = (
    ParameterSpec("hiring_speed", 0.05, 0.80),
    ParameterSpec("firing_speed", 0.01, 0.15),
    # ParameterSpec("random_firing_probability", 0.0, 0.05),
    # ParameterSpec("individuals_quitting_temperature", 0.1, 2.0),
    ParameterSpec("labour_market_tightness_markup_scale", 0.0, 0.5),
    ParameterSpec("labour_inputs_increase_employed", 0.0, 0.03),
    # ParameterSpec("labour_inputs_decrease_unemployed", 0.0, 0.05),
    # ParameterSpec("unemployed_reservation_wage_timespan", 1.0, 8.0),
    # ParameterSpec("hiring_cost_fraction", 0.0, 0.20),
    # ParameterSpec("firing_cost_fraction", 0.0, 0.40),
    # ParameterSpec("wage_adjustment_horizon", 1.0, 12.0),
    # # ParameterSpec("capital_labour_substitution_term", 0.0, 1.0),
    # ParameterSpec("effort_intensity_cap", 1.0, 2.0),
    # ParameterSpec("effort_productivity_gain_speed", 0.0, 1.0),
    # ParameterSpec("housing_cost_unemployment_burden", 0.0, 1.0),
)




SUPPORTED_INDICATORS = (
    "mean_unemployment_rate"
)


def build_problem(parameter_specs: list[ParameterSpec]) -> dict[str, Any]:
    return {
        "num_vars": len(parameter_specs),
        "names": [p.name for p in parameter_specs],
        "bounds": [[p.low, p.high] for p in parameter_specs],
    }


def generate_param_values(
        problem: dict[str, Any],
        method: str,
        n_base: int,
        *,
        calc_second_order: bool,
        morris_levels: int,
) -> np.ndarray:
    if method == "sobol":
        if saltelli_sample is not None:
            return saltelli_sample.sample(
                problem,
                n_base,
                calc_second_order=calc_second_order,
            )
        return sobol_sample.sample(
            problem,
            n_base,
            calc_second_order=calc_second_order,
        )

    if method == "morris":
        return morris_sample.sample(
            problem,
            N=n_base,
            num_levels=morris_levels,
        )

    raise ValueError(f"Unsupported method: {method}")


def choose_countries(data: DataWrapper, requested_country: str | list[str] | None) -> list[str]:
    def _to_iso3_code(country_key: Any) -> str:
        raw = country_key.value if hasattr(country_key, "value") else country_key
        code = str(raw).strip().upper()
        if len(code) != 3 or not code.isalpha():
            raise ValueError(f"Invalid country key {country_key!r}; expected ISO alpha-3 code.")
        return code

    available_set: set[str] = set()
    for country_key in data.synthetic_countries.keys():
        code = _to_iso3_code(country_key)
        if code != "ROW":
            available_set.add(code)
    available = sorted(available_set)
    if not available:
        raise ValueError("No non-ROW countries available in the loaded data.")

    if requested_country is None:
        return [available[0]]

    requested_list = requested_country if isinstance(requested_country, list) else [requested_country]
    requested_codes = [str(c).strip().upper() for c in requested_list]

    for requested_code in requested_codes:
        if len(requested_code) != 3 or not requested_code.isalpha():
            raise ValueError(
                f"requested_country must be 3-letter country code(s) (ISO alpha-3), got {requested_country!r}."
            )
        if requested_code not in available:
            raise ValueError(f"Country code {requested_code!r} not found. Available: {available}")

    return sorted(set(requested_codes))


def make_base_configuration(data: DataWrapper, countries: list[str], t_max: int, seed: int) -> SimulationConfiguration:
    country_configs = {
        c: CountryConfiguration.n_industry_default(n_industries=data.n_industries) for c in countries
    }
    return SimulationConfiguration(
        country_configurations=country_configs,
        t_max=t_max,
        seed=seed,
    )


def apply_labour_parameters(
        base_config: SimulationConfiguration, countries: list[str], theta: np.ndarray
) -> SimulationConfiguration:
    config = copy.deepcopy(base_config)

    (
        hiring_speed,
        firing_speed,
        labour_market_tightness_markup_scale,
        labour_inputs_increase_employed,
        # labour_inputs_decrease_unemployed,
        # unemployed_reservation_wage_timespan
    ) = [float(x) for x in theta]

    for country in countries:
        cc = config.country_configurations[country]

        clearing = cc.labour_market.functions.clearing.parameters
        clearing["hiring_speed"] = hiring_speed
        clearing["firing_speed"] = firing_speed
        # clearing["random_firing_probability"] = random_firing_probability
        # clearing["hiring_cost_fraction"] = hiring_cost_fraction
        # clearing["firing_cost_fraction"] = firing_cost_fraction
        clearing["individuals_quitting"] = True

        wage_params = cc.firms.functions.wage_setter.parameters
        offered_wage_params = cc.firms.functions.offered_wage_setter.parameters
        wage_params["labour_market_tightness_markup_scale"] = labour_market_tightness_markup_scale
        offered_wage_params["labour_market_tightness_markup_scale"] = labour_market_tightness_markup_scale
        # wage_params["markup_time_span"] = max(1, int(np.rint(wage_adjustment_horizon)))
        # offered_wage_params["markup_time_span"] = max(1, int(np.rint(wage_adjustment_horizon)))

        labour_inputs_params = cc.individuals.functions.labour_inputs.parameters
        labour_inputs_params["increase_employed"] = labour_inputs_increase_employed
        # labour_inputs_params["decrease_unemployed"] = labour_inputs_decrease_unemployed

        # reservation_params = cc.individuals.functions.reservation_wages.parameters
        # desired_labour_params = cc.firms.functions.desired_labour.parameters
        # labour_productivity_params = cc.firms.functions.labour_productivity.parameters
        # social_housing_params = cc.central_government.functions.social_housing.parameters

    return config


def _clean_series(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]


def compute_indicator(simulation: Simulation, country: str, indicator: str, burn_in: int) -> float:
    econ_ts = simulation.countries[country].economy.ts

    if indicator in ("mean_unemployment", "mean_unemployment_rate", "unemployment_rate"):
        u = _clean_series(econ_ts.historic("unemployment_rate"))
        tail = u[burn_in:] if burn_in < len(u) else u
        return float(np.mean(tail))

    if indicator in ("mean_labour_force_participation_rate", "labour_force_participation_rate"):
        p = _clean_series(econ_ts.historic("participation_rate"))
        tail = p[burn_in:] if burn_in < len(p) else p
        return float(np.mean(tail))

    if indicator in ("mean_employment_rate", "employment_rate"):
        # Population employment rate = participation_rate * (1 - unemployment_rate)
        u = _clean_series(econ_ts.historic("unemployment_rate"))
        p = _clean_series(econ_ts.historic("participation_rate"))
        n = min(len(u), len(p))
        if n == 0:
            return float("nan")
        e = p[:n] * (1.0 - u[:n])
        tail = e[burn_in:] if burn_in < len(e) else e
        return float(np.mean(tail))

    if indicator == "unemployment_volatility":
        u = _clean_series(econ_ts.historic("unemployment_rate"))
        tail = u[burn_in:] if burn_in < len(u) else u
        return float(np.std(tail))

    if indicator == "mean_vacancy_rate":
        v = _clean_series(econ_ts.historic("vacancy_rate"))
        tail = v[burn_in:] if burn_in < len(v) else v
        return float(np.mean(tail))

    raise ValueError(f"Unsupported indicator: {indicator}")


def evaluate_param_row(
        model: Simulation,
        base_config: SimulationConfiguration,
        countries: list[str],
        theta: np.ndarray,
        *,
        indicator: str,
        burn_in: int,
        n_replications: int,
        run_id: int,
        base_seed: int,
) -> float:
    outputs: list[float] = []
    for rep in range(n_replications):
        run_seed = int(base_seed + run_id * 10_000 + rep)
        config = apply_labour_parameters(base_config, countries, theta)
        config.seed = run_seed
        model.reset(config)
        model.run()
        country_values = [compute_indicator(model, country, indicator, burn_in) for country in countries]
        outputs.append(float(np.mean(country_values)))
    return float(np.mean(outputs))


def run_sensitivity(
        *,
        pickle_path: Path,
        country: str | list[str] | None,
        method: str,
        indicator: str,
        n_base: int,
        t_max: int,
        burn_in: int,
        n_replications: int,
        base_seed: int,
        output_dir: Path,
        calc_second_order: bool,
        morris_levels: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    data = DataWrapper.init_from_pickle(path=pickle_path)
    country_codes = choose_countries(data, country)
    base_config = make_base_configuration(data, country_codes, t_max=t_max, seed=base_seed)
    model = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=base_config)

    parameter_specs = list(DEFAULT_PARAMETER_SPECS)
    problem = build_problem(parameter_specs)
    param_values = generate_param_values(
        problem,
        method=method,
        n_base=n_base,
        calc_second_order=calc_second_order,
        morris_levels=morris_levels,
    )

    y = np.zeros(param_values.shape[0], dtype=float)
    print(f"Running {param_values.shape[0]} ABM parameter sets ({method}) for indicator='{indicator}'...")
    print(f"Countries={country_codes}, t_max={t_max}, burn_in={burn_in}, replications={n_replications}")

    progress_stride = max(1, param_values.shape[0] // 20)
    for i, theta in enumerate(param_values):
        y[i] = evaluate_param_row(
            model,
            base_config,
            country_codes,
            theta,
            indicator=indicator,
            burn_in=burn_in,
            n_replications=n_replications,
            run_id=i,
            base_seed=base_seed,
        )
        if (i + 1) % progress_stride == 0 or (i + 1) == param_values.shape[0]:
            print(f"  completed {i + 1}/{param_values.shape[0]}")

    np.save(output_dir / "param_values.npy", param_values)
    np.save(output_dir / "Y.npy", y)
    pd.DataFrame(param_values, columns=problem["names"]).to_csv(output_dir / "param_values.csv", index=False)
    pd.DataFrame({"Y": y}).to_csv(output_dir / "Y.csv", index=False)

    metadata = {
        "pickle_path": str(pickle_path),
        "countries": country_codes,
        "method": method,
        "indicator": indicator,
        "n_base": int(n_base),
        "n_runs": int(param_values.shape[0]),
        "n_replications": int(n_replications),
        "t_max": int(t_max),
        "burn_in": int(burn_in),
        "base_seed": int(base_seed),
        "calc_second_order": bool(calc_second_order),
        "morris_levels": int(morris_levels),
        "problem": problem,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if method == "sobol":
        si = sobol_analyze.analyze(
            problem,
            y,
            calc_second_order=calc_second_order,
            print_to_console=False,
        )
        ranked = pd.DataFrame(
            {
                "parameter": problem["names"],
                "S1": si["S1"],
                "S1_conf": si["S1_conf"],
                "ST": si["ST"],
                "ST_conf": si["ST_conf"],
            }
        ).sort_values("ST", ascending=False)
        ranked.to_csv(output_dir / "sobol_indices_ranked.csv", index=False)
        (output_dir / "sobol_indices.json").write_text(
            json.dumps({k: np.asarray(v).tolist() for k, v in si.items()}, indent=2),
            encoding="utf-8",
        )
        print("\nTop parameters by Sobol ST:")
        print(ranked.to_string(index=False))
        return

    si = morris_analyze.analyze(
        problem,
        param_values,
        y,
        conf_level=0.95,
        print_to_console=False,
        num_levels=morris_levels,
    )
    ranked = pd.DataFrame(
        {
            "parameter": problem["names"],
            "mu_star": si["mu_star"],
            "mu_star_conf": si["mu_star_conf"],
            "sigma": si["sigma"],
        }
    ).sort_values("mu_star", ascending=False)
    ranked.to_csv(output_dir / "morris_indices_ranked.csv", index=False)
    (output_dir / "morris_indices.json").write_text(
        json.dumps({k: np.asarray(v).tolist() for k, v in si.items()}, indent=2),
        encoding="utf-8",
    )
    print("\nTop parameters by Morris mu_star:")
    print(ranked.to_string(index=False))


HARD_CODED_CONFIG: dict[str, Any] = {
    # Required: set your processed DataWrapper pickle path before running.
    "pickle_path": Path("/path/to/pre_data.pkl"),
    # Optional: if None, first non-ROW country in the data is used.
    "country": "GBR",
    "method": "sobol",  # "sobol" or "morris"
    "indicator": [
        "mean_unemployment_rate"
    ],
    "n_base": 64,
    "t_max": 80,
    "burn_in": 40,
    "n_replications": 3,
    "base_seed": 42,
    "output_dir": Path("examples/experiments/validation_output/labour_market_sensitivity_salib"),
    "calc_second_order": True,
    "morris_levels": 4,
}


def main() -> None:
    run_sensitivity(
        pickle_path=Path(HARD_CODED_CONFIG["pickle_path"]),
        country=HARD_CODED_CONFIG["country"],
        method=str(HARD_CODED_CONFIG["method"]),
        indicator=str(HARD_CODED_CONFIG["indicator"]),
        n_base=int(HARD_CODED_CONFIG["n_base"]),
        t_max=int(HARD_CODED_CONFIG["t_max"]),
        burn_in=int(HARD_CODED_CONFIG["burn_in"]),
        n_replications=int(HARD_CODED_CONFIG["n_replications"]),
        base_seed=int(HARD_CODED_CONFIG["base_seed"]),
        output_dir=Path(HARD_CODED_CONFIG["output_dir"]),
        calc_second_order=bool(HARD_CODED_CONFIG["calc_second_order"]),
        morris_levels=int(HARD_CODED_CONFIG["morris_levels"]),
    )


if __name__ == "__main__":
    main()
