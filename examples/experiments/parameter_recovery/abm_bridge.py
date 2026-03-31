"""
Run the macromodel as the generative simulator for parameter recovery.

Uses :func:`apply_theta_vector` to inject a labour-market :math:`\\theta` into one target country,
runs :class:`~macromodel.simulation.Simulation`, and maps the finished run to a summary vector via
an observer (same spirit as ``examples/compare_posterior_distributions.py``).

Inference is meant to come from **SNPE** (``macrocalib.training.train.training_pipeline``): either
train inside this workflow (expensive) or load a pickled posterior trained on the **same**
observer and parameter vector.
"""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from macro_data import DataWrapper
from macrocalib.sampler import Sampler
from macrocalib.sampler.sampler import process_runs
from macrocalib.training.train import training_pipeline
from macromodel.configurations import CountryConfiguration, SimulationConfiguration
from macromodel.simulation import Simulation
from sbi.utils import BoxUniform

from .configuration import apply_labour_exploration_joint_constraints, apply_theta_vector
from .constants import LABOUR_SIM_POLEDNA_CLEARING_MAX_SEED_RETRIES

# Order matches DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES (first 8 components).
# Aligned with LABOUR_EXPLORATION_BOUNDS_* in parameter_recovery.constants (Poledna-safe box).
_LABOUR_PRIOR_LOW = np.array(
    [0.58, 0.58, 0.0, 0.85, -0.35, -0.06, -0.06, 0.0],
    dtype=np.float32,
)
_LABOUR_PRIOR_HIGH = np.array(
    [1.48, 1.48, 0.012, 1.28, 0.52, 0.06, 0.06, 2.5],
    dtype=np.float32,
)


def default_labour_prior_box(param_dim: int) -> BoxUniform:
    """Uniform prior over plausible labour-calibration ranges (first ``param_dim`` entries)."""
    if param_dim > _LABOUR_PRIOR_LOW.shape[0]:
        raise ValueError(f"param_dim {param_dim} exceeds built-in prior length")
    low = torch.tensor(_LABOUR_PRIOR_LOW[:param_dim].copy())
    high = torch.tensor(_LABOUR_PRIOR_HIGH[:param_dim].copy())
    return BoxUniform(low=low, high=high)


def make_labour_theta_updater(
    target_country: str,
    param_names: Sequence[str],
) -> Callable[[SimulationConfiguration, np.ndarray], SimulationConfiguration]:
    """Return ``(base_cfg, theta) -> cfg`` with ``theta`` applied only to ``target_country``."""

    names = tuple(param_names)

    def updater(base_cfg: SimulationConfiguration, theta: np.ndarray) -> SimulationConfiguration:
        new_cfg = copy.deepcopy(base_cfg)
        cc = new_cfg.country_configurations[target_country]
        updated = apply_theta_vector(cc, np.asarray(theta, dtype=float).ravel(), names)
        new_cfg.country_configurations[target_country] = updated
        return new_cfg

    return updater


def default_labour_observer(
    country_key: str,
    *,
    extended: bool = False,
) -> Callable[[Simulation], np.ndarray]:
    """
    Summary statistics for one country: log-level moments of macro series (diffs over time).

    * ``extended=False``: 6 features (GDP, Unemp, CPI — mean/std of first differences in logs).
    * ``extended=True``: + wages + employment rate (8 features per country).
    """

    def standard(simulation: Simulation) -> np.ndarray:
        c = simulation.countries[country_key]
        df = pd.DataFrame(
            {
                "GDP": np.log(np.maximum(c.economy.gdp_output(), 1e-10)),
                "Unemp": np.log(np.maximum(c.economy.unemployment_rate(), 1e-10)),
                "CPI": np.log(np.maximum(c.economy.total_cpi_inflation(), 1e-10)),
            }
        )
        d = df.diff().iloc[1:]
        return np.array(
            [
                d["GDP"].mean(),
                d["GDP"].std(),
                d["Unemp"].mean(),
                d["Unemp"].std(),
                d["CPI"].mean(),
                d["CPI"].std(),
            ],
            dtype=float,
        )

    def ext(simulation: Simulation) -> np.ndarray:
        c = simulation.countries[country_key]
        so = c.shallow_output()
        df = pd.DataFrame(
            {
                "GDP": np.log(np.maximum(so["GDP"].values, 1e-10)),
                "Unemp": np.log(np.maximum(so["Unemployment Rate"].values, 1e-10)),
                "CPI": np.log(np.maximum(so["CPI"].values, 1e-10)),
                "Wages": np.log(np.maximum(so["Wages"].values, 1e-10)),
                "EmpRate": so["Employment Rate"].values,
            }
        )
        d = df.diff().iloc[1:]
        return np.array(
            [
                d["GDP"].mean(),
                d["GDP"].std(),
                d["Unemp"].mean(),
                d["Unemp"].std(),
                d["CPI"].mean(),
                d["CPI"].std(),
                d["Wages"].mean(),
                d["Wages"].std(),
                d["EmpRate"].mean(),
                d["EmpRate"].std(),
            ],
            dtype=float,
        )

    return ext if extended else standard


def build_base_simulation_configuration(
    datawrapper: DataWrapper,
    *,
    t_max: int = 15,
    seed: int = 0,
) -> SimulationConfiguration:
    countries = list(datawrapper.synthetic_countries.keys())
    cc = CountryConfiguration.n_industry_default(datawrapper.n_industries)
    return SimulationConfiguration(
        country_configurations={c: copy.deepcopy(cc) for c in countries},
        t_max=t_max,
        seed=seed,
    )


def make_abm_simulate_fn(
    datawrapper: DataWrapper,
    base_configuration: SimulationConfiguration,
    target_country: str,
    param_names: Sequence[str],
    *,
    observer: Callable[[Simulation], np.ndarray] | None = None,
    extended_observer: bool = False,
) -> Callable[[np.ndarray, int], np.ndarray]:
    """
    ``(theta_star, seed) -> y_obs`` using one reused :class:`Simulation` instance (``reset`` + ``run``).
    """
    if target_country not in datawrapper.synthetic_countries:
        raise KeyError(f"unknown country {target_country!r}; pick one of {list(datawrapper.synthetic_countries)!r}")
    from examples.experiments.firms_productivity_investment_aux import (
        apply_firms_productivity_investment_method_patch,
    )

    apply_firms_productivity_investment_method_patch()
    updater = make_labour_theta_updater(target_country, param_names)
    obs = observer or default_labour_observer(target_country, extended=extended_observer)
    template = copy.deepcopy(base_configuration)
    model = Simulation.from_datawrapper(datawrapper, template)

    p = len(tuple(param_names))
    low_np = np.asarray(_LABOUR_PRIOR_LOW[:p], dtype=float)
    high_np = np.asarray(_LABOUR_PRIOR_HIGH[:p], dtype=float)
    names_t = tuple(param_names)

    def simulate_fn(theta_star: np.ndarray, seed: int) -> np.ndarray:
        th = apply_labour_exploration_joint_constraints(
            np.asarray(theta_star, dtype=float).ravel(),
            low_np,
            high_np,
            names_t,
        )
        base_seed = int(seed)
        last_assert: AssertionError | None = None
        n_try = max(1, int(LABOUR_SIM_POLEDNA_CLEARING_MAX_SEED_RETRIES))
        for attempt in range(n_try):
            cfg = copy.deepcopy(base_configuration)
            cfg.seed = base_seed + attempt
            cfg = updater(cfg, th)
            model.reset(configuration=cfg)
            try:
                model.run()
            except AssertionError as err:
                last_assert = err
                continue
            y = np.asarray(obs(model), dtype=float).ravel()
            if not np.all(np.isfinite(y)):
                raise RuntimeError(
                    "Observer returned non-finite summaries (simulation may be unstable for this θ and seed)."
                )
            return y
        msg = (
            f"Simulation hit Poledna clearing assert after {n_try} seed offsets "
            f"(no_zero_employees). θ after joint projection = {th!r}."
        )
        if last_assert is not None:
            raise RuntimeError(msg) from last_assert
        raise RuntimeError(msg)

    return simulate_fn


def train_snpe_for_labour_recovery(
    datawrapper: DataWrapper,
    base_configuration: SimulationConfiguration,
    target_country: str,
    param_names: Sequence[str],
    *,
    n_sims: int,
    n_cores: int,
    prior: BoxUniform | None = None,
    extended_observer: bool = False,
):
    """
    Parallel ABM runs → SNPE posterior :math:`p(\\theta \\mid x)` with the same observer/updater
    as :func:`make_abm_simulate_fn`.
    """
    p = len(tuple(param_names))
    prior = prior or default_labour_prior_box(p)
    base_updater = make_labour_theta_updater(target_country, param_names)
    low_np = np.asarray(_LABOUR_PRIOR_LOW[:p], dtype=float)
    high_np = np.asarray(_LABOUR_PRIOR_HIGH[:p], dtype=float)
    names_t = tuple(param_names)

    def constrained_updater(
        base_cfg: SimulationConfiguration,
        theta: np.ndarray,
    ) -> SimulationConfiguration:
        th = apply_labour_exploration_joint_constraints(
            np.asarray(theta, dtype=float).ravel(),
            low_np,
            high_np,
            names_t,
        )
        return base_updater(base_cfg, th)

    observer = default_labour_observer(target_country, extended=extended_observer)
    sampler = Sampler(
        simulation_configuration=copy.deepcopy(base_configuration),
        datawrapper=datawrapper,
        n_cores=max(1, int(n_cores)),
        configuration_updater=constrained_updater,
        observer=observer,
    )

    def prior_sampler(n: int) -> np.ndarray:
        return prior.sample((n,)).numpy().astype(np.float64)

    n_per = max(1, int(n_sims) // max(1, int(n_cores)))
    runs = sampler.parallel_run(n_per, prior_sampler)
    x_t = torch.cat([torch.tensor(np.stack(res["simulations"]), dtype=torch.float32) for res in runs])
    theta_t = torch.cat([torch.tensor(res["thetas"], dtype=torch.float32) for res in runs])
    valid = torch.isfinite(x_t).all(dim=1)
    x_t = x_t[valid]
    theta_t = theta_t[valid]
    if x_t.shape[0] < 32:
        raise RuntimeError(
            f"Too few valid training simulations after filtering: {x_t.shape[0]} (need ≥ 32). "
            "Increase --train-snpe-sims or check ABM stability."
        )
    posterior = training_pipeline(x_t, theta_t)
    return posterior, x_t, theta_t


def make_posterior_infer_fn(posterior, *, n_posterior_samples: int) -> Callable[[np.ndarray, np.random.Generator], np.ndarray]:
    """Wrap an sbi posterior's ``sample`` for :func:`run_parameter_recovery_experiment`."""

    def infer_fn(y_obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        del rng
        x = torch.as_tensor(y_obs, dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        samples = posterior.sample((int(n_posterior_samples),), x=x)
        return samples.detach().cpu().numpy().astype(float)

    return infer_fn


def load_posterior_pickle(path: Path | str):
    """Load an object or ``{"posterior": ...}`` dict written by a training script."""
    path = Path(path)
    with path.open("rb") as f:
        blob = pickle.load(f)
    if isinstance(blob, dict) and "posterior" in blob:
        return blob["posterior"]
    return blob


def save_posterior_pickle(path: Path | str, posterior, *, extra: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {"posterior": posterior}
    if extra:
        blob.update(extra)
    with path.open("wb") as f:
        pickle.dump(blob, f)
