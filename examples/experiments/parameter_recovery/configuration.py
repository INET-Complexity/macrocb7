"""
Map flat calibration vectors to :class:`macromodel.configurations.country_configuration.CountryConfiguration`.

Aligned with labour-market knobs discussed in the thesis text:
hiring/firing speeds, quit temperature, random firing, wage tightness markup,
labour-input scaling (work-effort proxy), reservation-wage timespan.
"""

from __future__ import annotations

import copy
from typing import Sequence

import numpy as np

from macromodel.configurations.country_configuration import CountryConfiguration

from .constants import (
    DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES,
    LABOUR_EXPLORATION_HIRING_PER_FIRING_RATIO,
    LABOUR_POLEDNA_MAX_QUIT_TEMPERATURE_CAP,
    LABOUR_POLEDNA_MAX_RANDOM_FIRING_CAP,
)


def read_theta_vector(
    country: CountryConfiguration,
    param_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Extract current values for named parameters from a country configuration."""
    names = tuple(param_names) if param_names is not None else DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES
    out = np.zeros(len(names), dtype=float)
    for i, name in enumerate(names):
        out[i] = _read_one(country, name)
    return out


def apply_labour_exploration_joint_constraints(
    theta: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    param_names: Sequence[str],
    *,
    min_hiring_per_firing: float | None = None,
    for_global_variance_sa: bool = False,
) -> np.ndarray:
    """
    Stabilise labour θ for Poledna clearing:

    - **γ_H / γ_F**: enforce γ_H ≥ ratio·γ_F inside the box.
    - **Random firing / quit temperature**: apply hard caps (``LABOUR_POLEDNA_MAX_*``) so joint
      stochastic separations do not routinely drive firms to zero employment.
    - **for_global_variance_sa**: for Saltelli / dense MC grids, pin ``random_firing_probability``
      to its **lower bound** (usually 0) and ``individuals_quitting_temperature`` to **1.0**
      (macromodel default) so Poledna does not assert on ``no_zero_employees`` from stochastic
      separations. Sobol indices for those coordinates then refer to the **submodel** with
      baseline separation noise only; use OAT or a smaller local design to stress those knobs.
    """
    names = tuple(param_names)
    t = np.asarray(theta, dtype=float).ravel().copy()
    lo = np.asarray(low, dtype=float).ravel()
    hi = np.asarray(high, dtype=float).ravel()
    if t.shape[0] != len(names) or lo.shape[0] != len(names) or hi.shape[0] != len(names):
        raise ValueError("theta, low, high must match len(param_names)")
    ratio = float(
        LABOUR_EXPLORATION_HIRING_PER_FIRING_RATIO
        if min_hiring_per_firing is None
        else min_hiring_per_firing
    )
    if "hiring_speed" in names and "firing_speed" in names:
        ih = names.index("hiring_speed")
        iff = names.index("firing_speed")
        f = float(np.clip(t[iff], lo[iff], hi[iff]))
        h = float(np.clip(t[ih], lo[ih], hi[ih]))
        min_h = ratio * f
        if h < min_h:
            h = float(np.clip(min_h, lo[ih], hi[ih]))
        if h + 1e-15 < ratio * f:
            f = float(np.clip(h / ratio, lo[iff], hi[iff]))
            h = float(np.clip(max(h, ratio * f), lo[ih], hi[ih]))
        t[ih], t[iff] = h, f

    if "random_firing_probability" in names:
        ir = names.index("random_firing_probability")
        cap_rf = float(min(hi[ir], LABOUR_POLEDNA_MAX_RANDOM_FIRING_CAP))
        t[ir] = float(np.clip(t[ir], lo[ir], cap_rf))
    if "individuals_quitting_temperature" in names:
        iq = names.index("individuals_quitting_temperature")
        cap_q = float(min(hi[iq], LABOUR_POLEDNA_MAX_QUIT_TEMPERATURE_CAP))
        t[iq] = float(np.clip(t[iq], lo[iq], cap_q))

    if for_global_variance_sa:
        if "random_firing_probability" in names:
            ir = names.index("random_firing_probability")
            t[ir] = float(lo[ir])
        if "individuals_quitting_temperature" in names:
            iq = names.index("individuals_quitting_temperature")
            t[iq] = float(np.clip(1.0, lo[iq], hi[iq]))
        for nm, w in (
            ("labour_inputs_increase_employed", 0.03),
            ("labour_inputs_decrease_unemployed", 0.03),
        ):
            if nm in names:
                ix = names.index(nm)
                t[ix] = float(np.clip(t[ix], -w, w))

    return t


def apply_theta_vector(
    country: CountryConfiguration,
    theta: np.ndarray,
    param_names: Sequence[str] | None = None,
) -> CountryConfiguration:
    """Deep copy ``country`` and overwrite listed parameters from ``theta`` (same order as ``param_names``)."""
    names = tuple(param_names) if param_names is not None else DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES
    t = np.asarray(theta, dtype=float).ravel()
    if t.shape[0] != len(names):
        raise ValueError(f"theta length {t.shape[0]} != len(param_names) {len(names)}")
    cfg = copy.deepcopy(country)
    for val, name in zip(t, names):
        _write_one(cfg, name, float(val))
    return cfg


def _read_one(cc: CountryConfiguration, name: str) -> float:
    if name == "hiring_speed":
        return float(cc.labour_market.functions.clearing.parameters["hiring_speed"])
    if name == "firing_speed":
        return float(cc.labour_market.functions.clearing.parameters["firing_speed"])
    if name == "random_firing_probability":
        return float(cc.labour_market.functions.clearing.parameters["random_firing_probability"])
    if name == "individuals_quitting_temperature":
        return float(cc.labour_market.functions.clearing.parameters["individuals_quitting_temperature"])
    if name == "labour_market_tightness_markup_scale":
        return float(cc.firms.functions.wage_setter.parameters["labour_market_tightness_markup_scale"])
    if name == "labour_inputs_increase_employed":
        return float(cc.individuals.functions.labour_inputs.parameters["increase_employed"])
    if name == "labour_inputs_decrease_unemployed":
        return float(cc.individuals.functions.labour_inputs.parameters["decrease_unemployed"])
    if name == "unemployed_reservation_wage_timespan":
        return float(cc.individuals.functions.reservation_wages.parameters["unemployed_reservation_wage_timespan"])
    raise KeyError(f"unknown labour calibration parameter {name!r}")


def _write_one(cc: CountryConfiguration, name: str, val: float) -> None:
    if name == "hiring_speed":
        cc.labour_market.functions.clearing.parameters["hiring_speed"] = val
    elif name == "firing_speed":
        cc.labour_market.functions.clearing.parameters["firing_speed"] = val
    elif name == "random_firing_probability":
        cc.labour_market.functions.clearing.parameters["random_firing_probability"] = val
    elif name == "individuals_quitting_temperature":
        cc.labour_market.functions.clearing.parameters["individuals_quitting_temperature"] = val
    elif name == "labour_market_tightness_markup_scale":
        cc.firms.functions.wage_setter.parameters["labour_market_tightness_markup_scale"] = val
    elif name == "labour_inputs_increase_employed":
        cc.individuals.functions.labour_inputs.parameters["increase_employed"] = val
    elif name == "labour_inputs_decrease_unemployed":
        cc.individuals.functions.labour_inputs.parameters["decrease_unemployed"] = val
    elif name == "unemployed_reservation_wage_timespan":
        # macromodel slices arrays with this value, so it must be an int
        cc.individuals.functions.reservation_wages.parameters["unemployed_reservation_wage_timespan"] = int(
            max(0, round(val))
        )
    else:
        raise KeyError(f"unknown labour calibration parameter {name!r}")
