"""Labour-market calibration vector layout (no macromodel import)."""

from __future__ import annotations

# Default column order for ``theta`` (extend or override via ``param_names``).
DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES: tuple[str, ...] = (
    "hiring_speed",
    "firing_speed",
    "random_firing_probability",
    "individuals_quitting_temperature",
    "labour_market_tightness_markup_scale",
    "labour_inputs_increase_employed",
    "labour_inputs_decrease_unemployed",
    "unemployed_reservation_wage_timespan",
)

# Uniform box for **exploration** (Sobol / PRCC / wide OAT) and SNPE prior defaults.
#
# Rationale (codebase-anchored, conservative for Poledna clearing):
#
# - **hiring_speed / firing_speed**: ``labour_market_configuration`` defaults are 1.0 / 1.0.
#   ``parameter_recovery.scenarios`` stress case ``high_friction`` uses 0.35 / 1.65 — still
#   feasible. The previous wide box [0.15, 2.3] for both allowed γ_H≪γ_F corners that frequently
#   violate the Poledna invariant “every firm keeps ≥1 worker” (``clearing.py`` asserts
#   ``no_zero_employees``). The box is tightened again and
#   ``labour_market_sensitivity_analysis.apply_labour_exploration_joint_constraints`` enforces
#   γ_H ≳ ratio·γ_F on every sampled vector so joint corners stay feasible.
# - **random_firing_probability**: keep small; compound risk with firing_speed.
# - **individuals_quitting_temperature**: default 1.0; scenario ``quitty`` uses 1.4; narrow band.
# - **labour_market_tightness_markup_scale**: scenario ``wage_markup`` uses 0.35; symmetric
#   moderate range around calibrated values.
# - **labour_inputs_***: scenario ``labour_inputs_shift`` uses ±0.01–0.02; ±0.06 stays local.
# - **unemployed_reservation_wage_timespan**: cap below 4.0 to limit reservation-wage dynamics
#   volatility in short ``t_max`` runs.
#
# Same order as :data:`DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES`.
LABOUR_EXPLORATION_BOUNDS_LOW: tuple[float, ...] = (
    0.58,
    0.58,
    0.0,
    0.85,
    -0.35,
    -0.06,
    -0.06,
    0.0,
)
LABOUR_EXPLORATION_BOUNDS_HIGH: tuple[float, ...] = (
    1.48,
    1.48,
    0.012,
    1.28,
    0.52,
    0.06,
    0.06,
    2.5,
)

# Minimum γ_H / γ_F for joint projection (see ``apply_labour_exploration_joint_constraints``).
# Raised after residual Poledna ``no_zero_employees`` failures at 0.35 with stochastic clearing.
LABOUR_EXPLORATION_HIRING_PER_FIRING_RATIO: float = 0.45

# Hard caps applied after box clipping (stochastic separations still empty firms otherwise).
LABOUR_POLEDNA_MAX_RANDOM_FIRING_CAP: float = 0.012
LABOUR_POLEDNA_MAX_QUIT_TEMPERATURE_CAP: float = 1.28

# Retries with different ``SimulationConfiguration.seed`` when clearing asserts (same θ).
LABOUR_SIM_POLEDNA_CLEARING_MAX_SEED_RETRIES: int = 40
