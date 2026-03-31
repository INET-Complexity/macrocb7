"""
Parameter-recovery (synthetic-data) experiments for ABM calibration.

Tests whether :math:`\\theta^* \\to \\tilde{Y} \\to \\hat{\\theta}` is approximately
identity for a fixed inference pipeline (SBI / ABC / MSM — user-provided).

Heavy imports (``macromodel`` / ``CountryConfiguration``) are loaded only when you
access symbols that need them (PEP 562 lazy attributes).
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES",
    "AggregatedRecoveryMetrics",
    "ParameterRecoveryExperimentResult",
    "ParameterRecoveryScenario",
    "SingleDatasetResult",
    "apply_theta_vector",
    "read_theta_vector",
    "bias_rmse_coverage_width",
    "credible_intervals",
    "pooled_posterior_correlation",
    "posterior_mean",
    "default_labour_market_scenarios",
    "run_parameter_recovery_experiment",
    "recovery_ranks_for_sbc_plot",
]

_LAZY = {
    "DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES": ("constants", "DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES"),
    "apply_theta_vector": ("configuration", "apply_theta_vector"),
    "read_theta_vector": ("configuration", "read_theta_vector"),
    "AggregatedRecoveryMetrics": ("types", "AggregatedRecoveryMetrics"),
    "ParameterRecoveryExperimentResult": ("types", "ParameterRecoveryExperimentResult"),
    "ParameterRecoveryScenario": ("types", "ParameterRecoveryScenario"),
    "SingleDatasetResult": ("types", "SingleDatasetResult"),
    "bias_rmse_coverage_width": ("metrics", "bias_rmse_coverage_width"),
    "credible_intervals": ("metrics", "credible_intervals"),
    "pooled_posterior_correlation": ("metrics", "pooled_posterior_correlation"),
    "posterior_mean": ("metrics", "posterior_mean"),
    "default_labour_market_scenarios": ("scenarios", "default_labour_market_scenarios"),
    "run_parameter_recovery_experiment": ("experiment", "run_parameter_recovery_experiment"),
    "recovery_ranks_for_sbc_plot": ("experiment", "recovery_ranks_for_sbc_plot"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        mod_name, attr = _LAZY[name]
        mod = importlib.import_module(f"{__name__}.{mod_name}")
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
