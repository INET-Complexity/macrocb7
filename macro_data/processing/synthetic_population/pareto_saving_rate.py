"""Pareto household saving rates on [0, 1], with the mode at zero.

The same functions are used to initialise rates and to update them. Households
are ranked by log relative income and log relative wealth, with income weighted
twice wealth. The saving rate is the Pareto quantile of that rank.
"""

import numpy as np
import pandas as pd


def income_wealth_rank(income: np.ndarray, wealth: np.ndarray) -> np.ndarray:
    """Rank households by income and wealth, with the poorest at zero."""
    income = np.nan_to_num(np.asarray(income, dtype=float), nan=0.0)
    wealth = np.nan_to_num(np.asarray(wealth, dtype=float), nan=0.0)
    income_ratio = income / (income.mean() + 1e-6)
    wealth_ratio = wealth / (wealth.mean() + 1e-6)
    score = np.log(np.maximum(income_ratio, 0.0) + 1.0) + 0.5 * np.log(np.maximum(wealth_ratio, 0.0) + 1.0)
    rank = pd.Series(score).rank(method="min").to_numpy()
    span = float(rank.max() - rank.min())
    if span <= 0.0:
        return np.zeros(len(rank), dtype=float)
    return (rank - rank.min()) / span


def pareto_saving_rates(rank: np.ndarray, alpha: float) -> np.ndarray:
    """Pareto saving rates on [0, 1] with mode at zero.

    ``alpha >= 1`` keeps the density decreasing, so the mode stays at zero.
    The poorest rank is exactly zero and the richest rank is exactly one.
    """
    alpha = max(float(alpha), 1.0)
    return np.clip(1.0 - np.power(1.0 - rank, 1.0 / alpha), 0.0, 1.0)
