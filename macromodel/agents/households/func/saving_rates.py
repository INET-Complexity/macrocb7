"""Household saving rate determination implementation.

This module implements household saving behavior through:
- Saving rate calculation
- Income-based adjustments
- Model-based predictions
- Average rate application

The implementation handles:
- Household-specific rates
- Income-based variations
- Model-driven predictions
- Rate normalization
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from macro_data.processing.synthetic_population.pareto_saving_rate import (
    income_wealth_rank,
    pareto_saving_rates,
)


class SavingRatesSetter(ABC):
    """Abstract base class for household saving rate behavior.

    Defines interface for determining saving rates based on:
    - Household characteristics
    - Income levels
    - Model predictions
    - Average rates

    Attributes:
        independents (list[str]): Independent variables for rate calculation
    """

    def __init__(self, independents: list[str]):
        self.independents = independents

    @abstractmethod
    def get_saving_rates(
        self,
        n_households: int,
        average_saving_rate: float,
        current_independents: np.ndarray,
        initial_independents: np.ndarray,
        model: Optional[Any],
        previous_saving_rates: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate household saving rates.

        Args:
            n_households (int): Number of households
            average_saving_rate (float): Average saving rate
            current_independents (np.ndarray): Current independent variables
            initial_independents (np.ndarray): Initial independent variables
            model (Optional[Any]): Prediction model
            previous_saving_rates (Optional[np.ndarray]): Saving rate recorded for
                the previous period, one value per household. Unused by setters
                that recompute the rate.

        Returns:
            np.ndarray: Saving rates by household
        """
        pass


class AverageSavingRatesSetter(SavingRatesSetter):
    """Simple saving rate implementation using average rates.

    Applies the same average saving rate to all households.
    Used for scenarios where household-specific rates are not needed.
    """

    def get_saving_rates(
        self,
        n_households: int,
        average_saving_rate: float,
        current_independents: np.ndarray,
        initial_independents: np.ndarray,
        model: Optional[Any],
        previous_saving_rates: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return average saving rate for all households.

        Args:
            n_households (int): Number of households
            average_saving_rate (float): Average saving rate
            current_independents (np.ndarray): Current independent variables
            initial_independents (np.ndarray): Initial independent variables
            model (Optional[Any]): Prediction model
            previous_saving_rates (Optional[np.ndarray]): Unused.

        Returns:
            np.ndarray: Uniform saving rate array
        """
        return np.full(n_households, average_saving_rate)


class ConstantSavingRatesSetter(SavingRatesSetter):
    def get_saving_rates(
        self,
        n_households: int,
        average_saving_rate: float,
        current_independents: np.ndarray,
        initial_independents: np.ndarray,
        model: Optional[Any],
        previous_saving_rates: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        # x = (x - x.min()) / (x.max() - x.min())  # noqa
        initial_independents = initial_independents.astype(float)
        initial_independents /= initial_independents.sum(axis=0)
        return np.clip(model.predict(initial_independents), 0.0, 1.0)


class DefaultSavingRatesSetter(SavingRatesSetter):
    """Default implementation of household saving rate behavior.

    Implements saving rate determination through:
    - Model-based predictions
    - Variable normalization
    Predictions are clipped to [0, 1].
    """

    def get_saving_rates(
        self,
        n_households: int,
        average_saving_rate: float,
        current_independents: np.ndarray,
        initial_independents: np.ndarray,
        model: Optional[Any],
        previous_saving_rates: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate saving rates using default behavior.

        Determines rates through:
        - Variable normalization
        - Model prediction

        Args:
            n_households (int): Number of households
            average_saving_rate (float): Average saving rate
            current_independents (np.ndarray): Current independent variables
            initial_independents (np.ndarray): Initial independent variables
            model (Optional[Any]): Prediction model
            previous_saving_rates (Optional[np.ndarray]): Unused.

        Returns:
            np.ndarray: Saving rates by household
        """
        current_independents /= current_independents.sum(axis=0)
        return np.clip(model.predict(current_independents), 0.0, 1.0)


class LaggedSavingRatesSetter(SavingRatesSetter):
    """Keep each household's saving rate from the previous period.

    The vector is the initial ``Saving Rate`` stored on the household time series
    (for WAS, the survey rate after the IOT rescale). A caller that replaces the
    current tip before consumption changes this period, and that new value is what
    the next period retains. Income and debt are not used.
    """

    def get_saving_rates(
        self,
        n_households: int,
        average_saving_rate: float,
        current_independents: np.ndarray,
        initial_independents: np.ndarray,
        model: Optional[Any],
        previous_saving_rates: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return the previous period's saving rates, clipped to [0, 1].

        Args:
            n_households (int): Number of households
            average_saving_rate (float): Used only when no previous vector is supplied
            current_independents (np.ndarray): Unused
            initial_independents (np.ndarray): Unused
            model (Optional[Any]): Unused
            previous_saving_rates (Optional[np.ndarray]): Saving rate from the previous period

        Returns:
            np.ndarray: Saving rates by household
        """
        if previous_saving_rates is None:
            return np.clip(np.full(n_households, average_saving_rate), 0.0, 1.0)
        return np.clip(np.array(previous_saving_rates, dtype=float, copy=True), 0.0, 1.0)


class ParetoSavingRatesSetter(SavingRatesSetter):
    """Reapply the initial Pareto saving-rate model each period.

    Households are ranked on current income and wealth with the same weights
    used at initialisation. The shape fitted then, ``pareto_alpha``, is held
    fixed, so the mode stays at zero and every rate stays in [0, 1]. A
    household's rate changes when its rank changes.
    """

    def get_saving_rates(
        self,
        n_households: int,
        average_saving_rate: float,
        current_independents: np.ndarray,
        initial_independents: np.ndarray,
        model: Optional[Any],
        previous_saving_rates: Optional[np.ndarray] = None,
        income: Optional[np.ndarray] = None,
        wealth: Optional[np.ndarray] = None,
        pareto_alpha: float = 1.0,
    ) -> np.ndarray:
        """Return Pareto saving rates for the current income and wealth.

        Args:
            n_households (int): Number of households
            average_saving_rate (float): Used when income or wealth is missing
            current_independents (np.ndarray): Unused
            initial_independents (np.ndarray): Unused
            model (Optional[Any]): Unused
            previous_saving_rates (Optional[np.ndarray]): Unused when income and
                wealth are supplied
            income (Optional[np.ndarray]): Current household income
            wealth (Optional[np.ndarray]): Current household wealth
            pareto_alpha (float): Shape fitted at initialisation. Defaults to 1.

        Returns:
            np.ndarray: Saving rates by household
        """
        if income is None or wealth is None:
            if previous_saving_rates is None:
                return np.clip(np.full(n_households, average_saving_rate), 0.0, 1.0)
            return np.clip(np.array(previous_saving_rates, dtype=float, copy=True), 0.0, 1.0)
        rank = income_wealth_rank(income, wealth)
        return pareto_saving_rates(rank, pareto_alpha)
