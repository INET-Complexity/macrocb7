from abc import ABC, abstractmethod

import numpy as np


class DesiredLabourSetter(ABC):
    """Abstract base class for determining firms' desired labor inputs.

    This class defines strategies for calculating optimal labor demand based on:
    - Production targets
    - Input constraints (intermediate and capital)
    - Complementarity between labor and other inputs

    The labor demand calculation considers the interaction between different
    factors of production, with configurable weights for:
    - Intermediate input constraints (materials, supplies)
    - Capital input constraints (machinery, equipment)

    Attributes:
        consider_intermediate_inputs (float): Weight given to intermediate input constraints
            Clipped to range [0,1], where higher values mean stronger complementarity
        consider_capital_inputs (float): Weight given to capital input constraints
            Clipped to range [0,1], where higher values mean stronger complementarity
    """

    def __init__(
        self,
        consider_intermediate_inputs: float,
        consider_capital_inputs: float,
    ) -> None:
        """Initialize the desired labor setter with input consideration weights.

        Args:
            consider_intermediate_inputs (float): Weight for intermediate input constraints
                Will be clipped to range [0,1]
            consider_capital_inputs (float): Weight for capital input constraints
                Will be clipped to range [0,1]
        """
        self.consider_intermediate_inputs = max(0.0, min(1.0, consider_intermediate_inputs))
        self.consider_capital_inputs = max(0.0, min(1.0, consider_capital_inputs))

    @abstractmethod
    def compute_desired_labour(
        self,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
    ) -> np.ndarray:
        """Calculate desired labor inputs for each firm.

        Args:
            current_target_production (np.ndarray): Target production levels
            current_limiting_intermediate_inputs (np.ndarray): Production constraints
                from intermediate input availability
            current_limiting_capital_inputs (np.ndarray): Production constraints
                from capital input availability

        Returns:
            np.ndarray: Desired labor inputs for each firm
        """
        pass


def capital_labour_saving_factor(
    current_capital_stock: np.ndarray,
    initial_capital_stock: np.ndarray,
    prices: np.ndarray,
    elasticity: float,
) -> np.ndarray:
    """Scale labour productivity up as the real capital stock rises above its initial level.

    The factor is ``(K / K0) ** elasticity``, and it is never below 1. A capital
    stock at or below its initial value leaves labour need unchanged, because a
    smaller stock already limits output through the capital constraint. Both
    stocks are valued at the same initial prices, so the ratio is a volume index.

    Args:
        current_capital_stock (np.ndarray): Capital stock by firm and good
        initial_capital_stock (np.ndarray): Initial capital stock by firm and good
        prices (np.ndarray): Initial price of each capital good
        elasticity (float): How strongly a larger capital stock reduces labour need.
            At 1, a doubled capital stock halves labour need. At 0, labour need
            does not change.

    Returns:
        np.ndarray: Labour-saving factor for each firm, at least 1
    """
    n_firms = current_capital_stock.shape[0]
    if elasticity == 0.0:
        return np.ones(n_firms)
    current_value = np.nansum(np.asarray(current_capital_stock, dtype=float) * prices, axis=1)
    initial_value = np.nansum(np.asarray(initial_capital_stock, dtype=float) * prices, axis=1)
    ratio = np.divide(
        current_value,
        initial_value,
        out=np.ones(n_firms, dtype=float),
        where=np.isfinite(initial_value) & (initial_value > 0.0),
    )
    ratio = np.where(np.isfinite(ratio), ratio, 1.0)
    return np.maximum(ratio, 1.0) ** elasticity


class DefaultDesiredLabourSetter(DesiredLabourSetter):
    """Default implementation of desired labor calculation.

    This class implements a labor demand strategy that:
    1. Starts with target production levels
    2. Adjusts for intermediate input constraints
    3. Further adjusts for capital input constraints

    The adjustments reflect the complementarity between labor and other
    inputs in the production process, ensuring labor demand is consistent
    with available complementary factors of production.
    """

    def compute_desired_labour(
        self,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
    ) -> np.ndarray:
        """Calculate desired labor using the default adjustment strategy.

        Adjusts target production downward based on input constraints:
        1. First considers intermediate input limitations with configured weight
        2. Then considers capital input limitations with configured weight
        The final value represents feasible labor demand given input constraints.

        Args:
            current_target_production (np.ndarray): Initial production targets
            current_limiting_intermediate_inputs (np.ndarray): Intermediate input constraints
            current_limiting_capital_inputs (np.ndarray): Capital input constraints

        Returns:
            np.ndarray: Adjusted labor demand accounting for input complementarities
        """
        current_target_production = np.minimum(
            current_target_production,
            current_target_production
            + self.consider_intermediate_inputs * (current_limiting_intermediate_inputs - current_target_production),
        )
        current_target_production = np.minimum(
            current_target_production,
            current_target_production
            + self.consider_capital_inputs * (current_limiting_capital_inputs - current_target_production),
        )
        return current_target_production


class CapitalSubstitutingDesiredLabourSetter(DesiredLabourSetter):
    """Labour demand that falls as the real capital stock rises above its initial level.

    The production target is not reduced for a short workforce or a short intermediate
    stock. Installed capital above the initial stock produces the same output with
    fewer workers. The factor is ``(K / K0) ** elasticity`` and is never below 1.
    The same factor raises output per worker, so the smaller workforce can still
    produce the plan.
    """

    def compute_desired_labour(
        self,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_capital_stock: np.ndarray | None = None,
        initial_capital_stock: np.ndarray | None = None,
        prices: np.ndarray | None = None,
        elasticity: float = 0.0,
    ) -> np.ndarray:
        """Return the labour required by the production target after capital substitution.

        Args:
            current_target_production (np.ndarray): Production target used for hiring
            current_limiting_intermediate_inputs (np.ndarray): Intermediate capacity.
                Retained for the setter interface and not applied.
            current_limiting_capital_inputs (np.ndarray): Capital capacity.
                Retained for the setter interface and not applied.
            current_capital_stock (np.ndarray): Capital stock by firm and good
            initial_capital_stock (np.ndarray): Initial capital stock by firm and good
            prices (np.ndarray): Initial price of each capital good
            elasticity (float): How strongly a larger capital stock reduces labour need.
                At 1, a doubled capital stock halves labour need. At 0, labour need
                does not change.

        Returns:
            np.ndarray: Desired labour input, in units of output, for each firm
        """
        del current_limiting_intermediate_inputs, current_limiting_capital_inputs
        target = np.asarray(current_target_production, dtype=float)
        if current_capital_stock is None or initial_capital_stock is None or prices is None:
            return target
        return target / capital_labour_saving_factor(
            current_capital_stock,
            initial_capital_stock,
            prices,
            elasticity,
        )

    def adjust_industry_labour_productivity(
        self,
        industry_labour_productivity: np.ndarray,
        current_capital_stock: np.ndarray,
        initial_capital_stock: np.ndarray,
        prices: np.ndarray,
        elasticity: float,
    ) -> np.ndarray:
        """Raise output per worker by the same factor that reduced the hiring target.

        Args:
            industry_labour_productivity (np.ndarray): Output per worker before capital substitution
            current_capital_stock (np.ndarray): Capital stock by firm and good
            initial_capital_stock (np.ndarray): Initial capital stock by firm and good
            prices (np.ndarray): Initial price of each capital good
            elasticity (float): Substitution elasticity used for the hiring target

        Returns:
            np.ndarray: Output per worker after capital substitution
        """
        return industry_labour_productivity * capital_labour_saving_factor(
            current_capital_stock,
            initial_capital_stock,
            prices,
            elasticity,
        )
