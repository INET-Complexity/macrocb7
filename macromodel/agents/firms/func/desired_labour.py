from abc import ABC, abstractmethod

import numpy as np


def capital_deepening_scale(
    current_capital: np.ndarray | None,
    initial_capital: np.ndarray | None,
    elasticity: float,
) -> np.ndarray | None:
    """Productivity scale from installed capital above its initial level.

    The scale is ``(K / K0) ** elasticity`` when the installed stock exceeds
    its initial level, and 1 otherwise. Replacing worn-out capital, which
    leaves the stock at its initial level, does not change the scale. A stock
    at or below that level, a missing stock, or a non-positive initial stock
    also leaves the scale at 1.

    Args:
        current_capital (np.ndarray | None): Installed capital by firm
        initial_capital (np.ndarray | None): Initial installed capital by firm
        elasticity (float): Elasticity of labour productivity to extra capital,
            in [0, 1]

    Returns:
        np.ndarray | None: Scale by firm, or None when a stock is missing
    """
    if current_capital is None or initial_capital is None:
        return None
    current = np.asarray(current_capital, dtype=float)
    initial = np.asarray(initial_capital, dtype=float)
    ratio = np.divide(
        current,
        initial,
        out=np.ones(current.shape, dtype=float),
        where=initial > 0.0,
    )
    scale = np.ones(current.shape, dtype=float)
    deepened = ratio > 1.0
    scale[deepened] = np.power(ratio[deepened], elasticity)
    return scale


def constrain_target(target: np.ndarray, limiting: np.ndarray, weight: float) -> np.ndarray:
    """Pull a target toward a limiting input.

    A zero weight leaves the target unchanged, so an infinite or missing limit
    is never multiplied by zero. A non-finite limit does not constrain the target.
    """
    if weight == 0.0:
        return target
    limiting = np.asarray(limiting, dtype=float)
    gap = np.zeros(target.shape, dtype=float)
    finite = np.isfinite(limiting) & np.isfinite(target)
    gap[finite] = limiting[finite] - target[finite]
    return np.minimum(target, target + weight * gap)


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
        elasticity (float): Elasticity of labour productivity to capital installed
            above its initial level. Unused by the default setter.
    """

    def __init__(
        self,
        consider_intermediate_inputs: float,
        consider_capital_inputs: float,
        elasticity: float = 0.3,
    ) -> None:
        """Initialize the desired labor setter with input consideration weights.

        Args:
            consider_intermediate_inputs (float): Weight for intermediate input constraints
                Will be clipped to range [0,1]
            consider_capital_inputs (float): Weight for capital input constraints
                Will be clipped to range [0,1]
            elasticity (float, optional): Capital-deepening elasticity, clipped to
                [0, 1]. Defaults to 0.3. Unused by the default setter.
        """
        self.consider_intermediate_inputs = max(0.0, min(1.0, consider_intermediate_inputs))
        self.consider_capital_inputs = max(0.0, min(1.0, consider_capital_inputs))
        self.elasticity = max(0.0, min(1.0, elasticity))

    @abstractmethod
    def compute_desired_labour(
        self,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_capital_stock: np.ndarray | None = None,
        initial_capital_stock: np.ndarray | None = None,
    ) -> np.ndarray:
        """Calculate desired labor inputs for each firm.

        Args:
            current_target_production (np.ndarray): Target production levels
            current_limiting_intermediate_inputs (np.ndarray): Production constraints
                from intermediate input availability
            current_limiting_capital_inputs (np.ndarray): Production constraints
                from capital input availability
            current_capital_stock (np.ndarray | None): Installed capital by firm,
                valued at initial prices
            initial_capital_stock (np.ndarray | None): Initial installed capital
                by firm, valued at the same prices

        Returns:
            np.ndarray: Desired labor inputs for each firm
        """
        pass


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
        current_capital_stock: np.ndarray | None = None,
        initial_capital_stock: np.ndarray | None = None,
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
        target = constrain_target(
            current_target_production,
            current_limiting_intermediate_inputs,
            self.consider_intermediate_inputs,
        )
        return constrain_target(target, current_limiting_capital_inputs, self.consider_capital_inputs)


class CapitalDeepeningDesiredLabourSetter(DefaultDesiredLabourSetter):
    """Desired labour that falls as installed capital rises above its initial level.

    Labour productivity scales with extra installed capital:

        productivity scale = (K / K0) ** elasticity

    when ``K > K0``, and 1 otherwise. Desired labour for a given output target
    is the default requirement divided by that scale. An elasticity of 1 means
    that doubling the capital stock halves labour requirements. An elasticity of
    0 leaves labour demand unchanged. The default elasticity is 0.3.

    Capital replacement, which restores the stock to its initial level, does
    not change labour demand. A stock below its initial level does not raise
    labour demand through this channel.
    """

    def compute_desired_labour(
        self,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_capital_stock: np.ndarray | None = None,
        initial_capital_stock: np.ndarray | None = None,
    ) -> np.ndarray:
        """Scale default labour demand by the capital-deepening productivity factor.

        Args:
            current_target_production (np.ndarray): Target production levels
            current_limiting_intermediate_inputs (np.ndarray): Intermediate input constraints
            current_limiting_capital_inputs (np.ndarray): Capital input constraints
            current_capital_stock (np.ndarray | None): Installed capital by firm
            initial_capital_stock (np.ndarray | None): Initial installed capital by firm

        Returns:
            np.ndarray: Desired labour inputs for each firm
        """
        desired = super().compute_desired_labour(
            current_target_production=current_target_production,
            current_limiting_intermediate_inputs=current_limiting_intermediate_inputs,
            current_limiting_capital_inputs=current_limiting_capital_inputs,
        )
        scale = capital_deepening_scale(current_capital_stock, initial_capital_stock, self.elasticity)
        if scale is None:
            return desired
        return desired / scale
