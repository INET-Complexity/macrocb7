from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class TargetIntermediateInputsSetter(ABC):
    """Abstract base class for determining firms' target intermediate input requirements.

    This class defines strategies for calculating optimal intermediate input demand based on:
    - Production targets and productivity
    - Current stock levels and historical usage
    - Financial constraints and credit availability

    The calculation is done in two steps:
    1. Computing unconstrained targets based on production needs
    2. Adjusting targets based on financial constraints

    Attributes:
        target_intermediate_inputs_fraction (float): Retained for the setter
            interface. The purchase formula does not apply it.
        credit_gap_fraction (float): How much to reduce input targets when
            facing credit constraints (between 0 and 1)
        adjustment_speed (float): Speed at which a short stock pulls the
            planning target toward the output that stock can support
        spare_capacity_fraction (float): Share of intermediate capacity kept
            idle when sizing the required stock
    """

    def __init__(
        self,
        target_intermediate_inputs_fraction: float,
        credit_gap_fraction: float,
        adjustment_speed: float = 0.2,
        spare_capacity_fraction: float = 0.1,
    ) -> None:
        """Initialize the target intermediate inputs setter.

        Args:
            target_intermediate_inputs_fraction (float): Retained for the setter
                interface. The purchase formula does not apply it.
            credit_gap_fraction (float): How much to reduce input targets when
                facing credit constraints (between 0 and 1)
            adjustment_speed (float): When the current intermediate stock cannot
                support the production target, fraction of the gap by which the
                target used for purchases moves from that target toward the
                output the stock can support. Defaults to 0.2.
            spare_capacity_fraction (float): Share of intermediate capacity kept
                idle when sizing purchases. A value of 0.1 means the stock is
                large enough that the planning target uses 90 percent of
                capacity. Defaults to 0.1.
        """
        self.target_intermediate_inputs_fraction = target_intermediate_inputs_fraction
        self.credit_gap_fraction = credit_gap_fraction
        self.adjustment_speed = adjustment_speed
        self.spare_capacity_fraction = spare_capacity_fraction

    @abstractmethod
    def compute_unconstrained_target_intermediate_inputs(
        self,
        current_target_production: np.ndarray,
        intermediate_inputs_productivity_matrix: np.ndarray,
        prev_intermediate_inputs_stock: np.ndarray,
        initial_intermediate_inputs_stock: np.ndarray,
        prev_production: np.ndarray,
        initial_production: np.ndarray,
        previous_good_prices: np.ndarray,
        substitution_bundle_matrix: np.ndarray,
        intermediate_inputs_used_this_period: np.ndarray,
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate unconstrained target intermediate inputs for each firm.

        This represents the ideal amount of intermediate inputs needed,
        before considering financial constraints. The quantity is the stock
        required for the planning target minus the stock remaining after this
        period's use.

        Args:
            current_target_production (np.ndarray): Target production levels
            intermediate_inputs_productivity_matrix (np.ndarray): Matrix showing how
                efficiently each input type contributes to production
            prev_intermediate_inputs_stock (np.ndarray): Current stock of
                intermediate inputs by type
            initial_intermediate_inputs_stock (np.ndarray): Initial stock levels
                of intermediate inputs by type
            prev_production (np.ndarray): Previous period's production levels
            initial_production (np.ndarray): Initial production levels
            previous_good_prices (np.ndarray): Previous period's input prices
            substitution_bundle_matrix (np.ndarray): Matrix defining substitution
                bundles for inputs (not used in Leontief technology)
            intermediate_inputs_used_this_period (np.ndarray): Intermediate goods
                removed from the stock by this period's production
            extra_taxes (Optional[np.ndarray], optional): Additional taxes on inputs
                that may affect input decisions. Defaults to None.

        Returns:
            np.ndarray: Unconstrained target intermediate inputs by firm and type
        """
        pass

    @abstractmethod
    def compute_target_intermediate_inputs(
        self,
        unconstrained_target_intermediate_inputs: np.ndarray,
        target_short_term_credit: np.ndarray,
        received_short_term_credit: np.ndarray,
        previous_good_prices: np.ndarray,
        expected_inflation: float,
    ) -> np.ndarray:
        """Calculate financially constrained target intermediate inputs.

        Adjusts the unconstrained targets based on credit availability
        and financial constraints.

        Args:
            unconstrained_target_intermediate_inputs (np.ndarray): Ideal input
                quantities before financial constraints
            target_short_term_credit (np.ndarray): Desired short-term credit
            received_short_term_credit (np.ndarray): Actually received credit
            previous_good_prices (np.ndarray): Previous period's input prices
            expected_inflation (float): Expected inflation rate

        Returns:
            np.ndarray: Financially constrained target intermediate inputs
        """
        pass


class FinancialTargetIntermediateInputsSetter(TargetIntermediateInputsSetter):
    """Implementation of intermediate input targeting with financial considerations.

    This class implements a strategy that:
    1. Converts the production target into the intermediate stock required to meet it
    2. Orders replacement of inputs used this period plus any extra stock needed
       to close the gap between that required stock and the stock remaining
       after use
    3. Further adjusts based on credit constraints and price expectations

    The approach ensures that input targets are:
    - Sufficient for planned production
    - Efficient in stock management
    - Financially feasible
    """

    def compute_unconstrained_target_intermediate_inputs(
        self,
        current_target_production: np.ndarray,
        intermediate_inputs_productivity_matrix: np.ndarray,
        prev_intermediate_inputs_stock: np.ndarray,
        initial_intermediate_inputs_stock: np.ndarray,
        prev_production: np.ndarray,
        initial_production: np.ndarray,
        previous_good_prices: np.ndarray,
        substitution_bundle_matrix: np.ndarray,
        intermediate_inputs_used_this_period: np.ndarray,
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate unconstrained intermediate purchases as replacement plus restocking.

        The method:
        1. If the current stock cannot support the production target, moves the
           target used for purchases ``adjustment_speed`` of the way from that
           target toward the output the stock can support.
        2. Converts that target into the stock of each good required to support
           it with ``spare_capacity_fraction`` of capacity left idle.
        3. Subtracts this period's use from the current stock.
        4. Orders the gap between required stock and that remaining stock.

        The gap is replacement of inputs removed this period plus extra stock
        when the pre-use stock is below the stock the target requires. A good
        whose remaining stock already covers the target is not ordered. Use
        above the stock on hand cannot be replaced beyond buying the required
        stock.

        Args:
            current_target_production (np.ndarray): Target production levels
            intermediate_inputs_productivity_matrix (np.ndarray): Output per unit
                of each intermediate good
            prev_intermediate_inputs_stock (np.ndarray): Current stock levels
            initial_intermediate_inputs_stock (np.ndarray): Reference stock levels.
                Retained for the setter interface.
            prev_production (np.ndarray): Production in the current period.
                Retained for the setter interface.
            initial_production (np.ndarray): Reference production levels.
                Retained for the setter interface.
            previous_good_prices (np.ndarray): Previous period's input prices
            substitution_bundle_matrix (np.ndarray): Matrix defining substitution
                bundles for inputs (not used in Leontief technology)
            intermediate_inputs_used_this_period (np.ndarray): Intermediate goods
                removed from the stock by this period's production
            extra_taxes (Optional[np.ndarray], optional): Additional taxes on inputs
                that may affect input decisions. Defaults to None.

        Returns:
            np.ndarray: Unconstrained target intermediate inputs by firm and type
        """
        del (
            initial_intermediate_inputs_stock,
            prev_production,
            initial_production,
            previous_good_prices,
            substitution_bundle_matrix,
            extra_taxes,
        )

        productivity = np.asarray(intermediate_inputs_productivity_matrix, dtype=float)
        stock = np.asarray(prev_intermediate_inputs_stock, dtype=float)
        used = np.asarray(intermediate_inputs_used_this_period, dtype=float)
        target = np.asarray(current_target_production, dtype=float)

        output_stock_can_support = np.multiply(
            productivity,
            stock,
            out=np.full(productivity.shape, np.inf, dtype=float),
            where=np.isfinite(productivity),
        ).min(axis=1)
        planning_target = target.copy()
        stock_constrains_target = np.isfinite(output_stock_can_support) & (output_stock_can_support < target)
        planning_target[stock_constrains_target] = target[stock_constrains_target] + (
            self.adjustment_speed * (output_stock_can_support[stock_constrains_target] - target[stock_constrains_target])
        )
        utilised_share = 1.0 - min(max(self.spare_capacity_fraction, 0.0), 0.99)
        intermediate_required = np.divide(
            planning_target[:, None],
            productivity * utilised_share,
            out=np.zeros(productivity.shape, dtype=float),
            where=np.isfinite(productivity) & (productivity != 0.0),
        )
        stock_after_use = np.maximum(0.0, stock - used)
        return np.maximum(0.0, intermediate_required - stock_after_use)

    def compute_target_intermediate_inputs(
        self,
        unconstrained_target_intermediate_inputs: np.ndarray,
        target_short_term_credit: np.ndarray,
        received_short_term_credit: np.ndarray,
        previous_good_prices: np.ndarray,
        expected_inflation: float,
    ) -> np.ndarray:
        """Calculate financially constrained intermediate input targets.

        Adjusts unconstrained targets downward based on:
        1. Credit gap (difference between desired and received credit)
        2. Expected price changes
        3. Previous period prices

        Args:
            unconstrained_target_intermediate_inputs (np.ndarray): Ideal input
                quantities before financial constraints
            target_short_term_credit (np.ndarray): Desired short-term credit
            received_short_term_credit (np.ndarray): Actually received credit
            previous_good_prices (np.ndarray): Previous period's input prices
            expected_inflation (float): Expected inflation rate

        Returns:
            np.ndarray: Financially constrained target intermediate inputs,
                adjusted for credit availability and price expectations
        """
        return np.maximum(
            0.0,
            unconstrained_target_intermediate_inputs
            - self.credit_gap_fraction
            * (target_short_term_credit - received_short_term_credit)[:, None]
            / ((1 + expected_inflation) * previous_good_prices),
        )


class BundleWeightedTargetIntermediateInputsSetter(FinancialTargetIntermediateInputsSetter):
    """Implementation of intermediate input targeting with bundle-based weighting.

    This class extends the financial targeting approach by applying weights to the
    unconstrained targets based on:
    - Input prices
    - Productivity coefficients
    - Substitution bundles

    The weighting mechanism allows for substitution between inputs within the same bundle
    based on relative prices and productivity.
    """

    def __init__(
        self,
        target_intermediate_inputs_fraction: float,
        credit_gap_fraction: float,
        beta: float = 1.0,
        adjustment_speed: float = 0.2,
        spare_capacity_fraction: float = 0.1,
    ) -> None:
        """Initialize the bundle-weighted target intermediate inputs setter.

        Args:
            target_intermediate_inputs_fraction (float): Retained for the setter
                interface. The purchase formula does not apply it.
            credit_gap_fraction (float): How much to reduce input targets when
                facing credit constraints (between 0 and 1)
            beta (float, optional): Parameter controlling the sensitivity of weights
                to price and productivity differences. Defaults to 1.0.
            adjustment_speed (float): When the current intermediate stock cannot
                support the production target, fraction of the gap by which the
                target used for purchases moves toward the output the stock can
                support. Defaults to 0.2.
            spare_capacity_fraction (float): Share of intermediate capacity kept
                idle when sizing purchases. Defaults to 0.1.
        """
        super().__init__(
            target_intermediate_inputs_fraction,
            credit_gap_fraction,
            adjustment_speed=adjustment_speed,
            spare_capacity_fraction=spare_capacity_fraction,
        )
        self.beta = beta

    def compute_unconstrained_target_intermediate_inputs(
        self,
        current_target_production: np.ndarray,
        intermediate_inputs_productivity_matrix: np.ndarray,
        prev_intermediate_inputs_stock: np.ndarray,
        initial_intermediate_inputs_stock: np.ndarray,
        prev_production: np.ndarray,
        initial_production: np.ndarray,
        previous_good_prices: np.ndarray,
        substitution_bundle_matrix: np.ndarray,
        intermediate_inputs_used_this_period: np.ndarray,
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate bundle-weighted unconstrained intermediate input targets.

        The method:
        1. Computes base unconstrained targets using the parent class method
        2. Calculates weights based on prices, productivity, and bundles
        3. Applies the weights to the unconstrained targets

        Args:
            current_target_production (np.ndarray): Target production levels
            intermediate_inputs_productivity_matrix (np.ndarray): Input-output
                coefficients matrix
            prev_intermediate_inputs_stock (np.ndarray): Current stock levels
            initial_intermediate_inputs_stock (np.ndarray): Reference stock levels
            prev_production (np.ndarray): Current production levels
            initial_production (np.ndarray): Reference production levels
            previous_good_prices (np.ndarray): Previous period's input prices
            substitution_bundle_matrix (np.ndarray): Matrix defining substitution
                bundles for inputs
            intermediate_inputs_used_this_period (np.ndarray): Intermediate goods
                removed from the stock by this period's production
            extra_taxes (Optional[np.ndarray], optional): Additional taxes on inputs
                that may affect input decisions. Defaults to None.

        Returns:
            np.ndarray: Bundle-weighted unconstrained target intermediate inputs
        """

        if extra_taxes is None:
            extra_taxes = np.zeros_like(previous_good_prices)

        # Get base unconstrained targets from parent class
        base_targets = super().compute_unconstrained_target_intermediate_inputs(
            current_target_production,
            intermediate_inputs_productivity_matrix,
            prev_intermediate_inputs_stock,
            initial_intermediate_inputs_stock,
            prev_production,
            initial_production,
            previous_good_prices,
            substitution_bundle_matrix,
            intermediate_inputs_used_this_period,
            extra_taxes,
        )

        # Calculate average price (using nanmean to handle potential NaN values)
        avg_price = np.nanmean(previous_good_prices)

        # Calculate unnormalized weights
        # exp(-beta / avg_price * price[j] / productivity_matrix[i,j])
        unnormalized_weights = np.exp(-self.beta / avg_price * (previous_good_prices + extra_taxes))

        unnormalized_weights = np.outer(np.ones_like(unnormalized_weights), unnormalized_weights)

        # Create bundle matrix C = M*M.transpose() and replace non-zero coefficients with 1
        n_industries = substitution_bundle_matrix.shape[0]
        bundle_matrix = np.zeros((n_industries, n_industries))

        # Compute C = M*M.transpose()
        bundle_matrix = np.dot(substitution_bundle_matrix, substitution_bundle_matrix.T)

        # Replace non-zero coefficients with 1
        bundle_matrix = np.where(bundle_matrix > 0, 1, 0)

        # Calculate normalization factors for each firm and input
        # sum_l b[i,l] * unnormalized_weights[i,l]
        normalization_factors = np.einsum("jl, il -> ij", bundle_matrix, unnormalized_weights)

        # Calculate normalized weights
        normalized_weights = np.divide(
            unnormalized_weights,
            normalization_factors,
            out=np.ones_like(unnormalized_weights),
            where=normalization_factors != 0,
        )

        normalized_weights *= bundle_matrix.sum(axis=0)

        # Apply weights to base targets
        weighted_targets = base_targets * normalized_weights

        return weighted_targets
