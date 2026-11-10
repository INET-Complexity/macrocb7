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
        target_intermediate_inputs_fraction (float): Fraction of existing stock
            considered available for future production
        credit_gap_fraction (float): How much to reduce input targets when
            facing credit constraints (between 0 and 1)
    """

    def __init__(
        self,
        target_intermediate_inputs_fraction: float,
        credit_gap_fraction: float,
        **kwargs,
    ) -> None:
        """Initialize the target intermediate inputs setter.

        Args:
            target_intermediate_inputs_fraction (float): Fraction of existing stock
                considered available for future production
            credit_gap_fraction (float): How much to reduce input targets when
                facing credit constraints (between 0 and 1)
            **kwargs: Parameters used by other setters in this slot. Ignored here.
        """
        del kwargs
        self.target_intermediate_inputs_fraction = target_intermediate_inputs_fraction
        self.credit_gap_fraction = credit_gap_fraction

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
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate unconstrained target intermediate inputs for each firm.

        This represents the ideal amount of intermediate inputs needed,
        before considering financial constraints.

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
    1. Calculates base input needs from production targets and productivity
    2. Adjusts for existing stock levels relative to historical usage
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
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate unconstrained intermediate input targets with stock adjustment.

        The method:
        1. Converts production targets to input needs using productivity matrix
        2. Adjusts for current stock levels relative to historical usage
        3. Ensures non-negative targets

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
                bundles for inputs (not used in Leontief technology)
            extra_taxes (Optional[np.ndarray], optional): Additional taxes on inputs
                that may affect input decisions. Defaults to None.

        Returns:
            np.ndarray: Unconstrained target intermediate inputs by firm and type
        """
        target_intermediate_inputs = np.divide(
            current_target_production[:, None],
            intermediate_inputs_productivity_matrix,
            out=np.zeros(intermediate_inputs_productivity_matrix.shape),
            where=intermediate_inputs_productivity_matrix != 0.0,
        )

        # Take current stock of intermediate inputs into accounts
        target_intermediate_inputs = np.maximum(
            0.0,
            target_intermediate_inputs
            - self.target_intermediate_inputs_fraction
            * (
                prev_intermediate_inputs_stock
                - (
                    (
                        np.divide(
                            prev_production,
                            initial_production,
                            out=np.zeros(prev_production.shape),
                            where=initial_production != 0.0,
                        )
                    )[:, None]
                    * initial_intermediate_inputs_stock
                )
            ),
        )

        return target_intermediate_inputs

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
        **kwargs,
    ) -> None:
        """Initialize the bundle-weighted target intermediate inputs setter.

        Args:
            target_intermediate_inputs_fraction (float): Fraction of existing stock
                considered available for future production
            credit_gap_fraction (float): How much to reduce input targets when
                facing credit constraints (between 0 and 1)
            beta (float, optional): Parameter controlling the sensitivity of weights
                to price and productivity differences. Defaults to 1.0.
        """
        super().__init__(target_intermediate_inputs_fraction, credit_gap_fraction, **kwargs)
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


def price_bundle_weights(
    previous_good_prices: np.ndarray,
    substitution_bundle_matrix: np.ndarray,
    beta: float,
    extra_taxes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Weight goods inside a substitution bundle by relative price.

    Args:
        previous_good_prices (np.ndarray): Previous period's input prices
        substitution_bundle_matrix (np.ndarray): Matrix defining substitution bundles
        beta (float): Sensitivity of the weights to price differences
        extra_taxes (Optional[np.ndarray], optional): Additional taxes on inputs

    Returns:
        np.ndarray: Weights with shape (n_goods, n_goods)
    """
    if extra_taxes is None:
        extra_taxes = np.zeros_like(previous_good_prices)

    avg_price = np.nanmean(previous_good_prices)
    unnormalized_weights = np.exp(-beta / avg_price * (previous_good_prices + extra_taxes))
    unnormalized_weights = np.outer(np.ones_like(unnormalized_weights), unnormalized_weights)
    bundle_matrix = np.dot(substitution_bundle_matrix, substitution_bundle_matrix.T)
    bundle_matrix = np.where(bundle_matrix > 0, 1, 0)
    normalization_factors = np.einsum("jl, il -> ij", bundle_matrix, unnormalized_weights)
    normalized_weights = np.divide(
        unnormalized_weights,
        normalization_factors,
        out=np.ones_like(unnormalized_weights),
        where=normalization_factors != 0,
    )
    return normalized_weights * bundle_matrix.sum(axis=0)


class StockReplacementTargetIntermediateInputsSetter(FinancialTargetIntermediateInputsSetter):
    """Intermediate purchases as replacement of inputs used plus restocking to the required stock.

    The production target is converted into the intermediate stock of each good
    required to meet it, leaving ``spare_capacity_fraction`` of capacity idle.
    The firm orders the gap between that stock and the stock remaining after
    this period's use. Credit constraints apply as in
    ``FinancialTargetIntermediateInputsSetter``.
    """

    def __init__(
        self,
        target_intermediate_inputs_fraction: float,
        credit_gap_fraction: float,
        spare_capacity_fraction: float = 0.0,
        **kwargs,
    ) -> None:
        """Initialize the stock-replacement intermediate setter.

        Args:
            target_intermediate_inputs_fraction (float): Retained for configuration
                compatibility. This purchase formula does not apply it.
            credit_gap_fraction (float): How much to reduce input targets when
                facing credit constraints (between 0 and 1)
            spare_capacity_fraction (float): Share of intermediate capacity kept idle
                when sizing purchases. Defaults to 0.0.
            **kwargs: Parameters used by other setters in this slot. Ignored here.
        """
        super().__init__(target_intermediate_inputs_fraction, credit_gap_fraction, **kwargs)
        self.spare_capacity_fraction = spare_capacity_fraction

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
        intermediate_inputs_used_this_period: Optional[np.ndarray] = None,
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Order replacement of inputs used this period plus any restocking still required.

        Args:
            current_target_production (np.ndarray): Intermediate planning target
            intermediate_inputs_productivity_matrix (np.ndarray): Output per unit of each good
            prev_intermediate_inputs_stock (np.ndarray): Current intermediate stock
            initial_intermediate_inputs_stock (np.ndarray): Initial stock. Retained for the interface.
            prev_production (np.ndarray): Current production. Retained for the interface.
            initial_production (np.ndarray): Initial production. Retained for the interface.
            previous_good_prices (np.ndarray): Previous prices. Retained for the interface.
            substitution_bundle_matrix (np.ndarray): Substitution bundles. Retained for the interface.
            intermediate_inputs_used_this_period (np.ndarray): Inputs removed by this period's production
            extra_taxes (Optional[np.ndarray], optional): Additional taxes. Retained for the interface.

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
        if intermediate_inputs_used_this_period is None:
            raise ValueError("StockReplacementTargetIntermediateInputsSetter requires inputs used this period.")

        productivity = np.asarray(intermediate_inputs_productivity_matrix, dtype=float)
        stock = np.asarray(prev_intermediate_inputs_stock, dtype=float)
        used = np.asarray(intermediate_inputs_used_this_period, dtype=float)
        planning_target = np.asarray(current_target_production, dtype=float)
        utilised_share = 1.0 - min(max(self.spare_capacity_fraction, 0.0), 0.99)
        intermediate_required = np.divide(
            planning_target[:, None],
            productivity * utilised_share,
            out=np.zeros(productivity.shape, dtype=float),
            where=np.isfinite(productivity) & (productivity != 0.0),
        )
        stock_after_use = np.maximum(0.0, stock - used)
        return np.maximum(0.0, intermediate_required - stock_after_use)


class BundleWeightedStockReplacementTargetIntermediateInputsSetter(StockReplacementTargetIntermediateInputsSetter):
    """Stock-replacement intermediate purchases, reweighted inside each substitution bundle."""

    def __init__(
        self,
        target_intermediate_inputs_fraction: float,
        credit_gap_fraction: float,
        beta: float = 1.0,
        spare_capacity_fraction: float = 0.0,
        **kwargs,
    ) -> None:
        """Initialize the bundle-weighted stock-replacement intermediate setter.

        Args:
            target_intermediate_inputs_fraction (float): Retained for configuration compatibility
            credit_gap_fraction (float): How much to reduce input targets when credit is short
            beta (float, optional): Sensitivity of bundle weights to prices. Defaults to 1.0.
            spare_capacity_fraction (float): Share of intermediate capacity kept idle. Defaults to 0.0.
            **kwargs: Parameters used by other setters in this slot. Ignored here.
        """
        super().__init__(
            target_intermediate_inputs_fraction,
            credit_gap_fraction,
            spare_capacity_fraction=spare_capacity_fraction,
            **kwargs,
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
        intermediate_inputs_used_this_period: Optional[np.ndarray] = None,
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate bundle-weighted stock-replacement intermediate targets.

        Returns:
            np.ndarray: Bundle-weighted unconstrained target intermediate inputs
        """
        base_targets = super().compute_unconstrained_target_intermediate_inputs(
            current_target_production,
            intermediate_inputs_productivity_matrix,
            prev_intermediate_inputs_stock,
            initial_intermediate_inputs_stock,
            prev_production,
            initial_production,
            previous_good_prices,
            substitution_bundle_matrix,
            intermediate_inputs_used_this_period=intermediate_inputs_used_this_period,
            extra_taxes=extra_taxes,
        )
        weights = price_bundle_weights(
            previous_good_prices,
            substitution_bundle_matrix,
            self.beta,
            extra_taxes,
        )
        return base_targets * weights
