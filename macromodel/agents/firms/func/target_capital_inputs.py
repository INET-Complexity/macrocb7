from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class TargetCapitalInputsSetter(ABC):
    """Abstract base class for determining firms' capital input targets.

    This class defines strategies for calculating optimal capital input
    demand based on:
    - Production targets and depreciation
    - Current capital stock levels
    - Historical usage patterns
    - Financial constraints

    The capital targeting process considers:
    - Replacement of depreciated capital
    - Capacity expansion needs
    - Credit availability
    - Price expectations

    Attributes:
        target_capital_inputs_fraction (float): Fraction of existing capital
            stock considered available for future production
        credit_gap_fraction (float): How much to reduce capital targets
            when facing credit constraints (between 0 and 1)
    """

    def __init__(
        self,
        target_capital_inputs_fraction: float,
        credit_gap_fraction: float,
        adjustment_speed: float = 0.2,
        spare_capacity_fraction: float = 0.0,
    ):
        """Initialize the target capital inputs setter.

        Args:
            target_capital_inputs_fraction (float): Fraction of existing capital
                stock considered available for future production
            credit_gap_fraction (float): How much to reduce capital targets
                when facing credit constraints (between 0 and 1)
            adjustment_speed (float): Retained for the setter interface. The
                reduction is applied to ``current_target_production`` before
                this setter sizes the purchase: when capital capacity is below
                the headline target, that target has already moved
                ``adjustment_speed`` of the way toward capital capacity.
                Defaults to 0.2.
            spare_capacity_fraction (float): Share of capital capacity kept idle
                when sizing purchases. A value of 0.2 means the stock is large
                enough that the planning target uses 80 percent of capacity.
                Defaults to 0.0.
        """
        self.target_capital_inputs_fraction = target_capital_inputs_fraction
        self.credit_gap_fraction = credit_gap_fraction
        self.adjustment_speed = adjustment_speed
        self.spare_capacity_fraction = spare_capacity_fraction

    @abstractmethod
    def compute_unconstrained_target_capital_inputs(
        self,
        current_target_production: np.ndarray,
        capital_inputs_depreciation_matrix: np.ndarray,
        prev_capital_inputs_stock: np.ndarray,
        initial_capital_inputs_stock: np.ndarray,
        prev_production: np.ndarray,
        initial_production: np.ndarray,
        previous_good_prices: np.ndarray,
        substitution_bundle_matrix: np.ndarray,
        capital_inputs_productivity_matrix: np.ndarray,
        capital_depreciated_this_period: np.ndarray,
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate unconstrained target capital inputs for each firm.

        Determines ideal capital input needs before considering
        financial constraints, based on:
        - Production targets
        - Capital productivity coefficients
        - Depreciation of the current capital stock
        - Current stock levels

        Args:
            current_target_production (np.ndarray): Target production levels
            capital_inputs_depreciation_matrix (np.ndarray): Depreciation
                coefficients for different capital types
            prev_capital_inputs_stock (np.ndarray): Current capital stock
                by type
            initial_capital_inputs_stock (np.ndarray): Initial capital stock
                levels by type
            prev_production (np.ndarray): Production that depreciates the
                stock in the current period
            initial_production (np.ndarray): Initial production levels
            previous_good_prices (np.ndarray): Previous period's input prices
            substitution_bundle_matrix (np.ndarray): Matrix defining substitution
                bundles for inputs (not used in Leontief technology)
            capital_inputs_productivity_matrix (np.ndarray): Output per unit of
                each capital good. Capital required is the reciprocal.
            capital_depreciated_this_period (np.ndarray): Capital goods removed
                from the stock by this period's production
            extra_taxes (Optional[np.ndarray], optional): Additional taxes on inputs
                that may affect input decisions. Defaults to None.

        Returns:
            np.ndarray: Unconstrained target capital inputs by firm and type
        """
        pass

    @abstractmethod
    def compute_target_capital_inputs(
        self,
        unconstrained_target_capital_inputs: np.ndarray,
        target_long_term_credit: np.ndarray,
        received_long_term_credit: np.ndarray,
        previous_good_prices: np.ndarray,
        expected_inflation: float,
    ) -> np.ndarray:
        """Calculate financially constrained target capital inputs.

        Adjusts unconstrained targets based on:
        - Credit availability
        - Price expectations
        - Financial constraints

        Args:
            unconstrained_target_capital_inputs (np.ndarray): Ideal capital
                input quantities before financial constraints
            target_long_term_credit (np.ndarray): Desired long-term credit
            received_long_term_credit (np.ndarray): Actually received credit
            previous_good_prices (np.ndarray): Previous period's prices
            expected_inflation (float): Expected inflation rate

        Returns:
            np.ndarray: Financially constrained target capital inputs
        """
        pass


class FinancialTargetCapitalInputsSetter(TargetCapitalInputsSetter):
    """Implementation of capital input targeting with financial considerations.

    This class implements a strategy that:
    1. Converts the production target into the capital stock required to meet it
    2. Orders replacement of this period's depreciation plus any expansion needed
       to close the gap between that required stock and the stock remaining
       after depreciation
    3. Further adjusts based on credit constraints and price expectations

    The approach ensures that capital targets are:
    - Sufficient for planned production
    - Efficient in stock management
    - Financially feasible
    """

    def compute_unconstrained_target_capital_inputs(
        self,
        current_target_production: np.ndarray,
        capital_inputs_depreciation_matrix: np.ndarray,
        prev_capital_inputs_stock: np.ndarray,
        initial_capital_inputs_stock: np.ndarray,
        prev_production: np.ndarray,
        initial_production: np.ndarray,
        previous_good_prices: np.ndarray,
        substitution_bundle_matrix: np.ndarray,
        capital_inputs_productivity_matrix: np.ndarray,
        capital_depreciated_this_period: np.ndarray,
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate unconstrained capital purchases as replacement plus expansion.

        The method:
        1. Treats ``current_target_production`` as the capital planning target.
           When capital capacity is below the headline production target, that
           target has already moved ``adjustment_speed`` of the way toward
           capital capacity.
        2. Converts that target into the capital stock of each good required to
           support it with ``spare_capacity_fraction`` of capacity left idle.
        3. Subtracts this period's depreciation from the current stock.
        4. Orders the gap between required stock and that remaining stock.

        The gap is replacement of capital removed this period plus expansion
        when the pre-depreciation stock is below the stock the target requires.
        A good whose remaining stock already covers the target is not ordered.
        Depreciation above the stock on hand cannot be replaced beyond buying
        the required stock.

        Args:
            current_target_production (np.ndarray): Target production levels
            capital_inputs_depreciation_matrix (np.ndarray): Depreciation
                coefficients. Retained for the setter interface; the depreciated
                quantity is ``capital_depreciated_this_period``.
            prev_capital_inputs_stock (np.ndarray): Current stock levels
            initial_capital_inputs_stock (np.ndarray): Reference stock levels
            prev_production (np.ndarray): Production in the current period
            initial_production (np.ndarray): Reference production levels
            previous_good_prices (np.ndarray): Previous period's input prices
            substitution_bundle_matrix (np.ndarray): Matrix defining substitution
                bundles for inputs (not used in Leontief technology)
            capital_inputs_productivity_matrix (np.ndarray): Output per unit of
                each capital good
            capital_depreciated_this_period (np.ndarray): Capital goods removed
                from the stock by this period's production
            extra_taxes (Optional[np.ndarray], optional): Additional taxes on inputs
                that may affect input decisions. Defaults to None.

        Returns:
            np.ndarray: Unconstrained target capital inputs by firm and type
        """
        del (
            capital_inputs_depreciation_matrix,
            initial_capital_inputs_stock,
            prev_production,
            initial_production,
            previous_good_prices,
            substitution_bundle_matrix,
            extra_taxes,
        )

        planning_target = np.asarray(current_target_production, dtype=float)
        utilised_share = 1.0 - min(max(self.spare_capacity_fraction, 0.0), 0.99)
        capital_required = np.divide(
            planning_target[:, None],
            capital_inputs_productivity_matrix * utilised_share,
            out=np.zeros_like(capital_inputs_productivity_matrix),
            where=np.isfinite(capital_inputs_productivity_matrix) & (capital_inputs_productivity_matrix != 0.0),
        )
        stock_after_depreciation = np.maximum(
            0.0,
            prev_capital_inputs_stock - capital_depreciated_this_period,
        )
        return np.maximum(0.0, capital_required - stock_after_depreciation)

    def compute_target_capital_inputs(
        self,
        unconstrained_target_capital_inputs: np.ndarray,
        target_long_term_credit: np.ndarray,
        received_long_term_credit: np.ndarray,
        previous_good_prices: np.ndarray,
        expected_inflation: float,
    ) -> np.ndarray:
        """Calculate financially constrained capital input targets.

        Adjusts unconstrained targets downward based on:
        1. Credit gap (difference between desired and received credit)
        2. Expected price changes
        3. Previous period prices

        Args:
            unconstrained_target_capital_inputs (np.ndarray): Ideal capital
                input quantities before financial constraints
            target_long_term_credit (np.ndarray): Desired long-term credit
            received_long_term_credit (np.ndarray): Actually received credit
            previous_good_prices (np.ndarray): Previous period's prices
            expected_inflation (float): Expected inflation rate

        Returns:
            np.ndarray: Financially constrained target capital inputs,
                adjusted for credit availability and price expectations
        """
        return np.maximum(
            0.0,
            unconstrained_target_capital_inputs
            - self.credit_gap_fraction
            * (target_long_term_credit - received_long_term_credit)[:, None]
            / ((1 + expected_inflation) * previous_good_prices),
        )


class CapacityExpansionTargetCapitalInputsSetter(FinancialTargetCapitalInputsSetter):
    """Capital targeting that builds capacity towards target production.

    Firms buy the capital used up at target production, plus a fraction of any
    shortfall between the stock needed for target production and the stock they hold:

        target = y * delta + capacity_adjustment_speed * max(0, K0 * y / y0 - K)

    where ``y`` is target production, ``delta`` the depreciation coefficients, ``K0``
    and ``y0`` the initial capital stock and production, and ``K`` the current stock.
    ``K0 * y / y0`` keeps the initial spare capacity set by the capital utilisation
    rate. Investment is irreversible: surplus capital only depreciates, because the
    stock is many quarters of output and cutting purchases by the surplus would stop
    capital-goods demand after a small fall in sales. ``target_capital_inputs_fraction``
    is not used. Credit constraints apply as in ``FinancialTargetCapitalInputsSetter``.

    Attributes:
        capacity_adjustment_speed (float): Share of the capital gap closed per period
    """

    def __init__(
        self,
        target_capital_inputs_fraction: float,
        credit_gap_fraction: float,
        capacity_adjustment_speed: float = 0.25,
        spare_capacity_fraction: float = 0.0,
    ) -> None:
        """Initialize the capacity-expansion target capital inputs setter.

        Args:
            target_capital_inputs_fraction (float): Kept for configuration compatibility; not used
            credit_gap_fraction (float): How much to reduce capital targets when
                facing credit constraints (between 0 and 1)
            capacity_adjustment_speed (float, optional): Share of the gap between required
                and current capital stock closed per period. Defaults to 0.25.
            spare_capacity_fraction (float): Kept for configuration compatibility. This
                setter sizes the stock from the initial capital utilisation rate.
                Defaults to 0.0.
        """
        super().__init__(
            target_capital_inputs_fraction,
            credit_gap_fraction,
            spare_capacity_fraction=spare_capacity_fraction,
        )
        self.capacity_adjustment_speed = capacity_adjustment_speed

    def compute_unconstrained_target_capital_inputs(
        self,
        current_target_production: np.ndarray,
        capital_inputs_depreciation_matrix: np.ndarray,
        prev_capital_inputs_stock: np.ndarray,
        initial_capital_inputs_stock: np.ndarray,
        prev_production: np.ndarray,
        initial_production: np.ndarray,
        previous_good_prices: np.ndarray,
        substitution_bundle_matrix: np.ndarray,
        capital_inputs_productivity_matrix: Optional[np.ndarray] = None,
        capital_depreciated_this_period: Optional[np.ndarray] = None,
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate replacement plus capacity-expansion capital targets.

        ``capital_inputs_productivity_matrix`` and ``capital_depreciated_this_period``
        are accepted so this setter can be called from the shared firm demand path.
        The purchase itself still uses the depreciation coefficients and the initial
        capital stock.

        Args:
            [same as FinancialTargetCapitalInputsSetter]

        Returns:
            np.ndarray: Unconstrained target capital inputs by firm and type
        """
        del (
            prev_production,
            previous_good_prices,
            substitution_bundle_matrix,
            capital_inputs_productivity_matrix,
            capital_depreciated_this_period,
            extra_taxes,
        )
        replacement = current_target_production[:, None] * capital_inputs_depreciation_matrix
        production_ratio = np.divide(
            current_target_production,
            initial_production,
            out=np.zeros_like(current_target_production),
            where=initial_production != 0.0,
        )
        shortfall = np.maximum(
            0.0, production_ratio[:, None] * initial_capital_inputs_stock - prev_capital_inputs_stock
        )
        return replacement + self.capacity_adjustment_speed * shortfall


class BundleWeightedTargetCapitalInputsSetter(FinancialTargetCapitalInputsSetter):
    """Implementation of capital input targeting with bundle-based weighting.

    This class extends the financial targeting approach by applying weights to the
    unconstrained targets based on:
    - Input prices
    - Depreciation coefficients
    - Substitution bundles

    The weighting mechanism allows for substitution between capital inputs within the same bundle
    based on relative prices and depreciation rates.
    """

    def __init__(
        self,
        target_capital_inputs_fraction: float,
        credit_gap_fraction: float,
        beta: float = 1.0,
        spare_capacity_fraction: float = 0.0,
    ) -> None:
        """Initialize the bundle-weighted target capital inputs setter.

        Args:
            target_capital_inputs_fraction (float): Fraction of existing capital
                stock considered available for future production
            credit_gap_fraction (float): How much to reduce capital targets when
                facing credit constraints (between 0 and 1)
            beta (float, optional): Parameter controlling the sensitivity of weights
                to price and depreciation differences. Defaults to 1.0.
            spare_capacity_fraction (float): Share of capital capacity kept idle
                when the parent setter sizes purchases. Defaults to 0.0.
        """
        super().__init__(
            target_capital_inputs_fraction,
            credit_gap_fraction,
            spare_capacity_fraction=spare_capacity_fraction,
        )
        self.beta = beta

    def compute_unconstrained_target_capital_inputs(
        self,
        current_target_production: np.ndarray,
        capital_inputs_depreciation_matrix: np.ndarray,
        prev_capital_inputs_stock: np.ndarray,
        initial_capital_inputs_stock: np.ndarray,
        prev_production: np.ndarray,
        initial_production: np.ndarray,
        previous_good_prices: np.ndarray,
        substitution_bundle_matrix: np.ndarray,
        capital_inputs_productivity_matrix: np.ndarray,
        capital_depreciated_this_period: np.ndarray,
        extra_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate bundle-weighted unconstrained capital input targets.

        The method:
        1. Computes base unconstrained targets using the parent class method
        2. Calculates weights based on prices, depreciation, and bundles
        3. Applies the weights to the unconstrained targets

        Args:
            current_target_production (np.ndarray): Target production levels
            capital_inputs_depreciation_matrix (np.ndarray): Depreciation rates
            prev_capital_inputs_stock (np.ndarray): Current stock levels
            initial_capital_inputs_stock (np.ndarray): Reference stock levels
            prev_production (np.ndarray): Current production levels
            initial_production (np.ndarray): Reference production levels
            previous_good_prices (np.ndarray): Previous period's input prices
            substitution_bundle_matrix (np.ndarray): Matrix defining substitution
                bundles for inputs
            capital_inputs_productivity_matrix (np.ndarray): Output per unit of
                each capital good
            capital_depreciated_this_period (np.ndarray): Capital goods removed
                from the stock by this period's production
            extra_taxes (Optional[np.ndarray], optional): Additional taxes on inputs
                that may affect input decisions. Defaults to None.

        Returns:
            np.ndarray: Bundle-weighted unconstrained target capital inputs
        """

        if extra_taxes is None:
            extra_taxes = np.zeros_like(previous_good_prices)

        # Get base unconstrained targets from parent class
        base_targets = super().compute_unconstrained_target_capital_inputs(
            current_target_production,
            capital_inputs_depreciation_matrix,
            prev_capital_inputs_stock,
            initial_capital_inputs_stock,
            prev_production,
            initial_production,
            previous_good_prices,
            substitution_bundle_matrix,
            capital_inputs_productivity_matrix,
            capital_depreciated_this_period,
            extra_taxes,
        )

        # Calculate average price (using nanmean to handle potential NaN values)
        avg_price = np.nanmean(previous_good_prices)

        # Calculate unnormalized weights
        # exp(-beta / avg_price * price[j] / depreciation_matrix[i,j])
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
