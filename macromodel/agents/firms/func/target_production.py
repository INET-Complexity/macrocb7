from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


def clip(x: float) -> float:
    """Clip a value to the range [0, 1].

    Args:
        x (float): Value to clip

    Returns:
        float: Clipped value between 0 and 1
    """
    return max(0.0, min(1.0, x))


class TargetProductionSetter(ABC):
    """Abstract base class for determining firms' target production levels.

    This class defines strategies for setting production targets based on various factors:
    - Expected demand
    - Current inventory levels
    - Input constraints (labor, intermediate, capital)
    - Financial constraints (equity, debt, credit)

    The class uses multiple parameters to weight different factors:
    - Inventory management (existing and target ratios)
    - Financial constraints (debt/equity limits)
    - Input considerations (how much each input type affects targets)

    Attributes:
        existing_inventory_fraction (float): Weight given to current inventory in target calculation
        target_inventory_to_production_fraction (float): Desired inventory-to-production ratio
        financial_constrains_fraction (float): Weight of financial constraints on targets
        maximum_debt_to_equity_ratio (float): Maximum allowed debt/equity ratio
        intermediate_inputs_target_considers_labour_inputs (float): Weight of labor constraints on intermediate inputs
        intermediate_inputs_target_considers_intermediate_inputs (float): Weight of input constraints on intermediate inputs
        intermediate_inputs_target_considers_capital_inputs (float): Weight of capital constraints on intermediate inputs
        capital_inputs_target_considers_labour_inputs (float): Weight of labor constraints on capital inputs
        capital_inputs_target_considers_intermediate_inputs (float): Weight of input constraints on capital inputs
        capital_inputs_target_considers_capital_inputs (float): Weight of capital constraints on capital inputs
        growth_rate (float): Proportional increase on previous production sought by growth-seeking firms
        demand_tolerance (float): Minimum relative unmet demand, as a fraction of previous
            production, required before a growth-seeking firm may raise production
    """

    def __init__(
        self,
        existing_inventory_fraction: float,
        target_inventory_to_production_fraction: float,
        financial_constrains_fraction: float,
        maximum_debt_to_equity_ratio: float,
        intermediate_inputs_target_considers_labour_inputs: float,
        intermediate_inputs_target_considers_intermediate_inputs: float,
        intermediate_inputs_target_considers_capital_inputs: float,
        capital_inputs_target_considers_labour_inputs: float,
        capital_inputs_target_considers_intermediate_inputs: float,
        capital_inputs_target_considers_capital_inputs: float,
        growth_rate: float = 0.0,
        demand_tolerance: float = 0.0,
        **kwargs,
    ):
        """Initialize the target production setter with configuration parameters.

        Args:
            existing_inventory_fraction (float): Weight of current inventory
            target_inventory_to_production_fraction (float): Desired inventory ratio
            financial_constrains_fraction (float): Weight of financial constraints
            maximum_debt_to_equity_ratio (float): Maximum debt/equity ratio
            intermediate_inputs_target_considers_labour_inputs (float): Labor weight for intermediates
            intermediate_inputs_target_considers_intermediate_inputs (float): Input weight for intermediates
            intermediate_inputs_target_considers_capital_inputs (float): Capital weight for intermediates
            capital_inputs_target_considers_labour_inputs (float): Labor weight for capital
            capital_inputs_target_considers_intermediate_inputs (float): Input weight for capital
            capital_inputs_target_considers_capital_inputs (float): Capital weight for capital
            growth_rate (float, optional): Growth sought by growth-seeking firms; unused by
                other setters. Defaults to 0.0.
            demand_tolerance (float, optional): Minimum unmet-demand ratio for growth-seeking
                firms; unused by other setters. Defaults to 0.0.
            **kwargs: Parameters used by other setters in this slot. Ignored here.
        """
        del kwargs
        self.growth_rate = growth_rate
        self.demand_tolerance = demand_tolerance
        self.existing_inventory_fraction = existing_inventory_fraction
        self.target_inventory_to_production_fraction = target_inventory_to_production_fraction
        self.financial_constrains_fraction = financial_constrains_fraction
        self.maximum_debt_to_equity_ratio = maximum_debt_to_equity_ratio

        self.intermediate_inputs_target_considers_labour_inputs = clip(
            intermediate_inputs_target_considers_labour_inputs
        )
        self.intermediate_inputs_target_considers_labour_inputs = intermediate_inputs_target_considers_labour_inputs
        self.intermediate_inputs_target_considers_intermediate_inputs = clip(
            intermediate_inputs_target_considers_intermediate_inputs
        )
        self.intermediate_inputs_target_considers_intermediate_inputs = (
            intermediate_inputs_target_considers_intermediate_inputs
        )
        self.intermediate_inputs_target_considers_capital_inputs = clip(
            intermediate_inputs_target_considers_capital_inputs
        )
        self.intermediate_inputs_target_considers_capital_inputs = intermediate_inputs_target_considers_capital_inputs

        self.capital_inputs_target_considers_labour_inputs = clip(capital_inputs_target_considers_labour_inputs)
        self.capital_inputs_target_considers_labour_inputs = capital_inputs_target_considers_labour_inputs
        self.capital_inputs_target_considers_intermediate_inputs = clip(
            capital_inputs_target_considers_intermediate_inputs
        )
        self.capital_inputs_target_considers_intermediate_inputs = capital_inputs_target_considers_intermediate_inputs
        self.capital_inputs_target_considers_capital_inputs = clip(capital_inputs_target_considers_capital_inputs)
        self.capital_inputs_target_considers_capital_inputs = capital_inputs_target_considers_capital_inputs

    @abstractmethod
    def compute_target_production(
        self,
        current_estimated_demand: np.ndarray,
        initial_inventory: np.ndarray,
        previous_inventory: np.ndarray,
        previous_production: np.ndarray,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_firm_equity: np.ndarray,
        current_firm_debt: np.ndarray,
        previous_loans_applied_for: np.ndarray,
        current_firm_deposits: np.ndarray,
        interest_on_overdraft_rates: np.ndarray,
        interest_paid_on_loans: np.ndarray,
        previous_demand: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate target production levels for each firm.

        Args:
            current_estimated_demand (np.ndarray): Expected demand for each firm
            initial_inventory (np.ndarray): Starting inventory levels
            previous_inventory (np.ndarray): Previous period inventory
            previous_production (np.ndarray): Previous period production
            current_target_production (np.ndarray): Current production targets
            current_limiting_intermediate_inputs (np.ndarray): Input constraints
            current_limiting_capital_inputs (np.ndarray): Capital constraints
            current_firm_equity (np.ndarray): Current equity levels
            current_firm_debt (np.ndarray): Current debt levels
            previous_loans_applied_for (np.ndarray): Previous loan applications
            current_firm_deposits (np.ndarray): Current deposit balances
            interest_on_overdraft_rates (np.ndarray): Overdraft interest rates
            interest_paid_on_loans (np.ndarray): Interest payments on loans
            previous_demand (np.ndarray, optional): Previous period realised demand
                (sales plus excess demand)

        Returns:
            np.ndarray: Target production quantities for each firm
        """
        pass

    @abstractmethod
    def compute_constrained_intermediate_inputs_target_production(
        self,
        previous_production: np.ndarray,
        current_target_production: np.ndarray,
        current_limiting_labour_inputs: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_firm_equity: np.ndarray,
        current_firm_debt: np.ndarray,
        previous_loans_applied_for: np.ndarray,
    ) -> np.ndarray:
        """Calculate constrained production targets considering intermediate input limitations.

        Args:
            previous_production (np.ndarray): Previous period production
            current_target_production (np.ndarray): Current production targets
            current_limiting_labour_inputs (np.ndarray): Labor constraints
            current_limiting_intermediate_inputs (np.ndarray): Input constraints
            current_limiting_capital_inputs (np.ndarray): Capital constraints
            current_firm_equity (np.ndarray): Current equity levels
            current_firm_debt (np.ndarray): Current debt levels
            previous_loans_applied_for (np.ndarray): Previous loan applications

        Returns:
            np.ndarray: Constrained production targets accounting for intermediate inputs
        """
        pass

    @abstractmethod
    def compute_constrained_capital_inputs_target_production(
        self,
        previous_production: np.ndarray,
        current_target_production: np.ndarray,
        current_limiting_labour_inputs: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_firm_equity: np.ndarray,
        current_firm_debt: np.ndarray,
        previous_loans_applied_for: np.ndarray,
    ) -> np.ndarray:
        """Calculate constrained production targets considering capital input limitations.

        Args:
            previous_production (np.ndarray): Previous period production
            current_target_production (np.ndarray): Current production targets
            current_limiting_labour_inputs (np.ndarray): Labor constraints
            current_limiting_intermediate_inputs (np.ndarray): Input constraints
            current_limiting_capital_inputs (np.ndarray): Capital constraints
            current_firm_equity (np.ndarray): Current equity levels
            current_firm_debt (np.ndarray): Current debt levels
            previous_loans_applied_for (np.ndarray): Previous loan applications

        Returns:
            np.ndarray: Constrained production targets accounting for capital inputs
        """
        pass


class DefaultTargetProductionSetter(TargetProductionSetter):
    """Default implementation of target production setting.

    This class implements a production target setting strategy that considers:
    1. Expected demand adjusted for desired inventory levels
    2. Financial constraints based on debt/equity ratios
    3. Input constraints (labor, intermediate, capital) with configurable weights
    """

    def compute_target_production(
        self,
        current_estimated_demand: np.ndarray,
        initial_inventory: np.ndarray,
        previous_inventory: np.ndarray,
        previous_production: np.ndarray,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_firm_equity: np.ndarray,
        current_firm_debt: np.ndarray,
        previous_loans_applied_for: np.ndarray,
        current_firm_deposits: np.ndarray,
        interest_on_overdraft_rates: np.ndarray,
        interest_paid_on_loans: np.ndarray,
        previous_demand: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calculate target production levels using the default strategy.

        Computes targets based on:
        1. Expected demand minus a fraction of existing inventory
        2. Plus a target buffer stock of inventory
        3. Adjusted for financial constraints if enabled

        Args:
            [same as abstract method]

        Returns:
            np.ndarray: Target production quantities for each firm
        """
        if self.financial_constrains_fraction == 0.0:
            return np.maximum(
                1e-12,
                current_estimated_demand
                - self.existing_inventory_fraction * previous_inventory
                + self.target_inventory_to_production_fraction * previous_production,
            )
        else:
            return np.maximum(
                1e-12,
                current_estimated_demand
                - self.existing_inventory_fraction * previous_inventory
                + self.target_inventory_to_production_fraction * previous_production
                - self.financial_constrains_fraction
                * previous_production
                * np.divide(
                    previous_loans_applied_for,
                    self.maximum_debt_to_equity_ratio * current_firm_equity
                    - current_firm_debt
                    + np.minimum(0.0, current_firm_deposits)
                    - interest_on_overdraft_rates
                    - interest_paid_on_loans,
                    out=np.zeros_like(previous_loans_applied_for),
                    where=self.maximum_debt_to_equity_ratio * current_firm_equity
                    - current_firm_debt
                    + np.minimum(0.0, current_firm_deposits)
                    - interest_on_overdraft_rates
                    - interest_paid_on_loans
                    != 0.0,
                ),
            )

    def compute_constrained_intermediate_inputs_target_production(
        self,
        previous_production: np.ndarray,
        current_target_production: np.ndarray,
        current_limiting_labour_inputs: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_firm_equity: np.ndarray,
        current_firm_debt: np.ndarray,
        previous_loans_applied_for: np.ndarray,
    ) -> np.ndarray:
        """Adjust production targets based on intermediate input constraints.

        Modifies targets considering:
        1. Labor input constraints with configured weight
        2. Intermediate input constraints with configured weight
        3. Capital input constraints with configured weight

        Args:
            [same as abstract method]

        Returns:
            np.ndarray: Adjusted production targets considering input constraints
        """
        current_target_production = np.minimum(
            current_target_production,
            current_target_production
            + self.intermediate_inputs_target_considers_labour_inputs
            * (current_limiting_labour_inputs - current_target_production),
        )
        current_target_production = np.minimum(
            current_target_production,
            current_target_production
            + self.intermediate_inputs_target_considers_intermediate_inputs
            * (current_limiting_intermediate_inputs - current_target_production),
        )
        current_target_production = np.minimum(
            current_target_production,
            current_target_production
            + self.intermediate_inputs_target_considers_capital_inputs
            * (current_limiting_capital_inputs - current_target_production),
        )

        return current_target_production

    def compute_constrained_capital_inputs_target_production(
        self,
        previous_production: np.ndarray,
        current_target_production: np.ndarray,
        current_limiting_labour_inputs: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_firm_equity: np.ndarray,
        current_firm_debt: np.ndarray,
        previous_loans_applied_for: np.ndarray,
    ) -> np.ndarray:
        """Adjust production targets based on capital input constraints.

        Modifies targets considering:
        1. Labor input constraints with configured weight
        2. Intermediate input constraints with configured weight
        3. Capital input constraints with configured weight

        Args:
            [same as abstract method]

        Returns:
            np.ndarray: Adjusted production targets considering capital constraints
        """
        current_target_production = np.minimum(
            current_target_production,
            current_target_production
            + self.capital_inputs_target_considers_labour_inputs
            * (current_limiting_labour_inputs - current_target_production),
        )
        current_target_production = np.minimum(
            current_target_production,
            current_target_production
            + self.capital_inputs_target_considers_intermediate_inputs
            * (current_limiting_intermediate_inputs - current_target_production),
        )
        current_target_production = np.minimum(
            current_target_production,
            current_target_production
            + self.capital_inputs_target_considers_capital_inputs
            * (current_limiting_capital_inputs - current_target_production),
        )

        return current_target_production


class GrowthSeekingTargetProductionSetter(DefaultTargetProductionSetter):
    """Target production setting in which firms raise output only to meet unmet demand.

    A firm may raise production only when last period's realised demand exceeded
    production by more than `demand_tolerance`. Those firms target at least
    `(1 + growth_rate)` times last period's production. Every other firm keeps the
    default target, capped at last period's production. `growth_rate` and
    `demand_tolerance` are set in the TargetProduction configuration.
    """

    def compute_target_production(self, previous_demand: Optional[np.ndarray] = None, **kwargs) -> np.ndarray:
        """Calculate target production, raising it only when unmet demand is large.

        Unmet demand is realised demand minus production. Production is allowed to
        rise only when that gap is strictly larger than `demand_tolerance` times
        previous production.

        Args:
            previous_demand (np.ndarray, optional): Previous period realised demand
            **kwargs: Same arguments as DefaultTargetProductionSetter.compute_target_production

        Returns:
            np.ndarray: Target production quantities for each firm
        """
        target = super().compute_target_production(**kwargs)
        if previous_demand is None:
            return target

        previous_production = kwargs["previous_production"]
        unmet_demand_exceeds_tolerance = (previous_demand - previous_production) > (
            self.demand_tolerance * previous_production
        )
        return np.where(
            unmet_demand_exceeds_tolerance,
            np.maximum(target, (1 + self.growth_rate) * previous_production),
            np.minimum(target, previous_production),
        )


class CapitalAdjustedTargetProductionSetter(DefaultTargetProductionSetter):
    """Headline production target with a shared, capital-adjusted input plan.

    The headline target is the default demand and inventory target. When capital
    capacity is below that headline, hiring, intermediate purchases, and capital
    purchases all use a target that has moved ``adjustment_speed`` of the way
    toward capital capacity. Labour and intermediate capacity do not change it.
    """

    def __init__(self, adjustment_speed: float = 0.5, **kwargs):
        """Initialize the capital-adjusted target production setter.

        Args:
            adjustment_speed (float): Fraction of the gap between the headline
                target and capital capacity that is closed when capital binds.
                Defaults to 0.5.
            **kwargs: Arguments accepted by ``DefaultTargetProductionSetter``.
        """
        super().__init__(**kwargs)
        self.adjustment_speed = adjustment_speed

    def compute_input_planning_target(
        self,
        current_target_production: np.ndarray,
        current_limiting_labour_inputs: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
    ) -> np.ndarray:
        """Choose the production target for hiring and both input purchases.

        Args:
            current_target_production (np.ndarray): Headline production target
            current_limiting_labour_inputs (np.ndarray): Output the current workforce can produce.
                Retained for the setter interface.
            current_limiting_intermediate_inputs (np.ndarray): Output the current intermediate
                stock can produce. Retained for the setter interface.
            current_limiting_capital_inputs (np.ndarray): Output the current capital stock can produce

        Returns:
            np.ndarray: Capital-adjusted production target for hiring and purchases
        """
        del current_limiting_labour_inputs, current_limiting_intermediate_inputs
        headline = np.asarray(current_target_production, dtype=float)
        capacity = np.asarray(current_limiting_capital_inputs, dtype=float)
        binds = np.isfinite(capacity) & np.isfinite(headline) & (capacity < headline)
        pulled = headline + self.adjustment_speed * (capacity - headline)
        return np.where(binds, pulled, headline)

    def compute_constrained_intermediate_inputs_target_production(
        self,
        previous_production: np.ndarray,
        current_target_production: np.ndarray,
        current_limiting_labour_inputs: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_firm_equity: np.ndarray,
        current_firm_debt: np.ndarray,
        previous_loans_applied_for: np.ndarray,
    ) -> np.ndarray:
        """Return the capital-adjusted production target for intermediate purchases.

        Args:
            [same as abstract method]

        Returns:
            np.ndarray: Capital-adjusted production target
        """
        del (
            previous_production,
            current_firm_equity,
            current_firm_debt,
            previous_loans_applied_for,
        )
        return self.compute_input_planning_target(
            current_target_production=current_target_production,
            current_limiting_labour_inputs=current_limiting_labour_inputs,
            current_limiting_intermediate_inputs=current_limiting_intermediate_inputs,
            current_limiting_capital_inputs=current_limiting_capital_inputs,
        )

    def compute_constrained_capital_inputs_target_production(
        self,
        previous_production: np.ndarray,
        current_target_production: np.ndarray,
        current_limiting_labour_inputs: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        current_firm_equity: np.ndarray,
        current_firm_debt: np.ndarray,
        previous_loans_applied_for: np.ndarray,
    ) -> np.ndarray:
        """Return the capital-adjusted production target for capital purchases.

        Args:
            [same as abstract method]

        Returns:
            np.ndarray: Capital-adjusted production target
        """
        del (
            previous_production,
            current_firm_equity,
            current_firm_debt,
            previous_loans_applied_for,
        )
        return self.compute_input_planning_target(
            current_target_production=current_target_production,
            current_limiting_labour_inputs=current_limiting_labour_inputs,
            current_limiting_intermediate_inputs=current_limiting_intermediate_inputs,
            current_limiting_capital_inputs=current_limiting_capital_inputs,
        )


class DemandWeightedTargetProductionSetter(CapitalAdjustedTargetProductionSetter):
    """Production target as a weighted average of the previous target and previous demand.

    The target for this quarter is ``(1 - weight_B)`` times the previous quarter's
    production target plus ``weight_B`` times observed demand from the previous quarter.
    When no previous target exists, the target is previous demand. Hiring and input
    purchases still use the capital-adjusted planning target.
    """

    def __init__(self, weight_B: float = 0.7, **kwargs):
        """Initialize the demand-weighted target production setter.

        Args:
            weight_B (float): Weight on previous-quarter demand. The previous target
                keeps weight ``1 - weight_B``. Defaults to 0.7.
            **kwargs: Arguments accepted by ``CapitalAdjustedTargetProductionSetter``.
        """
        super().__init__(**kwargs)
        self.weight_B = clip(weight_B)

    def compute_target_production(self, previous_demand: Optional[np.ndarray] = None, **kwargs) -> np.ndarray:
        """Update the production target from the previous target and previous demand.

        Args:
            previous_demand (np.ndarray, optional): Observed demand from the previous quarter.
                Falls back to the default demand-based target when omitted.
            **kwargs: Same arguments as DefaultTargetProductionSetter.compute_target_production.
                ``current_target_production`` is the previous quarter's production target.

        Returns:
            np.ndarray: Target production quantities for each firm
        """
        if previous_demand is None:
            return super().compute_target_production(**kwargs)

        previous_target = kwargs["current_target_production"]
        usable_previous_target = np.where(np.isfinite(previous_target), previous_target, previous_demand)
        return np.maximum(
            1e-12,
            (1.0 - self.weight_B) * usable_previous_target + self.weight_B * previous_demand,
        )
