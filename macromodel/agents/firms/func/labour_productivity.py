from abc import ABC, abstractmethod

import numpy as np

from macromodel.agents.firms.func.desired_labour import capital_deepening_scale


class LabourProductivitySetter(ABC):
    """Abstract base class for determining labor productivity adjustments.

    This class defines strategies for calculating labor productivity factors
    based on:
    - Work effort potential and limits
    - Input availability and constraints
    - Industry-specific productivity baselines
    - Adjustment speed parameters

    The productivity setting process considers:
    - Maximum allowable work effort increases
    - Complementarity with other inputs
    - Speed of productivity adjustments

    Attributes:
        max_increase_in_work_effort (float): Maximum allowed increase in
            productivity through work effort
        consider_intermediate_inputs (float): Weight given to intermediate
            input constraints (0 to 1)
        consider_capital_inputs (float): Weight given to capital input
            constraints (0 to 1)
        work_effort_increase_speed (float): Rate at which work effort
            adjustments are implemented
        elasticity (float): Elasticity of labour productivity to capital installed
            above its initial level. Unused by the work-effort and exogenous setters.
    """

    def __init__(
        self,
        max_increase_in_work_effort: float,
        consider_intermediate_inputs: float,
        consider_capital_inputs: float,
        work_effort_increase_speed: float,
        elasticity: float = 0.3,
    ) -> None:
        """Initialize the labor productivity setter with adjustment parameters.

        Args:
            max_increase_in_work_effort (float): Maximum allowed increase in
                productivity through work effort
            consider_intermediate_inputs (float): Weight for intermediate
                input constraints (clipped to [0,1])
            consider_capital_inputs (float): Weight for capital input
                constraints (clipped to [0,1])
            work_effort_increase_speed (float): Rate of work effort adjustment
                implementation
            elasticity (float, optional): Capital-deepening elasticity, clipped to
                [0, 1]. Defaults to 0.3. Unused by the work-effort and exogenous setters.
        """
        self.max_increase_in_work_effort = max_increase_in_work_effort
        self.consider_intermediate_inputs = max(0.0, min(1.0, consider_intermediate_inputs))
        self.consider_intermediate_inputs = consider_intermediate_inputs
        self.consider_capital_inputs = max(0.0, min(1.0, consider_capital_inputs))
        self.consider_capital_inputs = consider_capital_inputs
        self.work_effort_increase_speed = work_effort_increase_speed
        self.elasticity = max(0.0, min(1.0, elasticity))

    @abstractmethod
    def compute_labour_productivity_factor(
        self,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        labour_inputs_from_employees: np.ndarray,
        industry_labour_productivity_by_firm: np.ndarray,
        previous_labour_productivity_factor: np.ndarray | None = None,
        current_capital_stock: np.ndarray | None = None,
        initial_capital_stock: np.ndarray | None = None,
    ) -> np.ndarray:
        """Calculate labor productivity adjustment factors for each firm.

        Determines appropriate productivity multipliers considering:
        - Production targets and constraints
        - Available inputs and their limitations
        - Current labor inputs and industry standards
        - Maximum allowable adjustments

        Args:
            current_target_production (np.ndarray): Target production levels
            current_limiting_intermediate_inputs (np.ndarray): Production possible
                with available intermediate inputs
            current_limiting_capital_inputs (np.ndarray): Production possible
                with available capital inputs
            labour_inputs_from_employees (np.ndarray): Current labor input levels
            industry_labour_productivity_by_firm (np.ndarray): Industry standard
                productivity levels by firm
                previous_labour_productivity_factor (np.ndarray | None): Previous
                    period's productivity factor, when available
            current_capital_stock (np.ndarray | None): Installed capital by firm,
                valued at initial prices
            initial_capital_stock (np.ndarray | None): Initial installed capital
                by firm, valued at the same prices

        Returns:
            np.ndarray: Labor productivity adjustment factors by firm
        """
        pass


class WorkEffortLabourProductivitySetter(LabourProductivitySetter):
    """Implementation of productivity setting based on work effort.

    This class implements a strategy that:
    1. Adjusts production targets for input constraints
    2. Calculates required productivity increases
    3. Limits increases to feasible ranges
    4. Implements changes at specified speed

    The approach ensures that:
    - Productivity changes respect input complementarities
    - Adjustments stay within feasible bounds
    - Changes occur at appropriate speeds
    """

    def compute_labour_productivity_factor(
        self,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        labour_inputs_from_employees: np.ndarray,
        industry_labour_productivity_by_firm: np.ndarray,
        previous_labour_productivity_factor: np.ndarray | None = None,
        current_capital_stock: np.ndarray | None = None,
        initial_capital_stock: np.ndarray | None = None,
    ) -> np.ndarray:
        """Calculate productivity factors based on work effort adjustments.

        The method:
        1. Adjusts targets for intermediate input constraints
        2. Further adjusts for capital input constraints
        3. Calculates required productivity increase
        4. Applies speed and maximum constraints

        Args:
            current_target_production (np.ndarray): Target production levels
            current_limiting_intermediate_inputs (np.ndarray): Intermediate
                input production capacity
            current_limiting_capital_inputs (np.ndarray): Capital input
                production capacity
            labour_inputs_from_employees (np.ndarray): Current labor inputs
            industry_labour_productivity_by_firm (np.ndarray): Industry
                standard productivity levels

        Returns:
            np.ndarray: Productivity adjustment factors, where 1.0 represents
                no change and values > 1.0 represent productivity increases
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
        labour_capacity = labour_inputs_from_employees * industry_labour_productivity_by_firm
        # A firm with no employees has no work effort to adjust. Leave the factor at 1.
        required_effort = np.divide(
            current_target_production,
            labour_capacity,
            out=np.ones(current_target_production.shape, dtype=float),
            where=labour_capacity != 0.0,
        )
        return 1.0 + self.work_effort_increase_speed * (
            np.minimum(self.max_increase_in_work_effort, required_effort) - 1.0
        )


class ExogenousLabourProductivitySetter(LabourProductivitySetter):
    """Apply a fixed exogenous labour productivity growth rate each period."""

    def __init__(self, growth_rate: float = 0.01, **kwargs) -> None:
        """Initialize with a proportional growth rate.

        Args:
            growth_rate (float): Proportional increase applied each period.
                Defaults to 0.01 (1%).
            **kwargs: Ignored; accepts work-effort config keys so the shared
                LabourProductivity parameter dict can instantiate this class.
        """
        self.growth_rate = growth_rate

    def compute_labour_productivity_factor(
        self,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        labour_inputs_from_employees: np.ndarray,
        industry_labour_productivity_by_firm: np.ndarray,
        previous_labour_productivity_factor: np.ndarray | None = None,
        current_capital_stock: np.ndarray | None = None,
        initial_capital_stock: np.ndarray | None = None,
    ) -> np.ndarray:
        """Calculate productivity factors based on work effort adjustments.

        The method:
        1. Adjusts targets for intermediate input constraints
        2. Further adjusts for capital input constraints
        3. Calculates required productivity increase
        4. Applies speed and maximum constraints

        Args:
            current_target_production (np.ndarray): Target production levels
            current_limiting_intermediate_inputs (np.ndarray): Intermediate
                input production capacity
            current_limiting_capital_inputs (np.ndarray): Capital input
                production capacity
            labour_inputs_from_employees (np.ndarray): Current labor inputs
            industry_labour_productivity_by_firm (np.ndarray): Industry
                standard productivity levels

        Returns:
            np.ndarray: Productivity adjustment factors, where each firm
                receives the same exogenous increase.
        """
        if previous_labour_productivity_factor is None:
            previous_labour_productivity_factor = np.ones_like(
                industry_labour_productivity_by_firm,
                dtype=float,
            )
        return previous_labour_productivity_factor * (1.0 + self.growth_rate)


class CapitalDeepeningLabourProductivitySetter(WorkEffortLabourProductivitySetter):
    """Work-effort productivity scaled up by capital installed above its initial level.

    The work-effort factor is multiplied by ``(K / K0) ** elasticity`` when the
    installed capital stock exceeds its initial level. An elasticity of 1 means
    that doubling the capital stock doubles output per worker, which halves the
    labour required for a given output target. The default elasticity is 0.3.

    Capital at or below its initial level, including replacement of worn-out
    capital, leaves this factor at the work-effort value. Pair this setter with
    ``CapitalDeepeningDesiredLabourSetter`` so firms also demand fewer workers.
    """

    def compute_labour_productivity_factor(
        self,
        current_target_production: np.ndarray,
        current_limiting_intermediate_inputs: np.ndarray,
        current_limiting_capital_inputs: np.ndarray,
        labour_inputs_from_employees: np.ndarray,
        industry_labour_productivity_by_firm: np.ndarray,
        previous_labour_productivity_factor: np.ndarray | None = None,
        current_capital_stock: np.ndarray | None = None,
        initial_capital_stock: np.ndarray | None = None,
    ) -> np.ndarray:
        """Raise the work-effort productivity factor when installed capital has grown.

        Args:
            current_target_production (np.ndarray): Target production levels
            current_limiting_intermediate_inputs (np.ndarray): Intermediate input capacity
            current_limiting_capital_inputs (np.ndarray): Capital input capacity
            labour_inputs_from_employees (np.ndarray): Current labor inputs
            industry_labour_productivity_by_firm (np.ndarray): Industry productivity
            previous_labour_productivity_factor (np.ndarray | None): Previous factor
            current_capital_stock (np.ndarray | None): Installed capital by firm
            initial_capital_stock (np.ndarray | None): Initial installed capital by firm

        Returns:
            np.ndarray: Productivity adjustment factors by firm
        """
        factor = super().compute_labour_productivity_factor(
            current_target_production=current_target_production,
            current_limiting_intermediate_inputs=current_limiting_intermediate_inputs,
            current_limiting_capital_inputs=current_limiting_capital_inputs,
            labour_inputs_from_employees=labour_inputs_from_employees,
            industry_labour_productivity_by_firm=industry_labour_productivity_by_firm,
            previous_labour_productivity_factor=previous_labour_productivity_factor,
        )
        scale = capital_deepening_scale(current_capital_stock, initial_capital_stock, self.elasticity)
        if scale is None:
            return factor
        return factor * scale
