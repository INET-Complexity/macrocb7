from abc import ABC, abstractmethod

import numpy as np


class PriceSetter(ABC):
    """Abstract base class for determining firms' price-setting strategies.

    This class defines strategies for calculating prices based on:
    - Market conditions (supply, demand, inventories)
    - Cost factors (unit costs, inflation)
    - Competitive positioning (sector averages)
    - Adjustment speeds and noise

    The price setting process considers:
    - General inflation expectations
    - Demand-pull inflation pressures
    - A partial adjustment toward a markup on the firm's own unit cost
    - Random price variations

    Attributes:
        price_setting_noise_std (float): Standard deviation of random
            price adjustments
        price_setting_speed_gf (float): Speed of general inflation
            pass-through (0 to 1)
        price_setting_speed_dp (float): Speed of demand-pull inflation
            adjustments (0 to 1)
        price_setting_speed_cp (float): Fraction of the gap between the
            inflation-indexed price and the desired markup price that is
            closed each quarter (0 to 1)
        desired_markup (float | None): Target margin over unit cost. None
            anchors each firm to the margin implied by its first positive
            price and unit cost.
    """

    def __init__(
        self,
        price_setting_noise_std: float,
        price_setting_speed_gf: float,
        price_setting_speed_dp: float,
        price_setting_speed_cp: float,
        desired_markup: float | None = None,
    ):
        """Initialize the price setter with adjustment parameters.

        Args:
            price_setting_noise_std (float): Standard deviation of random
                price adjustments
            price_setting_speed_gf (float): Speed of general inflation
                pass-through (clipped to [0,1])
            price_setting_speed_dp (float): Speed of demand-pull inflation
                adjustments (clipped to [0,1])
            price_setting_speed_cp (float): Fraction of the markup gap closed
                each quarter (clipped to [0,1])
            desired_markup (float | None): Common target markup. None keeps
                each firm's own initial margin.
        """
        self.price_setting_noise_std = price_setting_noise_std
        self.price_setting_speed_gf = max(0.0, min(1.0, price_setting_speed_gf))
        self.price_setting_speed_gf = price_setting_speed_gf
        self.price_setting_speed_dp = max(0.0, min(1.0, price_setting_speed_dp))
        self.price_setting_speed_dp = price_setting_speed_dp
        self.price_setting_speed_cp = min(1.0, max(0.0, price_setting_speed_cp))
        self.desired_markup = desired_markup
        self._anchored_markup: np.ndarray | None = None

    @abstractmethod
    def compute_price(
        self,
        prev_prices: np.ndarray,
        current_estimated_ppi_inflation: float,
        excess_demand: np.ndarray,
        inventories: np.ndarray,
        production: np.ndarray,
        prev_average_good_prices: np.ndarray,
        prev_firm_prices: np.ndarray,
        prev_supply: np.ndarray,
        prev_demand: np.ndarray,
        current_firm_sectors: np.ndarray,
        curr_unit_costs: np.ndarray,
        prev_unit_costs: np.ndarray,
        ppi_during: np.ndarray,
        current_time: int,
    ) -> np.ndarray:
        """Calculate prices for each firm based on market conditions.

        Determines appropriate prices considering:
        - Previous prices and inflation expectations
        - Supply-demand balance and inventories
        - Cost changes and sector averages
        - Market positioning and competition

        Args:
            prev_prices (np.ndarray): Previous period's prices
            current_estimated_ppi_inflation (float): Expected PPI inflation
            excess_demand (np.ndarray): Excess demand by firm
            inventories (np.ndarray): Current inventory levels
            production (np.ndarray): Current production levels
            prev_average_good_prices (np.ndarray): Previous sector averages
            prev_firm_prices (np.ndarray): Previous firm-specific prices
            prev_supply (np.ndarray): Previous period's supply
            prev_demand (np.ndarray): Previous period's demand
            current_firm_sectors (np.ndarray): Sector ID for each firm
            curr_unit_costs (np.ndarray): Current unit costs
            prev_unit_costs (np.ndarray): Previous unit costs
            ppi_during (np.ndarray): PPI time series
            current_time (int): Current period index

        Returns:
            np.ndarray: Updated prices by firm
        """
        pass


class DefaultPriceSetter(PriceSetter):
    """Price setting from inflation expectations and a target markup.

    Each quarter the firm:
    1. Indexes last quarter's price by expected PPI inflation, demand pressure,
       and a small idiosyncratic shock
    2. Sets a desired price equal to its unit cost times one plus the target markup
    3. Closes a fixed fraction of the gap between those two prices

    Expected inflation is applied only to the inherited price. The desired
    price uses realised unit cost and is not inflated again, so the same
    expected cost increase is not passed through twice.
    """

    def compute_price(
        self,
        prev_prices: np.ndarray,
        current_estimated_ppi_inflation: float,
        excess_demand: np.ndarray,
        inventories: np.ndarray,
        production: np.ndarray,
        prev_average_good_prices: np.ndarray,
        prev_firm_prices: np.ndarray,
        prev_supply: np.ndarray,
        prev_demand: np.ndarray,
        current_firm_sectors: np.ndarray,
        curr_unit_costs: np.ndarray,
        prev_unit_costs: np.ndarray,
        ppi_during: np.ndarray,
        current_time: int,
        min_inflation: float = -0.1,
        max_inflation: float = 0.1,
    ) -> np.ndarray:
        """Calculate prices from inflation indexation and partial markup adjustment.

        The method:
        1. Maps sector average prices to firms for the demand-pull term
        2. Indexes the previous price by expected PPI inflation, demand pressure, and noise
        3. Moves part of the way from that indexed price to unit cost times (1 + markup)

        Args:
            [same as parent class]
            min_inflation (float, optional): Lower bound on the demand-pull rate.
                Defaults to -0.1 (-10%).
            max_inflation (float, optional): Upper bound on the demand-pull rate.
                Defaults to 0.1 (10%).

        Returns:
            np.ndarray: Updated prices by firm, guaranteed to be positive
        """
        average_price_by_firm = prev_average_good_prices[current_firm_sectors]

        # Demand-pull inflation
        demand_pull_inflation = np.zeros_like(prev_firm_prices)
        ind_canvas = np.logical_or(
            np.logical_and(
                prev_supply <= prev_demand,
                prev_firm_prices < average_price_by_firm,
            ),
            np.logical_and(
                prev_supply > prev_demand,
                prev_firm_prices >= average_price_by_firm,
            ),
        )
        demand_pull_inflation[ind_canvas] = (
            np.divide(
                prev_demand[ind_canvas],
                prev_supply[ind_canvas],
                out=np.ones_like(prev_demand[ind_canvas]),
                where=prev_supply[ind_canvas] != 0.0,
            )
            - 1.0
        )
        demand_pull_inflation = np.maximum(min_inflation, np.minimum(max_inflation, demand_pull_inflation))

        indexed_price = (
            prev_prices
            * (1 + np.random.normal(0.0, self.price_setting_noise_std, prev_prices.shape))
            * (1 + self.price_setting_speed_gf * current_estimated_ppi_inflation)
            * (1 + self.price_setting_speed_dp * demand_pull_inflation)
        )

        # Desired price is a markup on realised unit cost. It is not scaled by
        # expected inflation: that factor is already on the inherited price.
        # Unit cost is the latest cost recorded before this price decision.
        markup = self._desired_markup(prev_prices, curr_unit_costs)
        desired_price = curr_unit_costs * (1.0 + markup)
        can_adjust = np.isfinite(markup) & np.isfinite(desired_price) & (curr_unit_costs > 0.0)
        new_price = np.array(indexed_price, dtype=float, copy=True)
        new_price[can_adjust] = indexed_price[can_adjust] + self.price_setting_speed_cp * (
            desired_price[can_adjust] - indexed_price[can_adjust]
        )

        return np.maximum(1e-2, new_price)

    def _desired_markup(self, prev_prices: np.ndarray, curr_unit_costs: np.ndarray) -> np.ndarray:
        """Target markup over unit cost for each firm.

        A configured markup applies to every firm. Otherwise each firm keeps
        the margin implied by the first quarter in which both its price and
        its unit cost are positive.
        """
        if self.desired_markup is not None:
            return np.full(np.shape(prev_prices), float(self.desired_markup), dtype=float)

        n_firms = len(prev_prices)
        if self._anchored_markup is None or len(self._anchored_markup) != n_firms:
            self._anchored_markup = np.full(n_firms, np.nan)
        valid = (
            (curr_unit_costs > 0.0)
            & (prev_prices > 0.0)
            & np.isfinite(curr_unit_costs)
            & np.isfinite(prev_prices)
        )
        unset = np.isnan(self._anchored_markup) & valid
        self._anchored_markup[unset] = prev_prices[unset] / curr_unit_costs[unset] - 1.0
        return self._anchored_markup


class ExogenousPriceSetter(PriceSetter):
    """Implementation of price setting using exogenous price paths.

    This class implements a simplified strategy where:
    - Prices follow a pre-determined path
    - Market conditions are ignored
    - Cost changes are ignored
    - No random variations are added

    This approach is useful for:
    - Model testing and validation
    - Policy analysis with controlled prices
    - Scenarios with external price determination
    """

    def compute_price(
        self,
        prev_prices: np.ndarray,
        current_estimated_ppi_inflation: float,
        excess_demand: np.ndarray,
        inventories: np.ndarray,
        production: np.ndarray,
        prev_average_good_prices: np.ndarray,
        prev_firm_prices: np.ndarray,
        prev_supply: np.ndarray,
        prev_demand: np.ndarray,
        current_firm_sectors: np.ndarray,
        curr_unit_costs: np.ndarray,
        prev_unit_costs: np.ndarray,
        ppi_during: np.ndarray,
        current_time: int,
        min_inflation: float = -0.1,
        max_inflation: float = 0.1,
    ) -> np.ndarray:
        """Set prices according to exogenous PPI path.

        Simply returns the pre-determined PPI value for the current period,
        ignoring all market conditions and other parameters.

        Args:
            [same as parent class, all unused except:]
            ppi_during (np.ndarray): PPI time series
            current_time (int): Current period index
            min_inflation (float, optional): Unused. Defaults to -0.1.
            max_inflation (float, optional): Unused. Defaults to 0.1.

        Returns:
            np.ndarray: Price level from exogenous PPI path
        """
        return ppi_during[current_time]
