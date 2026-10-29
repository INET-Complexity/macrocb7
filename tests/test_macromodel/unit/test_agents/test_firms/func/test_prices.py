import numpy as np

from macromodel.agents.firms.func.prices import DefaultPriceSetter


def _set_price(setter, prev_prices, unit_costs, inflation=0.0):
    prev_prices = np.asarray(prev_prices, dtype=float)
    unit_costs = np.asarray(unit_costs, dtype=float)
    n_firms = len(prev_prices)
    return setter.compute_price(
        prev_prices=prev_prices,
        current_estimated_ppi_inflation=inflation,
        excess_demand=np.zeros(n_firms),
        inventories=np.zeros(n_firms),
        production=np.ones(n_firms),
        prev_average_good_prices=np.ones(1),
        prev_firm_prices=prev_prices,
        prev_supply=np.ones(n_firms),
        prev_demand=np.ones(n_firms),
        current_firm_sectors=np.zeros(n_firms, dtype=int),
        curr_unit_costs=unit_costs,
        prev_unit_costs=unit_costs,
        ppi_during=np.ones(3),
        current_time=1,
    )


def _setter(**overrides):
    parameters = {
        "price_setting_noise_std": 0.0,
        "price_setting_speed_gf": 1.0,
        "price_setting_speed_dp": 0.0,
        "price_setting_speed_cp": 0.3,
        "desired_markup": 0.3,
    }
    parameters.update(overrides)
    return DefaultPriceSetter(**parameters)


class TestDefaultPriceSetter:
    def test_partial_adjustment_closes_a_fraction_of_the_markup_gap(self):
        price = _set_price(_setter(), [10.0], [10.0])

        # Desired price is 10 * 1.3 = 13. Speed 0.3 closes 0.9 of the gap.
        assert price == np.array([10.9])

    def test_expected_inflation_is_not_applied_to_the_cost_target(self):
        setter = _setter(desired_markup=0.0)
        price = _set_price(setter, [10.0], [10.0], inflation=0.1)

        # Indexed price is 11. The cost target stays at 10, so 30% of that gap is closed.
        assert price == np.array([10.7])

    def test_zero_adjustment_speed_keeps_full_inflation_pass_through(self):
        setter = _setter(price_setting_speed_cp=0.0, desired_markup=0.0)
        price = _set_price(setter, [10.0], [10.0], inflation=0.1)

        assert price == np.array([11.0])

    def test_missing_unit_cost_does_not_pull_the_price_to_zero(self):
        price = _set_price(_setter(), [10.0], [0.0])

        assert price == np.array([10.0])

    def test_unconfigured_markup_is_the_firms_initial_margin(self):
        setter = _setter(desired_markup=None)

        first = _set_price(setter, [10.0], [8.0])
        second = _set_price(setter, [10.0], [12.0])

        # Initial margin is 10/8 - 1 = 0.25, so the first price is already at target.
        assert first == np.array([10.0])
        # Desired price becomes 12 * 1.25 = 15. Speed 0.3 closes 1.5 of the gap.
        assert second == np.array([11.5])
