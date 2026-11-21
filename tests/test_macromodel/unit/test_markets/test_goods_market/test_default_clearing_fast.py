"""Accounting and price sensitivity of FastZIGoodsMarketClearer."""

import numpy as np

from macromodel.agents.agent import Agent
from macromodel.configurations import GoodsMarketConfiguration
from macromodel.markets.goods_market.func.clearing import FastZIGoodsMarketClearer
from macromodel.markets.goods_market.value_type import ValueType
from macromodel.timeseries import TimeSeries


def _agent(country, buy_type, sell_type, buy_priority, n_buy, n_sell, n_industries=1):
    return Agent(
        country_name=country,
        all_country_names=["GBR", "ROW"],
        n_industries=n_industries,
        n_transactors_sell=n_sell,
        n_transactors_buy=n_buy,
        ts=TimeSeries(),
        states={},
        transactor_settings={
            "Buyer Value Type": buy_type,
            "Seller Value Type": sell_type,
            "Buyer Priority": buy_priority,
            "Seller Priority": 0,
        },
    )


def _expected_shares(initial, price, temperature, distribution):
    """Sale probabilities from initial production and the price kernel."""
    initial = np.asarray(initial, dtype=np.float64)
    price = np.asarray(price, dtype=np.float64)
    if initial.sum() > 0.0:
        production = initial / initial.sum()
    else:
        production = np.full(initial.shape, 1.0 / len(initial))
    exponent = np.clip(-temperature * price, -700.0, 700.0)
    price_weight = np.exp(exponent)
    price_weight /= price_weight.sum()
    if distribution == "multiplicative":
        weight = production * price_weight
    else:
        weight = 0.5 * (production + price_weight)
    weight[weight <= 0.0] = 1e-20
    return weight / weight.sum()


def _clear(participants, n_industries, temperature, distribution="additive"):
    params = dict(GoodsMarketConfiguration().functions.clearing.parameters)
    params["price_temperature"] = temperature
    params["seller_selection_distribution_type"] = distribution
    clearer = FastZIGoodsMarketClearer(**params)
    for agents in participants.values():
        for agent in agents:
            agent.prepare()
    clearer.clear(
        goods_market_participants=participants,
        n_industries=n_industries,
        default_origin_trade_proportions=np.zeros(n_industries),
        default_destin_trade_proportions=np.zeros(n_industries),
        buyer_priorities={},
        previous_supply_chain={g: {} for g in range(n_industries)},
        current_supply_chain={g: {} for g in range(n_industries)},
    )


def test_priority_buyer_is_served_before_households():
    firms = _agent("GBR", ValueType.REAL, ValueType.REAL, 1, n_buy=1, n_sell=1)
    firms.set_goods_to_buy(np.array([[1.0]]))
    firms.set_goods_to_sell(np.array([1.0]))
    firms.set_prices(np.array([1.0]))
    firms.set_seller_industries(np.array([0]))
    firms.set_maximum_excess_demand(np.array([0.0]))

    households = _agent("GBR", ValueType.NOMINAL, ValueType.NONE, 0, n_buy=1, n_sell=1)
    households.set_goods_to_buy(np.array([[100.0]]))
    households.set_goods_to_sell(np.array([0.0]))
    households.set_prices(np.array([0.0]))

    _clear({"GBR": [firms, households]}, n_industries=1, temperature=2.0)

    assert firms.transactor_buyer_states["Real Amount bought"][0, 0] == 1.0
    assert firms.transactor_buyer_states["Nominal Amount spent"][0, 0] == 1.0
    assert households.transactor_buyer_states["Real Amount bought"][0, 0] == 0.0
    assert firms.transactor_seller_states["Real Amount sold"][0] == 1.0


def test_buyer_spending_matches_seller_revenue_and_cheap_sellers_sell_more():
    sellers = _agent("GBR", ValueType.NONE, ValueType.REAL, 0, n_buy=1, n_sell=2)
    sellers.set_goods_to_buy(np.zeros((1, 1)))
    sellers.set_goods_to_sell(np.array([500.0, 500.0]))
    sellers.set_prices(np.array([1.0, 4.0]))
    sellers.set_seller_industries(np.array([0, 0]))
    sellers.set_maximum_excess_demand(np.array([0.0, 0.0]))

    households = _agent("GBR", ValueType.NOMINAL, ValueType.NONE, 0, n_buy=200, n_sell=1)
    households.set_goods_to_buy(np.full((200, 1), 1.0))
    households.set_goods_to_sell(np.zeros(1))
    households.set_prices(np.zeros(1))

    _clear({"GBR": [sellers, households]}, n_industries=1, temperature=2.0)

    sold = sellers.transactor_seller_states["Real Amount sold"]
    spent = households.transactor_buyer_states["Nominal Amount spent"].sum()
    revenue = sellers.transactor_seller_states["Prices"] @ sold
    assert np.isclose(spent, 200.0)
    assert np.isclose(spent, revenue)
    assert sold[0] > sold[1]


def test_industries_are_cleared_separately():
    firms = _agent("GBR", ValueType.REAL, ValueType.REAL, 1, n_buy=1, n_sell=2, n_industries=2)
    firms.set_goods_to_buy(np.array([[1.0, 3.0]]))
    firms.set_goods_to_sell(np.array([1.0, 3.0]))
    firms.set_prices(np.array([2.0, 5.0]))
    firms.set_seller_industries(np.array([0, 1]))
    firms.set_maximum_excess_demand(np.array([0.0, 0.0]))

    _clear({"GBR": [firms]}, n_industries=2, temperature=2.0)

    bought = firms.transactor_buyer_states["Real Amount bought"][0]
    assert np.allclose(bought, [1.0, 3.0])
    assert np.allclose(firms.transactor_buyer_states["Nominal Amount spent"][0], [2.0, 15.0])
    assert np.allclose(firms.transactor_seller_states["Real Amount sold"], [1.0, 3.0])


def _sell_to_many(initial, price, stock, n_buyers, temperature, distribution, seed):
    """Sell to many unit buyers. Weights use initial production; stock can differ."""
    sellers = _agent("GBR", ValueType.NONE, ValueType.REAL, 0, n_buy=1, n_sell=len(initial))
    sellers.set_goods_to_buy(np.zeros((1, 1)))
    sellers.set_goods_to_sell(np.asarray(initial, dtype=np.float64))
    sellers.set_prices(np.asarray(price, dtype=np.float64))
    sellers.set_seller_industries(np.zeros(len(initial), dtype=np.int64))
    sellers.set_maximum_excess_demand(np.zeros(len(initial)))

    buyers = _agent("GBR", ValueType.REAL, ValueType.NONE, 0, n_buy=n_buyers, n_sell=1)
    buyers.set_goods_to_buy(np.ones((n_buyers, 1)))
    buyers.set_goods_to_sell(np.zeros(1))
    buyers.set_prices(np.zeros(1))

    participants = {"GBR": [sellers, buyers]}
    params = dict(GoodsMarketConfiguration().functions.clearing.parameters)
    params["price_temperature"] = temperature
    params["seller_selection_distribution_type"] = distribution
    clearer = FastZIGoodsMarketClearer(**params)
    for agents in participants.values():
        for agent in agents:
            agent.prepare()
    # prepare() copies initial production into stock. Put the offered stock back.
    sellers.transactor_seller_states["Remaining Goods"] = np.asarray(stock, dtype=np.float64)
    np.random.seed(seed)
    clearer.clear(
        goods_market_participants=participants,
        n_industries=1,
        default_origin_trade_proportions=np.zeros(1),
        default_destin_trade_proportions=np.zeros(1),
        buyer_priorities={},
        previous_supply_chain={0: {}},
        current_supply_chain={0: {}},
    )
    sold = sellers.transactor_seller_states["Real Amount sold"]
    assert sold.sum() == n_buyers
    return sold


def _assert_shares(sold, initial, price, temperature, distribution):
    expected = _expected_shares(initial, price, temperature, distribution)
    shares = sold / sold.sum()
    standard_error = np.sqrt(expected * (1.0 - expected) / sold.sum())
    gap = np.abs(shares - expected)
    limit = 6.0 * standard_error + 1.0 / sold.sum()
    assert np.all(gap <= limit), (shares, expected, gap, limit)


def test_additive_sale_shares_follow_production_and_price():
    initial = [9.0, 1.0]
    price = [0.0, 2.0]
    sold = _sell_to_many(
        initial, price, stock=[1e8, 1e8], n_buyers=8000, temperature=2.0, distribution="additive", seed=11
    )
    _assert_shares(sold, initial, price, 2.0, "additive")


def test_multiplicative_sale_shares_follow_the_product_of_weights():
    initial = [9.0, 1.0]
    price = [0.0, 2.0]
    sold = _sell_to_many(
        initial, price, stock=[1e8, 1e8], n_buyers=8000, temperature=2.0, distribution="multiplicative", seed=12
    )
    _assert_shares(sold, initial, price, 2.0, "multiplicative")


def test_additive_seller_with_no_initial_production_is_still_drawn_on_price():
    initial = [0.0, 10.0]
    price = [0.0, 2.0]
    sold = _sell_to_many(
        initial, price, stock=[1e8, 1e8], n_buyers=8000, temperature=2.0, distribution="additive", seed=13
    )
    _assert_shares(sold, initial, price, 2.0, "additive")


def test_multiplicative_seller_with_no_initial_production_sells_nothing():
    sold = _sell_to_many(
        [0.0, 10.0],
        [1.0, 1.0],
        stock=[1e8, 1e8],
        n_buyers=4000,
        temperature=0.0,
        distribution="multiplicative",
        seed=14,
    )
    assert sold[0] == 0.0
    assert sold[1] == 4000.0


def test_sellers_with_no_initial_production_are_drawn_on_price():
    initial = [0.0, 0.0]
    price = [0.0, 2.0]
    sold = _sell_to_many(
        initial, price, stock=[1e8, 1e8], n_buyers=8000, temperature=2.0, distribution="multiplicative", seed=15
    )
    _assert_shares(sold, initial, price, 2.0, "multiplicative")


def test_weights_follow_initial_production_until_a_seller_stocks_out():
    sold = _sell_to_many(
        [500.0, 500.0],
        [1.0, 1.0],
        stock=[100.0, 10000.0],
        n_buyers=400,
        temperature=2.0,
        distribution="additive",
        seed=16,
    )
    assert sold[0] == 100.0
    assert sold[1] == 300.0


def test_rest_of_world_sale_is_recorded_on_buyer_and_seller():
    seller = _agent("ROW", ValueType.NONE, ValueType.REAL, 0, n_buy=1, n_sell=1)
    seller.set_goods_to_buy(np.zeros((1, 1)))
    seller.set_goods_to_sell(np.array([4.0]))
    seller.set_prices(np.array([2.0]))
    seller.set_seller_industries(np.array([0]))
    seller.set_maximum_excess_demand(np.array([0.0]))

    buyer = _agent("GBR", ValueType.REAL, ValueType.NONE, 0, n_buy=1, n_sell=1)
    buyer.set_goods_to_buy(np.array([[4.0]]))
    buyer.set_goods_to_sell(np.zeros(1))
    buyer.set_prices(np.zeros(1))

    _clear({"GBR": [buyer], "ROW": [seller]}, n_industries=1, temperature=2.0)

    assert buyer.transactor_buyer_states["Real Amount bought from ROW"][0, 0] == 4.0
    assert buyer.transactor_buyer_states["Nominal Amount spent on Goods from ROW"][0, 0] == 8.0
    assert seller.transactor_seller_states["Real Amount sold to GBR"][0] == 4.0
    assert buyer.transactor_buyer_states["Remaining Goods"][0, 0] == 0.0
    assert seller.transactor_seller_states["Remaining Goods"][0] == 0.0


def test_second_clear_reuses_the_excess_goods_array():
    buyer = _agent("GBR", ValueType.REAL, ValueType.NONE, 0, n_buy=1, n_sell=1)
    buyer.set_goods_to_buy(np.array([[1.0]]))
    buyer.set_goods_to_sell(np.zeros(1))
    buyer.set_prices(np.zeros(1))

    seller = _agent("GBR", ValueType.NONE, ValueType.REAL, 0, n_buy=1, n_sell=1)
    seller.set_goods_to_buy(np.zeros((1, 1)))
    seller.set_goods_to_sell(np.array([1.0]))
    seller.set_prices(np.array([1.0]))
    seller.set_seller_industries(np.array([0]))
    seller.set_maximum_excess_demand(np.array([0.0]))

    participants = {"GBR": [buyer, seller]}
    _clear(participants, n_industries=1, temperature=2.0)
    excess = buyer.transactor_buyer_states["Remaining Excess Goods"]

    _clear(participants, n_industries=1, temperature=2.0)

    assert buyer.transactor_buyer_states["Remaining Excess Goods"] is excess
    assert np.array_equal(excess, buyer.transactor_buyer_states["Remaining Goods"])


def test_rounding_updates_market_arrays_in_place():
    from macromodel.markets.goods_market.func.lib_default import clean_rounding_errors

    buyer = _agent("GBR", ValueType.REAL, ValueType.NONE, 0, n_buy=1, n_sell=1)
    buyer.set_goods_to_buy(np.array([[0.0]]))
    buyer.set_goods_to_sell(np.zeros(1))
    buyer.set_prices(np.zeros(1))
    buyer.prepare()
    remaining = buyer.transactor_buyer_states["Remaining Goods"]
    remaining[0, 0] = 1.2345678901234567e-13

    clean_rounding_errors({"GBR": [buyer]})

    assert buyer.transactor_buyer_states["Remaining Goods"] is remaining
    assert remaining[0, 0] == 0.0
