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


def _clear(participants, n_industries, temperature):
    params = dict(GoodsMarketConfiguration().functions.clearing.parameters)
    params["price_temperature"] = temperature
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
