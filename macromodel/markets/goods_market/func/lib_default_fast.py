"""Compiled clearing for FastZIGoodsMarketClearer.

Buyers are drawn uniformly from those who still want goods, with priority-1
buyers served first. A seller is drawn with probability proportional to the
configured mix of its initial production and exp(-price_temperature * price).
The trade size is the minimum of the buyer's demand and the seller's stock.
Seller weights are rebuilt only when a seller stocks out. Industries do not
share stock, so they are cleared in parallel.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from macromodel.markets.goods_market.value_type import ValueType


@njit(cache=True, nogil=True)
def _uniform(state):
    state[0] = np.uint64(state[0] * np.uint64(6364136223846793005) + np.uint64(1442695040888963407))
    return np.float64(state[0] >> np.uint64(11)) / np.float64(9007199254740992.0)


@njit(cache=True, nogil=True)
def _rebuild_cdf(active_s, n_active, initial, price, temperature, multiplicative, cdf):
    prod_sum = 0.0
    for k in range(n_active):
        prod_sum += initial[active_s[k]]
    price_w = np.empty(n_active, dtype=np.float64)
    price_sum = 0.0
    for k in range(n_active):
        expo = -temperature * price[active_s[k]]
        if expo > 700.0:
            expo = 700.0
        elif expo < -700.0:
            expo = -700.0
        weight = np.exp(expo)
        price_w[k] = weight
        price_sum += weight
    total = 0.0
    for k in range(n_active):
        prod = 1.0 / n_active if prod_sum <= 0.0 else initial[active_s[k]] / prod_sum
        p_weight = 1.0 / n_active if price_sum <= 0.0 else price_w[k] / price_sum
        weight = prod * p_weight if multiplicative == 1 else 0.5 * (prod + p_weight)
        if weight <= 0.0:
            weight = 1e-20
        total += weight
        cdf[k] = total
    return total


@njit(cache=True, nogil=True)
def _sample_cdf(cdf, n_active, target):
    lo = 0
    hi = n_active - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _drop(active, position, n_active):
    active[position] = active[n_active - 1]
    return n_active - 1


@njit(cache=True, nogil=True)
def clear_industry(
    demand,
    is_nominal,
    priority,
    buyer_country,
    stock,
    initial,
    price,
    seller_country,
    bought_from,
    spent_on,
    sold_to,
    temperature,
    multiplicative,
    seed,
):
    """Clear one industry in place. Each successful trade exhausts the buyer or the seller."""
    n_buyers = demand.shape[0]
    n_sellers = stock.shape[0]
    if n_buyers == 0 or n_sellers == 0:
        return
    state = np.empty(1, dtype=np.uint64)
    state[0] = np.uint64(seed)
    active_b = np.empty(n_buyers, dtype=np.int64)
    active_s = np.empty(n_sellers, dtype=np.int64)
    cdf = np.empty(n_sellers, dtype=np.float64)

    for phase in range(2):
        n_active_b = 0
        for i in range(n_buyers):
            take = priority[i] == 1 if phase == 0 else priority[i] != 1
            if take and demand[i] > 0.0:
                active_b[n_active_b] = i
                n_active_b += 1
        n_active_s = 0
        for j in range(n_sellers):
            if stock[j] > 0.0:
                active_s[n_active_s] = j
                n_active_s += 1
        if n_active_b == 0 or n_active_s == 0:
            continue
        weights_valid = False
        steps = 0
        guard = 2 * (n_active_b + n_active_s)
        while n_active_b > 0 and n_active_s > 0 and steps < guard:
            steps += 1
            if not weights_valid:
                _rebuild_cdf(active_s, n_active_s, initial, price, temperature, multiplicative, cdf)
                weights_valid = True
            buyer_pos = int(_uniform(state) * n_active_b)
            if buyer_pos >= n_active_b:
                buyer_pos = n_active_b - 1
            bi = active_b[buyer_pos]
            seller_pos = _sample_cdf(cdf, n_active_s, _uniform(state) * cdf[n_active_s - 1])
            si = active_s[seller_pos]
            unit_price = price[si]
            if is_nominal[bi] == 1:
                if unit_price <= 0.0:
                    n_active_s = _drop(active_s, seller_pos, n_active_s)
                    weights_valid = False
                    continue
                real = demand[bi] / unit_price
            else:
                real = demand[bi]
            if real > stock[si]:
                real = stock[si]
            if real <= 1e-15:
                if stock[si] <= 1e-12:
                    n_active_s = _drop(active_s, seller_pos, n_active_s)
                    weights_valid = False
                else:
                    n_active_b = _drop(active_b, buyer_pos, n_active_b)
                    demand[bi] = 0.0
                continue
            stock[si] -= real
            seller_done = stock[si] <= 1e-12
            if seller_done:
                real += stock[si]
                stock[si] = 0.0
            money = real * unit_price
            if is_nominal[bi] == 1:
                demand[bi] -= money
            else:
                demand[bi] -= real
            buyer_done = demand[bi] <= 1e-12
            if buyer_done:
                demand[bi] = 0.0
            sold_to[si, buyer_country[bi]] += real
            bought_from[bi, seller_country[si]] += real
            spent_on[bi, seller_country[si]] += money
            if seller_done:
                n_active_s = _drop(active_s, seller_pos, n_active_s)
                weights_valid = False
            if buyer_done:
                n_active_b = _drop(active_b, buyer_pos, n_active_b)


def clear_fast_zi_goods_market(
    goods_market_participants,
    n_industries,
    price_temperature,
    distribution_type,
):
    """Clear every industry and write sales back onto the participating agents."""
    if distribution_type not in ("additive", "multiplicative"):
        raise ValueError("Unknown distribution type", distribution_type)
    countries = list(goods_market_participants.keys())
    packed = _pack(goods_market_participants, countries, n_industries)
    if packed is None:
        return

    buyer_order, buyer_starts = _group(packed["buyer_industry"], n_industries)
    seller_order, seller_starts = _group(packed["seller_industry"], n_industries)
    demand = packed["demand"][buyer_order]
    is_nominal = packed["is_nominal"][buyer_order]
    priority = packed["priority"][buyer_order]
    buyer_country = packed["buyer_country"][buyer_order]
    buyer_refs = [packed["buyer_refs"][i] for i in buyer_order]
    stock = packed["stock"][seller_order]
    initial = packed["initial"][seller_order]
    price = packed["price"][seller_order]
    seller_country = packed["seller_country"][seller_order]
    seller_refs = [packed["seller_refs"][i] for i in seller_order]

    n_countries = len(countries)
    bought_from = np.zeros((demand.shape[0], n_countries))
    spent_on = np.zeros((demand.shape[0], n_countries))
    sold_to = np.zeros((stock.shape[0], n_countries))
    multiplicative = np.uint8(1 if distribution_type == "multiplicative" else 0)
    seeds = np.random.randint(1, np.iinfo(np.int32).max, size=n_industries).astype(np.uint64)
    temperature = np.float64(price_temperature)

    # Compile once before sharing the function across threads.
    clear_industry(
        demand[:0],
        is_nominal[:0],
        priority[:0],
        buyer_country[:0],
        stock[:0],
        initial[:0],
        price[:0],
        seller_country[:0],
        bought_from[:0],
        spent_on[:0],
        sold_to[:0],
        temperature,
        multiplicative,
        np.uint64(1),
    )

    def run(industry):
        b0 = int(buyer_starts[industry])
        b1 = int(buyer_starts[industry + 1])
        s0 = int(seller_starts[industry])
        s1 = int(seller_starts[industry + 1])
        if b0 == b1 or s0 == s1:
            return
        clear_industry(
            demand[b0:b1],
            is_nominal[b0:b1],
            priority[b0:b1],
            buyer_country[b0:b1],
            stock[s0:s1],
            initial[s0:s1],
            price[s0:s1],
            seller_country[s0:s1],
            bought_from[b0:b1],
            spent_on[b0:b1],
            sold_to[s0:s1],
            temperature,
            multiplicative,
            seeds[industry],
        )

    industries = [
        g
        for g in range(n_industries)
        if buyer_starts[g] < buyer_starts[g + 1] and seller_starts[g] < seller_starts[g + 1]
    ]
    workers = min(len(industries), os.cpu_count() or 1)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, industries))
    else:
        for industry in industries:
            run(industry)

    np.clip(demand, 0.0, None, out=demand)
    np.clip(stock, 0.0, None, out=stock)
    buyer_industry = np.empty(demand.shape[0], dtype=np.int64)
    for g in range(n_industries):
        buyer_industry[buyer_starts[g] : buyer_starts[g + 1]] = g
    _write_buyers(buyer_refs, buyer_industry, demand, bought_from, spent_on, countries)
    _write_sellers(seller_refs, stock, sold_to, countries)


def _pack(goods_market_participants, countries, n_industries):
    country_index = {name: i for i, name in enumerate(countries)}
    demand, is_nominal, priority, buyer_country, buyer_industry, buyer_refs = [], [], [], [], [], []
    stock, initial, price, seller_country, seller_industry, seller_refs = [], [], [], [], [], []

    for name, agents in goods_market_participants.items():
        ci = country_index[name]
        for agent in agents:
            buyers = agent.transactor_buyer_states
            if buyers.get("Value Type", ValueType.NONE) != ValueType.NONE and "Remaining Goods" in buyers:
                goods = np.asarray(buyers["Remaining Goods"], dtype=np.float64)
                if goods.ndim == 2 and goods.shape[1] >= n_industries:
                    rows, cols = np.nonzero(goods[:, :n_industries] > 0.0)
                    if len(rows):
                        demand.append(goods[rows, cols])
                        is_nominal.append(np.full(len(rows), buyers["Value Type"] == ValueType.NOMINAL, dtype=np.uint8))
                        priority.append(np.full(len(rows), buyers.get("Priority", 0) == 1, dtype=np.uint8))
                        buyer_country.append(np.full(len(rows), ci, dtype=np.int64))
                        buyer_industry.append(cols.astype(np.int64))
                        buyer_refs.extend((agent, int(row)) for row in rows)
            sellers = agent.transactor_seller_states
            if sellers.get("Value Type", ValueType.NONE) == ValueType.REAL and "Remaining Goods" in sellers:
                held = np.asarray(sellers["Remaining Goods"], dtype=np.float64)
                industries = np.asarray(sellers["Industries"])
                mask = (held > 0.0) & (industries >= 0) & (industries < n_industries)
                idx = np.flatnonzero(mask)
                if len(idx):
                    stock.append(held[idx])
                    initial.append(np.asarray(sellers["Initial Goods"], dtype=np.float64)[idx])
                    price.append(np.asarray(sellers["Prices"], dtype=np.float64)[idx])
                    seller_country.append(np.full(len(idx), ci, dtype=np.int64))
                    seller_industry.append(industries[idx].astype(np.int64))
                    seller_refs.extend((agent, int(row)) for row in idx)

    if not demand or not stock:
        return None
    return {
        "demand": np.concatenate(demand),
        "is_nominal": np.concatenate(is_nominal),
        "priority": np.concatenate(priority),
        "buyer_country": np.concatenate(buyer_country),
        "buyer_industry": np.concatenate(buyer_industry),
        "buyer_refs": buyer_refs,
        "stock": np.concatenate(stock),
        "initial": np.concatenate(initial),
        "price": np.concatenate(price),
        "seller_country": np.concatenate(seller_country),
        "seller_industry": np.concatenate(seller_industry),
        "seller_refs": seller_refs,
    }


def _group(industry, n_industries):
    order = np.argsort(industry, kind="mergesort")
    counts = np.bincount(industry, minlength=n_industries)
    starts = np.zeros(n_industries + 1, dtype=np.int64)
    starts[1:] = np.cumsum(counts)
    return order, starts


def _write_grouped(refs, assign):
    groups = {}
    for index, (agent, row) in enumerate(refs):
        groups.setdefault(id(agent), (agent, []))[1].append((index, row))
    for agent, pairs in groups.values():
        indices = np.array([index for index, _ in pairs], dtype=np.int64)
        rows = np.array([row for _, row in pairs], dtype=np.int64)
        assign(agent, indices, rows)


def _write_buyers(refs, industry, demand, bought_from, spent_on, countries):
    def assign(agent, indices, rows):
        cols = industry[indices]
        state = agent.transactor_buyer_states
        state["Remaining Goods"][rows, cols] = demand[indices]
        state["Real Amount bought"][rows, cols] += bought_from[indices].sum(axis=1)
        state["Nominal Amount spent"][rows, cols] += spent_on[indices].sum(axis=1)
        for country_i, name in enumerate(countries):
            state["Real Amount bought from " + name][rows, cols] += bought_from[indices, country_i]
            state["Nominal Amount spent on Goods from " + name][rows, cols] += spent_on[indices, country_i]

    _write_grouped(refs, assign)


def _write_sellers(refs, stock, sold_to, countries):
    def assign(agent, indices, rows):
        state = agent.transactor_seller_states
        state["Remaining Goods"][rows] = stock[indices]
        state["Real Amount sold"][rows] += sold_to[indices].sum(axis=1)
        for country_i, name in enumerate(countries):
            state["Real Amount sold to " + name][rows] += sold_to[indices, country_i]

    _write_grouped(refs, assign)
