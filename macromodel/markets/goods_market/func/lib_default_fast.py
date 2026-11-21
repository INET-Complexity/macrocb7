"""Compiled clearing for FastZIGoodsMarketClearer.

Buyers are drawn uniformly from those who still want goods, with priority-1
buyers served first. A seller is drawn from the configured mix of initial
production and exp(-price_temperature * price). Those two ingredients are fixed
for the clear: additive draws pick production or price with equal probability,
and multiplicative draws use their product. A seller who stocks out is removed
from the distributions. The trade size is the minimum of the buyer's demand
and the seller's stock.

Industries do not share stock, so they are cleared on one shared thread pool.
Set MACROMODEL_CLEARING_THREADS to cap that pool (use 1 when each process is
already one Monte Carlo draw).
"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from macromodel.markets.goods_market.value_type import ValueType

_executor = None
_executor_lock = threading.Lock()
_compiled = False


def _thread_budget():
    configured = os.environ.get("MACROMODEL_CLEARING_THREADS")
    if configured:
        try:
            return max(1, int(configured))
        except ValueError:
            pass
    return max(1, os.cpu_count() or 1)


def _shared_executor():
    global _executor
    if _executor is not None:
        return _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=_thread_budget())
    return _executor


@njit(cache=True, nogil=True)
def _uniform(state):
    state[0] = np.uint64(state[0] * np.uint64(6364136223846793005) + np.uint64(1442695040888963407))
    return np.float64(state[0] >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True, nogil=True)
def _exp_weight(price, temperature):
    expo = -temperature * price
    if expo > 700.0:
        expo = 700.0
    elif expo < -700.0:
        expo = -700.0
    return np.exp(expo)


@njit(cache=True, nogil=True)
def _fenwick_add(bit, index, delta):
    i = np.int64(index + 1)
    n = bit.shape[0]
    while i < n:
        bit[i] += delta
        i += i & -i


@njit(cache=True, nogil=True)
def _fenwick_prefix(bit, index):
    i = np.int64(index + 1)
    total = 0.0
    while i > 0:
        total += bit[i]
        i -= i & -i
    return total


@njit(cache=True, nogil=True)
def _fenwick_find(bit, target):
    """Smallest seller whose inclusive prefix reaches target."""
    n = bit.shape[0] - 1
    idx = 0
    step = 1
    while step << 1 <= n:
        step <<= 1
    while step > 0:
        nxt = idx + step
        if nxt <= n and bit[nxt] < target:
            idx = nxt
            target -= bit[nxt]
        step >>= 1
    if idx >= n:
        return n - 1
    return idx


@njit(cache=True, nogil=True)
def _living(alive, found):
    if alive[found] == 1:
        return found
    n = alive.shape[0]
    j = found + 1
    while j < n:
        if alive[j] == 1:
            return j
        j += 1
    j = 0
    while j < found:
        if alive[j] == 1:
            return j
        j += 1
    return found


@njit(cache=True, nogil=True)
def _sample_tree(bit, alive, state):
    total = _fenwick_prefix(bit, bit.shape[0] - 2)
    if total <= 0.0:
        return -1
    draw = _uniform(state) * total
    if draw <= 0.0:
        draw = total
    return _living(alive, _fenwick_find(bit, draw))


@njit(cache=True, nogil=True)
def _reset_sellers(
    stock, initial, price_w, alive, zero_pos, zeros, prod_bit, price_bit, qw_bit, count_bit, totals, counts
):
    """Load sellers who still hold stock. totals is production, price, product."""
    prod_bit[:] = 0.0
    price_bit[:] = 0.0
    qw_bit[:] = 0.0
    count_bit[:] = 0.0
    totals[0] = 0.0
    totals[1] = 0.0
    totals[2] = 0.0
    counts[0] = 0
    counts[1] = 0
    n_sellers = stock.shape[0]
    for j in range(n_sellers):
        alive[j] = 0
        zero_pos[j] = -1
        if stock[j] <= 0.0:
            continue
        alive[j] = 1
        counts[0] += 1
        _fenwick_add(price_bit, j, price_w[j])
        totals[1] += price_w[j]
        _fenwick_add(count_bit, j, 1.0)
        product = initial[j] * price_w[j]
        if initial[j] > 0.0:
            _fenwick_add(prod_bit, j, initial[j])
            totals[0] += initial[j]
        if initial[j] > 0.0 and product > 0.0:
            _fenwick_add(qw_bit, j, product)
            totals[2] += product
        else:
            zeros[counts[1]] = j
            zero_pos[j] = counts[1]
            counts[1] += 1


@njit(cache=True, nogil=True)
def _deactivate(si, initial, price_w, alive, zero_pos, zeros, prod_bit, price_bit, qw_bit, count_bit, totals, counts):
    if alive[si] == 0:
        return
    alive[si] = 0
    _fenwick_add(price_bit, si, -price_w[si])
    totals[1] -= price_w[si]
    if initial[si] > 0.0:
        _fenwick_add(prod_bit, si, -initial[si])
        totals[0] -= initial[si]
        product = initial[si] * price_w[si]
        if product > 0.0:
            _fenwick_add(qw_bit, si, -product)
            totals[2] -= product
    position = zero_pos[si]
    if position >= 0:
        last = counts[1] - 1
        moved = zeros[last]
        zeros[position] = moved
        zero_pos[moved] = position
        zero_pos[si] = -1
        counts[1] = last
    _fenwick_add(count_bit, si, -1.0)
    counts[0] -= 1


@njit(cache=True, nogil=True)
def _sample_seller(
    multiplicative,
    prod_bit,
    price_bit,
    qw_bit,
    count_bit,
    alive,
    zeros,
    totals,
    counts,
    state,
):
    """Draw one seller. Additive is an equal mixture; multiplicative is the product."""
    prod_sum = totals[0]
    price_sum = totals[1]
    if multiplicative == 1:
        if prod_sum <= 0.0 or price_sum <= 0.0:
            tree = price_bit if price_sum > 0.0 else count_bit
            return _sample_tree(tree, alive, state)
        n_zero = counts[1]
        mass_pos = totals[2] / (prod_sum * price_sum)
        draw = _uniform(state) * (mass_pos + n_zero * 1e-20)
        if n_zero > 0 and draw >= mass_pos:
            slot = int((draw - mass_pos) / 1e-20)
            if slot < 0:
                slot = 0
            elif slot >= n_zero:
                slot = n_zero - 1
            return zeros[slot]
        raw = draw * prod_sum * price_sum
        if raw <= 0.0 or raw > totals[2]:
            raw = totals[2]
        return _living(alive, _fenwick_find(qw_bit, raw))
    if _uniform(state) < 0.5:
        tree = prod_bit if prod_sum > 0.0 else count_bit
    else:
        tree = price_bit if price_sum > 0.0 else count_bit
    found = _sample_tree(tree, alive, state)
    if found < 0:
        found = _sample_tree(count_bit, alive, state)
    return found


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
    price_w = np.empty(n_sellers, dtype=np.float64)
    for j in range(n_sellers):
        price_w[j] = _exp_weight(price[j], temperature)
    alive = np.zeros(n_sellers, dtype=np.uint8)
    zero_pos = np.empty(n_sellers, dtype=np.int64)
    zeros = np.empty(n_sellers, dtype=np.int64)
    prod_bit = np.zeros(n_sellers + 1, dtype=np.float64)
    price_bit = np.zeros(n_sellers + 1, dtype=np.float64)
    qw_bit = np.zeros(n_sellers + 1, dtype=np.float64)
    count_bit = np.zeros(n_sellers + 1, dtype=np.float64)
    totals = np.zeros(3, dtype=np.float64)
    counts = np.zeros(2, dtype=np.int64)

    for phase in range(2):
        n_active_b = 0
        for i in range(n_buyers):
            chosen = priority[i] == 1 if phase == 0 else priority[i] != 1
            if chosen and demand[i] > 0.0:
                active_b[n_active_b] = i
                n_active_b += 1
        _reset_sellers(
            stock, initial, price_w, alive, zero_pos, zeros, prod_bit, price_bit, qw_bit, count_bit, totals, counts
        )
        if n_active_b == 0 or counts[0] == 0:
            continue
        steps = 0
        guard = 2 * (n_active_b + counts[0])
        while n_active_b > 0 and counts[0] > 0 and steps < guard:
            steps += 1
            buyer_pos = int(_uniform(state) * n_active_b)
            if buyer_pos >= n_active_b:
                buyer_pos = n_active_b - 1
            bi = active_b[buyer_pos]
            si = _sample_seller(
                multiplicative, prod_bit, price_bit, qw_bit, count_bit, alive, zeros, totals, counts, state
            )
            if si < 0:
                break
            unit_price = price[si]
            if is_nominal[bi] == 1:
                if unit_price <= 0.0:
                    _deactivate(
                        si,
                        initial,
                        price_w,
                        alive,
                        zero_pos,
                        zeros,
                        prod_bit,
                        price_bit,
                        qw_bit,
                        count_bit,
                        totals,
                        counts,
                    )
                    continue
                real = demand[bi] / unit_price
            else:
                real = demand[bi]
            if real > stock[si]:
                real = stock[si]
            if real <= 1e-15:
                if stock[si] <= 1e-12:
                    _deactivate(
                        si,
                        initial,
                        price_w,
                        alive,
                        zero_pos,
                        zeros,
                        prod_bit,
                        price_bit,
                        qw_bit,
                        count_bit,
                        totals,
                        counts,
                    )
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
                _deactivate(
                    si, initial, price_w, alive, zero_pos, zeros, prod_bit, price_bit, qw_bit, count_bit, totals, counts
                )
            if buyer_done:
                n_active_b = _drop(active_b, buyer_pos, n_active_b)


def _ensure_compiled():
    global _compiled
    if _compiled:
        return
    empty_f = np.zeros(0, dtype=np.float64)
    empty_i = np.zeros(0, dtype=np.int64)
    empty_u = np.zeros(0, dtype=np.uint8)
    empty_2 = np.zeros((0, 1), dtype=np.float64)
    clear_industry(
        empty_f,
        empty_u,
        empty_u,
        empty_i,
        empty_f,
        empty_f,
        empty_f,
        empty_i,
        empty_2,
        empty_2,
        empty_2,
        np.float64(1.0),
        np.uint8(0),
        np.uint64(1),
    )
    _compiled = True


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
    stock = packed["stock"][seller_order]
    initial = packed["initial"][seller_order]
    price = packed["price"][seller_order]
    seller_country = packed["seller_country"][seller_order]

    n_countries = len(countries)
    bought_from = np.zeros((demand.shape[0], n_countries))
    spent_on = np.zeros((demand.shape[0], n_countries))
    sold_to = np.zeros((stock.shape[0], n_countries))
    multiplicative = np.uint8(1 if distribution_type == "multiplicative" else 0)
    seeds = np.random.randint(1, np.iinfo(np.int32).max, size=n_industries).astype(np.uint64)
    temperature = np.float64(price_temperature)

    _ensure_compiled()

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
    if len(industries) > 1 and _thread_budget() > 1:
        list(_shared_executor().map(run, industries))
    else:
        for industry in industries:
            run(industry)

    np.clip(demand, 0.0, None, out=demand)
    np.clip(stock, 0.0, None, out=stock)
    _write_buyers(
        packed["buyer_slices"],
        packed["buyer_rows"],
        packed["buyer_industry"],
        _scatter_back(demand, buyer_order),
        _scatter_back(bought_from, buyer_order),
        _scatter_back(spent_on, buyer_order),
        countries,
    )
    _write_sellers(
        packed["seller_slices"],
        packed["seller_rows"],
        _scatter_back(stock, seller_order),
        _scatter_back(sold_to, seller_order),
        countries,
    )


def _pack(goods_market_participants, countries, n_industries):
    country_index = {name: i for i, name in enumerate(countries)}
    demand, is_nominal, priority, buyer_country, buyer_industry, buyer_rows = [], [], [], [], [], []
    stock, initial, price, seller_country, seller_industry, seller_rows = [], [], [], [], [], []
    buyer_slices, seller_slices = [], []
    buyer_at = seller_at = 0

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
                        buyer_industry.append(cols.astype(np.int64, copy=False))
                        buyer_rows.append(rows.astype(np.int64, copy=False))
                        buyer_slices.append((agent, buyer_at, buyer_at + len(rows)))
                        buyer_at += len(rows)
            sellers = agent.transactor_seller_states
            if sellers.get("Value Type", ValueType.NONE) == ValueType.REAL and "Remaining Goods" in sellers:
                held = np.asarray(sellers["Remaining Goods"], dtype=np.float64)
                industries = np.asarray(sellers["Industries"])
                chosen = np.flatnonzero((held > 0.0) & (industries >= 0) & (industries < n_industries))
                if len(chosen):
                    stock.append(held[chosen])
                    initial.append(np.asarray(sellers["Initial Goods"], dtype=np.float64)[chosen])
                    price.append(np.asarray(sellers["Prices"], dtype=np.float64)[chosen])
                    seller_country.append(np.full(len(chosen), ci, dtype=np.int64))
                    seller_industry.append(industries[chosen].astype(np.int64, copy=False))
                    seller_rows.append(chosen.astype(np.int64, copy=False))
                    seller_slices.append((agent, seller_at, seller_at + len(chosen)))
                    seller_at += len(chosen)

    if buyer_at == 0 or seller_at == 0:
        return None
    return {
        "demand": np.concatenate(demand),
        "is_nominal": np.concatenate(is_nominal),
        "priority": np.concatenate(priority),
        "buyer_country": np.concatenate(buyer_country),
        "buyer_industry": np.concatenate(buyer_industry),
        "buyer_rows": np.concatenate(buyer_rows),
        "buyer_slices": buyer_slices,
        "stock": np.concatenate(stock),
        "initial": np.concatenate(initial),
        "price": np.concatenate(price),
        "seller_country": np.concatenate(seller_country),
        "seller_industry": np.concatenate(seller_industry),
        "seller_rows": np.concatenate(seller_rows),
        "seller_slices": seller_slices,
    }


def _group(industry, n_industries):
    order = np.argsort(industry, kind="mergesort")
    counts = np.bincount(industry, minlength=n_industries)
    starts = np.zeros(n_industries + 1, dtype=np.int64)
    starts[1:] = np.cumsum(counts)
    return order, starts


def _scatter_back(sorted_values, order):
    original = np.empty_like(sorted_values)
    original[order] = sorted_values
    return original


def _write_buyers(slices, rows, industry, demand, bought_from, spent_on, countries):
    for agent, start, end in slices:
        row = rows[start:end]
        col = industry[start:end]
        bought = bought_from[start:end]
        spent = spent_on[start:end]
        state = agent.transactor_buyer_states
        state["Remaining Goods"][row, col] = demand[start:end]
        state["Real Amount bought"][row, col] += bought.sum(axis=1)
        state["Nominal Amount spent"][row, col] += spent.sum(axis=1)
        for country_i, name in enumerate(countries):
            state["Real Amount bought from " + name][row, col] += bought[:, country_i]
            state["Nominal Amount spent on Goods from " + name][row, col] += spent[:, country_i]


def _write_sellers(slices, rows, stock, sold_to, countries):
    for agent, start, end in slices:
        row = rows[start:end]
        sold = sold_to[start:end]
        state = agent.transactor_seller_states
        state["Remaining Goods"][row] = stock[start:end]
        state["Real Amount sold"][row] += sold.sum(axis=1)
        for country_i, name in enumerate(countries):
            state["Real Amount sold to " + name][row] += sold[:, country_i]
