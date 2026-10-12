"""Liquidation of a bankrupt firm's real assets.

A failed firm sells its inventory, intermediate-input stocks, and capital
stocks to other firms that have deposits to pay with. Buyers pay in proportion
to those deposits and receive the same fraction of the goods. Anything the
buyers cannot pay for is scrapped.

The cash is then applied to creditor claims in absolute priority: the firm's
overdraft at its house bank, then outstanding loans pro rata by principal.
The returned amounts are the claims that remain unpaid.
"""

import numpy as np


def sell_firm_assets(
    firm_id: int,
    firm_industry: int,
    industries: np.ndarray,
    deposits: np.ndarray,
    inventory: np.ndarray,
    firm_prices: np.ndarray,
    good_prices: np.ndarray,
    intermediate_stock: np.ndarray,
    capital_stock: np.ndarray,
    can_buy: np.ndarray,
) -> float:
    """Sell one firm's real assets and return the cash raised.

    Finished goods go onto a buyer's own inventory when the buyer produces
    that industry, and into its intermediate-input stock otherwise. Input
    and capital stocks stay in those stocks. The seller's real assets are
    cleared either way.

    Args:
        firm_id: Firm being liquidated.
        firm_industry: Industry index of that firm.
        industries: Industry index of every firm.
        deposits: Deposit balances, updated in place for buyers.
        inventory: Finished-goods inventories, updated in place.
        firm_prices: Each firm's own output price, used to value its inventory.
        good_prices: Current price of each industry's good.
        intermediate_stock: Intermediate-input stocks, updated in place.
        capital_stock: Capital-input stocks, updated in place.
        can_buy: Firms allowed to buy. The firm being sold is excluded.

    Returns:
        Cash paid by buyers. This is the estate available for creditors.
    """
    sale_value = float(
        inventory[firm_id] * firm_prices[firm_id]
        + np.dot(intermediate_stock[firm_id], good_prices)
        + np.dot(capital_stock[firm_id], good_prices)
    )
    sale_value = max(sale_value, 0.0)

    buyers = np.where(can_buy & (deposits > 0.0))[0]
    buyers = buyers[buyers != firm_id]
    capacity = float(deposits[buyers].sum()) if buyers.size else 0.0
    cash = min(sale_value, capacity)

    if cash > 0.0 and sale_value > 0.0:
        weights = deposits[buyers] / capacity
        fraction = cash / sale_value
        sold_inventory = inventory[firm_id] * fraction
        sold_intermediate = intermediate_stock[firm_id] * fraction
        sold_capital = capital_stock[firm_id] * fraction

        deposits[buyers] -= weights * cash
        deposits[buyers] = np.maximum(deposits[buyers], 0.0)

        if sold_inventory > 0.0:
            inventory_share = sold_inventory * weights
            same_industry = industries[buyers] == firm_industry
            if np.any(same_industry):
                inventory[buyers[same_industry]] += inventory_share[same_industry]
            others = ~same_industry
            if np.any(others):
                intermediate_stock[buyers[others], firm_industry] += inventory_share[others]

        intermediate_stock[buyers] += weights[:, None] * sold_intermediate
        capital_stock[buyers] += weights[:, None] * sold_capital

    inventory[firm_id] = 0.0
    intermediate_stock[firm_id] = 0.0
    capital_stock[firm_id] = 0.0
    return cash


def creditor_losses(
    cash: float,
    overdraft: float,
    loan_principal_by_bank: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Apply liquidation cash to claims and return the unpaid amounts.

    The house-bank overdraft is paid first. Any cash left is split across
    banks in proportion to the principal they are owed.

    Args:
        cash: Proceeds available to creditors.
        overdraft: Amount the firm owes its house bank on a negative deposit.
        loan_principal_by_bank: Outstanding short-term plus long-term principal
            owed to each bank.

    Returns:
        Unpaid overdraft, and unpaid loan principal by bank.
    """
    overdraft = max(float(overdraft), 0.0)
    paid_overdraft = min(max(cash, 0.0), overdraft)
    unpaid_overdraft = overdraft - paid_overdraft
    remaining = max(cash, 0.0) - paid_overdraft

    principal = np.maximum(np.asarray(loan_principal_by_bank, dtype=float), 0.0)
    total_principal = float(principal.sum())
    if total_principal <= 0.0:
        unpaid_loans = np.zeros_like(principal)
    else:
        paid_fraction = min(remaining, total_principal) / total_principal
        unpaid_loans = principal * (1.0 - paid_fraction)
    return unpaid_overdraft, unpaid_loans
