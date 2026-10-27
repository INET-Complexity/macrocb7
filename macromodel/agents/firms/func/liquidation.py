"""Restructuring of an insolvent firm.

The firm stays in its industry. Its loans are written off. Its inventory is
removed, and creditors are paid 80 percent of that inventory's market value.
The unpaid part of their claims is a bank loss.

Five percent of the workforce is laid off. Productive capital is liquidated
only when demand for the firm's sector has fallen in every quarter of the past two years,
in which case 30 percent of the capital stock is removed.
"""

import numpy as np

# Define the parameters for restructuring insolvent firms.
DEMAND_WINDOW_QUARTERS = 8  # Two years of quarterly sector demand
CREDIT_BAN_QUARTERS = 8  # Two years during which a restructured firm cannot borrow
LABOUR_RESTRUCTURING_FRACTION = 0.05  # The percentage of workforce laid off
CAPITAL_LIQUIDATION_IF_DEMAND_FALLING = 0.30  # The percentage of liquidated capital assets in thin market conditions
INVENTORY_RECOVERY_FRACTION = 0.80  # Share of inventory market value paid to creditors


def sector_demand_consistently_falling(
    demand_history: list[np.ndarray],
    industries: np.ndarray,
    n_industries: int,
    n_quarters: int = DEMAND_WINDOW_QUARTERS,
) -> np.ndarray:
    """Check whether the industry's demand fell in every quarter of the window.

    ``demand_history`` is firm-level realised demand, the oldest first. Sector
    demand is the sum across firms in that industry. The window is the last
    ``n_quarters`` observations.
    """
    falling = np.zeros(n_industries, dtype=bool)  # demand_history is the full list of firm-demand arrays
    if len(demand_history) < n_quarters or n_industries <= 0:  # Check that a sufficient number of quarters is available
        return falling

    window = np.vstack(demand_history[-n_quarters:])  # Keep only the most recent quarters
    industries = np.asarray(industries)
    valid = (industries >= 0) & (industries < n_industries)
    if not np.any(valid):
        return falling

    # Sum firm demand by industry for each of the eight quarters in one pass
    idx = industries[valid].astype(np.intp, copy=False)
    weights = np.ascontiguousarray(window[:, valid], dtype=float)
    offsets = (np.arange(n_quarters, dtype=np.intp) * n_industries)[:, None]
    sector_demand = np.bincount(
        (offsets + idx[None, :]).ravel(),
        weights=weights.ravel(),
        minlength=n_quarters * n_industries,
    ).reshape(n_quarters, n_industries)
    # Record True if demand is falling in each of the eight quarters
    falling[:] = np.all(np.diff(sector_demand, axis=0) < 0.0, axis=0)
    return falling


def recently_restructured(
    is_insolvent_history: list[np.ndarray],
    n_firms: int,
    n_quarters: int = CREDIT_BAN_QUARTERS,
) -> np.ndarray:
    """Firms restructured in any of the last ``n_quarters`` recorded periods.

    ``is_insolvent_history`` is oldest first. Each entry is 1 for a firm that
    was restructured in that period and 0 otherwise. A firm is barred from new
    borrowing when any of the last eight quarters, two years, is 1.
    """
    barred = np.zeros(n_firms, dtype=bool)
    if n_firms <= 0 or len(is_insolvent_history) == 0:
        return barred
    window = np.vstack(is_insolvent_history[-n_quarters:])
    width = min(n_firms, window.shape[1])
    barred[:width] = np.any(window[:, :width] > 0.0, axis=0)
    return barred


def restructuring_fractions(demand_consistently_falling: bool) -> tuple[float, float]:
    """Return the labour fraction s_L and the capital fraction s_K.

    Labour is always cut by 5 percent. Capital is cut by 30 percent when the
    sector's demand has been falling for two years, and is left unchanged
    when demand has been stable or growing.
    """
    capital_fraction = CAPITAL_LIQUIDATION_IF_DEMAND_FALLING if demand_consistently_falling else 0.0
    return LABOUR_RESTRUCTURING_FRACTION, capital_fraction


def inventory_recovery(market_value: float) -> float:
    """Cash creditors receive for an inventory that is written off, not sold."""
    return INVENTORY_RECOVERY_FRACTION * max(float(market_value), 0.0)


def liquidate_capital(capital_stock: np.ndarray, firm_id: int, fraction: float) -> None:
    """Remove a fraction of the firm's productive capital.
    A fraction of 0 leaves the stock unchanged.
    """
    if fraction <= 0.0:
        return
    capital_stock[firm_id] *= 1.0 - min(float(fraction), 1.0)


def creditor_losses(
    cash: float,
    overdraft: float,
    loan_principal_by_bank: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Apply recovery cash to claims and return the unpaid amounts.

    The house-bank overdraft is paid first. Any cash left is split across
    banks in proportion to the principal they are owed. For a restructured
    firm, cash is 80 percent of the market value of the inventory written off.
    A negative deposit is an overdraft, not cash.

    Args:
        cash: Amount applied to creditor claims.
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
