"""Restructuring of an insolvent firm.

The firm stays in its industry. Its loans are written off, and any positive
deposits pay creditor claims before the unpaid part is recorded as a bank
loss. Five percent of the workforce is laid off. Productive capital is
liquidated only when demand for the firm's sector has fallen in every quarter
of the past two years, in which case 30 percent of the capital stock is
removed. Capital is not sold to other firms.
"""

import numpy as np

# The model steps in quarters, so two years are eight observations.
DEMAND_WINDOW_QUARTERS = 8
LABOUR_RESTRUCTURING_FRACTION = 0.05
CAPITAL_LIQUIDATION_IF_DEMAND_FALLING = 0.30


def sector_demand_consistently_falling(
    demand_history: list[np.ndarray],
    industries: np.ndarray,
    n_industries: int,
    n_quarters: int = DEMAND_WINDOW_QUARTERS,
) -> np.ndarray:
    """Return whether each industry's demand fell in every quarter of the window.

    ``demand_history`` is firm-level realised demand, oldest first. Sector
    demand is the sum across firms in that industry. The window is the last
    ``n_quarters`` observations. A shorter history is not two years of decline.
    Stable or rising demand, including a single quarter that does not fall,
    is not a consistent decline.
    """
    falling = np.zeros(n_industries, dtype=bool)
    if len(demand_history) < n_quarters or n_industries <= 0:
        return falling

    window = np.vstack(demand_history[-n_quarters:])
    industries = np.asarray(industries)
    valid = (industries >= 0) & (industries < n_industries)
    if not np.any(valid):
        return falling

    # One pass over the firms in the window, rather than one pass per industry.
    idx = industries[valid].astype(np.intp, copy=False)
    weights = np.ascontiguousarray(window[:, valid], dtype=float)
    offsets = (np.arange(n_quarters, dtype=np.intp) * n_industries)[:, None]
    sector_demand = np.bincount(
        (offsets + idx[None, :]).ravel(),
        weights=weights.ravel(),
        minlength=n_quarters * n_industries,
    ).reshape(n_quarters, n_industries)
    falling[:] = np.all(np.diff(sector_demand, axis=0) < 0.0, axis=0)
    return falling


def restructuring_fractions(demand_consistently_falling: bool) -> tuple[float, float]:
    """Return the labour fraction ``s_L`` and the capital fraction ``s_K``.

    Labour is always cut by 5 percent. Capital is cut by 30 percent when the
    sector's demand has been falling for two years, and is left unchanged
    when demand has been stable or growing.
    """
    capital_fraction = CAPITAL_LIQUIDATION_IF_DEMAND_FALLING if demand_consistently_falling else 0.0
    return LABOUR_RESTRUCTURING_FRACTION, capital_fraction


def liquidate_capital(capital_stock: np.ndarray, firm_id: int, fraction: float) -> None:
    """Remove a fraction of one firm's productive capital.

    Inventory and intermediate stocks are left in place, and nothing is sold
    to other firms. A fraction of 0 leaves the stock unchanged.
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
    banks in proportion to the principal they are owed. Cash is the firm's
    positive deposit balance. A negative deposit is an overdraft, not cash.

    Args:
        cash: Deposits available to creditors.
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
