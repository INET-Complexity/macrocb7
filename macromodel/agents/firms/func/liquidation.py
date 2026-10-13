"""Restructuring of an insolvent firm.

The firm stays in its industry. Its loans are written off, and any positive
deposits pay creditor claims before the unpaid part is recorded as a bank
loss. A fraction of its workforce and of its productive capital is removed.
That fraction is the firm's insolvency gap, so a small shortfall is a mild
restructuring and a shortfall that covers the whole claim is close to
liquidation. Capital is not sold to other firms.
"""

import numpy as np


def insolvency_gap(equity: float, claims: float) -> float:
    """Uncovered share of creditor claims, in ``[0, 1]``.

    ``claims`` is the house-bank overdraft plus outstanding loan principal.
    The gap is zero when equity is non-negative. It is near zero when equity
    is only slightly negative against a large claim, and it is one when the
    firm's resources cover none of the claim.
    """
    shortfall = max(-float(equity), 0.0)
    claims = max(float(claims), 0.0)
    if shortfall <= 0.0:
        return 0.0
    if claims <= 0.0:
        return 1.0
    return float(min(shortfall / claims, 1.0))


def restructuring_fractions(equity: float, claims: float) -> tuple[float, float]:
    """Return the labour fraction ``s_L`` and the capital fraction ``s_K``.

    Both equal the insolvency gap.
    """
    gap = insolvency_gap(equity, claims)
    return gap, gap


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
