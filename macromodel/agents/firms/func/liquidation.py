"""Restructuring losses of an insolvent firm.

The firm stays in business. A fraction of its inventory, intermediate-input
stocks, and capital stocks is scrapped, and nothing is sold to other firms.
Its overdraft and loans are written off. With no sale proceeds, those claims
are unpaid and fall on the banks.
"""

import numpy as np


def haircut_real_assets(
    firm_ids: np.ndarray,
    severity: float,
    inventory: np.ndarray,
    intermediate_stock: np.ndarray,
    capital_stock: np.ndarray,
) -> None:
    """Scrap a fraction ``severity`` of the given firms' real assets.

    The remainder stays with the firm. Nothing is sold and no deposits move.
    ``severity`` of 0 leaves the stocks unchanged. ``severity`` of 1 removes them.
    """
    if firm_ids.size == 0 or severity <= 0.0:
        return
    keep = 1.0 - float(severity)
    inventory[firm_ids] *= keep
    intermediate_stock[firm_ids] *= keep
    capital_stock[firm_ids] *= keep


def creditor_losses(
    cash: float,
    overdraft: float,
    loan_principal_by_bank: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Apply any recovery cash to claims and return the unpaid amounts.

    The house-bank overdraft is paid first. Any cash left is split across
    banks in proportion to the principal they are owed. Restructuring passes
    zero cash, so the whole claim is unpaid.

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
