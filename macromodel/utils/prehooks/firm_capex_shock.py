"""Firm capex shock pre-hook.

This module provides a pre-hook that forces firms in target industries
to spend extra money on capital purchases according to a yearly CSV schedule.
Each yearly amount is distributed evenly across the 4 quarter timesteps.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from macromodel.simulation import Simulation


def create_firm_capex_shock_hook(
    country_code: str,
    yearly_schedule_csv: str | Path,
) -> Callable[[Simulation, int, int], None]:
    """Create a CSV-driven pre-hook to add extra capex spending by year/industry.

    Args:
        country_code: Country code present in `simulation.countries` (e.g. "GBR").
        yearly_schedule_csv: Path to CSV with columns:
            - industry_code
            - extra_capex_pounds
            - year
            Multiple rows (industries and years) are supported.

    Returns:
        Callable with signature `(simulation, t, year, month) -> None`.
    """
    csv_path = Path(yearly_schedule_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Firm capex shock hook: CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_columns = {"industry_code", "extra_capex_pounds", "year"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Firm capex shock hook: CSV is missing required columns: {sorted(missing)}. "
            f"Found: {list(df.columns)}"
        )

    # Keep only positive shocks. Duplicate (industry, year) rows are not allowed.
    df = df[["industry_code", "extra_capex_pounds", "year"]].copy()
    df["industry_code"] = df["industry_code"].astype(str)
    df["year"] = df["year"].astype(int)
    df["extra_capex_pounds"] = pd.to_numeric(df["extra_capex_pounds"], errors="coerce").fillna(0.0).astype(float)
    df = df[df["extra_capex_pounds"] > 0.0]

    duplicate_mask = df.duplicated(subset=["year", "industry_code"], keep=False)
    if duplicate_mask.any():
        duplicate_rows = df.loc[duplicate_mask, ["year", "industry_code"]].drop_duplicates()
        duplicate_pairs = [f"({int(r.year)}, {r.industry_code})" for r in duplicate_rows.itertuples(index=False)]
        raise ValueError(
            "Firm capex shock hook: duplicate (year, industry_code) rows found in CSV: "
            + ", ".join(duplicate_pairs)
        )
    df = df.sort_values(["year", "industry_code"])

    # Lookup map: (year, industry_code) -> annual amount
    annual_schedule = {
        (int(row.year), str(row.industry_code)): float(row.extra_capex_pounds)
        for row in df.itertuples(index=False)
    }
    quarter_start_months = {1, 4, 7, 10}

    logging.info(
        "Firm capex shock hook: Loaded %d yearly entries from %s",
        len(annual_schedule),
        csv_path,
    )

    def hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        if country_code not in simulation.countries:
            logging.warning(
                f"Firm capex shock hook: Country '{country_code}' not found. "
                f"Available: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms
        industries = list(firms.industries)

        # Always reset each timestep so the shock applies only when explicitly scheduled.
        n_firms = int(len(firms.states["Industry"]))
        n_industries = len(firms.industries)
        additional_depreciation = np.zeros((n_firms, n_industries), dtype=float)

        # Only apply on quarter starts, splitting annual amount evenly into 4 pieces.
        if month not in quarter_start_months:
            firms.states["additional_capital_depreciation"] = additional_depreciation
            return

        # Entries scheduled for the current year.
        year_entries = [(ind, amt) for (y, ind), amt in annual_schedule.items() if y == year]
        if not year_entries:
            firms.states["additional_capital_depreciation"] = additional_depreciation
            return

        current_good_prices = np.asarray(country.economy.ts.current("good_prices"), dtype=float)
        firm_industries = firms.states["Industry"]
        production = np.asarray(firms.ts.current("production"), dtype=float)

        applied_industries = []
        for industry_code, annual_amount in year_entries:
            if industry_code not in industries:
                logging.warning(
                    f"Firm capex shock hook: Industry '{industry_code}' not found for '{country_code}'. "
                    f"Available: {industries}"
                )
                continue

            industry_index = industries.index(industry_code)
            target_firm_mask = firm_industries == industry_index
            n_target_firms = int(np.sum(target_firm_mask))
            if n_target_firms == 0:
                logging.warning(
                    f"Firm capex shock hook: No firms found in industry '{industry_code}' "
                    f"for country '{country_code}'"
                )
                continue

            quarterly_amount = annual_amount / 4.0
            if quarterly_amount <= 0.0:
                continue

            # Allocate across firms (production-weighted, with equal fallback).
            firm_weights = np.nan_to_num(production[target_firm_mask], nan=0.0, posinf=0.0, neginf=0.0)
            total_firm_weights = float(np.sum(firm_weights))
            target_firm_indices = np.where(target_firm_mask)[0]
            if total_firm_weights <= 0:
                firm_shares = np.full(n_target_firms, 1.0 / n_target_firms, dtype=float)
            else:
                firm_shares = firm_weights / total_firm_weights

            # Allocate across capital-good types using industry technology composition.
            capital_productivity_rates = np.asarray(
                firms.base_capital_inputs_productivity_matrix[:, industry_index], dtype=float
            )
            non_zero = capital_productivity_rates > 0
            if np.any(non_zero):
                relative_shares = np.zeros_like(capital_productivity_rates, dtype=float)
                relative_shares[non_zero] = capital_productivity_rates[non_zero] / np.sum(
                    capital_productivity_rates[non_zero]
                )
            else:
                relative_shares = np.full_like(capital_productivity_rates, 1.0 / len(capital_productivity_rates))

            # Convert currency amount into additional_capital_depreciation units.
            avg_capital_price = float(relative_shares @ current_good_prices)
            if avg_capital_price <= 0:
                logging.warning(
                    "Firm capex shock hook: Cannot convert cost -> capital units for industry '%s' "
                    "because (relative_shares @ good_prices) is non-positive: %s",
                    industry_code,
                    avg_capital_price,
                )
                continue

            total_additional_capital_units = quarterly_amount / avg_capital_price
            additional_per_firm_scalar = firm_shares * total_additional_capital_units

            for i, firm_idx in enumerate(target_firm_indices):
                additional_depreciation[firm_idx] += additional_per_firm_scalar[i] * relative_shares

            applied_industries.append(industry_code)

        firms.states["additional_capital_depreciation"] = additional_depreciation

        if applied_industries:
            logging.info(
                "Firm capex shock hook: Applied quarterly capex shocks for %d industry entries "
                "in %s at %d-%02d (quarter split of annual schedule).",
                len(applied_industries),
                country_code,
                year,
                month,
            )

    return hook

