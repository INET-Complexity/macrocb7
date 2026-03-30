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
    subsidised: bool = False,
) -> Callable[[Simulation, int, int, int], None]:
    """Create a pre-hook that forces firms to spend extra CAPEX.

    Args:
        country_code: Country code (e.g. "GBR").
        yearly_schedule_csv: Path to CSV (columns: industry_code, extra_capex_pounds, year).
        subsidised: If True, provides a government subsidy to target firms (via an injected
            deposits transfer) so they can cover the extra CAPEX. The subsidy for each firm
            equals that firm's share of the extra CAPEX applied at the current timestep.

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

    # Load shocks. Positive values increase CAPEX; negative values reduce it.
    df = df[["industry_code", "extra_capex_pounds", "year"]].copy()
    df["industry_code"] = df["industry_code"].astype(str)
    df["year"] = df["year"].astype(int)
    df["extra_capex_pounds"] = pd.to_numeric(df["extra_capex_pounds"], errors="coerce").fillna(0.0).astype(float)
    # Drop exact zeros (no-op rows).
    df = df[df["extra_capex_pounds"] != 0.0]

    # Check for duplicate (year, industry_code) rows.
    duplicate_mask = df.duplicated(subset=["year", "industry_code"], keep=False)
    if duplicate_mask.any():
        duplicate_rows = df.loc[duplicate_mask, ["year", "industry_code"]].drop_duplicates()
        duplicate_pairs = [f"({int(r.year)}, {r.industry_code})" for r in duplicate_rows.itertuples(index=False)]
        raise ValueError(
            "Firm capex shock hook: duplicate (year, industry_code) rows found in CSV: "
            + ", ".join(duplicate_pairs)
        )
    df = df.sort_values(["year", "industry_code"])

    # Create a lookup map: (year, industry_code) -> amount of extra capex (in pounds)
    annual_schedule = {
        (int(row.year), str(row.industry_code)): float(row.extra_capex_pounds)
        for row in df.itertuples(index=False)
    }

    # Define the months that start a quarter.
    quarter_start_months = {1, 4, 7, 10}

    # Log the number of entries loaded.
    logging.info(
        "Firm capex shock hook: Loaded %d yearly entries from %s",
        len(annual_schedule),
        csv_path,
    )

    # Define the pre-hook function.
    def hook(simulation: Simulation, t: int, year: int, month: int) -> None:
        # Check if the country exists.
        if country_code not in simulation.countries:
            logging.warning(
                f"Firm capex shock hook: Country '{country_code}' not found. "
                f"Available: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        firms = country.firms
        industries = list(firms.industries)
        excluded_capital_good_sectors = {"B05", "C19"}
        excluded_capital_good_indices = [
            industries.index(code) for code in excluded_capital_good_sectors if code in industries
        ]

        # Always reset each timestep so the shock applies only when explicitly scheduled.
        n_firms = int(len(firms.states["Industry"]))
        n_industries = len(firms.industries)
        # Initialise the additional capex array.
        additional_depreciation = np.zeros((n_firms, n_industries), dtype=float)
        # If subsidised=True, store subsidy amounts (in currency) per firm for this timestep.
        subsidy_per_firm = np.zeros(n_firms, dtype=float)

        # Apply on quarter starts.
        if month not in quarter_start_months:
            # If not a quarter start, do nothing.
            firms.states["additional_capital_depreciation"] = additional_depreciation
            return

        # Get the entries scheduled for the current year.
        year_entries = [(ind, amt) for (y, ind), amt in annual_schedule.items() if y == year]
        if not year_entries:
            # If no entries are scheduled for the current year, do nothing.
            firms.states["additional_capital_depreciation"] = additional_depreciation
            return

        # Get the current good prices.
        current_good_prices = np.asarray(country.economy.ts.current("good_prices"), dtype=float)
        # Get the firm industry assignments.
        firm_industries = firms.states["Industry"]
        # Get the current production.
        production = np.asarray(firms.ts.current("production"), dtype=float)

        applied_industries = []
        for industry_code, annual_amount in year_entries:
            # Check that the target industry exists.
            if industry_code not in industries:
                logging.warning(
                    f"Firm capex shock hook: Industry '{industry_code}' not found for '{country_code}'. "
                    f"Available: {industries}"
                )
                continue

            industry_index = industries.index(industry_code)
            target_firm_mask = firm_industries == industry_index
            n_target_firms = int(np.sum(target_firm_mask))

            # Check that there are firms in the target industry.
            if n_target_firms == 0:
                logging.warning(
                    f"Firm capex shock hook: No firms found in industry '{industry_code}' "
                    f"for country '{country_code}'"
                )
                continue

            # Calculate the quarterly amount (can be negative to reduce CAPEX).
            quarterly_amount = annual_amount / 4.0
            # Skip exact zeros (no-op).
            if quarterly_amount == 0.0:
                continue

            # Allocate the extra CAPEX across firms (production-weighted allocation).
            firm_weights = np.nan_to_num(production[target_firm_mask], nan=0.0, posinf=0.0, neginf=0.0)
            total_firm_weights = float(np.sum(firm_weights))
            target_firm_indices = np.where(target_firm_mask)[0]
            if total_firm_weights <= 0:
                firm_shares = np.full(n_target_firms, 1.0 / n_target_firms, dtype=float)
            else:
                firm_shares = firm_weights / total_firm_weights

            # Allocate the extra spending across capital good types.
            capital_productivity_rates = np.asarray(
                firms.base_capital_inputs_productivity_matrix[:, industry_index], dtype=float
            )
            non_zero = capital_productivity_rates > 0
            eligible = non_zero.copy()
            if excluded_capital_good_indices:
                eligible[excluded_capital_good_indices] = False

            if np.any(eligible):
                relative_shares = np.zeros_like(capital_productivity_rates, dtype=float)
                relative_shares[eligible] = capital_productivity_rates[eligible] / np.sum(
                    capital_productivity_rates[eligible]
                )
            else:
                n_goods = int(len(capital_productivity_rates))
                eligible_goods = np.ones(n_goods, dtype=bool)
                if excluded_capital_good_indices:
                    eligible_goods[excluded_capital_good_indices] = False
                n_eligible = int(np.sum(eligible_goods))
                if n_eligible <= 0:
                    logging.warning(
                        "Firm capex shock hook: Cannot allocate CAPEX across capital goods for industry '%s' "
                        "because all goods are excluded (%s).",
                        industry_code,
                        sorted(excluded_capital_good_sectors),
                    )
                    continue

                relative_shares = np.zeros_like(capital_productivity_rates, dtype=float)
                relative_shares[eligible_goods] = 1.0 / n_eligible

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

            if subsidised and quarterly_amount > 0.0:
                # Subsidy equals the firm share of the extra CAPEX applied in this quarter.
                # Each firm belongs to exactly one industry, so shares won't overlap across industries.
                subsidy_per_firm[target_firm_indices] += firm_shares * quarterly_amount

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

        # Optionally subsidise target firms to cover the extra CAPEX.
        # Subsidy amount equals each firm's share of the extra CAPEX at this timestep.
        if subsidised and subsidy_per_firm.sum() > 0:
            n_target_firms = int(np.sum(subsidy_per_firm > 0))
            total_subsidy = float(subsidy_per_firm[subsidy_per_firm > 0].sum())

            current_deposits = firms.ts.current("deposits").copy()
            non_zero_subsidy = subsidy_per_firm > 0
            current_deposits[non_zero_subsidy] += subsidy_per_firm[non_zero_subsidy]
            firms.ts.override_current("deposits", current_deposits)

            logging.info(
                "Firm capex shock hook: Provided CAPEX share subsidy of %0.2f to %d firm(s) "
                "at %s %d-%02d.",
                total_subsidy,
                n_target_firms,
                country_code,
                year,
                month,
            )
            country.central_government.ts.debt[-1] += total_subsidy

    return hook

