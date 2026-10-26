"""Targeted household investment prehook for CCC residential retrofit CAPEX.

Each quarter:
1. Compute (or reuse) a per-house retrofit cost = total CCC residential CAPEX /
   number of houses pending retrofit at first application.
2. Convert that quarter's CAPEX into a number of houses to retrofit.
3. Randomly select that many not-yet-retrofitted houses and mark them retrofitted.
4. If ``apply_costs`` is True, allocate the industry-split CAPEX to the linked
   households; otherwise leave monetary investment at zero (retrofit pacing only).
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd

from macromodel.simulation import Simulation


def create_targeted_hh_inv_prehook(
    country_code: str,
    subsidy: bool,
    yearly_CCC_data: pd.DataFrame,
    apply_costs: bool = True,
) -> Callable[[Simulation, int, int, int], None]:
    """Create a prehook that targets residential CCC CAPEX at pending houses.

    Args:
        country_code: Country in the simulation to apply the shock to.
        subsidy: If True, top up selected households' deposits by their
            extra investment and raise government debt by the same total.
            Ignored when ``apply_costs`` is False.
        yearly_CCC_data: DataFrame with columns ``industry_code``,
            ``extra_capex_pounds``, ``year``.
        apply_costs: If True, allocate CAPEX to households (and optionally
            subsidise). If False, still mark houses retrofitted on the CCC
            schedule but set ``extra_investment`` to zero.
    """
    applied = [False]
    # Locked on first quarter with CCC CAPEX and pending houses.
    per_house_cost: list[Optional[float]] = [None]
    gov_target_adjustment_key = "_ccc_target_consumption_adjustment_lcu"
    consumption_wrapper_installed = [False]

    yearly_capex = {
        year: grp.set_index("industry_code")["extra_capex_pounds"] for year, grp in yearly_CCC_data.groupby("year")
    }
    total_residential_capex = float(
        pd.to_numeric(yearly_CCC_data["extra_capex_pounds"], errors="coerce").fillna(0.0).sum()
    )

    def targeted_hh_inv_prehook(simulation: Simulation, t: int, year: int, month: int) -> None:
        # Check if the country exists in the simulation
        if country_code not in simulation.countries:
            logging.warning(
                f"Household Targeted Investment Hook: Country '{country_code}' not found in simulation. "
                f"Available countries: {list(simulation.countries.keys())}"
            )
            return

        country = simulation.countries[country_code]
        households = country.households
        n_households = country.households.ts.n_households[0]
        industries = country.firms.industries
        n_industries = country.firms.n_industries
        properties = country.housing_market.states["properties"]

        if apply_costs and not consumption_wrapper_installed[0]:
            government_entities = country.government_entities
            government_entities.states[gov_target_adjustment_key] = np.zeros(n_industries)
            base_compute_target_consumption = government_entities.functions["consumption"].compute_target_consumption

            def _compute_target_consumption_with_adjustment(*args, **kwargs):
                target_consumption = base_compute_target_consumption(*args, **kwargs)
                adjustment = government_entities.states.get(gov_target_adjustment_key)
                if adjustment is not None and np.any(adjustment):
                    target_consumption = target_consumption + adjustment
                    government_entities.states[gov_target_adjustment_key] = np.zeros_like(adjustment)
                return target_consumption

            government_entities.functions["consumption"].compute_target_consumption = (
                _compute_target_consumption_with_adjustment
            )
            consumption_wrapper_installed[0] = True

        missing = set(yearly_CCC_data["industry_code"].unique()) - set(industries)
        if missing:
            logging.warning(
                f"Household Targeted Investment Hook: Industries {sorted(missing)} not found in country {country_code}. "
                f"Available industries: {industries}"
            )
            return

        if month not in [1, 4, 7, 10]:
            logging.warning(
                f"Household Targeted Investment Hook: current month {month} not start of a quarter (months: 1,4,7,10)."
            )

        if "retrofitted" not in properties.columns:
            properties["retrofitted"] = False
        if "retrofitted_at" not in properties.columns:
            properties["retrofitted_at"] = np.where(properties["retrofitted"], -1, np.iinfo(np.int32).max)

        if year not in yearly_capex:
            households.states["extra_investment"] = np.zeros((n_households, n_industries))
            return

        pending_mask = ~properties["retrofitted"].astype(bool)
        pending_ids = properties.index[pending_mask].to_numpy()
        n_pending = len(pending_ids)

        if n_pending == 0:
            logging.info(
                "Household Targeted Investment Hook: no houses pending retrofit; setting extra_investment to zero."
            )
            households.states["extra_investment"] = np.zeros((n_households, n_industries))
            return

        if per_house_cost[0] is None:
            if total_residential_capex <= 0:
                logging.warning(
                    "Household Targeted Investment Hook: total CCC residential CAPEX is non-positive; "
                    "setting extra_investment to zero."
                )
                households.states["extra_investment"] = np.zeros((n_households, n_industries))
                return
            per_house_cost[0] = total_residential_capex / n_pending
            logging.info(
                "Household Targeted Investment Hook: per-house retrofit cost set to "
                f"{per_house_cost[0]:,.2f} "
                f"(total CAPEX {total_residential_capex:,.2f} / {n_pending} pending houses)."
            )

        raw_year_capex = yearly_capex[year].reindex(industries, fill_value=0).to_numpy(dtype=float)
        price_ratio = country.economy.ts.current("good_prices") / country.economy.ts.initial("good_prices")
        current_capex = raw_year_capex / 4.0 * price_ratio
        quarterly_capex_nominal = float(raw_year_capex.sum() / 4.0)

        n_to_target = int(quarterly_capex_nominal / per_house_cost[0])
        n_to_target = max(0, min(n_to_target, n_pending))

        extra_investment = np.zeros((n_households, n_industries))
        if n_to_target == 0:
            households.states["extra_investment"] = extra_investment
            return

        selected_ids = np.random.choice(pending_ids, size=n_to_target, replace=False)

        if apply_costs:
            selected = properties.loc[selected_ids]
            owners = selected["Corresponding Owner Household ID"].to_numpy(dtype=int)
            inhabitants = selected["Corresponding Inhabitant Household ID"].to_numpy(dtype=int)

            # Owner -1 is treated as government-owned stock and charged to government target consumption.
            owner_is_government = owners == -1
            household_ids = np.where(owner_is_government, -1, np.where(owners >= 0, owners, inhabitants))

            # Split the quarter's industry CAPEX equally across all selected houses.
            capex_per_house = current_capex / n_to_target
            government_target_consumption_addition = capex_per_house * owner_is_government.sum()

            valid = (household_ids >= 0) & (household_ids < n_households)
            if not np.any(valid) and not np.any(owner_is_government):
                logging.warning(
                    "Household Targeted Investment Hook: selected houses have no valid linked households; "
                    "marking houses retrofitted without allocating CAPEX."
                )
            else:
                valid_household_ids = household_ids[valid]
                for household_id in valid_household_ids:
                    extra_investment[household_id, :] += capex_per_house
                if np.any(owner_is_government):
                    country.government_entities.states[gov_target_adjustment_key] += (
                        government_target_consumption_addition
                    )

            if subsidy:
                households.ts.wealth_deposits[-1] += extra_investment.sum(axis=1)
                country.central_government.ts.debt[-1] += extra_investment.sum()

        properties.loc[selected_ids, "retrofitted"] = True
        properties.loc[selected_ids, "retrofitted_at"] = t
        households.states["extra_investment"] = extra_investment
        applied[0] = True

    return targeted_hh_inv_prehook
