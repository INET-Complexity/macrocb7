import pandas as pd

from macromodel.utils_cb7.prehooks.CCC_hooks.firms_energy_transition import (
    build_firms_energy_transition_schedule,
)


def _write_ccc(tmp_path):
    sector = pd.DataFrame(
        [
            {
                "sector": "Electricity supply",
                "year": year,
                "variable": "Energy: final demand electricity",
                "scenario": scenario,
                "value": value,
            }
            for year in (2025, 2050)
            for scenario, value in (("Baseline", 100), ("Balanced Pathway", 60))
        ]
    )
    subsector = pd.DataFrame(
        [
            {
                "sector": "Industry",
                "subsector": "Chemicals",
                "year": 2025,
                "variable": "Energy: final demand oil",
                "scenario": scenario,
                "value": value,
            }
            for scenario, value in (("Baseline", 60), ("Balanced Pathway", 30))
        ]
    )
    sector_path = tmp_path / "CCC_sector.csv"
    subsector_path = tmp_path / "CCC_subsector.csv"
    sector.to_csv(sector_path, index=False)
    subsector.to_csv(subsector_path, index=False)
    return sector_path, subsector_path


def _row(schedule, code, year):
    match = schedule.loc[(schedule["industry_code"] == code) & (schedule["year"] == year)]
    assert len(match) == 1
    return match.iloc[0]


def test_schedule_keeps_ons_codes_and_rolls_up_oecd_aggregates(tmp_path):
    sector_path, subsector_path = _write_ccc(tmp_path)

    ons = build_firms_energy_transition_schedule(
        ["D351", "C203", "G45"],
        sector_path,
        subsector_path,
    )
    assert _row(ons, "D351", 2025)["electricity_multiplier"] == 0.6
    assert _row(ons, "D351", 2030)["electricity_multiplier"] == 1.0
    assert _row(ons, "C203", 2025)["oil_multiplier"] == 0.5
    assert _row(ons, "G45", 2025)["electricity_multiplier"] == 1.0
    assert _row(ons, "G45", 2025)["oil_multiplier"] == 1.0
    assert _row(ons, "G45", 2050)["gas_multiplier"] == 0.0
    assert _row(ons, "G45", 2050)["solid_fuel_multiplier"] == 0.0
    assert _row(ons, "G45", 2038)["oil_multiplier"] == 0.48

    oecd = build_firms_energy_transition_schedule(
        ["D", "C20", "G"],
        sector_path,
        subsector_path,
    )
    assert _row(oecd, "D", 2025)["electricity_multiplier"] == 0.6
    assert _row(oecd, "C20", 2025)["oil_multiplier"] == 0.5
    assert _row(oecd, "G", 2050)["solid_fuel_multiplier"] == 0.0
    assert "D351" not in set(oecd["industry_code"])
    assert "C203" not in set(oecd["industry_code"])
