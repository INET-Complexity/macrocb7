import pandas as pd
import pytest

from macromodel.utils_cb7.CCC_data_pipeline import household_energy_multipliers


def _energy_data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "year": 2025,
                "scenario": "Balanced Pathway",
                "variable": "Energy: final demand electricity",
                "value": 100,
            },
            {"year": 2050, "scenario": "Balanced Pathway", "variable": "Energy: final demand electricity", "value": 60},
            {"year": 2025, "scenario": "Balanced Pathway", "variable": "Energy: final demand gas", "value": 50},
            {"year": 2050, "scenario": "Balanced Pathway", "variable": "Energy: final demand gas", "value": 20},
            {"year": 2025, "scenario": "Balanced Pathway", "variable": "Energy: final demand oil", "value": 50},
            {"year": 2050, "scenario": "Balanced Pathway", "variable": "Energy: final demand oil", "value": 10},
            {"year": 2025, "scenario": "Balanced Pathway", "variable": "Energy: final demand solid fuel", "value": 40},
            {"year": 2050, "scenario": "Balanced Pathway", "variable": "Energy: final demand solid fuel", "value": 20},
            {
                "year": 2025,
                "scenario": "Balanced Pathway",
                "variable": "Energy: gross demand electricity",
                "value": 1000,
            },
            {
                "year": 2050,
                "scenario": "Balanced Pathway",
                "variable": "Energy: gross demand electricity",
                "value": 1000,
            },
            {"year": 2025, "scenario": "Baseline", "variable": "Energy: final demand electricity", "value": 10},
            {"year": 2050, "scenario": "Baseline", "variable": "Energy: final demand electricity", "value": 10},
        ]
    )


def test_household_energy_multipliers_use_final_balanced_pathway_demand():
    assert household_energy_multipliers(_energy_data()) == {"D351": 0.6, "D352_3": 0.4, "C19": 0.2, "B05": 0.5}


@pytest.mark.parametrize(
    "alter, expected_message",
    [
        (lambda frame: frame[frame["year"] != 2050], "missing CCC final-demand year"),
        (lambda frame: frame[frame["scenario"] != "Balanced Pathway"], "missing CCC final-demand year"),
        (
            lambda frame: frame.assign(value=frame["value"].where(frame["year"] != 2025, 0)),
            "2025 demand for 'electricity' is zero",
        ),
    ],
)
def test_household_energy_multipliers_validate_input(alter, expected_message):
    with pytest.raises(ValueError, match=expected_message):
        household_energy_multipliers(alter(_energy_data()))
