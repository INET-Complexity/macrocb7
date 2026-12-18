"""Model construction rejects a negative opening deposit balance.

The t0 bank series ``deposits_from_*`` are sums of the depositors' opening balances and the t0
``overdrafts_to_*`` are zero, so the bank books are gross only if no opening balance is negative.
"""

from copy import deepcopy

import pytest

from macromodel.configurations import CountryConfiguration, SimulationConfiguration
from macromodel.simulation import Simulation


def _build(datawrapper):
    configuration = SimulationConfiguration(country_configurations={"FRA": CountryConfiguration()})
    configuration.seed = 0
    return Simulation.from_datawrapper(datawrapper=datawrapper, simulation_configuration=configuration)


def test__non_negative_opening_balances_build(datawrapper):
    country = _build(datawrapper).countries["FRA"]
    assert (country.firms.ts.current("deposits") >= 0.0).all()
    assert (country.households.ts.current("wealth_deposits") >= 0.0).all()


def test__negative_household_opening_balance_raises(datawrapper):
    data = deepcopy(datawrapper)
    household_data = data.synthetic_countries["FRA"].population.household_data
    household_data.loc[household_data.index[0], "Wealth in Deposits"] = -1.0
    with pytest.raises(ValueError, match="Negative opening deposit balance"):
        _build(data)


def test__negative_firm_opening_balance_raises(datawrapper):
    data = deepcopy(datawrapper)
    firm_data = data.synthetic_countries["FRA"].firms.firm_data
    firm_data.loc[firm_data.index[0], "Deposits"] = -1.0
    with pytest.raises(ValueError, match="Negative opening deposit balance"):
        _build(data)
