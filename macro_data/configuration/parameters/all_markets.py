"""Labour-market parameters estimable from empirical data.

The entries below are the continuous scalars whose effects show up in the
aggregate labour-market observables available for France (unemployment rate,
GDP growth, CPI inflation, compensation growth, participation rate). Their
ordering is the calibration vector used by the labour-market inference
pipeline.

Two related clearing parameters, ``random_firing_probability`` and
``individuals_quitting_temperature``, are deliberately omitted: with stock data
alone they are observationally equivalent, and separating them needs the
model-internal flow statistics (especially ``quit_fire_ratio``) rather than
anything in the national accounts.
"""

# Continuous labour-market parameters identifiable from empirical aggregates.
# Config paths:
#   hiring_speed / firing_speed
#       -> labour_market.functions.clearing.parameters
#   labour_market_tightness_markup_scale
#       -> firms.functions.offered_wages / paid_wages.parameters
#   labour_inputs_increase_employed / labour_inputs_decrease_unemployed
#       -> individuals.functions.labour_inputs.parameters
#         (keys: increase_employed, decrease_unemployed)
#   unemployed_reservation_wage_timespan
#       -> individuals.functions.reservation_wages.parameters
LABOUR_MARKET_PARAMETERS = [
    "hiring_speed",
    "firing_speed",
    "labour_market_tightness_markup_scale",
    "labour_inputs_increase_employed",
    "labour_inputs_decrease_unemployed",
    "unemployed_reservation_wage_timespan",
]

# Identified by which empirical moment (see LABOUR_MARKET_OBSERVABLES ordering
# in the shallow-output observer / data extractor).
LABOUR_MARKET_PARAMETER_MOMENTS = {
    "hiring_speed": ("unemployment_rate",),
    "firing_speed": ("unemployment_rate",),
    "labour_market_tightness_markup_scale": ("total_compensation", "cpi_inflation"),
    "labour_inputs_increase_employed": ("participation_rate", "total_growth"),
    "labour_inputs_decrease_unemployed": ("participation_rate", "unemployment_rate"),
    "unemployed_reservation_wage_timespan": ("total_compensation", "unemployment_rate"),
}
