# Randomness inventory

This document records the active random-number calls in
[`macromodel/`](../macromodel/) and explains what each call changes. It also
records the seed/reset points and the one wall-clock call. Line numbers refer
to the current source tree and may change as the code evolves.

## Scope and seed behavior

The simulation uses NumPy's legacy global random-number generator. A simulation
seed is applied in [`simulation.py:180`](../macromodel/simulation.py#L180)
when a simulation is built, and again in [`simulation.py:229`](../macromodel/simulation.py#L229)
when it is reset. [`simulation.py:561`](../macromodel/simulation.py#L561)
seeds NumPy's generator inside Numba-compiled code. Calls below therefore
consume the same global stream unless a caller resets it.

The calls in this inventory are stochastic model behavior, not random
initialization of the pickle. The existing CB7 worker passes one seed per run
through `SimulationConfiguration`.

The final column in each table identifies the configuration setting that gates
the call. “Always (path)” means there is no separate on/off switch: the call
executes whenever that implementation path is selected. Defaults below are the
defaults in [`macromodel/configurations/`](../macromodel/configurations/).
Numeric noise scales of `0.0` and probabilities of `0.0` effectively disable
the corresponding draw's effect, even though the call site may still execute.

## Random calls by subsystem

### Forecasting

The two random calls in [`forecaster.py`](../macromodel/forecaster/forecaster.py)
belong only to `ManualAutoregForecaster`. They draw one innovation for each
forecast step from a normal distribution with mean `0` and standard deviation
equal to the fitted AR residual standard deviation. The innovation is added to
the AR prediction before the next forecast step is calculated, so a noisy
earlier step can affect all later steps in the same forecast horizon.

The other forecasters do not call NumPy's random generator:

- `ConstantForecaster` returns its configured constant.
- `OLSForecaster` extrapolates a fitted linear trend.
- `ImplementedAutoregForecaster` uses statsmodels `AutoReg` and returns its
  fitted forecast without adding a random innovation.
- Exogenous forecasting wrappers return the supplied exogenous path directly.

The `assume_zero_noise` argument therefore matters only for the manual AR
implementation. It does not add noise to constant, OLS, statsmodels AR, or
exogenous forecasts.

#### Deployments

| Deployment | Wrapper / call site | What is forecast | How manual-AR noise is used | Default deployment |
|---|---|---|---|---|
| Domestic economic growth | `Economy.step` via [`economy.py:446`](../macromodel/economy/economy.py#L446), configured by [`economy_configuration.py`](../macromodel/configurations/economy_configuration.py) | Historical growth rates used for forward growth expectations and subsequent production/economic calculations. | Each requested horizon step receives an independent AR residual; later steps use the prior noisy forecast. | `GrowthManualForecastingAutoReg`, `lags=1` |
| Domestic inflation | `Economy.step` via [`economy.py:384`](../macromodel/economy/economy.py#L384) and [`economy.py:415`](../macromodel/economy/economy.py#L415) | Inflation expectations used by economic and pricing calculations. | The noisy AR forecast is bounded by configured minimum/maximum values after forecasting. | `InflationManualForecastingAutoReg`, `lags=1` |
| House-price growth | `Economy.step` via [`economy.py:474`](../macromodel/economy/economy.py#L474) | Expected HPI growth used in household property valuation and housing decisions. | The noisy AR forecast is bounded by configured HPI limits after forecasting. | `HPIManualForecastingAutoReg`, `lags=1` |
| Rest-of-world imports | [`imports.py:135`](../macromodel/rest_of_the_world/func/imports.py#L135) and [`imports.py:146`](../macromodel/rest_of_the_world/func/imports.py#L146) | Aggregate real import demand, exponentiated when the model is fitted in log space, then distributed across initial import demand. | With `consistency=1`, one multi-step noisy forecast is cached and reused by time index. With `consistency=0`, one noisy one-step forecast is generated each call. | Default is `InflationRoWImportsSetter`, so no forecaster noise by default |
| Rest-of-world exports | [`exports.py:131`](../macromodel/rest_of_the_world/func/exports.py#L131) and [`exports.py:142`](../macromodel/rest_of_the_world/func/exports.py#L142) | Aggregate real export demand, exponentiated when fitted in log space, then distributed across initial export demand. | With `consistency=1`, one multi-step noisy forecast is cached and reused by time index. With `consistency=0`, one noisy one-step forecast is generated each call. | Default is `GrowthRoWExportsSetter`, so no forecaster noise by default |
| Government consumption | [`consumption.py:183`](../macromodel/agents/government_entities/func/consumption.py#L183), [`consumption.py:190`](../macromodel/agents/government_entities/func/consumption.py#L190), [`consumption.py:200`](../macromodel/agents/government_entities/func/consumption.py#L200), and alternate growth path at [`consumption.py:451`](../macromodel/agents/government_entities/func/consumption.py#L451) | Aggregate government-consumption target, then allocated across industries and adjusted for prices/inflation. | A multi-step forecast is cached when consistency is enabled; otherwise a one-step forecast is drawn each period. Some paths forecast levels and others forecast growth rates before reconstructing levels. | `government_entities.functions.consumption.name`; default `RevenueGrowthGovernmentConsumptionSetter`, which does not call a forecaster (off). Manual-AR paths are opt-in; `parameters["consistency"]` defaults to `1.0` |

For domestic country simulations, `CountryConfiguration.assume_zero_noise`
defaults to `True`; for the rest of the world,
`RestOfTheWorldConfiguration.assume_zero_noise` also defaults to `True`.
Consequently, the default manual-AR deployments are deterministic unless a
caller overrides `assume_zero_noise=False`. The default CB7 worker constructs a
country configuration with these defaults.

The default domestic economy configuration selects manual AR forecasting for
growth, inflation, and HPI, but the country-level `assume_zero_noise=True`
setting suppresses its random innovations. The default Rest-of-World
configuration selects growth-based exports and inflation-based imports, so its
import/export setters do not use the forecaster at all. The default government
consumption configuration selects revenue-linked growth, which also does not
use the forecaster. Manual-AR government consumption and Rest-of-World
autoregressive import/export setters are available configuration alternatives.

| Location | Call | Effect | Configuration gate / default |
|---|---|---|---|
| [`forecaster.py:205`](../macromodel/forecaster/forecaster.py#L205) | `np.random.normal` | Adds a normally distributed residual to a forecast when the forecast is generated from the model's residual variance. | `assume_zero_noise`; default `True` for country/ROW configurations |
| [`forecaster.py:211`](../macromodel/forecaster/forecaster.py#L211) | `np.random.normal` | Same residual-noise step for the alternate forecasting branch. | `assume_zero_noise`; default `True` for country/ROW configurations |

### Firms

| Location | Call | Effect | Configuration gate / default |
|---|---|---|---|
| [`prices.py:204`](../macromodel/agents/firms/func/prices.py#L204) | `np.random.normal` | Adds firm price-setting noise to previous prices. | `firms.prices.parameters["price_setting_noise_std"]`; default `0.05` (on) |
| [`productivity_growth.py:230`](../macromodel/agents/firms/func/productivity_growth.py#L230) | `np.random.normal` | Generates firm-level productivity/TFP shocks. | Productivity-growth function's shock parameters; no separate configuration switch found (path-dependent) |
| [`tail_estimation.py:31`](../macromodel/agents/firms/utils/tail_estimation.py#L31) | `np.random.uniform` | Perturbs observations with small uniform noise before tail estimation. | `calculate_hill_exponent`; default `False` (off) |
| [`tail_estimation.py:251, 271`](../macromodel/agents/firms/utils/tail_estimation.py#L251) | `np.random.choice` | Resamples ordered observations with replacement for one tail-estimation path. | `calculate_hill_exponent`; default `False` (off) |
| [`tail_estimation.py:622, 641`](../macromodel/agents/firms/utils/tail_estimation.py#L622) | `np.random.choice` | Resamples observations with replacement for another tail-estimation path. | `calculate_hill_exponent`; default `False` (off) |
| [`tail_estimation.py:1000, 1025`](../macromodel/agents/firms/utils/tail_estimation.py#L1000) | `np.random.choice` | Resamples observations with replacement for the third tail-estimation path. | `calculate_hill_exponent`; default `False` (off) |

The six `choice` calls are separate call sites even though they perform the
same kind of bootstrap operation; only the estimator branch that is invoked
consumes its corresponding draws.

### Households and housing

| Location | Call | Effect | Configuration gate / default |
|---|---|---|---|
| [`financial_assets.py:137`](../macromodel/agents/households/func/financial_assets.py#L137) | `np.random.normal` | Adds normally distributed noise to household financial-asset outcomes. | `households.financial_assets.parameters["income_from_fa_noise_std"]`; default `0.0` (off) |
| [`property.py:265`](../macromodel/agents/households/func/property.py#L265) | `np.random.random` | Determines which private renters do not stay in their current property. | `probability_stay_in_rented_property`; default `0.5` (on) |
| [`property.py:270`](../macromodel/agents/households/func/property.py#L270) | `np.random.random` | Determines which owners do not stay in their current property. | `probability_stay_in_owned_property`; default `0.5` (on) |
| [`property.py:279`](../macromodel/agents/households/func/property.py#L279) | `np.random.normal` | Perturbs the maximum amount households are willing to pay for housing. | `maximum_price_noise_variance`; default `0.3` (on) |
| [`property.py:303`](../macromodel/agents/households/func/property.py#L303) | `np.random.random` | Converts each household's calculated buying probability into a buy-versus-rent decision. | `cost_comparison_temperature` and computed `prob_buying`; default `1.0` (on) |
| [`property.py:361`](../macromodel/agents/households/func/property.py#L361) | `np.random.random` | Selects properties whose sale prices will be reduced. | `price_decrease_probability`; default `0.0` (off) |
| [`property.py:366`](../macromodel/agents/households/func/property.py#L366) | `np.random.normal` | Determines the size of selected sale-price reductions. | `price_decrease_variance`; default `0.0` (off; selection probability also `0.0`) |
| [`property.py:431`](../macromodel/agents/households/func/property.py#L431) | `np.random.random` | Selects existing rental properties whose offered rents will be reduced. | `rent_decrease_probability`; default `0.0` (off) |
| [`property.py:433`](../macromodel/agents/households/func/property.py#L433) | `np.random.normal` | Determines the size of selected rent reductions. | `rent_decrease_variance`; default `0.0` (off; selection probability also `0.0`) |
| [`housing_market/func/value.py:97`](../macromodel/markets/housing_market/func/value.py#L97) | `np.random.normal` | Adds random fluctuation to current property values. | `housing_market.value.parameters["random_fluctuation_std"]`; default `0.0` (off) |
| [`housing_market/func/clearing.py:214`](../macromodel/markets/housing_market/func/clearing.py#L214) | `np.random.choice` | Randomizes the order in which households with housing demand are processed. | No separate gate; always active when housing clearing runs (default clearer `AutomaticHousingMarketClearer`) |
| [`housing_market/func/clearing.py:400`](../macromodel/markets/housing_market/func/clearing.py#L400) | `np.random.normal` | Adds noise to a housing-market price/value calculation. | `housing_market.clearing.parameters["random_assignment_shock_variance"]`; default `0.0` (off) |
| [`housing_market.py:310`](../macromodel/markets/housing_market/housing_market.py#L310) | `np.random.choice` | Selects houses to receive the retrofit/investment treatment. | CCC targeted-investment prehook / `hh_CAPEX`; default baseline `False` (off) |
| [`hh_targeted_investment_shock.py:150`](../macromodel/utils_cb7/prehooks/CCC_hooks/hh_targeted_investment_shock.py#L150) | `np.random.choice` | Selects pending household IDs to receive the targeted CCC investment shock. | CCC targeted-investment prehook / `hh_CAPEX`; default baseline `False` (off) |

### Labour market

| Location | Call | Effect | Configuration gate / default |
|---|---|---|---|
| [`clearing.py:462`](../macromodel/markets/labour_market/func/clearing.py#L462) | `np.random.choice` | Randomizes the firing order when productivity-sorted firing is disabled. | `sorted_firing`; default `True` (random path off) |
| [`clearing.py:521`](../macromodel/markets/labour_market/func/clearing.py#L521) | `np.random.shuffle` | Randomizes the order in which firms with labour shortages attempt to hire. | Labour clearer path; no separate switch found (default clearer `PolednaLabourMarketClearer`) |
| [`clearing.py:648`](../macromodel/markets/labour_market/func/clearing.py#L648) | `np.random.choice` | Chooses a worker from eligible candidates when optimized hiring is disabled. | `optimised_hiring`; default `True` (random path off) |
| [`clearing.py:700`](../macromodel/markets/labour_market/func/clearing.py#L700) | `np.random.random` | Applies the configured random-firing probability to employed individuals. | `random_firing_probability`; default `0.0` (off) |
| [`clearing.py:761`](../macromodel/markets/labour_market/func/clearing.py#L761) | `np.random.random` | Applies each employed individual's wage/wealth-dependent probability of quitting. | `individuals_quitting`; default `False` (off) |
| [`clearing.py:1074`](../macromodel/markets/labour_market/func/clearing.py#L1074) | `np.random.choice` | Randomly selects individuals for firing in the alternate labour-clearing path. | `sorted_firing`; default `True` (random path off) |
| [`clearing.py:1149`](../macromodel/markets/labour_market/func/clearing.py#L1149) | `np.random.choice` | Randomly selects unemployed workers to fill labour demand in the alternate hiring path. | `optimised_hiring`; default `True` (random path off) |

### Goods-market matching

The default and water-bucket implementations use the following call sites.
They affect buyer/seller matching, not quantities directly.

| Location | Call | Effect | Configuration gate / default |
|---|---|---|---|
| [`goods_market/func/lib_default.py:224, 233`](../macromodel/markets/goods_market/func/lib_default.py#L224) | `np.random.choice` | Selects a buyer agent, weighted by the number of active demands; the first line is the high-priority branch and the second is the fallback. | `goods_market.clearing.name`; default `WaterBucketGoodsMarketClearer` (off) |
| [`goods_market/func/lib_default.py:287`](../macromodel/markets/goods_market/func/lib_default.py#L287) | `np.random.choice` | Selects a specific high-priority buying firm. | `goods_market.clearing.name`; default water-bucket (off) |
| [`goods_market/func/lib_default.py:302`](../macromodel/markets/goods_market/func/lib_default.py#L302) | `np.random.choice` | Selects the country of the buyer, weighted by active demand. | `goods_market.clearing.name`; default water-bucket (off) |
| [`goods_market/func/lib_default.py:311`](../macromodel/markets/goods_market/func/lib_default.py#L311) | `np.random.choice` | Selects the buyer-agent group within that country, weighted by demand. | `goods_market.clearing.name`; default water-bucket (off) |
| [`goods_market/func/lib_default.py:317`](../macromodel/markets/goods_market/func/lib_default.py#L317) | `np.random.choice` | Selects the specific buyer index within the chosen group. | `goods_market.clearing.name`; default water-bucket (off) |
| [`goods_market/func/lib_default.py:364`](../macromodel/markets/goods_market/func/lib_default.py#L364) | `np.random.random` | Decides whether the buyer keeps a previous seller relationship. | `probability_keeping_previous_seller`; default `0.0` (off) |
| [`goods_market/func/lib_default.py:380`](../macromodel/markets/goods_market/func/lib_default.py#L380) | `np.random.choice` | Selects among eligible previous sellers when relationship retention succeeds. | `probability_keeping_previous_seller`; default `0.0` (off) |
| [`goods_market/func/lib_default.py:480`](../macromodel/markets/goods_market/func/lib_default.py#L480) | `np.random.choice` | Selects a seller from the computed production/price-based seller distribution. | `goods_market.clearing.name`; default water-bucket (off) |
| [`goods_market/func/lib_water_bucket.py:314, 324`](../macromodel/markets/goods_market/func/lib_water_bucket.py#L314) | `np.random.choice` | Selects a fallback buyer when the production/demand distribution is empty; the two lines cover separate priority cases. | `goods_market.clearing.parameters["deterministic"]`; default `True` (stochastic path off) |
| [`goods_market/func/lib_water_bucket.py:342`](../macromodel/markets/goods_market/func/lib_water_bucket.py#L342) | `np.random.choice` | Randomly orders sellers using the calculated water-bucket distribution. | `goods_market.clearing.parameters["deterministic"]`; default `True` (stochastic path off) |
| [`goods_market/func/lib_water_bucket.py:395, 405`](../macromodel/markets/goods_market/func/lib_water_bucket.py#L395) | `np.random.choice` | Selects a fallback lender/buyer in the two priority cases. | `goods_market.clearing.parameters["deterministic"]`; default `True` (stochastic path off) |
| [`goods_market/func/lib_water_bucket.py:435`](../macromodel/markets/goods_market/func/lib_water_bucket.py#L435) | `np.random.choice` | Randomly orders candidate sellers/buyers for water-bucket allocation. | `goods_market.clearing.parameters["deterministic"]`; default `True` (stochastic path off) |
| [`goods_market/func/lib_water_bucket.py:476, 477`](../macromodel/markets/goods_market/func/lib_water_bucket.py#L476) | `np.random.choice` | Randomizes high- and low-priority groups before allocation. | `goods_market.clearing.parameters["deterministic"]`; default `True` (stochastic path off) |
| [`goods_market/func/lib_water_bucket.py:482`](../macromodel/markets/goods_market/func/lib_water_bucket.py#L482) | `np.random.choice` | Randomizes the final priority ordering. | `goods_market.clearing.parameters["deterministic"]`; default `True` (stochastic path off) |

### Credit-market matching

The credit-market default implementation mirrors the goods-market matching
logic, while the water-bucket implementation adds randomized allocation
orders.

| Location | Call | Effect | Configuration gate / default |
|---|---|---|---|
| [`credit_market/func/lib_default.py:272, 281`](../macromodel/markets/credit_market/func/lib_default.py#L272) | `np.random.choice` | Selects a borrower agent weighted by outstanding credit demand; the two lines are priority and fallback branches. | `credit_market.clearing.name`; default `WaterBucketCreditMarketClearer` (off) |
| [`credit_market/func/lib_default.py:353`](../macromodel/markets/credit_market/func/lib_default.py#L353) | `np.random.choice` | Selects a specific high-priority borrower request. | `credit_market.clearing.name`; default water-bucket (off) |
| [`credit_market/func/lib_default.py:368`](../macromodel/markets/credit_market/func/lib_default.py#L368) | `np.random.choice` | Selects a borrower country weighted by active requests. | `credit_market.clearing.name`; default water-bucket (off) |
| [`credit_market/func/lib_default.py:377`](../macromodel/markets/credit_market/func/lib_default.py#L377) | `np.random.choice` | Selects the borrower-agent group within the chosen country. | `credit_market.clearing.name`; default water-bucket (off) |
| [`credit_market/func/lib_default.py:383`](../macromodel/markets/credit_market/func/lib_default.py#L383) | `np.random.choice` | Selects the specific credit request. | `credit_market.clearing.name`; default water-bucket (off) |
| [`credit_market/func/lib_default.py:452`](../macromodel/markets/credit_market/func/lib_default.py#L452) | `np.random.random` | Decides whether the borrower retains a previous lender relationship. | `probability_keeping_previous_seller`; default `0.0` (off) |
| [`credit_market/func/lib_default.py:468`](../macromodel/markets/credit_market/func/lib_default.py#L468) | `np.random.choice` | Selects among eligible previous lenders when retention succeeds. | `probability_keeping_previous_seller`; default `0.0` (off) |
| [`credit_market/func/lib_default.py:583`](../macromodel/markets/credit_market/func/lib_default.py#L583) | `np.random.choice` | Selects a lender from the normalized lender distribution. | `credit_market.clearing.name`; default water-bucket (off) |
| [`credit_market/func/lib_water_bucket.py:311, 318`](../macromodel/markets/credit_market/func/lib_water_bucket.py#L311) | `np.random.choice` | Selects fallback borrowers in the two priority cases. | `creditor_selection_is_deterministic`; default `True` (stochastic path off) |
| [`credit_market/func/lib_water_bucket.py:333`](../macromodel/markets/credit_market/func/lib_water_bucket.py#L333) | `np.random.choice` | Randomizes the borrower/lender ordering according to the water-bucket distribution. | `creditor_selection_is_deterministic`; default `True` (stochastic path off) |
| [`credit_market/func/lib_water_bucket.py:385, 392`](../macromodel/markets/credit_market/func/lib_water_bucket.py#L385) | `np.random.choice` | Selects fallback lenders in the two priority cases. | `creditor_selection_is_deterministic`; default `True` (stochastic path off) |
| [`credit_market/func/lib_water_bucket.py:421`](../macromodel/markets/credit_market/func/lib_water_bucket.py#L421) | `np.random.choice` | Randomizes the complete set of candidates for allocation. | `creditor_selection_is_deterministic`; default `True` (stochastic path off) |
| [`credit_market/func/lib_water_bucket.py:465, 466`](../macromodel/markets/credit_market/func/lib_water_bucket.py#L465) | `np.random.choice` | Randomizes high- and low-priority candidate groups. | `creditor_selection_is_deterministic`; default `True` (stochastic path off) |
| [`credit_market/func/lib_water_bucket.py:470`](../macromodel/markets/credit_market/func/lib_water_bucket.py#L470) | `np.random.choice` | Randomizes the final priority ordering. | `creditor_selection_is_deterministic`; default `True` (stochastic path off) |

### Credit clearing

| Location | Call | Effect | Configuration gate / default |
|---|---|---|---|
| [`clearing.py:415, 418`](../macromodel/markets/credit_market/func/clearing.py#L415) | `np.random.choice` | Randomizes firms needing credit and the subset of banks considered for each firm. | Credit clearer path; default `WaterBucketCreditMarketClearer` (on) |
| [`clearing.py:553, 560`](../macromodel/markets/credit_market/func/clearing.py#L553) | `np.random.choice` | Randomizes households needing credit and their candidate-bank subsets. | Credit clearer path; default water-bucket (on) |
| [`clearing.py:675, 682`](../macromodel/markets/credit_market/func/clearing.py#L675) | `np.random.choice` | Performs the corresponding randomized household/bank selection in another credit-clearing branch. | Credit clearer path; default water-bucket (on) |
| [`clearing.py:865, 872`](../macromodel/markets/credit_market/func/clearing.py#L865) | `np.random.choice` | Performs the corresponding randomized firm/bank selection in another clearing branch. | Credit clearer path; default water-bucket (on) |
| [`clearing.py:1394`](../macromodel/markets/credit_market/func/clearing.py#L1394) | `np.random.choice` | Randomizes the order of agents considered for credit allocation. | Credit clearer path; default water-bucket (on) |
| [`clearing.py:1437`](../macromodel/markets/credit_market/func/clearing.py#L1437) | `np.random.choice` | Selects among eligible banks/lenders for a credit allocation. | `creditor_selection_is_deterministic`; default `True` (stochastic path off) |

## Non-random time call

[`mc_runs.py:42`](../macromodel/mc_runs.py#L42) calls `time.time()` to create
millisecond-based output filenames. It does not seed a generator and does not
affect model outcomes; it only makes filenames vary between runs.

## Commented-out calls

These are not executed:

- [`goods_market/func/lib_default.py:145`](../macromodel/markets/goods_market/func/lib_default.py#L145)
- [`goods_market/func/lib_default.py:180`](../macromodel/markets/goods_market/func/lib_default.py#L180)
- [`credit_market/func/lib_default.py:170`](../macromodel/markets/credit_market/func/lib_default.py#L170)
- [`credit_market/func/lib_default.py:205`](../macromodel/markets/credit_market/func/lib_default.py#L205)

They are retained examples of alternative random buyer-selection logic.
