# WAS (UK Wealth and Assets Survey) Integration

The ONS [Wealth and Assets Survey](https://www.ons.gov.uk/peoplepopulationandcommunity/personalandhouseholdfinances/incomeandwealth/methodologies/wealthandassetssurvey) (WAS) is the UK's primary household-level survey of wealth, assets, and debt. This integration registers WAS as a first-class microdata source so that GBR can be modelled on UK-native data rather than proxied through an EU country's HFCS survey.

## What it adds

- **`WASReader`** — loads WAS person- and household-level Stata files across rounds 1–8, applying alias- and suffix-aware fallbacks (e.g. `YInAcr7`↔`YInActr7`, `R*`↔`W*` suffix pairs, `sic_2digit`↔`siccode`).
- **`SyntheticWASPopulation`** — builds a GBR synthetic population aligned with `SyntheticHFCSPopulation`: weighted sampling with replacement, HMR vs. other-properties mortgage split, HFCS-style wealth-distribution fitting, constrained consumption-weight matching, IOT-anchored household investment rates.
- **Dispatch wiring** — GBR is now in `COUNTRIES_WITH_MICRODATA`, so `Country.UNITED_KINGDOM.has_microdata` is `True`. `DataWrapper.from_config` routes GBR through the WAS pipeline by default, with an explicit opt-out via `proxy_country_dict`.

## Quick start

The canonical entry point is `default_data_configuration` plus `DataWrapper.from_config`. See `inet-macro-dev/process_data.py` for the in-repo runnable example.

```python
from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration

DATA_PATH = "path/to/raw_data/"

# GBR with native WAS (no proxy supplied → WAS pipeline)
config = default_data_configuration(
    countries=["GBR"],
    year=2014,
    aggregate_industries=False,
)

wrapper = DataWrapper.from_config(
    configuration=config,
    raw_data_path=DATA_PATH,
    single_hfcs_survey=False,
)

wrapper.save("path/to/processed_data/data.pkl")
```

## Choosing between WAS and HFCS for GBR

An explicit entry in `proxy_country_dict` overrides native microdata. This is the only knob needed:

```python
# Force GBR through FRA's HFCS pipeline instead of WAS
config = default_data_configuration(
    countries=["GBR"],
    proxy_country_dict={"GBR": "FRA"},
    year=2014,
)
```

The full dispatch rule in `DataWrapper.from_config` is:

| Country config state | Builder invoked | Data source |
|---|---|---|
| `eu_proxy_country` set (e.g. via `proxy_country_dict`) | `SyntheticCountry.proxied_synthetic_country` | Proxy's HFCS |
| GBR + no proxy | `SyntheticCountry.uk_synthetic_country` | WAS |
| Any other country with native microdata + no proxy | `SyntheticCountry.eu_synthetic_country` | Native HFCS |
| No native microdata + no proxy | — | Raises `ValueError` |

The reader layer honours the same rule: `default_readers.py` skips loading WAS files when a proxy override is supplied for GBR, and keys the HFCS reader dict by the proxy country so the downstream population builder finds its data.

## Data requirements

### Directory layout

Place WAS Stata files under `raw_data/was/`:

```
raw_data/
└── was/
    ├── was_round_{n}_person_eul_*.dta     # Person-level file for round n
    └── was_round_{n}_hhold_eul_*.dta      # Household-level file for round n
```

The reader auto-selects the most recent round whose end-year is ≤ the simulation year, unless `round_number` is passed explicitly:

```python
from pathlib import Path
from macro_data.readers.population_data.was_reader import WASReader

was = WASReader.from_stata(
    country_name="United Kingdom",
    country_name_short="GB",
    year=2014,
    was_data_path=Path("raw_data/was"),
    # round_number=6,  # optional — auto-detected from `year` by default
)

households = was.households_df
individuals = was.individuals_df
```

WAS values are already denominated in GBP (the LCU for GBR), so no currency conversion is performed at read time.

### Required WAS variables

Variable names are suffixed by round (`w1`–`w5` for waves 1–5, `r6`–`r8` for rounds 6–8). The canonical mapping lives in `macro_data/readers/population_data/was_reader.py`; the table below lists the most important entries. Missing primary names automatically fall back to their documented aliases or `R`/`W` suffix pair, emitting an `INFO` log rather than failing.

**Person file (key fields):**

| WAS variable (round `r7` shown) | Standardised name |
|---|---|
| `personr7` | Person number |
| `CASEr7` | Household identifier |
| `sexr7` / `DVAge17r7` | Sex / Grouped age |
| `edlevelr7` | Education level |
| `wrkingr7` | Whether working in reference week |
| `siccoder7` / `sic_2digitr7` | SIC code (2-digit fallback) |
| `DVGIEmpr7` / `DVGISEr7` | Gross annual employee / self-employment income |
| `DVGrsRentAmtAnnualr7` / `dvrentamtannualr7` / `RentAmtr7` | Rental income (primary + two fallbacks) |
| `fincvr7` / `DVNIINVr7` | Investment income (value + banded fallback) |
| `FSavAbr7` | Savings over last two years (banded) |
| `UNumHsr7` / `UBuyLetr7` | Second-home / BTL property counts |
| `hhldrr7` | Tenure (own/rent) |

**Household file (key fields):**

| WAS variable | Standardised name |
|---|---|
| `hvaluer7` / `DVHValueR7` | Value of main residence (primary + alt) |
| `DVOPrValR7` | Value of other properties |
| `DVFFAssetsR7_SUM` | Formal financial assets |
| `DVSaValR7_SUM` | Total savings |
| `TOTPENR7` | Voluntary pension wealth |
| `TotmortR7` | Outstanding mortgage debt |
| `TOTCSCR7_aggr` | Credit-card debt |
| `AllgdR7` | Value of household valuables |

See the `person_var_mapping`, `hhold_var_mapping`, and `LOGICAL_FALLBACK_PAIRS` dictionaries in `was_reader.py` for the complete list.

## Implementation notes

### Alignment with the HFCS builder

`SyntheticWASPopulation` and `SyntheticHFCSPopulation` now share the following behaviours so that GDP-accounting identities hold across both sources:

- Weighted sampling with replacement, passed through `output_shares` where applicable.
- Mortgage debt decomposed into HMR and other-properties components.
- Consumption weights matched by income via a constrained `scipy.optimize.minimize` problem (HFCS implementation ported).
- Financial wealth distribution fitted via the HFCS Fraction-Deposits formulation.
- `set_debt_installments` produces the same array contract (sum across vintages).
- Debt vintages and installment schedules constructed identically.
- Outlier removal applied post-sample on `Rent Paid`, `Income` and `consumption-share`.
- Investment rates anchored to the IOT household-GFCF total and then normalised in lockstep with the `Investment` column (avoids the t=0↔t=1 GFCF and Exports jump previously observed).

### Configuration mechanics

- `macro_data/configuration/countries.py` now includes `"GBR"` in `COUNTRIES_WITH_MICRODATA`, making `Country.UNITED_KINGDOM.has_microdata` return `True`.
- `macro_data/configuration_utils.create_country_configurations` sets `eu_proxy_country` on the country config whenever `proxy_country_dict` contains that country, regardless of `has_microdata`. This is the switch consumed by the dispatch table above.
- `macro_data/readers/default_readers.from_raw_data` loads WAS only for GBR *and* only when no proxy override is set, and keys the HFCS reader dict by the proxy country so `readers.hfcs[proxy]` is always populated when the proxy path is used.

## Accessing WAS-built data

```python
from macro_data.configuration.countries import Country

uk_country = wrapper.synthetic_countries[Country.UNITED_KINGDOM]
households = uk_country.population.household_data

# WAS-specific columns are exposed under the standardised names
btl_count = households["Number of Buy to Let Properties"]
valuables = households["Value of Household Valuables"]
pension_wealth = households["Voluntary Pension"]
cc_debt = households["Outstanding Balance of Credit Card Debt"]
```

`Country(StrEnum)` compares equal to the underlying 3-letter string, so `wrapper.synthetic_countries["GBR"]` also works — the `Country` enum is preferred for clarity.

## Tests

```powershell
# Unit tests: WAS reader, WAS population builder, proxy-override dispatch
uv run pytest tests/test_macro_data/unit/test_readers/test_population_data/test_was_reader.py -q
uv run pytest tests/test_macro_data/unit/test_processing/test_synthetic_population/test_was_population.py -q
uv run pytest tests/test_macro_data/unit/test_configuration/test_proxy_override.py -q

# Larger end-to-end smoke test
uv run pytest tests/test_was_integration.py -q
```

Coverage includes:

- **Variable-mapping matrix** (`test_was_reader.py`) — every standardised variable is checked across rounds 1–8 using the fallback-pair table, with `UserWarning` (not failure) emitted for rounds that genuinely lack the variable.
- **Population-builder regressions** (`test_was_population.py`) — fallback paths for savings rates, deposits, consumption normalisation, wealth distribution, plus a guard against `print()` statements reappearing in the module.
- **Dispatch rule** (`test_proxy_override.py`) — seven tests lock the native-vs-proxy routing covered in the table above.

## Troubleshooting

| Symptom | Likely cause | Resolution |
|---|---|---|
| `FileNotFoundError: No person files found matching pattern ...` | WAS `.dta` files not present under `raw_data/was/`. | Stage the files or, if you want to proceed without WAS, supply a proxy: `proxy_country_dict={"GBR": "FRA"}`. |
| `WARNING:root:WAS data files not found for GBR. Falling back to HFCS data.` | Same as above — reader-level fallback fired. | Provide the files, or switch to the proxy path explicitly. |
| `INFO` logs like `WAS reader: using fallback 'YInActr7' in place of 'YInAc' (round r7)` | Expected behaviour — an alias was used. | No action required. These are informational only. |
| `WARNING:root:WAS reader mapping: some standard variables are absent in one or more waves ...` | Older waves (rounds 1–5) are legitimately sparser than 6–8. | Expected. If the simulation year targets a newer round, this is a no-op. |
| Unexpected `KeyError` on a standardised column (e.g. `"Value of Household Vehicles"`) | Reader returned a mapping that couldn't be resolved even after fallbacks. | Check the round folder contents; file an issue with the round, column, and fallback attempted. |

Enable verbose logging for deeper inspection:

```python
import logging
logging.basicConfig(level=logging.INFO)
```

## File layout

```
macro_data/
├── readers/
│   └── population_data/
│       └── was_reader.py                       # Reader + variable mappings
└── processing/
    └── synthetic_population/
        ├── was_synthetic_population.py         # SyntheticWASPopulation builder
        ├── was_household_tools.py              # Household-level feature engineering
        └── was_individual_tools.py             # Individual-level feature engineering

tests/
├── test_was_integration.py                     # End-to-end smoke test
└── test_macro_data/unit/
    ├── test_configuration/
    │   └── test_proxy_override.py              # Dispatch-rule tests
    ├── test_processing/test_synthetic_population/
    │   └── test_was_population.py              # Builder regression tests
    └── test_readers/test_population_data/
        └── test_was_reader.py                  # Variable/fallback matrix

examples/
└── was_integration_example.py                  # Stand-alone illustrative script

docs/
└── was_integration.md                          # This file
```

## Roadmap

Items still on the wishlist:

- Extend round coverage as new WAS waves (beyond round 8) are released.
- Sharper missing-value imputation for the wealth-distribution tail.
- Optional UK regional disaggregation.
- Longitudinal WAS panel support.

## References

- [ONS Wealth and Assets Survey methodology](https://www.ons.gov.uk/peoplepopulationandcommunity/personalandhouseholdfinances/incomeandwealth/methodologies/wealthandassetssurvey)
- `macro_data` package: [README](../README.md)
- In-repo runnable example: `inet-macro-dev/process_data.py`
