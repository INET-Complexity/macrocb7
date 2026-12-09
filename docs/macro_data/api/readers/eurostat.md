# EuroStatReader
Expected files:

eurostat_capital_stock_by_industry.csv (FRANCE ONLY)
[Capital stocks by industry (NACE Rev.2) and detailed asset type](https://ec.europa.eu/eurostat/databrowser/view/nama_10_nfa_st/default/table?lang=en)

eurostat_gva_income_by_industry.csv (FRANCE ONLY)
[Gross value added at basic prices by industry (NACE Rev.2)](https://ec.europa.eu/eurostat/databrowser/view/nama_10_a64/default/table?lang=en&utm_source=chatgpt.com)
`B1G` measures gross value added, while `D1` measures compensation of employees. Both use the same monetary unit, making them suitable for calculating the labour share of gross value added

eurostat_cbdebt_ratios.csv (Loans)
[Financial flows and stocks -> Financial balance sheets - annual data - Liabilities](https://ec.europa.eu/eurostat/databrowser/bookmark/eb62d909-07d1-4a15-a49b-9cffca4bee27?lang=en&createdAt=2026-11-13T09:35:15Z)

eurostat_cbequity_ratios.csv
[Financial flows and stocks -> Financial balance sheets - annual data - Assets](https://ec.europa.eu/eurostat/databrowser/bookmark/88174a5e-5107-43dc-9d42-deee1defca31?lang=en&createdAt=2026-11-13T09:34:29Z)


eurostat_central_govdebt_ratios.csv
[Government deficit/surplus, debt and associated data](https://ec.europa.eu/eurostat/api/dissemination/sdmx/3.0/data/dataflow/ESTAT/gov_10dd_edpt1/1.0/*.*.*.*.*?c[freq]=A&c[unit]=PC_GDP&c[sector]=S1311&c[na_item]=GD&c[geo]=BE,BG,CZ,DK,DE,EE,IE,EL,ES,FR,HR,IT,CY,LV,LT,LU,HU,MT,NL,AT,PL,PT,RO,SI,SK,FI,SE&c[TIME_PERIOD]=2025,2024,2023,2022,2021,2020,2019,2018,2017,2016,2015,2014,2013,2012,2011,2010,2009,2008,2007,2006,2005,2004,2003,2002,2001,2000,1999,1998,1997,1996)

eurostat_cpi.csv
[Consumer price index](https://ec.europa.eu/eurostat/databrowser/view/prc_ipc_g20/default/table?lang=en)

eurostat_firmdebt_ratios.csv
[Non-financial corporations' outstanding loan liabilities](https://ec.europa.eu/eurostat/api/dissemination/sdmx/3.0/data/dataflow/ESTAT/nasa_10_f_bs/1.0?c[freq]=A&c[unit]=PC_GDP&c[co_nco]=NCO&c[sector]=S11&c[finpos]=LIAB&c[na_item]=F4&format=csvdata&formatVersion=1.0)

eurostat_firmdeposit_ratios.csv
[Non-financial corporations' currency and deposits](https://ec.europa.eu/eurostat/api/dissemination/sdmx/3.0/data/dataflow/ESTAT/nasa_10_f_bs/1.0?c%5Bfreq%5D=A&c%5Bunit%5D=PC_GDP&c%5Bco_nco%5D=NCO&c%5Bsector%5D=S11&c%5Bfinpos%5D=ASS&c%5Bna_item%5D=F2&format=csvdata&formatVersion=1.0)

eurostat_firm_surplus.csv
[Symmetric input-output table at basic prices (product by product): total stock/flow, total products and final uses](https://ec.europa.eu/eurostat/databrowser/view/naio_10_cp1700/default/table?lang=en)

eurostat_gdp.csv
[Quarterly national accounts: Gross domestic product at market prices](https://ec.europa.eu/eurostat/databrowser/view/namq_10_gdp/default/table?lang=en)

eurostat_general_govdebt_ratios.csv
[Government deficit/surplus, debt and associated data](https://ec.europa.eu/eurostat/databrowser/bookmark/9522b524-44d3-4d02-a110-dc5c0cb5d81e?lang=en&createdAt=2026-11-13T13:35:39Z)

eurostat_hh_property_income.csv
[Property income: Households, Received](https://ec.europa.eu/eurostat/databrowser/bookmark/9d12ae79-08e7-47c9-8fed-e4badaff833a?lang=en&createdAt=2026-11-13T13:54:16Z)

eurostat_hh_surplus_income.csv
[Operating surplus and mixed income, net](https://ec.europa.eu/eurostat/databrowser/bookmark/367b8c57-5bd1-4fd9-8539-2d0ff42c6a17?lang=en&createdAt=2026-11-13T14:17:36Z)


eurostat_longterm_govbond_rates.csv
[Maastricht criterion bond yields](https://ec.europa.eu/eurostat/databrowser/view/irt_lt_mcby_a/default/table?lang=en)

irt_st_a.csv
[Money market interest rates - annual data](https://ec.europa.eu/eurostat/databrowser/view/irt_st_a__custom_24284471/default/table)

lfst_hhnhtych.csv
[Number of private households, in thousands of households](https://ec.europa.eu/eurostat/databrowser/bookmark/e00bd241-50ef-4dab-826d-0d11881ac381?lang=en&createdAt=2026-11-13T14:36:39Z)

naio_10_cp1700.csv
[Symmetric input-output table at basic prices (product × product)](https://ec.europa.eu/eurostat/databrowser/view/naio_10_cp1700__custom_24303009/default/table)
Column names that changed in the last version of query: induse -> prd_use, prod_na -> prd_ava

nama_10_nfa_fl.csv
[Capital formation by industry (NACE Rev.2) and detailed asset type. Dataset was replaced by] https://ec.europa.eu/eurostat/en/web/products-datasets/-/NAMA_10_A64_P5


Optional:
nama_10_a64.json
[Gross value added and income by detailed industry (NACE Rev. 2) - Dwellings (gross)](https://ec.europa.eu/eurostat/databrowser/bookmark/b703fa8a-32f2-47da-9c37-62a5022582b0?lang=en&createdAt=2026-11-13T19:41:01Z)

nama_10_nfa_st.csv/nama_10_nfa_st.json
[Cross-classification of fixed assets by industry and by asset (stocks)](https://ec.europa.eu/eurostat/databrowser/view/nama_10_nfa_st/default/table)


namq_10_gdp.csv
[Gross domestic product (GDP) and main components (output, expenditure and income): Gross domestic product at market prices](https://ec.europa.eu/eurostat/databrowser/view/namq_10_gdp/default/table?lang=en)

nasa_10_f_bs.csv
[Financial balance sheets](https://ec.europa.eu/eurostat/databrowser/view/nasa_10_f_bs/default/table?lang=en)

**Without UK data**. Dataset last update: 30/10/26 11:00:00

Once you download the data, you have to transpose the "TIME_PERIOD" column and substitute all empty cells with ": ". 
```
python
url = (
"https://ec.europa.eu/eurostat/api/dissemination/"
"sdmx/3.0/data/dataflow/ESTAT/nasa_10_f_bs/1.0"
)

# --------------------------------------------------
# EU countries
# --------------------------------------------------

geo = [
"AT", "BE", "BG", "CY", "CZ", "DE", "DK",
"EE", "EL", "ES", "FI", "FR", "HR", "HU",
"IE", "IT", "LT", "LU", "LV", "MT", "NL",
"PL", "PT", "RO", "SE", "SI", "SK"
]


# --------------------------------------------------
# Query
# --------------------------------------------------
#
# sector      = ALL
# finpos      = ALL
# na_item     = ALL
# time        = ALL
# geo         = selected EU countries
# unit        = MIO_NAC
# co_nco      = NCO
# --------------------------------------------------

params = {
"c[freq]": "A",
"c[unit]": "MIO_NAC",
"c[co_nco]": "NCO",
"c[geo]": ",".join(geo),
# Metadata + observation flags
"format": "csvdata",
"formatVersion": "2.0",
"labels": "id",
"attributes": "all",
"measures": "all",
"returnLastUpdateDate": "true",
"compress": "false"
}
```

nasa_10_nf_tr.csv
[Financial transactions](https://ec.europa.eu/eurostat/databrowser/view/nasa_10_f_tr/default/table)

**Without UK, NO (Norway) data**. Dataset last update: 29/10/26 23:00:00

```python
freq     = A
unit     = CP_MNAC
direct   = PAID, RECV
na_item  = B2A3N, D4, D41
sector   = S11, S12, S14
time     = ALL

geo_eu  = [
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR",
    "DE", "EL", "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL",
    "PL", "PT", "RO", "SK", "SI", "ES", "SE"
]

geo_non_eu = [
    # Additional European countries
    "CH",  # Switzerland
    "IS",  # Iceland
    "RS",  # Serbia
    "TR"  # Türkiye
]
```

perc_growth_sector_B.csv -> Sector B (Mining and quarrying) 
perc_growth_sector_C.csv -> Sector C (Manufacturing)
perc_growth_sector_D.csv -> Sector D (Electricity, Gas, Steam and Air Conditioning Supply)

[Production in industry - monthly data](https://ec.europa.eu/eurostat/databrowser/view/sts_inpr_m__custom_12618101/default/table?)

Once you download the data, you have to transpose the "TIME_PERIOD" column.

perc_growth_sector_F.csv
[Production in construction, monthly data](https://ec.europa.eu/eurostat/databrowser/view/sts_copr_m/default/table?lang=en)

perc_growth_services.csv #ToDo


sector_l_iot.csv
[Symmetric input-output table at basic prices (product by product)](https://ec.europa.eu/eurostat/databrowser/view/naio_10_cp1700/default/table?lang=en)

tec00132_linear.csv
[Investment by institutional sectors] (https://ec.europa.eu/eurostat/databrowser/view/tec00132/default/table)
**Also used for UK post-brexit.**

::: macro_data.readers.economic_data.eurostat_reader
    options:
        members:
            - EuroStatReader
            - get_files_with_codes
            - country_code_switch
            - find_value
            - nonfin_firm_debt_ratios
            - get_total_nonfin_firm_debt
            - get_total_fin_firm_debt
            - get_total_household_deposits
            - get_total_household_fixed_assets
            - nonfin_firm_deposit_ratios
            - get_quarterly_gdp
            - get_monthly_gdp
            - get_total_nonfin_firm_deposits
            - get_total_bank_equity
            - cb_debt_ratios
            - cb_equity_ratios
            - general_gov_debt_ratios
            - central_gov_debt_ratios
            - shortterm_interest_rates
            - longterm_central_gov_bond_rates
            - dividend_payout_ratio
            - firm_risk_premium
            - number_of_households
            - taxrate_on_capital_formation
            - get_perc_sectoral_growth
            - get_total_industry_debt_and_deposits
            - get_imputed_rent_fraction_of_country
            - get_investment_fractions_of_country
            - get_imputed_rent_fraction
            - prune
