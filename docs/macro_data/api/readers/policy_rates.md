# PolicyRatesReader

Expected files:

- `bis_cb_policy_rates.csv` - Bank for International Settlements (BIS), Central bank policy rates

API: https://data.bis.org/static/bulk/WS_CBPOL_csv_col.zip

Especial cases:
- `policy_rate_sgp.csv` - if country code is SGP (Singapore). MAS SORA daily series.

    API: "https://eservices.mas.gov.sg/Statistics/dir/DomesticInterestRates.aspx"


- `policy_rate_cri.csv` - if country code is CRI (Costa Rica).  BCCR - Daily Monetary Policy Rate. Tasa de política monetaria. BCCR table code: 3541 (TPM)

    API: "https://apim.bccr.fi.cr/SDDE/api/Bccr.Ge.SDDE.Publico.Indicadores.API"

    Create an account on [BCCR (Banco Central de Costa Rica) to access the data](https://sdd.bccr.fi.cr/es/IndicadoresEconomicos/Inicio/). The account is free and you will receive a token to access the data.

  
  

::: macro_data.readers.economic_data.policy_rates
    options:
        members:
            - PolicyRatesReader
            - get_policy_rates
            - get_dates
            - prune
