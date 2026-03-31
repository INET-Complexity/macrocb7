def _r_gdp(c): return c.economy.gdp_output()
def _r_unemployment_rate(c): return c.economy.unemployment_rate()
def _r_imports(c): return c.economy.total_imports()
def _r_exports(c): return c.economy.total_exports()
def _r_ppi(c): return c.economy.total_ppi_inflation()
def _r_cpi(c): return c.economy.total_cpi_inflation()
def _r_cfpi(c): return c.economy.total_cfpi_inflation()

def _r_firms_production(c): return c.firms.total_production()
def _r_firms_profits(c): return c.firms.total_profits()

def _r_gov_debt(c): return c.central_government.ts.get_aggregate("debt")
def _r_gov_revenue(c): return c.central_government.ts.get_aggregate("revenue")
def _r_gov_deficit(c): return c.central_government.ts.get_aggregate("deficit")

def _r_hh_income(c): return c.households.ts.get_aggregate("income")
def _r_hh_investment(c): return c.households.ts.get_aggregate("investment")
def _r_hh_consumption(c): return c.households.ts.get_aggregate("consumption")
def _r_hh_debt_total(c): return c.households.ts.get_aggregate("debt")
def _r_hh_wealth_total(c): return c.households.ts.get_aggregate("net_wealth")
def _r_hh_wealth_property(c):
    return [sum(x) for x in zip(
        c.households.ts.get_aggregate("wealth_main_residence"),
        c.households.ts.get_aggregate("wealth_other_properties"))]
def _r_hh_wealth_investment(c): return c.households.ts.get_aggregate("wealth_other_real_assets")
def _r_hh_wealth_savings(c): return c.households.ts.get_aggregate("wealth_deposits")

REPORTING_VARIABLES = {
    "GDP": _r_gdp,
    "Unemployment Rate": _r_unemployment_rate,
    "Imports": _r_imports,
    "Exports": _r_exports,
    "PPI": _r_ppi,
    "CPI": _r_cpi,
    "CFPI": _r_cfpi,
    "Firms Production": _r_firms_production,
    "Firms Profits": _r_firms_profits,
    "Government Debt": _r_gov_debt,
    "Government Revenue": _r_gov_revenue,
    "Government Deficit": _r_gov_deficit,
    "HH Income": _r_hh_income,
    "HH Investment": _r_hh_investment,
    "HH Consumption": _r_hh_consumption,
    "HH Debt: Total": _r_hh_debt_total,
    "HH Wealth: Total": _r_hh_wealth_total,
    "HH Wealth: Property": _r_hh_wealth_property,
    "HH Wealth: Investment": _r_hh_wealth_investment,
    "HH Wealth: Savings": _r_hh_wealth_savings,
}