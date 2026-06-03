from pathlib import Path
from dashboards import plot_lines
import pandas as pd

rel_df = pd.read_csv(
    Path("dev/results/processed_results/relative_scenario_exps.csv").resolve(),
    header=[0, 1],
    index_col=[0, 1, 2, 3],
    parse_dates=[3],
)
rel_df = rel_df.apply(pd.to_numeric, errors="coerce")
rel_df = rel_df.astype("float32")
print("Loaded df")

# Headline Figure
plot_lines(
    plot_path = Path("dev/results/plots/cb7_headline.png").resolve(),
    title = (
        "Headline Figures for full CB7 scenarios - with & without Subsidies"
        "\n"
        "(relative to Baseline)"
    ),
    data=rel_df,
    filter_dims = {"Scenario": ["All - Unsubsidised", "All - Firms & Households Subsidised"],
                   "var_level":"Global",
                   "var_name":["GDP","Unemployment Rate", "CPI", "Household Income"]},
    aesthetic_dims = {"hue":"Scenario","style":"Scenario","col":"var_name"},
)

# Individual Mechanism
plot_lines(
    plot_path = Path("dev/results/plots/gdp_mechanisms_sub.png").resolve(),
    title = (
        "GDP breakdown by individual mechanisms"
        "\n"
        "(relative to Basline)"
        ),
    data=rel_df,
    filter_dims = {"Scenario": ["Firms CAPEX - Subsidised", "Firms Energy",
                                "Households CAPEX - Subsidised", "Households Energy"],
                   "var_level":"Global",
                   "var_name":"GDP"},
    aesthetic_dims = {"hue":"Scenario","style":"Scenario"},
)

plot_lines(
    plot_path = Path("dev/results/plots/gdp_mechanisms_unsub.png").resolve(),
    title = (
        "GDP breakdown by individual mechanisms"
        "\n"
        "(relative to Basline)"
    ),
    data=rel_df,
    filter_dims = {"Scenario": ["Firms CAPEX - Unsubsidised", "Firms Energy",
                                "Households CAPEX - Unsubsidised", "Households Energy"],
                   "var_level":"Global",
                   "var_name":"GDP"},
    aesthetic_dims = {"hue":"Scenario","style":"Scenario"},
)

plot_lines(
    plot_path = Path("dev/results/plots/gdp_go_imp.png").resolve(),
    title = (
        "Macroeconomic breakdown figures for full CB7 scenario (no subsidy)"
        "\n"
        "(relative to Baseline)"
    ),
    data=rel_df,
    filter_dims = {"Scenario": "All - Unsubsidised",
                   "var_level":"Global",
                   "var_name":["GDP","Gross Output", "Imports"]},
    aesthetic_dims = {"hue":"Scenario","style":"Scenario","col":"var_name"},
)



# ['Firms CAPEX - Subsidised', 'Households Energy & CAPEX - Subsidised',
#        'Firms Energy & CAPEX - Subsidised',
#        'Households Energy & CAPEX - Unsubsidised', 'Households Energy',
#        'Firms CAPEX - Unsubsidised', 'Firms & Households CAPEX - Subsidised',
#        'Households CAPEX - Unsubsidised', 'All - Firms Subsidised',
#        'Firms Energy & CAPEX - Unsubsidised', 'Firms & Households Energy',
#        'All - Firms & Households Subsidised', 'Households CAPEX - Subsidised',
#        'Firms & Households CAPEX - Unsubsidised', 'Firms Energy',
#        'All - Households Subsidised', 'All - Unsubsidised']
