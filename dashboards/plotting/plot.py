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


plot_lines(
    plot_path = Path("dev/results/plots").resolve(),
    data=rel_df,
    filter_dims = {"Scenario": ["All - Unsubsidised", "All - Firms & Households Subsidised"],
                   "var_level":"Global",
                   "var_name":["GDP","Unemployment Rate", "CPI", "Household Income"]},
    aesthetic_dims = {"hue":"Scenario","style":"Scenario","col":"var_name"},
)