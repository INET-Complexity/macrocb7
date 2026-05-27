import datetime as dt
import os
import re
import warnings
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_style("whitegrid")

################ Variable Meta Data and processing ################
VAR_INFO = {
    # name: (relative_function, prefix, suffix)
    "GDP": ("% change", "£", "B"),
    "Unemployment Rate": ("difference", "", "%"),  # Only Absolute difference
    "Imports": ("% change", "£", "B"),
    "Exports": ("% change", "£", "B"),
    "CPI": ("% change", "", "%"),
    "Sales": ("% change", "£", "B"),
    "Production": ("% change", "£", "B"),
    "Wages": ("% change", "£", "B"),
    "Profits": ("% change", "£", "B"),
    "Capital Bought": ("% change", "£", "B"),
    "Household Consumption": ("% change", "£", "B"),
    "Gross Output": ("% change", "£", "B"),
    "Government Debt": ("% change", "£", "B"),
    "Government Revenue": ("% change", "£", "B"),
    "Government Deficit": ("% change", "£", "B"),
    "Household Income": ("% change", "£", "B"),
    "Household Investment": ("% change", "£", "B"),
    "Household Debt Total": ("% change", "£", "B"),
    "Household Wealth Total": ("% change", "£", "B"),
    "Household Real Assets": ("% change", "£", "B"),
    "Household Savings": ("% change", "£", "B"),
    "Industry Capital expenditure": ("% change", "£", "M"),
    "Industry Demand": ("% change", "£", "B"),
    "Industry Production": ("% change", "£", "B"),
    "Industry Sales": ("% change", "£", "B"),
    "Average Industry Price": ("% change", "£", ""),
    "Industry Price Inflation": ("% change", "", "%"),
    "Household Industry Consumption": ("% change", "£", "B"),
    "C27 to D Sales": ("% change", "£", "M"),
    "Wage Ratio": ("% change", "", "%"),
    "Profit Ratio": ("% change", "", "%"),
    "Real GDP": ("% change", "£", "B"),
    "Debt to GDP": ("difference", "", "%"),
}

def var_scale_label(relative, variable):
    rel_eq, unit, scale = VAR_INFO.get(variable, ("", "", ""))

    if relative and (rel_eq=='% change'):
        ylabel = f"{rel_eq} from Baseline"
        return 1, ylabel
    else:
        ylabel = f"{rel_eq} from Baseline ({unit}{scale})" if relative else f"({unit}{scale})"
        scale_factor = 1e-9 if scale=='B' else 1e-6 if scale=='M' else 1
        return scale_factor, ylabel

################ Chart Style by attributes ################
unsub_colour = {  #
    "Firms & Households": "#ffac00",
    "Households": "#d59399",
    "Firms": "#b8a0ff"}
sub_colour = {
    "Firms & Households": "#A0522D",
    "Households": "#C20078",
    "Firms": "#7142ff"
}
energy_colours = {
    "Electricity": "green",
    "Petroleum": "blue",
    "Coal & Gas": "black"
}
mechanism_texture = {"CAPEX": "//", "Energy": "\\\\", "Energy & CAPEX": "xx"}
mechanism_linestyle = {"CAPEX": (5,5), "Energy": (1,1), "Energy & CAPEX": ""}

# Extract style attributes keys from scenario name
def parse_scenario(name: str, attribute: str):
    """
    Splits scenario name into useful information for plot style.
        Args:
            name (str): scenario name
        Returns:
            agent (str): who shock(s) is applied to: Firms | Households | Firms & Households | No-one
            mechanism (str): type of shock(s) applied: CAPEX | Energy | Energy & CAPEX | No
            subsidised (str): if CAPEX is subsidised: Unsubsidised | Subsidised
            sub_reciever (str): who recieves subsidy: Firms | Households | Firms & Households | No-one
    """
    if name == "Baseline":
        colour = "darkgrey"
        style = ""
        texture = ""

    elif " - " in name:
        left, subsidy_str = name.rsplit(" - ", 1)
        m = re.match(r"^.*?(Uns|S)ubsidised", subsidy_str)
        if m.group(1)=="Uns":
            sub=False
        else:
            sub=True

        if left == "All":
            agent = "Firms & Households"
            mechanism = "Energy & CAPEX"
        else:
            m = re.match(r"^(.*?)\s+(Energy & CAPEX|CAPEX|Energy)$", left)
            agent, mechanism = m.group(1), m.group(2)
        
        colour = sub_colour[agent] if sub else unsub_colour[agent]
        style = mechanism_linestyle[mechanism]
        texture = mechanism_texture[mechanism]

    else:
        m = re.match(r"^(.*?)\s*(Energy)", name)
        agent, mechanism = m.group(1), m.group(2)

        colour = unsub_colour[agent]
        style = mechanism_linestyle[mechanism]
        texture = mechanism_texture[mechanism]

    if attribute == "colour":
        return colour
    elif attribute == "style":
        return style
    else: 
        return texture

get_colours = lambda ls, dim: [energy_colours[x] for x in ls] if dim=="var_label" else [parse_scenario(x, "colour") for x in ls] if dim=="Scenario" else []


get_styles = lambda ls, dim: [parse_scenario(x, "style") for x in ls] if dim=="Scenario" else []

################ Plotting ################
def filter_data(
        data,
        time_unit: str = "Time",
        Scenario: list | slice = slice(None),
        Seed: list | slice = slice(None),
        Time: list | slice = slice(None),
        var_level: list | slice = slice(None),
        var_name: list | slice = slice(None),
):
    
    if time_unit == "Time":
        data = data.droplevel("Carbon Budget Period", axis=0)
    else:
        data = data.droplevel("Time", axis=0)

    data = data.loc[
        pd.IndexSlice[Scenario, Seed, Time],
        pd.IndexSlice[var_level, var_name]
    ]

    data.index = data.index.set_levels(data.index.levels[0].str.replace(
            "All - Firms & Households Subsidised",
            "All - Subsidised"
        ), 
        level=0)


    if isinstance(var_level, list) and isinstance(var_name, list):
        data = data.melt(
            var_name = ["Industry", "var_name"],
            ignore_index=False,
        )
    elif isinstance(var_level, list):
        data = data.melt(
            var_name = "Industry",
            ignore_index=False,
            col_level=0
        )
    elif isinstance(var_name, list):
        data = data.melt(
            var_name = "Variable",
            ignore_index=False,
            col_level=1
        )
    else:
        data.columns = pd.Index(["value"])
    
    return data.reset_index().drop("Seed", axis=1)
    
def plot_lines(
    plot_path: Path,
    title: str,
    data: pd.DataFrame,
    filter_dims: dict,
    aesthetic_dims: dict,
    relative: bool = True,
    central_line: str = "median",
    confidence_intervals: list | None = None,
):
    
    data = filter_data(data, time_unit="Time", **filter_dims)

    if ("Scenario" in filter_dims):
        filter_dims["Scenario"] = ["All - Subsidised" if s=="All - Firms & Households Subsidised" else s for s in filter_dims["Scenario"]]
    
    # Scale data by variable(s) scale
    if len(filter_dims["var_name"])==1:
        scale, ylabel = var_scale_label(relative, *filter_dims["var_name"])
        data["value"] = data["value"]*scale

    elif len(filter_dims["var_name"])>1:
        vars_info = {var: var_scale_label(relative, var) for var in filter_dims["var_name"]}
        scales = {var: vars_info[var][0] for var in filter_dims["var_name"]}
        scales_ls = [*scales.values()]
        ylabels = {var: vars_info[var][1] for var in filter_dims["var_name"]}
        ylabels_ls = [*ylabels.values()]

        if len(set(scales_ls))==1 and len(set(ylabels_ls))==1:
            data["value"] = data["value"] * scales_ls[0]
            ylabel = ylabels_ls[0]

        else:
            data["value"] = data.apply(
                lambda row: row["value"] * scales[row["Variable"]],
                axis=1
            )
            ylabel = ylabels

    # define seaborn errorbars method
    if confidence_intervals is None:
        plotting_vars = {"estimator": central_line}
    else:
        seaborn_ci = ("pi", max(confidence_intervals) - min(confidence_intervals))
        plotting_vars = {"estimator": central_line, "errorbar": seaborn_ci}

    # Define aesthetic parameters
    if "hue" in aesthetic_dims:
        hue_dim = aesthetic_dims["hue"]
        hue_order = filter_dims[hue_dim]
        aesthetic_dims["hue_order"] = hue_order
        aesthetic_dims["palette"] = sns.color_palette(get_colours(hue_order, hue_dim))
    if "style" in aesthetic_dims:
        style_dim = aesthetic_dims["style"]
        style_order = filter_dims[style_dim]
        aesthetic_dims["style_order"] = style_order
        aesthetic_dims["dashes"] = get_styles(style_order, style_dim)
    if "col" in aesthetic_dims:
        col_order = filter_dims[aesthetic_dims["col"]]
        aesthetic_dims["col_order"] = col_order
        if len(col_order)%2==0:
            aesthetic_dims["col_wrap"]=2
        else:
            aesthetic_dims["col_wrap"]=1
    
    aesthetic_dims = {
        k: "Industry" if v=="var_level" else "Variable" if v=="var_name" else v 
        for k,v in aesthetic_dims.items()
    }

    # Plot line(s) on Facet Grid
    g = sns.relplot(
        data, x="Time", y="value",
        kind="line",
        **aesthetic_dims,
        **plotting_vars,
        # legend="full",
        height=3,
        aspect=3,
        facet_kws={"sharey":False},
    ).set_titles("{col_name}")
    
    g.fig.subplots_adjust(top=.8)

    #add overall title
    g.fig.suptitle(title)

    # Add Shock start line
    for ax in g.axes.flat:
        ax.axvline(x=dt.datetime(2025, 1, 1), linestyle="--", color="grey")
        ax.text(
            dt.datetime(2025, 1, 1),
            0.97,
            " CCC shock start",
            color="grey",
            va="top",
            ha="left",
            transform=ax.get_xaxis_transform(),
        )

    # Add y axis label(s)
    if isinstance(ylabel, str):
        g.set(ylabel=ylabel)
    elif isinstance(ylabel, dict) and (aesthetic_dims["col"]=="var_name"):
        for var, ax in g.axes_dict.items():
            ax.set_ylabel(ylabel[var])

    # # Add legend if relevant
    # legend_list = []

    # if ("hue" in aesthetic_dims) and ("style" in aesthetic_dims):
    #     if aesthetic_dims["hue"] == aesthetic_dims["style"]:
    #         legend_list = [
    #             mlines.Line2D(
    #                 [0],[0],
    #                 label = aesthetic_dims["hue_order"][i],
    #                 color = aesthetic_dims["palette"][i],
    #                 linestyle = aesthetic_dims["dashes"][i],
    #                 linewidth=2.5
    #             )
    #             for i in range(len(aesthetic_dims["hue_order"]))
    #         ]
    #     else:
    #         colour_list = [
    #             mlines.Line2D(
    #                 [0],[0],
    #                 label = aesthetic_dims["hue_order"][i],
    #                 color = aesthetic_dims["palette"][i],
    #                 linestyle = "-",
    #                 linewidth=2.5
    #             )
    #             for i in range(len(aesthetic_dims["hue_order"]))
    #         ]
    #         style_list = [
    #             mlines.Line2D(
    #                 [0],[0],
    #                 label = aesthetic_dims["style_order"][i],
    #                 color = "black",
    #                 linestyle = aesthetic_dims["dashes"][i],
    #                 linewidth=2.5
    #             )
    #             for i in range(len(aesthetic_dims["style_order"]))
    #         ]
    #         legend_list = colour_list + style_list

    # elif "hue" in aesthetic_dims:
    #     legend_list = [
    #         mlines.Line2D(
    #             [0],[0],
    #             label = aesthetic_dims["hue_order"][i],
    #             color = aesthetic_dims["palette"][i],
    #             linestyle = "-",
    #             linewidth=2.5
    #         )
    #         for i in range(len(aesthetic_dims["hue_order"]))
    #     ]
        
    # elif "style" in aesthetic_dims:
    #     legend_list = [
    #         mlines.Line2D(
    #             [0],[0],
    #             label = aesthetic_dims["style_order"][i],
    #             color = "black",
    #             linestyle = aesthetic_dims["dashes"][i],
    #             linewidth=2.5
    #         )
    #         for i in range(len(aesthetic_dims["style_order"]))
    #     ]

    # if legend_list:

    #     g.figure.legend(
    #         handles=legend_list,
    #         loc="center left",
    #         bbox_to_anchor=(1.02, 0.5),
    #         frameon=True,
    #         handlelength=2.5,
    #     )

    #     g.figure.subplots_adjust(right=0.82)

    g.savefig(plot_path)
    


    