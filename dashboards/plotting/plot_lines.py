import datetime as dt
import os
import re
import warnings
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_style("whitegrid"
            #   , rc={"axes.spines[:].set_visible":True}
            )

################ Variable Meta Data and processing ################
VAR_INFO = {
    # name: (relative_function, prefix, suffix)
    "GDP": ("% change", "£", "B", (0,7,1)),
    "Unemployment Rate": ("difference", "", "%", (-0.005,0.006,0.001)),
    "Imports": ("% change", "£", "B",(-8,4,1)),
    "Exports": ("% change", "£", "B",()),
    "CPI": ("% change", "", "%",(-1,6,1)),
    "Sales": ("% change", "£", "B",()),
    "Production": ("% change", "£", "B",()),
    "Wages": ("% change", "£", "B",()),
    "Profits": ("% change", "£", "B",()),
    "Capital Bought": ("% change", "£", "B",()),
    "Household Consumption": ("% change", "£", "B",(-1,6,1)),
    "Gross Output": ("% change", "£", "B", (-2,6,1)),
    "Government Debt": ("% change", "£", "B",()),
    "Government Revenue": ("% change", "£", "B",()),
    "Government Deficit": ("% change", "£", "B",()),
    "Household Income": ("% change", "£", "B",(-1,6,1)),
    "Household Investment": ("% change", "£", "B",()),
    "Household Debt Total": ("% change", "£", "B",()),
    "Household Wealth Total": ("% change", "£", "B",()),
    "Household Real Assets": ("% change", "£", "B",()),
    "Household Savings": ("% change", "£", "B",()),
    "Industry Capital expenditure": ("% change", "£", "M",()),
    "Industry Demand": ("% change", "£", "B",()),
    "Industry Production": ("% change", "£", "B",()),
    "Industry Sales": ("% change", "£", "B",()),
    "Average Industry Price": ("% change", "£", "",()),
    "Industry Price Inflation": ("% change", "", "%",()),
    "Household Industry Consumption": ("% change", "£", "B",()),
    "C27 to D Sales": ("% change", "£", "M",()),
    "Wage Ratio": ("% change", "", "%",()),
    "Profit Ratio": ("% change", "", "%",()),
    "Real GDP": ("% change", "£", "B", (-1,6,1)),
    "Debt to GDP": ("difference", "", "%",()),
}

def var_scale(relative, variable):
    rel_eq, _, scale, _ = VAR_INFO.get(variable, ("", "", "",""))

    if relative and (rel_eq=='% change'):
        return 1
    else:
        scale_factor = 1e-9 if scale=='B' else 1e-6 if scale=='M' else 1
        return scale_factor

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
    "Coal & Gas": "black",
    "Unshocked": "yellow",
    "Shocked":"green",
    "Coal & Gas & Mining Support":"black"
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

get_colours = lambda ls, dim: [energy_colours[x] for x in ls] if dim=="var_level" else [parse_scenario(x, "colour") for x in ls] if dim=="Scenario" else []


get_styles = lambda ls, dim: [parse_scenario(x, "style") for x in ls] if dim=="Scenario" else []

################ Plotting ################
def filter_data(
        data,
        time_unit: str = "Time",
        Scenario: list | str | slice = slice(None),
        Seed: list | str | slice = slice(None),
        Time: list | str | slice = slice(None),
        var_level: list | str | slice = slice(None),
        var_name: list | str | slice = slice(None),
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
    elif isinstance(data, pd.Series):
        data = data.to_frame("value")
    elif data.shape[1] == 1:
        data.columns = pd.Index(["value"])

    
    
    return data.reset_index()
    
def plot_lines(
        plot_path: Path,
        data: pd.DataFrame,
        filter_dims: dict,
        aesthetic_dims: dict,
        relative: bool = True,
        central_line: str = "median",
        confidence_intervals: list | None = None,
        sharey=True,
        legend: bool = False,
    ):
    
    data = filter_data(data, time_unit="Time", **filter_dims).drop("Seed", axis=1)

    if ("Scenario" in filter_dims):
        scenarios = filter_dims["Scenario"]
        scenarios = scenarios if isinstance(scenarios, list) else [scenarios]
        filter_dims["Scenario"] = ["All - Subsidised" if s=="All - Firms & Households Subsidised" else s for s in scenarios]
    
    # Scale data by variable(s) scale
    if isinstance(filter_dims["var_name"], str):
        scale = var_scale(relative, filter_dims["var_name"])
        data["value"] = data["value"]*scale
    elif isinstance(filter_dims["var_name"], list):
        if len(filter_dims["var_name"])==1:
            scale = var_scale(relative, filter_dims["var_name"])
            data["value"] = data["value"]*scale
        elif len(filter_dims["var_name"])>1:
            scales = {var: var_scale(relative, var) for var in filter_dims["var_name"]}
            scales_ls = [*scales.values()]

            if len(set(scales_ls))==1:
                data["value"] = data["value"] * scales_ls[0]
            else:
                data["value"] = data.apply(
                    lambda row: row["value"] * scales[row["Variable"]],
                    axis=1
                )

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
        print(f"Getting colour(s) from hue_dim:{hue_dim} & hue_order:{hue_order}")
        hue_order = hue_order if isinstance(hue_order, list) else [hue_order]
        aesthetic_dims["hue_order"] = hue_order
        aesthetic_dims["palette"] = sns.color_palette(get_colours(hue_order, hue_dim))
    if "style" in aesthetic_dims:
        style_dim = aesthetic_dims["style"]
        style_order = filter_dims[style_dim]
        style_order = style_order if isinstance(style_order, list) else [style_order]
        aesthetic_dims["style_order"] = style_order
        print(f"Getting style(s) from style_dim:{style_dim} & style_order:{style_order}")
        aesthetic_dims["dashes"] = get_styles(style_order, style_dim)
    if "col" in aesthetic_dims:
        col_order = filter_dims[aesthetic_dims["col"]]
        col_order = col_order if isinstance(col_order, list) else [col_order]
        aesthetic_dims["col_order"] = col_order
        if len(col_order)%2==0:
            aesthetic_dims["col_wrap"]=2
        else:
            aesthetic_dims["col_wrap"]=1
    
    if not legend:
        plotting_vars["legend"]=False

    if not sharey:
        plotting_vars["facet_kws"]={"sharey":False}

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
        height=3,
        aspect=2,
    ).set_titles("{col_name}").set(
        xlim=(dt.datetime(2014,1,1), dt.datetime(2050,1,1)),)

    if len(g.axes)==1:
        g.axes_dict[filter_dims["var_name"]] = g.axes[0][0]

    # Add axes details
    for var, ax in g.axes_dict.items():
        
        # Axis Title
        if var in filter_dims["var_name"]:
            var_name = var
            var_level = filter_dims["var_level"]
            ax.set_title(var)
        elif var in filter_dims["var_level"]:
            var_level = var
            var_name = filter_dims["var_name"]
            ax.set_title(var_name.replace("Industry",var_level).replace("Capital expenditure", "CAPEX"))
        elif var in filter_dims["Scenario"]:
            var_level = filter_dims["var_level"]
            var_name = filter_dims["var_name"]
            ax.set_title(var)
        
        var_info = VAR_INFO[var_name]

        # Axis y label
        if relative:
            if var in [var_name, var_level]:
                ax.set_ylabel(f"{var_info[0]} from Baseline")
            else:
                short_var = (var_name
                             .replace("Industry ","")
                             .replace("Capital expenditure","CAPEX")
                             .replace("Household","HH")
                             .replace("Average","Avg")
                )
                ax.set_ylabel(f"{short_var} {var_info[0]}")
            ax.axhline(y=0, color="grey", linewidth=0.5)
        else:
            ax.set_ylabel(f"{var_name} ({var_info[1]}{var_info[2]})")
        
        # Update y ticks
        if not sharey and var_info[3]:
            ax.set_yticks(np.arange(*var_info[3]))

        # Update x ticks
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        ax.xaxis.set_minor_locator(mdates.YearLocator(1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="x", which="minor", length=3, width=0.5, bottom=True, color="grey")
        ax.tick_params(axis="x", which="major", length=5, width=1, bottom=True, color="grey")

        # Add shock & carbon budget lines
        ax.axvline(x=dt.datetime(2025, 1, 1), linestyle="--", color="grey")
        ax.text(
            dt.datetime(2025, 1, 1),
            0.9,
            " Start",
            color="grey",
            va="bottom",
            ha="left",
            transform=ax.get_xaxis_transform(),
        )
        ax.axvline(x=dt.datetime(2028, 1, 1), linestyle=":", color="grey")
        ax.text(
            dt.datetime(2029, 12, 1),
            0.9,
            "CB5",
            color="grey",
            va="bottom",
            ha="left",
            transform=ax.get_xaxis_transform(),
        )
        ax.axvline(x=dt.datetime(2033, 1, 1), linestyle=":", color="grey")
        ax.text(
            dt.datetime(2034, 12, 1),
            0.9,
            "CB6",
            color="grey",
            va="bottom",
            ha="left",
            transform=ax.get_xaxis_transform(),
        )
        ax.axvline(x=dt.datetime(2038, 1, 1), linestyle=":", color="grey")
        ax.text(
            dt.datetime(2039, 12, 1),
            0.9,
            "CB7",
            color="grey",
            va="bottom",
            ha="left",
            transform=ax.get_xaxis_transform(),
        )
        ax.axvline(x=dt.datetime(2043, 1, 1), linestyle=":", color="grey")

    # Reposition Legend
    fig_legend = None
    if g.legend is not None:
        handles = g.legend.legend_handles
        labels = [t.get_text() for t in g.legend.get_texts()]
        g.legend.remove()
        g.figure.set_size_inches(3 * 2 * g._ncol, 3 * g._nrow)
        fig_legend = g.figure.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=2,
            frameon=True,
        )

    # Adjust figure layout to fit legend
    if fig_legend is not None:
        g.figure.canvas.draw()
        renderer = g.figure.canvas.get_renderer()
        fig_bbox = g.figure.get_window_extent(renderer)
        leg_bbox = fig_legend.get_window_extent(renderer)
        legend_height_frac = leg_bbox.height / fig_bbox.height
        new_top = 1.0 - legend_height_frac - 0.02
        g.figure.tight_layout(rect=[0, 0, 1, new_top])
    else:
        g.figure.tight_layout()

    g.savefig(plot_path)
    


    