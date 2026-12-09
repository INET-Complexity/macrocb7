"""Axis text and scaling for the results charts."""

from __future__ import annotations

import datetime as dt
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Annotation

from macromodel.utils_cb7 import results_processing_plot as plots


def test_display_names_drop_units_and_mark_real_nominal():
    assert plots.display_name("GDP_nominal") == "GDP, nominal"
    assert plots.display_name("Household Consumption Electricity_real") == "Household Consumption Electricity, real"
    assert plots.display_name("Deficit Risk Premium (pp)") == "Deficit Risk Premium"
    assert plots.display_name("C27_to_D351_sales_LCU") == "C27 to D351 sales"
    assert plots.display_name("inflation") == "Price index"
    assert plots.display_name("CPI YoY % change") == "CPI year-on-year change"


def test_units_match_how_the_series_are_stored():
    assert plots.axis_unit("GDP_nominal", relative=False) == "£ billion"
    assert plots.axis_unit("GDP_nominal", relative=True) == "%"
    assert plots.plotted_scale("GDP_nominal", relative=False) == 1e-9
    assert plots.plotted_scale("GDP_nominal", relative=True) == 1.0

    assert plots.axis_unit("Unemployment Rate", relative=False) == "Percent"
    assert plots.axis_unit("Unemployment Rate", relative=True) == "pp"
    assert plots.plotted_scale("Unemployment Rate", relative=True) == 100.0

    assert plots.axis_unit("CPI Level", relative=False) == "Index"
    assert plots.axis_unit("CPI Level", relative=True) == "Index points"
    assert plots.axis_unit("CPI YoY % change", relative=False) == "Percent"
    assert plots.axis_unit("CPI YoY % change", relative=True) == "pp"
    assert plots.plotted_scale("CPI YoY % change", relative=False) == 1.0
    assert plots.plot_spec("CPI YoY % change").relative_function is plots.absolute_difference
    assert "Government Debt Interest_nominal" in plots.CUSTOM_OUTPUT_VARIABLES
    assert "Government Debt Interest_real" in plots.CUSTOM_OUTPUT_VARIABLES
    assert plots.axis_unit("Government Debt Interest_nominal", relative=False) == "£ billion"
    assert plots.plotted_scale("Government Debt Interest_nominal", relative=False) == 1e-9
    assert plots.axis_unit("Government Debt Interest_nominal", relative=True) == "%"
    assert plots.display_name("Government Debt Interest_real") == "Government Debt Interest, real"
    assert "Government VAT_nominal" in plots.CUSTOM_OUTPUT_VARIABLES
    assert "Government Income Taxes_real" in plots.CUSTOM_OUTPUT_VARIABLES
    assert plots.axis_unit("Government VAT_nominal", relative=False) == "£ billion"
    assert plots.axis_unit("Government Debt / GDP", relative=False) == "Percent"
    assert plots.axis_unit("Government Debt / GDP", relative=True) == "%"
    assert plots.plotted_scale("Government Debt / GDP", relative=False) == 1.0
    assert plots.plotted_scale("Government Debt / GDP", relative=True) == 1.0
    assert plots.plot_spec("Government Debt / GDP").relative_function is plots.rate_difference
    assert plots.axis_unit("Central Bank Policy Rate", relative=False) == "Percent"
    assert plots.axis_unit("prices", relative=False) == "£"
    assert plots.axis_unit("real_amount_bought_as_capital_goods", relative=False) == "£ million"
    assert plots.display_name("wage_bill") == "Wage bill"
    assert plots.display_name("employment") == "Employment"
    assert plots.axis_unit("wage_bill", relative=False) == "£ billion"
    assert plots.plotted_scale("wage_bill", relative=False) == 1e-9
    assert plots.axis_unit("employment", relative=False) == "Employees"
    assert plots.axis_unit("employment", relative=True) == "%"
    assert {"wage_bill", "employment"} <= plots.CUSTOM_OUTPUT_VARIABLES


def test_relative_runs_by_scenario_converts_baselines_once(monkeypatch):
    times = pd.to_datetime(["2020-01-01", "2021-01-01"])

    def frame(values):
        return pd.DataFrame(
            values,
            index=pd.Index(times, name="Time"),
            columns=pd.MultiIndex.from_tuples([("Global", "GDP_nominal")]),
        )

    baseline_runs = {1: frame([10, 20]), 2: frame([20, 40])}
    shock_a_runs = {1: frame([11, 22]), 2: frame([22, 44])}
    shock_b_runs = {1: frame([9, 20]), 2: frame([18, 40])}
    original_convert = plots._numeric_float_frame
    conversion_counts = {}

    def count_conversion(data):
        conversion_counts[id(data)] = conversion_counts.get(id(data), 0) + 1
        return original_convert(data)

    monkeypatch.setattr(plots, "_numeric_float_frame", count_conversion)
    monkeypatch.setattr(plots, "COL_RELATIVE_FUNCTION_MAPPING", {"GDP_nominal": plots.rate_difference})

    relative = plots.relative_runs_by_scenario(
        {"Baseline": baseline_runs, "shock_a": shock_a_runs, "shock_b": shock_b_runs}
    )

    assert all(conversion_counts[id(data)] == 1 for data in baseline_runs.values())
    assert all(conversion_counts[id(data)] == 1 for data in shock_a_runs.values())
    assert all(conversion_counts[id(data)] == 1 for data in shock_b_runs.values())
    assert np.allclose(relative["shock_a"][("Global", "GDP_nominal")], 10.0)
    assert np.allclose(relative["shock_b"][("Global", "GDP_nominal")], [-10.0, 0.0, -10.0, 0.0])


def test_relative_runs_coalesces_missing_column_warnings(capsys):
    times = pd.to_datetime(["2020-01-01", "2021-01-01"])

    def frame(values):
        return pd.DataFrame(
            values,
            index=pd.Index(times, name="Time"),
            columns=pd.MultiIndex.from_tuples([("Global", "GDP_nominal")]),
        )

    baselines = {1: frame([10, 20]), 2: frame([20, 40])}
    shocks = {1: frame([11, 22]), 2: frame([22, 44])}

    plots.relative_runs(
        shocks,
        baselines,
        "shock",
        {
            "GDP_nominal": plots.rate_difference,
            "missing_variable": plots.rate_difference,
        },
    )

    warnings = capsys.readouterr().err
    assert warnings.count("Column missing_variable not found in baseline dataframe") == 1
    assert warnings.count("Column missing_variable not found in shock dataframe") == 1
    assert warnings.count("for 2 of 2 common runs.") == 2
    assert "seed=" not in warnings


def test_carbon_budget_ticks_are_short():
    assert plots.cb_names(dt.datetime(2020, 1, 1)) == "Spin-up"
    assert plots.cb_names(dt.datetime(2030, 6, 1)) == "CB5"
    assert plots.cb_names(dt.datetime(2035, 6, 1)) == "CB6"
    assert plots.cb_names(dt.datetime(2040, 6, 1)) == "CB7"
    assert plots.cb_names(dt.datetime(2043, 1, 1)) == "CB8"
    assert plots.cb_names(dt.datetime(2047, 10, 1)) == "CB8"
    assert plots.cb_names(dt.datetime(2048, 1, 1)) == "After CB8"


def _capture(monkeypatch):
    captured = {}

    def grab(fig, results_path, name):
        fig.savefig(io.BytesIO(), format="png")
        ax = fig.axes[0]
        captured["ylabel"] = ax.get_ylabel()
        captured["xlabel"] = ax.get_xlabel()
        title_artist = next((text for text in fig.texts if text.get_gid() == "title"), None)
        captured["title"] = "" if title_artist is None else title_artist.get_text()
        assert title_artist is not None
        captured["title_align"] = title_artist.get_horizontalalignment()
        captured["title_size"] = title_artist.get_fontsize()
        renderer = fig.canvas.get_renderer()
        title_box = title_artist.get_window_extent(renderer)
        captured["title_inside_figure"] = 0 <= title_box.y0 and title_box.y1 <= fig.bbox.height
        ylabel_box = ax.yaxis.label.get_window_extent(renderer)
        captured["title_ylabel_left_delta"] = float(title_box.x0 - ylabel_box.x0)
        family = title_artist.get_fontfamily()
        captured["title_family"] = family if isinstance(family, str) else " ".join(family)
        subtitle = next((text for text in fig.texts if text.get_gid() == "subtitle"), None)
        captured["subtitle"] = "" if subtitle is None else subtitle.get_text()
        captured["subtitle_size"] = None if subtitle is None else subtitle.get_fontsize()
        subtitle_family = "" if subtitle is None else subtitle.get_fontfamily()
        captured["subtitle_family"] = subtitle_family if isinstance(subtitle_family, str) else " ".join(subtitle_family)
        if subtitle is not None:
            subtitle_box = subtitle.get_window_extent(renderer=renderer)
            axes_box = ax.get_window_extent(renderer=renderer)
            captured["subtitle_inside_figure"] = 0 <= subtitle_box.y0 and subtitle_box.y1 <= fig.bbox.height
            captured["subtitle_ylabel_left_delta"] = float(subtitle_box.x0 - ylabel_box.x0)
            captured["subtitle_bottom_gap"] = float(subtitle_box.y0 - axes_box.y1) * 72 / fig.dpi
            captured["title_subtitle_gap"] = float(title_box.y0 - subtitle_box.y1) * 72 / fig.dpi
        tick_sizes = [tick.get_fontsize() for tick in ax.get_yticklabels() if tick.get_text()]
        captured["tick_size"] = tick_sizes[0] if tick_sizes else None
        axes_box = ax.get_window_extent(renderer)
        captured["left_margin"] = float(axes_box.x0 - fig.bbox.x0)
        captured["top_margin"] = float(fig.bbox.y1 - axes_box.y1)
        captured["ylim"] = ax.get_ylim()
        captured["texts"] = [text.get_text() for text in ax.texts if text.get_gid() != "subtitle"]
        captured["colours"] = [text.get_color() for text in ax.texts]
        captured["annotation_offsets"] = [text.get_position()[0] for text in ax.texts if isinstance(text, Annotation)]
        captured["xticks"] = [tick.get_text() for tick in ax.get_xticklabels()]
        captured["xlabel_weight"] = ax.xaxis.label.get_fontweight()
        captured["ylabel_weight"] = ax.yaxis.label.get_fontweight()
        captured["xtick_weights"] = [tick.get_fontweight() for tick in ax.get_xticklabels() if tick.get_text()]
        captured["ytick_weights"] = [tick.get_fontweight() for tick in ax.get_yticklabels() if tick.get_text()]
        captured["xlim"] = ax.get_xlim()
        legend = fig.legends[0] if fig.legends else ax.get_legend()
        captured["legend"] = [] if legend is None else [text.get_text() for text in legend.get_texts()]
        captured["legend_below"] = _legend_sits_below(fig, legend)
        captured["line_colours"] = [line.get_color() for line in ax.lines if line.get_linestyle() in ("-", "solid")]
        captured["stacks"] = [
            [float(value) for value in container.datavalues]
            for container in ax.containers
            if hasattr(container, "datavalues")
        ]
        plt.close(fig)

    monkeypatch.setattr(plots, "save_plot", grab)
    return captured


def _legend_sits_below(fig, legend) -> bool:
    """True when the legend is under the axes and within their width.

    The y-axis title shifts the axes right of the figure centre, so the legend
    is allowed to sit a little left of the axes centre.
    """
    if legend is None:
        return False
    renderer = fig.canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer)
    axes_box = fig.axes[0].get_window_extent(renderer)
    centre = (float(legend_box.x0) + float(legend_box.x1)) / 2
    below = float(legend_box.y1) <= float(axes_box.y0) + 2
    within_axes = float(axes_box.x0) < centre < float(axes_box.x1)
    return below and within_axes


def _global_frame(var_name, values):
    index = pd.MultiIndex.from_product(
        [[0, 1], pd.to_datetime(["2016-03-31", "2020-03-31", "2026-03-31", "2034-03-31"])],
        names=["Seed", "Time"],
    )
    frame = pd.DataFrame(np.tile(values, 2), index=index, columns=pd.Index([var_name]))
    frame.columns = pd.MultiIndex.from_product([["Global"], [var_name]])
    return frame


def test_government_spending_stacks_consumption_and_interest(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    index = pd.MultiIndex.from_product(
        [[0, 1], pd.to_datetime(["2016-03-31", "2020-03-31"])],
        names=["Seed", "Time"],
    )
    columns = pd.MultiIndex.from_product(
        [
            ["Global"],
            [
                "Government Consumption",
                "Government Social Transfers_nominal",
                "Government Debt Interest_nominal",
                "Government Gilt Redemptions_nominal",
            ],
        ]
    )
    values = np.tile(
        np.column_stack([[100e9, 110e9], [30e9, 40e9], [10e9, 20e9], [5e9, 15e9]]),
        (2, 1),
    )
    frame = pd.DataFrame(values, index=index, columns=columns)

    plots.plot_government_spending(tmp_path, frame, "Baseline")

    assert captured["ylabel"] == "£ billion"
    assert captured["title"] == "Government spending, nominal"
    assert captured["subtitle"] == "Baseline"
    assert captured["legend"] == ["Consumption", "Social transfers", "Debt interest", "Gilt redemptions"]
    assert captured["legend_below"]
    assert np.allclose(captured["stacks"][0], [100.0, 110.0])
    assert np.allclose(captured["stacks"][1], [30.0, 40.0])
    assert np.allclose(captured["stacks"][2], [10.0, 20.0])
    assert np.allclose(captured["stacks"][3], [5.0, 15.0])


def test_government_revenue_stacks_its_sources(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    components = plots.GOVERNMENT_REVENUE_COMPONENTS
    index = pd.MultiIndex.from_product(
        [[0, 1], pd.to_datetime(["2016-03-31", "2020-03-31"])],
        names=["Seed", "Time"],
    )
    block = np.vstack([np.arange(1, len(components) + 1), np.arange(1, len(components) + 1) * 2]) * 1e9
    frame = pd.DataFrame(
        np.tile(block, (2, 1)),
        index=index,
        columns=pd.MultiIndex.from_product([["Global"], [name for name, _label in components]]),
    )

    plots.plot_government_revenue(tmp_path, frame, "Baseline")

    assert captured["ylabel"] == "£ billion"
    assert captured["title"] == "Government revenue, nominal"
    assert captured["subtitle"] == "Baseline"
    assert captured["legend"] == [label for _name, label in components]
    assert captured["legend_below"]
    assert np.allclose(captured["stacks"][0], [1.0, 2.0])
    assert np.allclose(captured["stacks"][-1], [len(components), 2 * len(components)])


def test_government_spending_is_skipped_without_both_components(tmp_path, monkeypatch):
    called = {}

    def grab(*_args, **_kwargs):
        called["saved"] = True

    monkeypatch.setattr(plots, "save_plot", grab)
    plots.plot_government_spending(tmp_path, _global_frame("Government Consumption", [1e9, 1e9, 1e9, 1e9]), "Baseline")
    assert called == {}


def test_baseline_plots_are_absolute_lines_without_a_shock_scenario(tmp_path):
    for seed, debt_interest in ((1, [1e9, 2e9]), (2, [3e9, 4e9])):
        frame = pd.DataFrame(
            {
                "Government Consumption": [10e9, 12e9],
                "Government Social Transfers_nominal": [4e9, 5e9],
                "Government Debt Interest_nominal": debt_interest,
                "Government Gilt Redemptions_nominal": [0.5e9, 0.5e9],
                "Not a plotted column": [1.0, 1.0],
            }
        )
        frame.to_csv(tmp_path / f"GBR_run_{seed}.csv")

    plots.produce_baseline_plots(tmp_path, max_workers=2)

    plot_dir = tmp_path / "plots" / "absolute" / "global"
    assert (plot_dir / "Government Consumption.png").exists()
    assert (plot_dir / "Government Debt Interest_nominal.png").exists()
    assert (plot_dir / "Government Spending.png").exists()
    assert not (tmp_path / "plots" / "relative").exists()
    assert not (plot_dir / "Not a plotted column.png").exists()


def test_line_axis_uses_the_unit_and_scales_billions(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    plots.plot_line(
        tmp_path,
        _global_frame("GDP_nominal", [1.8e12, 1.9e12, 2.0e12, 2.1e12]),
        "Baseline",
        "GDP_nominal",
        relative=False,
        confidence_intervals=[5, 25, 75, 95],
    )
    assert captured["ylabel"] == "£ billion"
    assert captured["ylabel_weight"] == "bold"
    assert captured["xlabel"] == ""
    assert set(captured["xtick_weights"]) == {"normal"}
    assert set(captured["ytick_weights"]) == {"normal"}
    assert captured["title"] == "GDP, nominal"
    assert captured["subtitle"] == "Baseline"
    assert captured["title_inside_figure"]
    assert captured["subtitle_inside_figure"]
    assert captured["subtitle_size"] < captured["title_size"]
    assert "sans" in captured["subtitle_family"].lower()
    assert abs(captured["subtitle_ylabel_left_delta"]) < 1
    assert captured["subtitle_bottom_gap"] >= plots.SUBTITLE_GAP - 0.5
    assert captured["title_align"] == "left"
    assert abs(captured["title_ylabel_left_delta"]) < 1
    assert captured["title_size"] >= 20
    assert captured["title_subtitle_gap"] >= plots.TITLE_SUBTITLE_GAP - 0.5
    assert captured["tick_size"] < captured["title_size"]
    assert "serif" in captured["title_family"].lower()
    assert captured["left_margin"] > 40
    assert captured["top_margin"] > 40
    assert captured["legend"] == []
    assert captured["ylim"][1] < 1e6


def test_line_charts_drop_2050_q2_to_q4(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    times = pd.to_datetime(["2049-10-01", "2050-01-01", "2050-04-01", "2050-07-01", "2050-10-01"])
    index = pd.MultiIndex.from_product([[0], times], names=["Seed", "Time"])
    frame = pd.DataFrame(
        [1.0, 2.0, 30.0, 40.0, 50.0],
        index=index,
        columns=pd.MultiIndex.from_product([["Global"], ["Unemployment Rate"]]),
    )
    plots.plot_line(tmp_path, frame, "Baseline", "Unemployment Rate")
    assert captured["xlim"][1] == plots.mdates.date2num(dt.datetime(2050, 4, 1))
    assert captured["ylim"][1] < 250


def _quarterly_frame(var_name, values, level="Global"):
    times = pd.to_datetime(["2016-01-01", "2020-01-01", "2050-01-01", "2050-04-01"])
    index = pd.MultiIndex.from_product([[0, 1], times], names=["Seed", "Time"])
    return pd.DataFrame(
        np.tile(values, 2),
        index=index,
        columns=pd.MultiIndex.from_product([[level], [var_name]]),
    )


def test_overlay_line_draws_baseline_and_scenario_in_their_colours(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    plots.plot_overlay_line(
        tmp_path,
        _quarterly_frame("GDP_nominal", [1.5e12, 1.6e12, 1.7e12, 9e12]),
        _quarterly_frame("GDP_nominal", [1.5e12, 1.8e12, 2.0e12, 9e12]),
        "Firm energy shock",
        "GDP_nominal",
    )
    assert captured["ylabel"] == "£ billion"
    assert "relative" not in captured["title"].lower()
    assert captured["title"].startswith("GDP, nominal")
    assert captured["subtitle"].startswith("Firm energy shock and baseline")
    assert captured["legend"] == ["Baseline", "Firm energy shock"]
    assert captured["legend_below"]
    assert captured["ylim"][1] < 5000
    baseline = plots.scenario_colour("Baseline")
    shock = plots.scenario_colour("Firm energy shock")
    assert shock != baseline
    drawn = [tuple(colour[:3]) for colour in captured["line_colours"]]
    assert baseline in drawn
    assert shock in drawn


def test_relative_rate_axis_is_percentage_points(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    plots.plot_line(
        tmp_path,
        _global_frame("Unemployment Rate", [0.01, 0.02, 0.015, 0.03]),
        "CB7: No Subsidies",
        "Unemployment Rate",
        relative=True,
    )
    assert captured["ylabel"] == "pp"
    assert "relative to baseline" in captured["title"]
    assert "CCC shock" in captured["texts"]
    assert captured["ylim"][1] < 10


def test_comparison_bars_label_medians_and_use_short_periods(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    index = pd.MultiIndex.from_product([[0, 1], ["CB5", "CB6", "CB7", "CB8"]], names=["Seed", "Carbon Budget Period"])
    columns = pd.MultiIndex.from_product([["Global"], ["GDP_nominal"]])
    frame = pd.DataFrame(np.linspace(-2, 4, len(index)), index=index, columns=columns)
    plots.plot_comparison_bar(tmp_path, {"firms_energy": frame, "hh_energy": frame * 0.5}, "GDP_nominal")
    assert captured["ylabel"] == "%"
    assert captured["xlabel"] == "Carbon budget"
    assert captured["xlabel_weight"] == "bold"
    assert captured["ylabel_weight"] == "bold"
    assert set(captured["xtick_weights"]) == {"normal"}
    assert set(captured["ytick_weights"]) == {"normal"}
    assert captured["title"].startswith("GDP, nominal, relative to baseline")
    assert captured["subtitle_size"] < captured["title_size"]
    assert "sans" in captured["subtitle_family"].lower()
    assert abs(captured["subtitle_ylabel_left_delta"]) < 1
    assert captured["subtitle_bottom_gap"] >= plots.SUBTITLE_GAP - 0.5
    assert captured["legend"] == ["Firm energy shock", "Household energy shock"]
    assert captured["legend_below"]
    assert captured["xticks"][0] == "CB5\n2028 Q1–2032 Q4"
    assert captured["xticks"][-1] == "CB8\n2043 Q1–2047 Q4"
    assert len(captured["texts"]) == 8
    assert set(captured["texts"]) == {"-0.3%", "0.6%", "1.4%", "2.3%", "-0.1%", "0.3%", "0.7%", "1.1%"}
    assert captured["colours"].count("white") == 8
    assert captured["annotation_offsets"] == [6] * 8


def test_single_scenario_comparison_uses_scenario_title_without_legend(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    index = pd.MultiIndex.from_product([[0, 1], ["CB5", "CB6", "CB7", "CB8"]], names=["Seed", "Carbon Budget Period"])
    columns = pd.MultiIndex.from_product([["Global"], ["GDP_nominal"]])
    frame = pd.DataFrame(np.linspace(-2, 4, len(index)), index=index, columns=columns)

    plots.plot_comparison_bar(tmp_path, {"CB7_firms_unsub_hh_unsub": frame}, "GDP_nominal")

    assert captured["subtitle"] == "CB7: No Subsidies"
    assert captured["legend"] == []
    assert len(captured["annotation_offsets"]) == 4
    assert captured["annotation_offsets"] == [6] * 4


def test_comparison_variables_are_limited_to_columns_shared_by_the_group():
    index = pd.MultiIndex.from_product([[0], ["CB7"]], names=["Seed", "Carbon Budget Period"])
    first = pd.DataFrame(
        [[1, 2]],
        index=index,
        columns=pd.MultiIndex.from_tuples([("Global", "GDP_nominal"), ("Global", "employment")]),
    )
    second = first.loc[:, [("Global", "employment")]]

    assert plots.comparison_global_variables({"first": first, "second": second}) == ["employment"]


def test_produce_plots_adds_no_subsidies_comparison_against_baseline(tmp_path, monkeypatch):
    scenario = "CB7_firms_unsub_hh_unsub"
    other_scenario = "CB7_firms_sub_hh_unsub"
    index = pd.MultiIndex.from_product(
        [[0, 1], ["CB5", "CB6", "CB7", "CB8"]],
        names=["Seed", "Carbon Budget Period"],
    )
    frame = pd.DataFrame(
        np.ones((len(index), 1)),
        index=index,
        columns=pd.MultiIndex.from_tuples([("Global", "GDP_nominal")]),
    )
    scenarios = {"Baseline": frame, scenario: frame, other_scenario: frame}
    relative_scenarios = {scenario: frame, other_scenario: frame}
    captured = {}
    monkeypatch.setattr(plots, "read_all_experiments", lambda *_args, **_kwargs: scenarios)
    monkeypatch.setattr(plots, "absolute_runs_by_sceanrio", lambda _scenarios: scenarios)
    monkeypatch.setattr(plots, "relative_runs_by_scenario", lambda _scenarios: relative_scenarios)
    monkeypatch.setattr(plots, "agg_by_cb_periods", lambda data: data)
    monkeypatch.setattr(plots, "industry_level_gaps", lambda _scenarios: {})

    def capture_tasks(tasks, frames, **_kwargs):
        captured["tasks"] = tasks
        captured["frames"] = frames

    monkeypatch.setattr(plots, "_run_plot_tasks", capture_tasks)

    plots.produce_plots(str(tmp_path), max_workers=1)

    comparison_dir = "CB7_firms_unsub_hh_unsub_vs_baseline"
    comparison_tasks = [
        task for task in captured["tasks"] if task[0] == "comparison_bar" and Path(task[1]).name == comparison_dir
    ]
    assert len(comparison_tasks) == 1
    assert comparison_tasks[0][3] == "GDP_nominal"
    assert list(captured["frames"][comparison_tasks[0][2]]) == [scenario]


def test_industry_bars_label_the_end_of_the_bar(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    index = pd.MultiIndex.from_product([[0, 1], ["CB7"]], names=["Seed", "Carbon Budget Period"])
    columns = pd.MultiIndex.from_product([["A01", "C19"], ["profits"]])
    frame = pd.DataFrame([[4e9, -2e9], [6e9, -1e9]], index=index, columns=columns)
    plots.plot_cb7_industry_bar(tmp_path, frame, "Firm energy shock", "profits", relative=False, n_industries=2)
    assert captured["ylabel"] == "£ billion"
    assert "Price" not in captured["title"]
    assert any(text.startswith("£") for text in captured["texts"])
    assert "white" not in captured["colours"]
    assert captured["annotation_offsets"] == [6, 6]


def test_industry_level_gap_is_the_difference_in_level_units():
    times = pd.to_datetime(["2020-01-01", "2021-01-01"])
    index = pd.MultiIndex.from_product([[0], times], names=["Seed", "Time"])
    columns = pd.MultiIndex.from_tuples([("Global", "GDP_nominal"), ("A01", "profits"), ("C19", "prices")])
    baseline = pd.DataFrame([[1e9, 4e9, 1.0], [1e9, 4e9, 1.0]], index=index, columns=columns)
    shock = pd.DataFrame([[3e9, 6e9, 1.5], [3e9, 5e9, 1.2]], index=index, columns=columns)
    gaps = plots.industry_level_gaps({"Baseline": baseline, "firms_energy": shock})
    gap = gaps["firms_energy"]
    assert ("Global", "GDP_nominal") not in gap.columns
    assert np.allclose(gap[("A01", "profits")], [2e9, 1e9])
    assert np.allclose(gap[("C19", "prices")], [0.5, 0.2])
    assert plots.level_gap_unit("profits") == "£ billion"
    assert plots.level_gap_unit("prices") == "£"
    assert plots.level_gap_unit("inflation") == "Index points"


def test_industry_gap_bar_uses_level_units_not_percent(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    index = pd.MultiIndex.from_product([[0, 1], ["CB7"]], names=["Seed", "Carbon Budget Period"])
    columns = pd.MultiIndex.from_product([["A01"], ["profits"]])
    frame = pd.DataFrame([[2e9], [2e9]], index=index, columns=columns)
    plots.plot_cb7_industry_bar(
        tmp_path, frame, "Firm energy shock", "profits", relative=False, level_gap=True, n_industries=1
    )
    assert captured["ylabel"] == "£ billion"
    assert captured["title"].startswith("Profits, difference from baseline")
    assert "relative to baseline" not in captured["title"]
    assert captured["ylim"][1] < 10
