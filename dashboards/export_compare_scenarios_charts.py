"""
Export charts matching compare_scenarios.py (shallow output, and optionally
industry time series and inter-industry sales) to PNG via matplotlib.

Shallow **level** (absolute) comparison charts go under ``.../shallow/level/``; **relative**
charts under ``.../shallow/relative/``; period bars under ``.../shallow/relative_period_bars/``.
Industry and sales follow the same ``level/``, ``relative/``, ``relative_period_bars/`` pattern.

**Relative** line charts: for each non-baseline scenario,
``(scenario_stat / baseline_median) - 1`` for each aggregated band (baseline **median** is
the denominator), y-axis in **percent** (×100).

**Period bar charts** (``.../relative_period_bars/``): for each climate window, the **mean**
over quarters of the same series as the relative line chart — median track and q10/q90
bands vs baseline median (10/90 band across runs at each quarter), so bars align with the
``relative/`` time series rather than run-level period summaries.

X-axis labels: by default one tick every **4** timesteps (``--x-tick-step 4``); use ``0``
for the previous many-tick style.

Requires: pip install pandas numpy matplotlib

Default: batch export (``--batch-root`` defaults to ``C:\\Users\\reub0509\\Downloads\\v2``).

Example (batch, explicit root):
  python export_compare_scenarios_charts.py --batch-root "D:\\runs\\v2"

Example (single baseline vs one shock folder, not batch):
  python export_compare_scenarios_charts.py --single-run \\
    --baseline-dir "C:\\Users\\reub0509\\Downloads\\v2\\Baseline" \\
    --shock-dir "C:\\Users\\reub0509\\Downloads\\v2\\baseline_CB7_firms_subsidised_households_subsidised" \\
    --out-dir "./scenario_charts"

Batch with default root (same as ``python export_compare_scenarios_charts.py``):
  writes ``<batch-root>/<batch-out-subdir>/<scenario>/...`` and ``.../combined/...``;
  CB7 sector CSVs → each scenario's ``cb7_sector_bars/``.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter

# Match dashboards/compare_scenarios.py
SCENARIO_COLORS = {
    "baseline": "#1f77b4",
    "shocked": "#ff7f0e",
    "subsidised": "#2ca02c",
}
SCENARIO_LABELS = {"baseline": "Baseline", "shocked": "Shocked", "subsidised": "Subsidised"}

# Strip from folder names for batch output subfolders and chart legends (CSV ids stay full names).
_SCENARIO_FOLDER_DISPLAY_PREFIX = "baseline_CB7_"


def strip_scenario_folder_prefix(name: str) -> str:
    if name.startswith(_SCENARIO_FOLDER_DISPLAY_PREFIX):
        return name[len(_SCENARIO_FOLDER_DISPLAY_PREFIX) :]
    return name


# Extra distinct colors when more than named scenarios (batch combined charts)
_EXTRA_SCENARIO_COLORS = [
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
    "#7f7f7f",
]


def _scenario_bar_color(sid: str, index: int) -> str:
    if sid in SCENARIO_COLORS:
        return SCENARIO_COLORS[sid]
    return _EXTRA_SCENARIO_COLORS[index % len(_EXTRA_SCENARIO_COLORS)]


def _scenario_legend_label(sid: str) -> str:
    if sid in SCENARIO_LABELS:
        return SCENARIO_LABELS[sid]
    s = strip_scenario_folder_prefix(sid)
    if len(s) > 44:
        return s[:41] + "..."
    return s


VARIABLE_DISPLAY_NAMES = {
    "target_long_term_credit": "Target long-term credit",
    "target_capital_inputs": "Target capital inputs",
    "deposits": "Deposits",
    "nominal_amount_spent_in_lcu": "Total expenditure",
    "real_amount_bought_as_capital_goods": "Capital expenditure",
    "demand": "Demand",
    "production": "Production",
    "nominal_amount_sold_in_lcu": "Total sales",
}

SHALLOW_VARIABLES_DEFAULT = [
    "GDP",
    "Gross Output",
    "CPI",
    "Unemployment Rate",
    "Employment Rate",
    "Production",
    "Sales",
    "Wages",
    "Profits",
    "Household Consumption",
    "Government Debt",
    "HH Debt: Total",
    "HH Wealth: Total",
    "Used Input Costs",
    "Imports",
    "Exports",
]

# Climate pathway windows (inclusive calendar years) for period bar charts
RELATIVE_PERIOD_BARS = [
    ("CB5\n2028 Q1–2032 Q4", 2028, 2032),
    ("CB6\n2033 Q1–2037 Q4", 2033, 2037),
    ("CB7\n2038 Q1–2042 Q4", 2038, 2042),
]

# CB7-only sector breakdown charts (mean relative deviation vs baseline median over 2038–2042)
CB7_SECTOR_YEAR_LO = 2038
CB7_SECTOR_YEAR_HI = 2042

INDUSTRY_VARIABLE_OPTIONS = [
    "production",
    "demand",
    "deposits",
    "nominal_amount_sold_in_lcu",
    "nominal_amount_spent_in_lcu",
    "target_capital_inputs",
    "target_long_term_credit",
    "real_amount_bought_as_capital_goods",
]


def _slug(s: str) -> str:
    return re.sub(r"[^\w\-]+", "_", s.strip()).strip("_") or "var"


def discover_industry_codes(base_dir: Path, scenario_id: str, variable: str) -> list[str]:
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return []
    csvs = sorted(output_dir.glob(f"GBR_{variable}_{scenario_id}_*.csv"))
    if not csvs:
        return []
    try:
        df = pd.read_csv(csvs[0], index_col=0)
    except Exception:
        return []
    return sorted({str(c) for c in df.columns})


def discover_sales_pairs(base_dir: Path, scenario_id: str) -> list[tuple[str, str]]:
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return []
    pairs: set[tuple[str, str]] = set()
    suffix = f"_sales_{scenario_id}_"
    for file in output_dir.glob("GBR_*_sales_*.csv"):
        stem = file.stem
        if suffix not in stem:
            continue
        body = stem[4:] if stem.startswith("GBR_") else stem
        sales_split = body.split(f"_sales_{scenario_id}_", 1)[0]
        if "_to_" not in sales_split:
            continue
        seller, buyer = sales_split.split("_to_", 1)
        if seller and buyer:
            pairs.add((seller.upper(), buyer.upper()))
    return sorted(pairs)


def _coerce_shallow_run_index(run_data: pd.DataFrame) -> pd.DataFrame:
    """
    Shallow CSVs often use index_col=0 where column 1 is a *variable* (e.g. GDP), not calendar time.
    Float row labels break groupby/plots; use positional timestep 0..n-1 instead.
    """
    out = run_data.copy()
    idx = out.index
    if isinstance(idx, pd.DatetimeIndex):
        out.index = idx.rename(idx.name or "time")
        return out
    if pd.api.types.is_float_dtype(idx):
        out.index = pd.RangeIndex(len(out))
        out.index.name = "time"
        return out
    if isinstance(idx, pd.RangeIndex):
        out.index.name = idx.name or "time"
        return out
    if pd.api.types.is_integer_dtype(idx):
        out.index.name = idx.name or "time"
        return out
    if idx.dtype == object or pd.api.types.is_string_dtype(idx):
        try:
            # Heuristic: mixed string formats → pandas warns about inference; safe to ignore here.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                parsed = pd.to_datetime(idx, errors="coerce")
            if isinstance(parsed, pd.DatetimeIndex) and parsed.notna().mean() > 0.9:
                out.index = parsed
                out.index.name = "time"
                return out
        except Exception:
            pass
    out.index = pd.RangeIndex(len(out))
    out.index.name = "time"
    return out


_EXP_NUM_RE = re.compile(r"exp_?(\d+)", re.IGNORECASE)


def exp_int_from_stem(stem: str) -> int | None:
    """Monte Carlo seed from filename stem (e.g. ``...exp042...`` → ``42``)."""
    m = _EXP_NUM_RE.search(stem)
    return int(m.group(1)) if m else None


def paired_relative_ratio(baseline_run: pd.DataFrame, shock_run: pd.DataFrame) -> pd.DataFrame | None:
    """Per seed: ``(shock / baseline) - 1`` on common index and columns; zero baseline → NaN."""
    common_idx = baseline_run.index.intersection(shock_run.index)
    if len(common_idx) == 0:
        return None
    b = baseline_run.reindex(common_idx)
    s = shock_run.reindex(common_idx)
    common_cols = [c for c in b.columns if c in s.columns]
    if not common_cols:
        return None
    out = pd.DataFrame(index=common_idx)
    for c in common_cols:
        denom = pd.to_numeric(b[c], errors="coerce").astype(float)
        denom = denom.replace(0.0, np.nan)
        num = pd.to_numeric(s[c], errors="coerce").astype(float)
        out[c] = num / denom - 1.0
    return out


def build_paired_relative_ensemble_from_maps(
    baseline_map: dict[int, pd.DataFrame],
    shock_map: dict[int, pd.DataFrame],
    context: str,
) -> pd.DataFrame | None:
    """Concat paired per-seed relative frames as ``(run, time)`` multi-index."""
    keys_b = set(baseline_map)
    keys_s = set(shock_map)
    for k in sorted(keys_b - keys_s):
        print(
            f"Warning: {context} drop baseline seed exp{k} (no matching shock file)",
            file=sys.stderr,
        )
    for k in sorted(keys_s - keys_b):
        print(
            f"Warning: {context} drop shock seed exp{k} (no matching baseline file)",
            file=sys.stderr,
        )
    paired_order = sorted(keys_b & keys_s)
    if not paired_order:
        return None
    runs: list[pd.DataFrame] = []
    for k in paired_order:
        rel = paired_relative_ratio(baseline_map[k], shock_map[k])
        if rel is not None and len(rel):
            runs.append(rel)
        else:
            print(
                f"Warning: {context} drop seed exp{k} (no overlapping index/columns)",
                file=sys.stderr,
            )
    if not runs:
        return None
    return pd.concat(runs, keys=range(len(runs)), names=["run", "time"])


def load_shallow_output_folder_by_exp(output_dir: Path) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return out
    for file in sorted(output_dir.glob("*shallow_output*.csv")):
        exp = exp_int_from_stem(file.stem)
        if exp is None:
            continue
        if exp in out:
            print(
                f"Warning: duplicate exp{exp} in shallow files under {output_dir}, overwriting with {file.name}",
                file=sys.stderr,
            )
        try:
            run_data = pd.read_csv(file, index_col=0)
            run_data = _coerce_shallow_run_index(run_data)
            out[exp] = run_data
        except Exception as e:
            print(f"Warning: skip {file}: {e}", file=sys.stderr)
    return out


def load_industry_timeseries_by_exp(base_dir: Path, scenario_id: str, variable: str) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return out
    for file in sorted(output_dir.glob(f"GBR_{variable}_{scenario_id}_*.csv")):
        exp = exp_int_from_stem(file.stem)
        if exp is None:
            continue
        if exp in out:
            print(
                f"Warning: duplicate exp{exp} in industry files ({variable}/{scenario_id}), overwriting with {file.name}",
                file=sys.stderr,
            )
        try:
            run_data = pd.read_csv(file, index_col=0)
            run_data.index.name = "time"
            out[exp] = run_data
        except Exception as e:
            print(f"Warning: skip {file}: {e}", file=sys.stderr)
    return out


def load_industry_sales_by_exp(
    base_dir: Path, scenario_id: str, seller_industry: str, buyer_industry: str
) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return out
    pattern = f"GBR_{seller_industry.lower()}_to_{buyer_industry.lower()}_sales_{scenario_id}_*.csv"
    for file in sorted(output_dir.glob(pattern)):
        exp = exp_int_from_stem(file.stem)
        if exp is None:
            continue
        if exp in out:
            print(
                f"Warning: duplicate exp{exp} in sales files ({scenario_id}), overwriting with {file.name}",
                file=sys.stderr,
            )
        try:
            run_data = pd.read_csv(file, index_col=0)

            def parse_quarterly_date(date_str: str) -> pd.Timestamp:
                try:
                    year, quarter = str(date_str).split("-Q")
                    month = (int(quarter) - 1) * 3 + 1
                    return pd.Timestamp(year=int(year), month=month, day=1)
                except Exception:
                    return pd.NaT

            if run_data.index.name == "Date" or (
                isinstance(run_data.index, pd.Index) and run_data.index.dtype == "object"
            ):
                parsed_dates = [parse_quarterly_date(str(d)) for d in run_data.index]
                run_data.index = pd.DatetimeIndex(parsed_dates)
            out[exp] = run_data
        except Exception as e:
            print(f"Warning: skip {file}: {e}", file=sys.stderr)
    return out


def try_paired_relative_shallow(baseline_dir: Path, shock_dir: Path, var: str) -> pd.DataFrame | None:
    bmap = load_shallow_output_folder_by_exp(baseline_dir)
    smap = load_shallow_output_folder_by_exp(shock_dir)
    if not bmap or not smap:
        return None
    ens = build_paired_relative_ensemble_from_maps(bmap, smap, f"shallow {var!r}")
    if ens is None or var not in ens.columns:
        return None
    return ens


def try_paired_relative_industry(
    baseline_dir: Path,
    shock_dir: Path,
    sid_b: str,
    sid_s: str,
    variable: str,
    industry: str,
) -> pd.DataFrame | None:
    bmap = load_industry_timeseries_by_exp(baseline_dir, sid_b, variable)
    smap = load_industry_timeseries_by_exp(shock_dir, sid_s, variable)
    if not bmap or not smap:
        return None
    ens = build_paired_relative_ensemble_from_maps(bmap, smap, f"industry {variable}/{industry}")
    if ens is None or industry not in ens.columns:
        return None
    return ens


def try_paired_relative_sales(
    baseline_dir: Path,
    shock_dir: Path,
    sid_b: str,
    sid_s: str,
    seller_industry: str,
    buyer_industry: str,
    value_col: str,
) -> pd.DataFrame | None:
    bmap = load_industry_sales_by_exp(baseline_dir, sid_b, seller_industry, buyer_industry)
    smap = load_industry_sales_by_exp(shock_dir, sid_s, seller_industry, buyer_industry)
    if not bmap or not smap:
        return None
    ens = build_paired_relative_ensemble_from_maps(bmap, smap, f"sales {seller_industry}_to_{buyer_industry}")
    if ens is None:
        return None
    if value_col not in ens.columns:
        return None
    return ens


def load_shallow_output_folder(output_dir: Path) -> pd.DataFrame | None:
    """Load every CSV whose name contains 'shallow_output' (sorted)."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return None
    all_runs: list[pd.DataFrame] = []
    for file in sorted(output_dir.glob("*shallow_output*.csv")):
        try:
            run_data = pd.read_csv(file, index_col=0)
            run_data = _coerce_shallow_run_index(run_data)
            all_runs.append(run_data)
        except Exception as e:
            print(f"Warning: skip {file}: {e}", file=sys.stderr)
    if not all_runs:
        return None
    return pd.concat(all_runs, keys=range(len(all_runs)), names=["run", "time"])


def load_industry_timeseries(base_dir: Path, scenario_id: str, variable: str) -> pd.DataFrame | None:
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return None
    all_runs: list[pd.DataFrame] = []
    for file in sorted(output_dir.glob(f"GBR_{variable}_{scenario_id}_*.csv")):
        try:
            run_data = pd.read_csv(file, index_col=0)
            run_data.index.name = "time"
            all_runs.append(run_data)
        except Exception as e:
            print(f"Warning: skip {file}: {e}", file=sys.stderr)
    if not all_runs:
        return None
    return pd.concat(all_runs, keys=range(len(all_runs)), names=["run", "time"])


def load_industry_sales(
    base_dir: Path, scenario_id: str, seller_industry: str, buyer_industry: str
) -> pd.DataFrame | None:
    output_dir = Path(base_dir)
    if not output_dir.exists():
        return None
    all_runs: list[pd.DataFrame] = []
    pattern = f"GBR_{seller_industry.lower()}_to_{buyer_industry.lower()}_sales_{scenario_id}_*.csv"
    for file in sorted(output_dir.glob(pattern)):
        try:
            run_data = pd.read_csv(file, index_col=0)

            def parse_quarterly_date(date_str: str) -> pd.Timestamp:
                try:
                    year, quarter = str(date_str).split("-Q")
                    month = (int(quarter) - 1) * 3 + 1
                    return pd.Timestamp(year=int(year), month=month, day=1)
                except Exception:
                    return pd.NaT

            if run_data.index.name == "Date" or (
                isinstance(run_data.index, pd.Index) and run_data.index.dtype == "object"
            ):
                parsed_dates = [parse_quarterly_date(str(d)) for d in run_data.index]
                run_data.index = pd.DatetimeIndex(parsed_dates)
            all_runs.append(run_data)
        except Exception as e:
            print(f"Warning: skip {file}: {e}", file=sys.stderr)
    if not all_runs:
        return None
    return pd.concat(all_runs, keys=range(len(all_runs)), names=["run", "time"])


# Baseline: Baseline_exp###_{variable}.csv — shock scenarios: CB7_exp###_{variable}.csv (same variable suffix)
_BASELINE_STEM_VAR_A = re.compile(r"^Baseline_exp\d+_(.+)$", re.IGNORECASE)
_BASELINE_STEM_VAR_B = re.compile(r"^Baseline_exp_(\d+)_(.+)$", re.IGNORECASE)
_CB7_STEM_VAR_A = re.compile(r"^CB7_exp\d+_(.+)$", re.IGNORECASE)
_CB7_STEM_VAR_B = re.compile(r"^CB7_exp_(\d+)_(.+)$", re.IGNORECASE)


def _stem_to_baseline_exp_variable(stem: str) -> str | None:
    m = _BASELINE_STEM_VAR_A.match(stem)
    if m:
        return m.group(1)
    m = _BASELINE_STEM_VAR_B.match(stem)
    if m:
        return m.group(2)
    return None


def _stem_to_cb7_exp_variable(stem: str) -> str | None:
    m = _CB7_STEM_VAR_A.match(stem)
    if m:
        return m.group(1)
    m = _CB7_STEM_VAR_B.match(stem)
    if m:
        return m.group(2)
    return None


def _iter_glob_csv_unique(output_dir: Path, patterns: tuple[str, ...]) -> list[Path]:
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return []
    seen: set[Path] = set()
    out: list[Path] = []
    for pattern in patterns:
        for f in output_dir.glob(pattern):
            rp = f.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(f)
        for f in output_dir.rglob(pattern):
            rp = f.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(f)
    return sorted(out, key=lambda p: str(p).lower())


def _iter_baseline_sector_csv_paths(output_dir: Path) -> list[Path]:
    return _iter_glob_csv_unique(
        output_dir,
        ("Baseline_exp*_*.csv", "baseline_exp*_*.csv", "BASELINE_EXP*_*.csv"),
    )


def _iter_cb7_sector_csv_paths(output_dir: Path) -> list[Path]:
    return _iter_glob_csv_unique(
        output_dir,
        ("CB7_exp*_*.csv", "cb7_exp*_*.csv", "CB7_EXP*_*.csv"),
    )


def discover_cb7_sector_variables(baseline_dir: Path) -> list[str]:
    """
    Variable suffixes from ``Baseline_exp###_{variable}.csv`` in the baseline folder
    (columns = sector codes). Shock folders must use ``CB7_exp###_{same variable}.csv``.
    """
    found: set[str] = set()
    for f in _iter_baseline_sector_csv_paths(baseline_dir):
        v = _stem_to_baseline_exp_variable(f.stem)
        if v:
            found.add(v)
    return sorted(found)


def load_baseline_sector_expansion_csv(output_dir: Path, variable: str) -> pd.DataFrame | None:
    """Load all Baseline_exp*_{variable}.csv runs; concat as (run, time) × sectors."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return None
    all_runs: list[pd.DataFrame] = []
    for f in sorted(_iter_baseline_sector_csv_paths(output_dir)):
        v = _stem_to_baseline_exp_variable(f.stem)
        if v != variable:
            continue
        try:
            run_data = pd.read_csv(f, index_col=0)
            run_data = _coerce_shallow_run_index(run_data)
            all_runs.append(run_data)
        except Exception as e:
            print(f"Warning: skip {f}: {e}", file=sys.stderr)
    if not all_runs:
        return None
    return pd.concat(all_runs, keys=range(len(all_runs)), names=["run", "time"])


def load_cb7_sector_variable(output_dir: Path, variable: str) -> pd.DataFrame | None:
    """Load all CB7_exp*_{variable}.csv runs in a scenario folder; concat as (run, time) × sectors."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return None
    all_runs: list[pd.DataFrame] = []
    for f in sorted(_iter_cb7_sector_csv_paths(output_dir)):
        v = _stem_to_cb7_exp_variable(f.stem)
        if v != variable:
            continue
        try:
            run_data = pd.read_csv(f, index_col=0)
            run_data = _coerce_shallow_run_index(run_data)
            all_runs.append(run_data)
        except Exception as e:
            print(f"Warning: skip {f}: {e}", file=sys.stderr)
    if not all_runs:
        return None
    return pd.concat(all_runs, keys=range(len(all_runs)), names=["run", "time"])


def load_baseline_sector_csv_by_exp(output_dir: Path, variable: str) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return out
    for f in sorted(_iter_baseline_sector_csv_paths(output_dir)):
        v = _stem_to_baseline_exp_variable(f.stem)
        if v != variable:
            continue
        exp = exp_int_from_stem(f.stem)
        if exp is None:
            continue
        if exp in out:
            print(
                f"Warning: duplicate exp{exp} for Baseline sector {variable!r}, overwriting with {f.name}",
                file=sys.stderr,
            )
        try:
            run_data = pd.read_csv(f, index_col=0)
            run_data = _coerce_shallow_run_index(run_data)
            out[exp] = run_data
        except Exception as e:
            print(f"Warning: skip {f}: {e}", file=sys.stderr)
    return out


def load_cb7_sector_csv_by_exp(output_dir: Path, variable: str) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return out
    for f in sorted(_iter_cb7_sector_csv_paths(output_dir)):
        v = _stem_to_cb7_exp_variable(f.stem)
        if v != variable:
            continue
        exp = exp_int_from_stem(f.stem)
        if exp is None:
            continue
        if exp in out:
            print(
                f"Warning: duplicate exp{exp} for CB7 sector {variable!r}, overwriting with {f.name}",
                file=sys.stderr,
            )
        try:
            run_data = pd.read_csv(f, index_col=0)
            run_data = _coerce_shallow_run_index(run_data)
            out[exp] = run_data
        except Exception as e:
            print(f"Warning: skip {f}: {e}", file=sys.stderr)
    return out


def try_paired_relative_cb7_sector(baseline_dir: Path, shock_dir: Path, var: str) -> pd.DataFrame | None:
    bmap = load_baseline_sector_csv_by_exp(baseline_dir, var)
    smap = load_cb7_sector_csv_by_exp(shock_dir, var)
    if not bmap or not smap:
        return None
    return build_paired_relative_ensemble_from_maps(bmap, smap, f"CB7 sector {var!r}")


def common_sector_codes(
    baseline_df: pd.DataFrame | None,
    scenario_dfs: dict[str, pd.DataFrame | None],
) -> list[str]:
    cols: set[str] | None = None
    for df in [baseline_df, *scenario_dfs.values()]:
        if df is None:
            continue
        s = {str(c) for c in df.columns}
        cols = s if cols is None else cols & s
    return sorted(cols) if cols else []


def build_sector_cb7_period_data(
    baseline_df: pd.DataFrame | None,
    scenario_dfs: dict[str, pd.DataFrame | None],
    sector_codes: list[str],
    sid_b: str,
) -> dict[str, list[tuple[str, float, float, float]]] | None:
    """
    For each non-baseline scenario, rows (sector_code, mean_median_rel, mean_q10_rel, mean_q90_rel)
    over CB7 years only, same definitions as relative period bars.
    """
    if baseline_df is None or not sector_codes:
        return None
    baseline_stats_by_sector: dict[str, pd.DataFrame | None] = {
        sec: calculate_statistics(baseline_df, sec) for sec in sector_codes
    }
    scenario_stats_by_sid: dict[str, dict[str, pd.DataFrame | None]] = {}
    for sid, df in scenario_dfs.items():
        scenario_stats_by_sid[sid] = {}
        if df is None:
            for sec in sector_codes:
                scenario_stats_by_sid[sid][sec] = None
            continue
        for sec in sector_codes:
            scenario_stats_by_sid[sid][sec] = calculate_statistics(df, sec)

    period_data: dict[str, list[tuple[str, float, float, float]]] = {sid: [] for sid in scenario_dfs}
    for sector in sector_codes:
        smap: dict[str, pd.DataFrame | None] = {sid_b: baseline_stats_by_sector.get(sector)}
        for sid in scenario_dfs:
            smap[sid] = scenario_stats_by_sid[sid].get(sector)
        if smap.get(sid_b) is None:
            for sid in scenario_dfs:
                period_data[sid].append((sector, float("nan"), float("nan"), float("nan")))
            continue
        rel_multi = build_relative_scenario_stats(smap, sid_b)
        for sid in scenario_dfs:
            if sid not in rel_multi:
                period_data[sid].append((sector, float("nan"), float("nan"), float("nan")))
                continue
            t = period_averages_from_relative_df(rel_multi[sid], CB7_SECTOR_YEAR_LO, CB7_SECTOR_YEAR_HI)
            if t is None:
                period_data[sid].append((sector, float("nan"), float("nan"), float("nan")))
            else:
                cent, lo, hi = t
                period_data[sid].append((sector, cent, lo, hi))
    if not any(len(period_data[sid]) for sid in period_data):
        return None
    return period_data


def build_sector_cb7_period_data_from_paired(
    paired_relative_df: pd.DataFrame,
    sector_codes: list[str],
    sid_s: str,
) -> dict[str, list[tuple[str, float, float, float]]] | None:
    """CB7 sector bars from per-seed ``(shock/baseline) - 1`` ensemble."""
    if not sector_codes:
        return None
    period_data: dict[str, list[tuple[str, float, float, float]]] = {sid_s: []}
    for sector in sector_codes:
        st = calculate_statistics(paired_relative_df, sector)
        if st is None:
            period_data[sid_s].append((sector, float("nan"), float("nan"), float("nan")))
            continue
        t = period_averages_from_relative_df(st, CB7_SECTOR_YEAR_LO, CB7_SECTOR_YEAR_HI)
        if t is None:
            period_data[sid_s].append((sector, float("nan"), float("nan"), float("nan")))
        else:
            cent, lo, hi = t
            period_data[sid_s].append((sector, cent, lo, hi))
    if not period_data[sid_s]:
        return None
    return period_data


def filter_period_data_to_sectors(
    period_data: dict[str, list[tuple[str, float, float, float]]],
    sector_order: list[str],
) -> dict[str, list[tuple[str, float, float, float]]]:
    keep = set(sector_order)
    out: dict[str, list[tuple[str, float, float, float]]] = {}
    for sid, rows in period_data.items():
        by_sec = {r[0]: r for r in rows}
        out[sid] = [by_sec[s] for s in sector_order if s in by_sec and s in keep]
    return out


def rank_sectors_by_abs_median_single(
    rows: list[tuple[str, float, float, float]],
    top_n: int,
) -> list[str]:
    """Sectors with largest |median % deviation from baseline| for this scenario (CB7 window)."""
    scored: list[tuple[str, float]] = []
    for label, m, _lo, _hi in rows:
        if np.isfinite(m):
            scored.append((label, abs(float(m))))
        else:
            scored.append((label, -1.0))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [s for s, _ in scored[:top_n]]


def calculate_statistics(runs_df: pd.DataFrame | None, variable_name: str) -> pd.DataFrame | None:
    if runs_df is None:
        return None
    if isinstance(runs_df, pd.Series):
        var_data = runs_df
    elif variable_name in runs_df.columns:
        var_data = runs_df[variable_name]
    else:
        var_data = runs_df.iloc[:, 0]

    stats = var_data.groupby(level="time").agg(
        [
            ("mean", "mean"),
            ("median", "median"),
            ("q10", lambda x: x.quantile(0.1)),
            ("q25", lambda x: x.quantile(0.25)),
            ("q75", lambda x: x.quantile(0.75)),
            ("q90", lambda x: x.quantile(0.9)),
        ]
    )
    return stats


def stats_relative_to_baseline_median(
    baseline_stats: pd.DataFrame, scenario_stats: pd.DataFrame
) -> pd.DataFrame | None:
    """
    Relative deviation from baseline using baseline *median* as denominator for every band:
      (scenario_stat / baseline_median) - 1
    """
    common = baseline_stats.index.intersection(scenario_stats.index)
    if len(common) == 0:
        return None
    b = baseline_stats.loc[common]
    s = scenario_stats.loc[common]
    denom = b["median"].replace(0, np.nan)
    out = pd.DataFrame(index=common)
    for col in ("mean", "median", "q10", "q25", "q75", "q90"):
        if col not in s.columns:
            continue
        out[col] = s[col].astype(float) / denom - 1.0
    return out


def build_relative_scenario_stats(
    scenario_stats: dict[str, pd.DataFrame | None], baseline_id: str
) -> dict[str, pd.DataFrame]:
    """Non-baseline scenarios only; each frame is relative to baseline median."""
    base = scenario_stats.get(baseline_id)
    if base is None:
        return {}
    out: dict[str, pd.DataFrame] = {}
    for sid, st in scenario_stats.items():
        if sid == baseline_id or st is None:
            continue
        rel = stats_relative_to_baseline_median(base, st)
        if rel is not None and len(rel) > 0:
            out[sid] = rel
    return out


def _variable_series(df: pd.DataFrame, variable_name: str) -> pd.Series:
    if variable_name in df.columns:
        return df[variable_name]
    for c in df.columns:
        if str(c).lower() == str(variable_name).lower():
            return df[c]
    return df.iloc[:, 0]


def period_averages_from_relative_df(
    rel_df: pd.DataFrame,
    year_lo: int,
    year_hi: int,
) -> tuple[float, float, float] | None:
    """
    Mean over quarters in [year_lo, year_hi] of the same relative series as the line charts:
    median track (scenario_median/baseline_median - 1), lower band (q10/baseline_median - 1),
    upper band (q90/baseline_median - 1). Skips first timestep like the relative plots.
    """
    if rel_df is None or len(rel_df) <= 1:
        return None
    rel_df = rel_df.iloc[1:]
    if len(rel_df) == 0:
        return None
    if _use_quarter_start_for_first_axis(rel_df.index):
        dates = pd.period_range("2014Q1", periods=len(rel_df), freq="Q").to_timestamp(how="start")
    else:
        dates = _dates_for_time_index(rel_df.index)
    if len(dates) != len(rel_df):
        return None
    mask = (dates.year >= year_lo) & (dates.year <= year_hi)
    if not np.any(mask):
        return None
    cent = float(np.nanmean(rel_df["median"].to_numpy(dtype=float)[mask]))
    lo = float(np.nanmean(rel_df["q10"].to_numpy(dtype=float)[mask]))
    hi = float(np.nanmean(rel_df["q90"].to_numpy(dtype=float)[mask]))
    return cent, lo, hi


def build_period_bar_rows_from_relative(rel_df: pd.DataFrame) -> list[tuple[str, float, float, float]]:
    """One row per RELATIVE_PERIOD_BARS window: (label, mean_median_rel, mean_q10_rel, mean_q90_rel)."""
    rows: list[tuple[str, float, float, float]] = []
    for label, y0, y1 in RELATIVE_PERIOD_BARS:
        t = period_averages_from_relative_df(rel_df, y0, y1)
        if t is None:
            rows.append((label, float("nan"), float("nan"), float("nan")))
        else:
            cent, lo, hi = t
            rows.append((label, cent, lo, hi))
    return rows


def create_period_relative_bar_chart(
    period_data: dict[str, list[tuple[str, float, float, float]]],
    title: str,
    *,
    ylabel: str = "% change from baseline",
    fig_width_inches: float | None = None,
    annotate_bar_values: bool = True,
    show_percentile_labels: bool = True,
    x_tick_rotation: float = 0.0,
) -> plt.Figure | None:
    """
    `period_data`: scenario_id -> list of (label, mean_median_rel, mean_q10_rel, mean_q90_rel).
    Same definitions as the relative line chart, averaged over quarters in each window; fractions pre-%.
    Bar height = mean_median_rel; error caps at mean_q10_rel and mean_q90_rel.
    """
    if not period_data:
        return None
    scenario_ids = [k for k, v in period_data.items() if v]
    if not scenario_ids:
        return None
    n_periods = len(period_data[scenario_ids[0]])
    x_labels = [period_data[scenario_ids[0]][i][0] for i in range(n_periods)]
    x = np.arange(n_periods, dtype=float)
    n_s = len(scenario_ids)
    # Wide bars; ~0.96 of unit spacing per group (cap limits single-scenario width).
    width = min(0.96 / max(n_s, 1), 0.54)
    if fig_width_inches is None:
        fig_w = max(10.0, min(16.0, 6.0 + 2.0 * max(0, n_s - 1)))
        if n_periods > 3:
            fig_w = max(fig_w, min(56.0, 8.0 + 0.48 * n_periods * max(n_s, 1)))
    else:
        fig_w = max(8.0, fig_width_inches)
    fig, ax = plt.subplots(figsize=(fig_w, 5.2))
    for i, sid in enumerate(scenario_ids):
        rows = period_data[sid]
        color = _scenario_bar_color(sid, i)
        offset = (i - (n_s - 1) / 2.0) * width
        for p in range(n_periods):
            m, lo, hi = rows[p][1], rows[p][2], rows[p][3]
            if not np.isfinite(m):
                continue
            m *= 100.0
            lo *= 100.0
            hi *= 100.0
            # Matplotlib requires non-negative asymmetric errors; separate nanmeans can mis-order lo/m/hi.
            el = max(0.0, m - lo)
            eh = max(0.0, hi - m)
            pos = x[p] + offset
            ax.bar(
                pos,
                m,
                width,
                color=color,
                edgecolor="white",
                linewidth=0.35,
                yerr=np.array([[el], [eh]]),
                capsize=4,
                error_kw=dict(linewidth=1.2, capthick=1.2, color=color),
                zorder=2,
            )
            if annotate_bar_values:
                ax.annotate(
                    f"{m:.1f}%",
                    xy=(pos, m),
                    xytext=(8, 5),
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    fontsize=9,
                    color="0.2",
                    zorder=3,
                )
            if show_percentile_labels and i == 0 and p == n_periods // 2 and np.isfinite(lo) and np.isfinite(hi):
                y_lo_cap = m - el
                y_hi_cap = m + eh
                ax.annotate(
                    "10th percentile",
                    xy=(pos, y_lo_cap),
                    xytext=(-10, -6),
                    textcoords="offset points",
                    ha="right",
                    va="top",
                    fontsize=8,
                    color="0.35",
                    zorder=3,
                )
                ax.annotate(
                    "90th percentile",
                    xy=(pos, y_hi_cap),
                    xytext=(10, 6),
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    fontsize=8,
                    color="0.35",
                    zorder=3,
                )
    ax.axhline(0.0, color="0.4", linewidth=0.9, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10 if n_periods > 12 else 11)
    if x_tick_rotation:
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=x_tick_rotation, ha="right")
    ax.margins(x=0.02)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=15)
    ax.grid(True, axis="y", alpha=0.3)
    if n_s > 1:
        handles = [
            Patch(
                facecolor=_scenario_bar_color(sid, j),
                edgecolor="white",
                linewidth=0.5,
                label=_scenario_legend_label(sid),
            )
            for j, sid in enumerate(scenario_ids)
        ]
        ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.92)
    fig.tight_layout()
    return fig


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def _dates_for_time_index(time_index: pd.Index) -> pd.DatetimeIndex:
    """One calendar date per stats row: quarterly sim (2014-Q1, …) or parsed datetimes."""
    sim_start = pd.Timestamp("2014-01-01")
    n = len(time_index)
    if isinstance(time_index, pd.RangeIndex) or (
        isinstance(time_index, pd.Index) and pd.api.types.is_integer_dtype(time_index)
    ):
        return pd.date_range(start=sim_start, periods=n, freq="QE")
    if isinstance(time_index, pd.DatetimeIndex):
        return time_index
    if pd.api.types.is_float_dtype(time_index):
        # Mis-typed index (e.g. GDP); treat as positional quarters
        return pd.date_range(start=sim_start, periods=n, freq="QE")
    try:
        converted = pd.to_datetime(time_index, errors="coerce")
    except Exception:
        return pd.date_range(start=sim_start, periods=n, freq="QE")
    if isinstance(converted, pd.DatetimeIndex):
        dtidx = converted
    else:
        dtidx = pd.DatetimeIndex(converted)
    if dtidx.isna().all() or (hasattr(dtidx, "nunique") and dtidx.nunique() <= 1 and n > 1):
        return pd.date_range(start=sim_start, periods=n, freq="QE")
    return dtidx


def _use_quarter_start_for_first_axis(idx: pd.Index) -> bool:
    """Positional / mis-typed indices use synthetic quarters; first plotted row labels as Q1 not Q2."""
    if isinstance(idx, pd.RangeIndex) or (isinstance(idx, pd.Index) and pd.api.types.is_integer_dtype(idx)):
        return True
    return bool(pd.api.types.is_float_dtype(idx))


def _apply_x_ticks(ax, last_x: np.ndarray | None, x_tick_step: int) -> None:
    """Quarter labels; one tick every `x_tick_step` data points (4 ≈ yearly for quarterly sim). 0 = dense monthly locator."""
    if last_x is None or not len(last_x):
        return
    if x_tick_step <= 0:
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        return
    ticks = last_x[::x_tick_step]
    if len(ticks) == 0:
        ticks = last_x
    ax.xaxis.set_major_locator(FixedLocator(ticks))


def create_comparison_plot(
    scenario_stats: dict[str, pd.DataFrame | None],
    variable_name: str,
    title: str,
    ylabel: str | None = None,
    *,
    show_mean: bool = False,
    show_median: bool = True,
    show_ci: bool = True,
    shock_start: pd.Timestamp | None = None,
    shock_end: pd.Timestamp | None = None,
    x_tick_step: int = 4,
) -> plt.Figure | None:
    """Matplotlib chart: central line is median by default; bands q10–q90 / q25–q75 across runs."""
    if not any(s is not None for s in scenario_stats.values()):
        return None

    fig, ax = plt.subplots(figsize=(12, 5))

    def _quarter_label(x, _pos=None) -> str:
        dt = mdates.num2date(x)
        q = (dt.month - 1) // 3 + 1
        return f"{dt.year} Q{q}"

    if shock_start is not None and shock_end is not None:
        ax.axvspan(shock_start, shock_end, facecolor=(0.78, 0.78, 0.78), alpha=0.3, zorder=0)
        ax.text(
            mdates.date2num(shock_start),
            1.02,
            "Shock Period",
            transform=ax.get_xaxis_transform(),
            fontsize=11,
            color="gray",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=(0.78, 0.78, 0.78), alpha=0.5, edgecolor="none"),
        )

    last_x: np.ndarray | None = None
    for scenario, stats in scenario_stats.items():
        if stats is None or len(stats) <= 1:
            continue
        full_idx = stats.index
        stats = stats.iloc[1:]
        if _use_quarter_start_for_first_axis(full_idx):
            scenario_dates = pd.period_range("2014Q1", periods=len(stats), freq="Q").to_timestamp(how="start")
        else:
            dates_full = _dates_for_time_index(full_idx)
            scenario_dates = dates_full[1 : len(dates_full)]
        if len(scenario_dates) != len(stats):
            print(
                f"Warning: skip scenario {scenario!r}: date length {len(scenario_dates)} != stats length {len(stats)}",
                file=sys.stderr,
            )
            continue

        color = SCENARIO_COLORS.get(scenario, "#000000")
        r, g, b = _hex_to_rgb01(color)
        label = SCENARIO_LABELS.get(scenario, scenario)
        x = mdates.date2num(pd.DatetimeIndex(scenario_dates))
        last_x = x

        if show_ci:
            ax.fill_between(
                x,
                stats["q10"],
                stats["q90"],
                color=(r, g, b),
                alpha=0.2,
                linewidth=0,
                label=f"{label} 90% CI",
                zorder=1,
            )
            ax.fill_between(
                x,
                stats["q25"],
                stats["q75"],
                color=(r, g, b),
                alpha=0.1,
                linewidth=0,
                label=f"{label} 75% CI",
                zorder=2,
            )
        if show_mean:
            ax.plot(x, stats["mean"], color=color, linewidth=2, linestyle=":", label=f"{label} Mean", zorder=3)
        if show_median:
            ax.plot(x, stats["median"], color=color, linewidth=2, label=f"{label} Median", zorder=3)

    ax.set_title(title, fontsize=16)
    ax.set_xlabel("Time", fontsize=14)
    ax.set_ylabel(ylabel or variable_name, fontsize=14)
    ax.xaxis.set_major_formatter(FuncFormatter(_quarter_label))
    _apply_x_ticks(ax, last_x, x_tick_step)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    if last_x is None:
        return None
    return fig


def create_relative_comparison_plot(
    relative_stats: dict[str, pd.DataFrame],
    variable_name: str,
    title: str,
    ylabel: str | None = None,
    *,
    show_mean: bool = False,
    show_median: bool = True,
    show_ci: bool = True,
    shock_start: pd.Timestamp | None = None,
    shock_end: pd.Timestamp | None = None,
    x_tick_step: int = 4,
    percent_scale: bool = True,
) -> plt.Figure | None:
    """
    Plot precomputed relative stats: (scenario / baseline_median) - 1 per band.
    If percent_scale, multiply by 100 for y-axis (% vs baseline median).
    """
    if not relative_stats:
        return None

    scale = 100.0 if percent_scale else 1.0
    y_suffix = "% vs baseline (median)" if percent_scale else "rel. vs baseline (median)"

    fig, ax = plt.subplots(figsize=(12, 5))

    def _quarter_label(x, _pos=None) -> str:
        dt = mdates.num2date(x)
        q = (dt.month - 1) // 3 + 1
        return f"{dt.year} Q{q}"

    ax.axhline(0.0, color="0.35", linewidth=0.9, linestyle="-", zorder=1)

    if shock_start is not None and shock_end is not None:
        ax.axvspan(shock_start, shock_end, facecolor=(0.78, 0.78, 0.78), alpha=0.3, zorder=0)
        ax.text(
            mdates.date2num(shock_start),
            1.02,
            "Shock Period",
            transform=ax.get_xaxis_transform(),
            fontsize=11,
            color="gray",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=(0.78, 0.78, 0.78), alpha=0.5, edgecolor="none"),
        )

    last_x: np.ndarray | None = None
    for scenario, stats in relative_stats.items():
        if len(stats) <= 1:
            continue
        full_idx = stats.index
        stats = stats.iloc[1:]
        if _use_quarter_start_for_first_axis(full_idx):
            scenario_dates = pd.period_range("2014Q1", periods=len(stats), freq="Q").to_timestamp(how="start")
        else:
            dates_full = _dates_for_time_index(full_idx)
            scenario_dates = dates_full[1 : len(dates_full)]
        if len(scenario_dates) != len(stats):
            print(
                f"Warning: skip relative scenario {scenario!r}: date length mismatch",
                file=sys.stderr,
            )
            continue

        color = SCENARIO_COLORS.get(scenario, "#000000")
        r, g, b = _hex_to_rgb01(color)
        label = SCENARIO_LABELS.get(scenario, scenario)
        x = mdates.date2num(pd.DatetimeIndex(scenario_dates))
        last_x = x

        if show_ci:
            ax.fill_between(
                x,
                stats["q10"] * scale,
                stats["q90"] * scale,
                color=(r, g, b),
                alpha=0.2,
                linewidth=0,
                label=f"{label} 90% CI",
                zorder=2,
            )
            ax.fill_between(
                x,
                stats["q25"] * scale,
                stats["q75"] * scale,
                color=(r, g, b),
                alpha=0.1,
                linewidth=0,
                label=f"{label} 75% CI",
                zorder=3,
            )
        if show_mean:
            ax.plot(
                x,
                stats["mean"] * scale,
                color=color,
                linewidth=2,
                linestyle=":",
                label=f"{label} Mean",
                zorder=4,
            )
        if show_median:
            ax.plot(
                x,
                stats["median"] * scale,
                color=color,
                linewidth=2,
                label=f"{label} Median",
                zorder=4,
            )

    ax.set_title(title, fontsize=16)
    ax.set_xlabel("Time", fontsize=14)
    ax.set_ylabel(ylabel or f"{variable_name} ({y_suffix})", fontsize=14)
    ax.xaxis.set_major_formatter(FuncFormatter(_quarter_label))
    _apply_x_ticks(ax, last_x, x_tick_step)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    if last_x is None:
        return None
    return fig


def shock_timestamps(
    start_year: int,
    start_q: int,
    end_year: int,
    end_q: int,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    shock_start_month = (start_q - 1) * 3 + 1
    shock_start = pd.Timestamp(year=int(start_year), month=shock_start_month, day=1)
    if end_q == 4:
        shock_end = pd.Timestamp(year=int(end_year), month=12, day=31)
    elif end_q == 3:
        shock_end = pd.Timestamp(year=int(end_year), month=9, day=30)
    elif end_q == 2:
        shock_end = pd.Timestamp(year=int(end_year), month=6, day=30)
    else:
        shock_end = pd.Timestamp(year=int(end_year), month=3, day=31)
    return shock_start, shock_end


def save_comparison_png(
    scenario_stats: dict[str, pd.DataFrame | None],
    variable_name: str,
    title: str,
    path: Path,
    *,
    ylabel: str | None = None,
    show_mean: bool = False,
    show_median: bool = True,
    show_ci: bool = True,
    shock_start: pd.Timestamp | None = None,
    shock_end: pd.Timestamp | None = None,
    x_tick_step: int = 4,
) -> bool:
    """Write PNG with matplotlib."""
    mfig = create_comparison_plot(
        scenario_stats,
        variable_name,
        title,
        ylabel=ylabel,
        show_mean=show_mean,
        show_median=show_median,
        show_ci=show_ci,
        shock_start=shock_start,
        shock_end=shock_end,
        x_tick_step=x_tick_step,
    )
    if mfig is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    mfig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(mfig)
    return True


def save_relative_comparison_png(
    relative_stats: dict[str, pd.DataFrame],
    variable_name: str,
    title: str,
    path: Path,
    *,
    ylabel: str | None = None,
    show_mean: bool = False,
    show_median: bool = True,
    show_ci: bool = True,
    shock_start: pd.Timestamp | None = None,
    shock_end: pd.Timestamp | None = None,
    x_tick_step: int = 4,
) -> bool:
    mfig = create_relative_comparison_plot(
        relative_stats,
        variable_name,
        title,
        ylabel=ylabel,
        show_mean=show_mean,
        show_median=show_median,
        show_ci=show_ci,
        shock_start=shock_start,
        shock_end=shock_end,
        x_tick_step=x_tick_step,
    )
    if mfig is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    mfig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(mfig)
    return True


def export_stats_csv(stats: pd.DataFrame, path: Path, scenario: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = stats.copy()
    out.insert(0, "scenario", scenario)
    out.to_csv(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export compare_scenarios-style charts to PNG.")
    p.add_argument(
        "--baseline-dir",
        type=Path,
        default=Path(r"C:\Users\reub0509\Downloads\v2\Baseline"),
        help="Folder with baseline *shallow_output*.csv files",
    )
    p.add_argument(
        "--shock-dir",
        type=Path,
        default=Path(r"C:\Users\reub0509\Downloads\v2\baseline_CB7_firms_subsidised_households_subsidised"),
        help="Folder with shock/policy *shallow_output*.csv files",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("scenario_comparison_charts"),
        help="Directory for PNG (and optional CSV) outputs",
    )
    p.add_argument("--baseline-id", default="baseline", help="Scenario key for baseline (colors/labels)")
    p.add_argument("--shock-id", default="shocked", help="Scenario key for shock folder")
    p.set_defaults(show_mean=False, show_median=True)
    p.add_argument("--show-mean", action="store_true", help="Also draw mean line (default: median only)")
    p.add_argument("--no-show-median", dest="show_median", action="store_false", help="Hide median line")
    p.add_argument("--show-ci", action="store_true", default=True)
    p.add_argument("--no-show-ci", dest="show_ci", action="store_false")
    p.add_argument("--show-shock-period", action="store_true", default=True)
    p.add_argument("--no-show-shock-period", dest="show_shock_period", action="store_false")
    p.add_argument("--shock-start-year", type=int, default=2016)
    p.add_argument("--shock-start-q", type=int, default=2)
    p.add_argument("--shock-end-year", type=int, default=2017)
    p.add_argument("--shock-end-q", type=int, default=2)
    p.add_argument(
        "--shallow-vars",
        nargs="*",
        default=None,
        help=f"Shallow columns to plot (default: all dashboard defaults). Example: GDP CPI",
    )
    p.add_argument("--export-stats-csv", action="store_true", help="Also write per-scenario stats CSVs")
    p.add_argument(
        "--x-tick-step",
        type=int,
        default=4,
        help="One x-axis label every N timesteps (default 4 ≈ one label per year for quarterly data). Use 0 for the previous many-ticks (monthly locator) style.",
    )
    p.add_argument(
        "--skip-relative",
        action="store_true",
        help="Do not write % vs baseline (median) relative charts under .../relative/",
    )
    p.add_argument(
        "--skip-period-bars",
        action="store_true",
        help="Do not write CB5/CB6/CB7 period bar charts under .../relative_period_bars/",
    )
    p.add_argument("--skip-shallow", action="store_true")
    p.add_argument("--skip-industry", action="store_true", help="Skip GBR_* industry timeseries plots")
    p.add_argument("--skip-sales", action="store_true", help="Skip inter-industry sales plot")
    p.add_argument(
        "--industry-variable",
        default="production",
        choices=INDUSTRY_VARIABLE_OPTIONS,
    )
    p.add_argument(
        "--industry-codes",
        nargs="*",
        default=None,
        help="Industry codes to plot (default: C28 A01 if present)",
    )
    p.add_argument("--sales-seller", default="C28")
    p.add_argument("--sales-buyer", default="A01")
    p.add_argument(
        "--single-run",
        action="store_true",
        help="Export one baseline vs one shock using --baseline-dir, --shock-dir, and --out-dir "
        "(default is batch mode via --batch-root).",
    )
    p.add_argument(
        "--batch-root",
        type=Path,
        default=Path(r"C:\Users\reub0509\Downloads\v2"),
        help="Parent folder containing baseline + multiple scenario run folders (default batch mode). "
        "Writes under batch_root/batch_out_subdir/<scenario_folder_name>/... "
        "Uses folder names as scenario IDs; ignores --baseline-dir, --shock-dir, and --out-dir unless --single-run.",
    )
    p.add_argument(
        "--baseline-subdir",
        default="Baseline",
        help="Under --batch-root, directory name of the baseline run (case-insensitive).",
    )
    p.add_argument(
        "--batch-out-subdir",
        default="scenario_comparison_charts",
        help="Under --batch-root, output parent folder; each scenario gets its own subfolder inside.",
    )
    p.add_argument(
        "--no-batch-combined-period-bars",
        dest="batch_combined_period_bars",
        action="store_false",
        default=True,
        help="In batch mode, skip multi-scenario period bar charts under .../combined/relative_period_bars/.",
    )
    p.add_argument(
        "--no-cb7-sector-bars",
        dest="cb7_sector_bars",
        action="store_false",
        default=True,
        help="In batch mode, skip CB7_exp### sector breakdown charts under combined/cb7_sector_bars/.",
    )
    p.add_argument(
        "--cb7-sector-top-n",
        type=int,
        default=10,
        help="Also write top-N sectors by max |median %% deviation| (CB7). 0 disables the extra chart.",
    )
    return p.parse_args()


def discover_batch_scenario_dirs(
    batch_root: Path,
    baseline_subdir: str,
    batch_out_subdir: str,
) -> tuple[Path, list[Path]]:
    """
    Resolve baseline path and list sibling directories (shock scenarios), sorted by name.
    Skips the batch output parent folder if it sits under batch_root.
    """
    batch_root = batch_root.expanduser().resolve()
    if not batch_root.is_dir():
        raise FileNotFoundError(f"Batch root is not a directory: {batch_root}")
    want = baseline_subdir.strip().lower()
    children = sorted(
        [p for p in batch_root.iterdir() if p.is_dir() and not p.name.startswith(".")],
        key=lambda p: p.name.lower(),
    )
    baseline_path: Path | None = None
    for p in children:
        if p.name.lower() == want:
            baseline_path = p
            break
    if baseline_path is None:
        raise FileNotFoundError(f"No baseline folder matching {baseline_subdir!r} under {batch_root}")
    out_parent = (batch_root / batch_out_subdir).resolve()
    shocks: list[Path] = []
    for p in children:
        if p.resolve() == baseline_path.resolve():
            continue
        if p.resolve() == out_parent:
            continue
        if p.name.lower() == batch_out_subdir.strip().lower():
            continue
        shocks.append(p)
    return baseline_path, shocks


def run_export(
    args: argparse.Namespace,
    baseline_dir: Path,
    shock_dir: Path,
    out_dir: Path,
    sid_b: str,
    sid_s: str,
) -> int:
    """Run full export for one baseline vs one shock; return number of figures written."""
    scenarios: dict[str, Path] = {sid_b: baseline_dir, sid_s: shock_dir}

    shock_start = shock_end = None
    if args.show_shock_period:
        shock_start, shock_end = shock_timestamps(
            args.shock_start_year,
            args.shock_start_q,
            args.shock_end_year,
            args.shock_end_q,
        )

    shallow_vars = list(args.shallow_vars) if args.shallow_vars else list(SHALLOW_VARIABLES_DEFAULT)

    n_exported = 0

    # --- Shallow output ---
    if not args.skip_shallow:
        shallow_data: dict[str, pd.DataFrame | None] = {
            sid_b: load_shallow_output_folder(baseline_dir),
            sid_s: load_shallow_output_folder(shock_dir),
        }
        for k, pth in scenarios.items():
            if shallow_data[k] is None:
                print(f"Warning: no *shallow_output*.csv in {pth}", file=sys.stderr)

        for var in shallow_vars:
            scenario_stats: dict[str, pd.DataFrame | None] = {}
            for scenario in scenarios:
                if shallow_data[scenario] is not None:
                    scenario_stats[scenario] = calculate_statistics(shallow_data[scenario], var)
                else:
                    scenario_stats[scenario] = None
            out_png = out_dir / "shallow" / "level" / f"{_slug(var)}.png"
            ok = save_comparison_png(
                scenario_stats,
                var,
                f"{var} Comparison Across Scenarios",
                out_png,
                ylabel=var,
                show_mean=args.show_mean,
                show_median=args.show_median,
                show_ci=args.show_ci,
                shock_start=shock_start if args.show_shock_period else None,
                shock_end=shock_end if args.show_shock_period else None,
                x_tick_step=args.x_tick_step,
            )
            if not ok:
                print(f"Skip shallow plot (no data): {var}", file=sys.stderr)
                continue
            n_exported += 1
            print(out_png)
            rel = None
            if not args.skip_relative or not args.skip_period_bars:
                paired_rel = try_paired_relative_shallow(baseline_dir, shock_dir, var)
                if paired_rel is not None:
                    st_p = calculate_statistics(paired_rel, var)
                    rel = {sid_s: st_p} if st_p is not None else build_relative_scenario_stats(
                        scenario_stats, sid_b
                    )
                else:
                    rel = build_relative_scenario_stats(scenario_stats, sid_b)
            if not args.skip_relative and rel:
                out_rel = out_dir / "shallow" / "relative" / f"{_slug(var)}.png"
                if save_relative_comparison_png(
                    rel,
                    var,
                    f"{var} — % change vs baseline (median)",
                    out_rel,
                    show_mean=args.show_mean,
                    show_median=args.show_median,
                    show_ci=args.show_ci,
                    shock_start=shock_start if args.show_shock_period else None,
                    shock_end=shock_end if args.show_shock_period else None,
                    x_tick_step=args.x_tick_step,
                ):
                    n_exported += 1
                    print(out_rel)
            if not args.skip_period_bars and rel:
                period_data = {sid: build_period_bar_rows_from_relative(rdf) for sid, rdf in rel.items()}
                if period_data:
                    fig_pb = create_period_relative_bar_chart(
                        period_data,
                        f"{var} — average annual change",
                    )
                    if fig_pb is not None:
                        outp = out_dir / "shallow" / "relative_period_bars" / f"{_slug(var)}.png"
                        outp.parent.mkdir(parents=True, exist_ok=True)
                        fig_pb.savefig(outp, dpi=200, bbox_inches="tight")
                        plt.close(fig_pb)
                        n_exported += 1
                        print(outp)
            if args.export_stats_csv:
                for sc, st in scenario_stats.items():
                    if st is not None:
                        export_stats_csv(st, out_dir / "shallow" / "stats" / f"{_slug(var)}_{sc}.csv", sc)

    # --- Industry time series (same scenario IDs in filenames as --baseline-id / --shock-id) ---
    if not args.skip_industry:
        ref = sid_b if discover_industry_codes(baseline_dir, sid_b, args.industry_variable) else sid_s
        discovered = discover_industry_codes(scenarios[ref], ref, args.industry_variable)
        codes = args.industry_codes
        if not codes:
            codes = [c for c in ["C28", "A01"] if c in discovered]
            if not codes and discovered:
                codes = discovered[: min(2, len(discovered))]

        industry_data: dict[str, pd.DataFrame | None] = {}
        for scenario in scenarios:
            industry_data[scenario] = load_industry_timeseries(scenarios[scenario], scenario, args.industry_variable)

        for industry in codes:
            scenario_stats = {}
            for scenario in scenarios:
                if industry_data[scenario] is not None:
                    scenario_stats[scenario] = calculate_statistics(industry_data[scenario], industry)
                else:
                    scenario_stats[scenario] = None
            var_display = VARIABLE_DISPLAY_NAMES.get(args.industry_variable, args.industry_variable.title())
            out_png = out_dir / "industry" / args.industry_variable / "level" / f"{_slug(industry)}.png"
            ok = save_comparison_png(
                scenario_stats,
                industry,
                f"{industry} {var_display} Comparison Across Scenarios",
                out_png,
                ylabel=f"{industry} {var_display}",
                show_mean=args.show_mean,
                show_median=args.show_median,
                show_ci=args.show_ci,
                shock_start=shock_start if args.show_shock_period else None,
                shock_end=shock_end if args.show_shock_period else None,
                x_tick_step=args.x_tick_step,
            )
            if not ok:
                print(
                    f"Skip industry plot (no data): {industry} {args.industry_variable}",
                    file=sys.stderr,
                )
                continue
            n_exported += 1
            print(out_png)
            rel = None
            if not args.skip_relative or not args.skip_period_bars:
                paired_rel = try_paired_relative_industry(
                    baseline_dir, shock_dir, sid_b, sid_s, args.industry_variable, industry
                )
                if paired_rel is not None:
                    st_p = calculate_statistics(paired_rel, industry)
                    rel = {sid_s: st_p} if st_p is not None else build_relative_scenario_stats(
                        scenario_stats, sid_b
                    )
                else:
                    rel = build_relative_scenario_stats(scenario_stats, sid_b)
            if not args.skip_relative and rel:
                out_rel = out_dir / "industry" / args.industry_variable / "relative" / f"{_slug(industry)}.png"
                if save_relative_comparison_png(
                    rel,
                    industry,
                    f"{industry} {var_display} — % change vs baseline (median)",
                    out_rel,
                    ylabel=f"{industry} {var_display} (% vs baseline median)",
                    show_mean=args.show_mean,
                    show_median=args.show_median,
                    show_ci=args.show_ci,
                    shock_start=shock_start if args.show_shock_period else None,
                    shock_end=shock_end if args.show_shock_period else None,
                    x_tick_step=args.x_tick_step,
                ):
                    n_exported += 1
                    print(out_rel)
            if not args.skip_period_bars and rel:
                period_data = {sid: build_period_bar_rows_from_relative(rdf) for sid, rdf in rel.items()}
                if period_data:
                    fig_pb = create_period_relative_bar_chart(
                        period_data,
                        f"{industry} {var_display} — average annual change",
                    )
                    if fig_pb is not None:
                        outp = (
                            out_dir
                            / "industry"
                            / args.industry_variable
                            / "relative_period_bars"
                            / f"{_slug(industry)}.png"
                        )
                        outp.parent.mkdir(parents=True, exist_ok=True)
                        fig_pb.savefig(outp, dpi=200, bbox_inches="tight")
                        plt.close(fig_pb)
                        n_exported += 1
                        print(outp)

    # --- Sales ---
    if not args.skip_sales:
        sales_data = {
            sid_b: load_industry_sales(baseline_dir, sid_b, args.sales_seller, args.sales_buyer),
            sid_s: load_industry_sales(shock_dir, sid_s, args.sales_seller, args.sales_buyer),
        }
        col_name = f"{args.sales_seller}_to_{args.sales_buyer}_sales_LCU"
        scenario_stats: dict[str, pd.DataFrame | None] = {}
        for scenario in scenarios:
            if sales_data[scenario] is None:
                scenario_stats[scenario] = None
                continue
            actual_col = None
            for col in sales_data[scenario].columns:
                if str(col).lower() == col_name.lower():
                    actual_col = col
                    break
            if actual_col is None and len(sales_data[scenario].columns) > 0:
                actual_col = sales_data[scenario].columns[0]
            if actual_col:
                scenario_stats[scenario] = calculate_statistics(sales_data[scenario], actual_col)
            else:
                scenario_stats[scenario] = None

        out_png = out_dir / "sales" / "level" / f"{args.sales_seller}_to_{args.sales_buyer}.png"
        ok = save_comparison_png(
            scenario_stats,
            col_name,
            f"{args.sales_seller} to {args.sales_buyer} Sales Comparison Across Scenarios",
            out_png,
            ylabel="Sales (LCU)",
            show_mean=args.show_mean,
            show_median=args.show_median,
            show_ci=args.show_ci,
            shock_start=shock_start if args.show_shock_period else None,
            shock_end=shock_end if args.show_shock_period else None,
            x_tick_step=args.x_tick_step,
        )
        if ok:
            n_exported += 1
            print(out_png)
            rel = None
            if not args.skip_relative or not args.skip_period_bars:
                sales_pair_col = None
                if sales_data[sid_b] is not None:
                    for col in sales_data[sid_b].columns:
                        if str(col).lower() == col_name.lower():
                            sales_pair_col = col
                            break
                    if sales_pair_col is None and len(sales_data[sid_b].columns) > 0:
                        sales_pair_col = sales_data[sid_b].columns[0]
                paired_rel = (
                    try_paired_relative_sales(
                        baseline_dir,
                        shock_dir,
                        sid_b,
                        sid_s,
                        args.sales_seller,
                        args.sales_buyer,
                        sales_pair_col,
                    )
                    if sales_pair_col is not None
                    else None
                )
                if paired_rel is not None and sales_pair_col is not None:
                    st_p = calculate_statistics(paired_rel, sales_pair_col)
                    rel = {sid_s: st_p} if st_p is not None else build_relative_scenario_stats(
                        scenario_stats, sid_b
                    )
                else:
                    rel = build_relative_scenario_stats(scenario_stats, sid_b)
            if not args.skip_relative and rel:
                out_rel = out_dir / "sales" / "relative" / f"{args.sales_seller}_to_{args.sales_buyer}.png"
                if save_relative_comparison_png(
                    rel,
                    col_name,
                    f"{args.sales_seller} to {args.sales_buyer} sales — % change vs baseline (median)",
                    out_rel,
                    ylabel="Sales (% vs baseline median)",
                    show_mean=args.show_mean,
                    show_median=args.show_median,
                    show_ci=args.show_ci,
                    shock_start=shock_start if args.show_shock_period else None,
                    shock_end=shock_end if args.show_shock_period else None,
                    x_tick_step=args.x_tick_step,
                ):
                    n_exported += 1
                    print(out_rel)
            if not args.skip_period_bars and rel:
                period_data = {sid: build_period_bar_rows_from_relative(rdf) for sid, rdf in rel.items()}
                if period_data:
                    fig_pb = create_period_relative_bar_chart(
                        period_data,
                        f"{args.sales_seller} to {args.sales_buyer} sales — average annual change",
                    )
                    if fig_pb is not None:
                        outp = (
                            out_dir
                            / "sales"
                            / "relative_period_bars"
                            / f"{args.sales_seller}_to_{args.sales_buyer}.png"
                        )
                        outp.parent.mkdir(parents=True, exist_ok=True)
                        fig_pb.savefig(outp, dpi=200, bbox_inches="tight")
                        plt.close(fig_pb)
                        n_exported += 1
                        print(outp)
        else:
            print(
                "Skip sales plot (no GBR_*_sales_* data for both scenarios).",
                file=sys.stderr,
            )

    return n_exported


def run_batch_combined_period_bars(
    args: argparse.Namespace,
    baseline_dir: Path,
    shock_dirs: list[Path],
    batch_out_root: Path,
    sid_b: str,
) -> int:
    """
    One chart per variable with all non-baseline scenarios side by side per CB period
    (under batch_out_root/combined/relative_period_bars/).
    """
    if not args.batch_combined_period_bars or args.skip_period_bars:
        return 0
    shock_ids = [d.name for d in shock_dirs]
    scenarios: dict[str, Path] = {sid_b: baseline_dir}
    for sid, pth in zip(shock_ids, shock_dirs):
        scenarios[sid] = pth

    n_exported = 0
    comb = batch_out_root / "combined" / "relative_period_bars"

    # --- Shallow: all scenarios vs same baseline ---
    if not args.skip_shallow:
        shallow_data: dict[str, pd.DataFrame | None] = {
            sid: load_shallow_output_folder(pth) for sid, pth in scenarios.items()
        }
        shallow_vars = list(args.shallow_vars) if args.shallow_vars else list(SHALLOW_VARIABLES_DEFAULT)
        for var in shallow_vars:
            period_data: dict[str, list[tuple[str, float, float, float]]] = {}
            for sid in shock_ids:
                paired_rel = try_paired_relative_shallow(baseline_dir, scenarios[sid], var)
                if paired_rel is not None:
                    st_p = calculate_statistics(paired_rel, var)
                    if st_p is not None:
                        period_data[sid] = build_period_bar_rows_from_relative(st_p)
                        continue
                scenario_stats = {
                    sid_b: calculate_statistics(shallow_data[sid_b], var)
                    if shallow_data[sid_b] is not None
                    else None,
                    sid: calculate_statistics(shallow_data[sid], var) if shallow_data[sid] is not None else None,
                }
                rel_one = build_relative_scenario_stats(scenario_stats, sid_b)
                if rel_one and sid in rel_one:
                    period_data[sid] = build_period_bar_rows_from_relative(rel_one[sid])
            if not period_data:
                continue
            fig_pb = create_period_relative_bar_chart(
                period_data,
                f"{var} — all scenarios vs baseline (median), by period",
            )
            if fig_pb is None:
                continue
            outp = comb / f"{_slug(var)}.png"
            outp.parent.mkdir(parents=True, exist_ok=True)
            fig_pb.savefig(outp, dpi=200, bbox_inches="tight")
            plt.close(fig_pb)
            n_exported += 1
            print(outp)

    # --- Industry (same layout) ---
    if not args.skip_industry:
        ref = sid_b if discover_industry_codes(baseline_dir, sid_b, args.industry_variable) else shock_ids[0]
        discovered = discover_industry_codes(scenarios[ref], ref, args.industry_variable)
        codes = args.industry_codes
        if not codes:
            codes = [c for c in ["C28", "A01"] if c in discovered]
            if not codes and discovered:
                codes = discovered[: min(2, len(discovered))]
        industry_data: dict[str, pd.DataFrame | None] = {}
        for sid in scenarios:
            industry_data[sid] = load_industry_timeseries(scenarios[sid], sid, args.industry_variable)
        var_display = VARIABLE_DISPLAY_NAMES.get(args.industry_variable, args.industry_variable.title())
        comb_ind = batch_out_root / "combined" / args.industry_variable / "relative_period_bars"
        for industry in codes:
            period_data: dict[str, list[tuple[str, float, float, float]]] = {}
            for sid in shock_ids:
                paired_rel = try_paired_relative_industry(
                    baseline_dir, scenarios[sid], sid_b, sid, args.industry_variable, industry
                )
                if paired_rel is not None:
                    st_p = calculate_statistics(paired_rel, industry)
                    if st_p is not None:
                        period_data[sid] = build_period_bar_rows_from_relative(st_p)
                        continue
                scenario_stats_i = {
                    sid_b: calculate_statistics(industry_data[sid_b], industry)
                    if industry_data[sid_b] is not None
                    else None,
                    sid: calculate_statistics(industry_data[sid], industry)
                    if industry_data[sid] is not None
                    else None,
                }
                rel_one = build_relative_scenario_stats(scenario_stats_i, sid_b)
                if rel_one and sid in rel_one:
                    period_data[sid] = build_period_bar_rows_from_relative(rel_one[sid])
            if not period_data:
                continue
            fig_pb = create_period_relative_bar_chart(
                period_data,
                f"{industry} {var_display} — all scenarios vs baseline (median), by period",
            )
            if fig_pb is None:
                continue
            outp = comb_ind / f"{_slug(industry)}.png"
            outp.parent.mkdir(parents=True, exist_ok=True)
            fig_pb.savefig(outp, dpi=200, bbox_inches="tight")
            plt.close(fig_pb)
            n_exported += 1
            print(outp)

    # --- Sales ---
    if not args.skip_sales:
        sales_data: dict[str, pd.DataFrame | None] = {}
        for sid in scenarios:
            sales_data[sid] = load_industry_sales(scenarios[sid], sid, args.sales_seller, args.sales_buyer)
        col_name = f"{args.sales_seller}_to_{args.sales_buyer}_sales_LCU"
        scenario_stats_s: dict[str, pd.DataFrame | None] = {}
        for sid in scenarios:
            if sales_data[sid] is None:
                scenario_stats_s[sid] = None
                continue
            actual_col = None
            for col in sales_data[sid].columns:
                if str(col).lower() == col_name.lower():
                    actual_col = col
                    break
            if actual_col is None and len(sales_data[sid].columns) > 0:
                actual_col = sales_data[sid].columns[0]
            if actual_col:
                scenario_stats_s[sid] = calculate_statistics(sales_data[sid], actual_col)
            else:
                scenario_stats_s[sid] = None
        sales_pair_col = None
        if sales_data[sid_b] is not None:
            for col in sales_data[sid_b].columns:
                if str(col).lower() == col_name.lower():
                    sales_pair_col = col
                    break
            if sales_pair_col is None and len(sales_data[sid_b].columns) > 0:
                sales_pair_col = sales_data[sid_b].columns[0]
        period_data: dict[str, list[tuple[str, float, float, float]]] = {}
        for sid in shock_ids:
            if sales_pair_col is not None:
                paired_rel = try_paired_relative_sales(
                    baseline_dir,
                    scenarios[sid],
                    sid_b,
                    sid,
                    args.sales_seller,
                    args.sales_buyer,
                    sales_pair_col,
                )
                if paired_rel is not None:
                    st_p = calculate_statistics(paired_rel, sales_pair_col)
                    if st_p is not None:
                        period_data[sid] = build_period_bar_rows_from_relative(st_p)
                        continue
            rel_one = build_relative_scenario_stats(scenario_stats_s, sid_b)
            if rel_one and sid in rel_one:
                period_data[sid] = build_period_bar_rows_from_relative(rel_one[sid])
        if period_data:
            fig_pb = create_period_relative_bar_chart(
                period_data,
                f"{args.sales_seller} to {args.sales_buyer} sales — all scenarios vs baseline (median), by period",
            )
            if fig_pb is not None:
                outp = (
                    batch_out_root
                    / "combined"
                    / "sales"
                    / "relative_period_bars"
                    / f"{args.sales_seller}_to_{args.sales_buyer}.png"
                )
                outp.parent.mkdir(parents=True, exist_ok=True)
                fig_pb.savefig(outp, dpi=200, bbox_inches="tight")
                plt.close(fig_pb)
                n_exported += 1
                print(outp)

    return n_exported


def run_cb7_sector_breakdown_charts(
    args: argparse.Namespace,
    baseline_dir: Path,
    shock_dir: Path,
    out_dir: Path,
    sid_b: str,
    sid_s: str,
    *,
    discovered_variables: list[str] | None = None,
) -> int:
    """
    One scenario vs baseline: sector bar charts for CB7 window only.
    Baseline: ``Baseline_exp###_{var}.csv``; this scenario: ``CB7_exp###_{var}.csv`` (same ``{var}``).
    Writes ``out_dir/cb7_sector_bars/{var}_all_sectors.png`` and optional ``*_top{N}_sectors.png``.
    """
    if not getattr(args, "cb7_sector_bars", True):
        return 0
    variables = (
        discovered_variables if discovered_variables is not None else discover_cb7_sector_variables(baseline_dir)
    )
    if not variables:
        if discovered_variables is None:
            sample = ""
            if baseline_dir.is_dir():
                csvs = sorted(baseline_dir.glob("*.csv"))[:8]
                if csvs:
                    sample = f" Sample .csv in baseline folder: {', '.join(p.name for p in csvs)}."
                else:
                    sub = [p.name for p in baseline_dir.iterdir() if p.is_dir()][:5]
                    if sub:
                        sample = f" Subfolders: {', '.join(sub)}."
            print(
                f"CB7 sector: no Baseline_exp*_*.csv files matched under {baseline_dir} "
                f"(need Baseline_exp###_{{var}}.csv in baseline; CB7_exp###_{{var}}.csv in each scenario).{sample}",
                file=sys.stderr,
            )
        return 0
    top_n = int(getattr(args, "cb7_sector_top_n", 10) or 0)
    n_exported = 0
    out_base = out_dir / "cb7_sector_bars"
    scen_label = _scenario_legend_label(sid_s)

    for var in variables:
        paired_rel = try_paired_relative_cb7_sector(baseline_dir, shock_dir, var)
        if paired_rel is not None:
            sector_codes = sorted(str(c) for c in paired_rel.columns)
            period_data = build_sector_cb7_period_data_from_paired(paired_rel, sector_codes, sid_s)
        else:
            baseline_df = load_baseline_sector_expansion_csv(baseline_dir, var)
            if baseline_df is None:
                continue
            scenario_dfs: dict[str, pd.DataFrame | None] = {sid_s: load_cb7_sector_variable(shock_dir, var)}
            if scenario_dfs[sid_s] is None:
                print(
                    f"Warning: skip CB7 sector chart for {var!r} ({scen_label}): no CB7_exp data",
                    file=sys.stderr,
                )
                continue
            sector_codes = common_sector_codes(baseline_df, scenario_dfs)
            if not sector_codes:
                print(
                    f"Warning: skip CB7 sector chart for {var!r} ({scen_label}): no common sector columns",
                    file=sys.stderr,
                )
                continue
            period_data = build_sector_cb7_period_data(baseline_df, scenario_dfs, sector_codes, sid_b)
        if not period_data or sid_s not in period_data:
            continue

        common_kw = dict(
            annotate_bar_values=len(sector_codes) <= 16,
            show_percentile_labels=len(sector_codes) <= 8,
            x_tick_rotation=55.0 if len(sector_codes) > 8 else 0.0,
        )
        fig_all = create_period_relative_bar_chart(
            period_data,
            f"{var} — sector breakdown (CB7 2038–2042), % vs baseline median — {scen_label}",
            **common_kw,
        )
        if fig_all is not None:
            outp = out_base / f"{_slug(var)}_all_sectors.png"
            outp.parent.mkdir(parents=True, exist_ok=True)
            fig_all.savefig(outp, dpi=200, bbox_inches="tight")
            plt.close(fig_all)
            n_exported += 1
            print(outp)

        rows = period_data[sid_s]
        if top_n > 0 and len(sector_codes) > top_n:
            top_secs = rank_sectors_by_abs_median_single(rows, top_n)
            if not top_secs:
                continue
            pd_top = filter_period_data_to_sectors(period_data, top_secs)
            fig_top = create_period_relative_bar_chart(
                pd_top,
                f"{var} — top {top_n} sectors by |median| vs baseline (CB7) — {scen_label}",
                **common_kw,
            )
            if fig_top is not None:
                outp = out_base / f"{_slug(var)}_top{top_n}_sectors.png"
                outp.parent.mkdir(parents=True, exist_ok=True)
                fig_top.savefig(outp, dpi=200, bbox_inches="tight")
                plt.close(fig_top)
                n_exported += 1
                print(outp)

    return n_exported


def main() -> int:
    args = parse_args()
    if not args.single_run:
        try:
            baseline_dir, shock_dirs = discover_batch_scenario_dirs(
                args.batch_root,
                args.baseline_subdir,
                args.batch_out_subdir,
            )
        except FileNotFoundError as e:
            print(str(e), file=sys.stderr)
            return 1
        if not shock_dirs:
            print(
                "No non-baseline scenario folders found under batch root.",
                file=sys.stderr,
            )
            return 1
        sid_b = args.baseline_id
        total = 0
        root = args.batch_root.expanduser().resolve()
        for shock_dir in shock_dirs:
            sid_s = shock_dir.name
            out_dir = root / args.batch_out_subdir / _slug(strip_scenario_folder_prefix(shock_dir.name))
            print(
                f"Export baseline vs {strip_scenario_folder_prefix(sid_s)} -> {out_dir}",
                file=sys.stderr,
            )
            total += run_export(args, baseline_dir, shock_dir, out_dir, sid_b, sid_s)
        comb_root = root / args.batch_out_subdir
        n_comb = run_batch_combined_period_bars(args, baseline_dir, shock_dirs, comb_root, sid_b)
        total += n_comb
        if n_comb:
            print(f"Combined multi-scenario period bars -> {comb_root / 'combined'}", file=sys.stderr)
        vars_cb7 = discover_cb7_sector_variables(baseline_dir)
        if not vars_cb7 and getattr(args, "cb7_sector_bars", True):
            sample = ""
            if baseline_dir.is_dir():
                csvs = sorted(baseline_dir.glob("*.csv"))[:8]
                if csvs:
                    sample = f" Sample .csv in baseline folder: {', '.join(p.name for p in csvs)}."
            print(
                f"CB7 sector: no Baseline_exp*_*.csv files matched under {baseline_dir} "
                f"(need Baseline_exp###_{{var}}.csv in baseline; CB7_exp###_{{var}}.csv in each scenario).{sample}",
                file=sys.stderr,
            )
        n_cb7 = 0
        for shock_dir in shock_dirs:
            sid_s = shock_dir.name
            out_dir = root / args.batch_out_subdir / _slug(strip_scenario_folder_prefix(shock_dir.name))
            n_cb7 += run_cb7_sector_breakdown_charts(
                args,
                baseline_dir,
                shock_dir,
                out_dir,
                sid_b,
                sid_s,
                discovered_variables=vars_cb7,
            )
        total += n_cb7
        if n_cb7:
            print(
                f"CB7 sector breakdown bars -> each scenario under {comb_root}/<scenario>/cb7_sector_bars/",
                file=sys.stderr,
            )
        if total == 0:
            print("No figures exported in batch mode.", file=sys.stderr)
            return 1
        return 0
    baseline_dir = args.baseline_dir.expanduser().resolve()
    shock_dir = args.shock_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    n = run_export(
        args,
        baseline_dir,
        shock_dir,
        out_dir,
        args.baseline_id,
        args.shock_id,
    )
    n_cb7 = run_cb7_sector_breakdown_charts(
        args,
        baseline_dir,
        shock_dir,
        out_dir,
        args.baseline_id,
        args.shock_id,
    )
    if n_cb7:
        print(
            f"CB7 sector breakdown bars -> {out_dir / 'cb7_sector_bars'}",
            file=sys.stderr,
        )
    if n == 0 and n_cb7 == 0:
        print("No figures exported. Check folders and filenames.", file=sys.stderr)
    return 0 if (n + n_cb7) > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
