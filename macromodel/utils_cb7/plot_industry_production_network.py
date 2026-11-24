
"""
CB7 VEHICLES-CENTRED INVESTMENT-DEMAND NETWORK
==============================================

Figure 1:
    Fixed 2019 production and capital network,
    centred on Vehicles' investment demand.

Figure 2:
    Production responses across three carbon-budget
    periods. Employment responses are optional.

Figure 3:
    Investment exposure versus employment response.
    Generated only when PLOT_EMPLOYMENT = True.

STRUCTURAL DATA
---------------
ONS 2019 symmetric domestic product-by-product IOT.
GBR_2019.pkl capital productivity/depreciation.

INVESTMENT DATA
---------------
Additional firm CAPEX from the CCC sector and
subsector tables, using the same firms_CAPEX schedule
passed to the firm capex pre-hook.

Fossil capital goods are excluded and eligible
capital shares proportionally renormalised.

NETWORK
-------
The network is fixed using 2019 data.

Distance 0:
    Vehicles (C29), the focal investing sector.

Distance 1:
    Direct capital-goods suppliers to Vehicles.

Distance 2:
    First upstream intermediate-input suppliers.

Distance 3:
    Second upstream intermediate-input suppliers.
    The figures stop at this tier.

Other targeted investors remain blue but are positioned
according to their distance from Vehicles.

Demand arrows point purchaser -> supplier.

NODE ENCODING
-------------
Blue: targeted CCC investing industry.
Orange: other industry.
Star: Vehicles, the focal investor.

Dark contour: baseline reference size.
Coloured area: signed percentage deviation.
    Positive response -> marker expands.
    Negative response -> marker contracts.

Install:
    pip install numpy pandas openpyxl matplotlib
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import pickle
import re
import sys

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

SCENARIO_NAME = "firms_CAPEX_unsub"

SCENARIO_DIR = (
    ROOT / "dev/results/scenario" / SCENARIO_NAME
)

BASELINE_DIR = (
    ROOT / "dev/results/scenario/Baseline"
)

IO_FILE = (
    ROOT / "dev/data/raw_data/ons/nasu1719pr.xlsx"
)

PROCESSED_DATA = (
    ROOT / "dev/data/processed_data/GBR_2019.pkl"
)

INDUSTRIES_MODULE = (
    ROOT
    / "macrocb7/macro_data/readers/io_tables/industries.py"
)

CCC_PIPELINE = (
    ROOT
    / "macrocb7/macromodel/utils_cb7/CCC_data_pipeline.py"
)

INDUSTRY_NAMES_SOURCE = (
    ROOT
    / "macrocb7/macromodel/utils_cb7/results_processing_plot.py"
)

CCC_SECTOR = (
    ROOT / "dev/data/raw_data/CCC/CCC_sector.csv"
)

CCC_SUBSECTOR = (
    ROOT / "dev/data/raw_data/CCC/CCC_subsector.csv"
)

OUT_DIR = (
    ROOT
    / "dev/results/scenario/"
    "investment_network_figures"
)

WINDOWS = [
    (2028, 2032),
    (2033, 2037),
    (2038, 2042),
]

PRODUCTION_VARIABLE = "production"
EMPLOYMENT_VARIABLE = "unemployment"

# Industry employment is not currently written to
# the combined_data files.
PLOT_EMPLOYMENT = False

# ------------------------------------------------------------
# FOCAL INVESTOR
# ------------------------------------------------------------

FOCAL_INVESTOR = "C29"
FOCAL_NAME = "Vehicles"

# ------------------------------------------------------------
# NETWORK SETTINGS
# ------------------------------------------------------------

EXCLUDED = "L68A"

FOSSIL_CAPITAL = {
    "B05",
    "C19",
    "B06 & B07",
    "D352_3",
}

N_INTERMEDIATE_EDGES = 65
N_CAPITAL_EDGES = 65

MIN_PATH_SHARE = 0.01
MAX_DISTANCE = 4

# Figures stop at the second upstream input tier.
# Distance 1 is the direct capital supplier.
# Distances 2 and 3 are the first and second
# upstream intermediate suppliers.
MAX_PLOT_DISTANCE = 3

USE_AGGREGATION = True

MAX_WORKERS = 8

BLUE = "#2F6FED"
ORANGE = "#F08A24"
GREY = "#64748B"

MIN_AREA = 40.0
CONTOUR_AREA = 220.0
MAX_AREA = 700.0

CONTOUR_COLOUR = "#1E293B"

# Vehicles star.
FOCAL_STAR_AREA = 850.0
FOCAL_STAR_EDGE = "#172B4D"
FOCAL_STAR_LINEWIDTH = 2.0

# When True, the Vehicles star remains a constant
# size, rather than changing with production.
FIXED_FOCAL_STAR_SIZE = True

N_LABELS = 12

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "white",
})


# ============================================================
# 2. PROJECT UTILITIES
# ============================================================

def load_module(path, name):

    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def industry_names():

    tree = ast.parse(
        INDUSTRY_NAMES_SOURCE.read_text(
            encoding="utf-8"
        )
    )

    for node in tree.body:

        if isinstance(node, ast.Assign):

            for target in node.targets:

                if (
                    isinstance(target, ast.Name)
                    and target.id == "INDUSTRIES"
                ):
                    return ast.literal_eval(node.value)

    return {}


def ons_section(code):

    if code[:1] in {"R", "S", "T"}:
        return "R_S"

    return code[:1]


SERVICE_GROUPS = {
    "G": "Trade",
    "I": "Hospitality",
    "J": "Information",
    "K": "Finance",
    "L": "Real estate",
    "M": "Professional",
    "N": "Admin",
    "O": "Public admin",
    "Q": "Health",
    "R_S": "Other services",
}


def aggregation_groups(pipeline, industries):

    if not USE_AGGREGATION:
        return {}

    groups = {
        "Food and drink": list(
            pipeline.FOOD_AND_DRINK
        ),
        "Chemicals": list(
            pipeline.CHEMICALS
        ),
        "Other industry": list(
            pipeline.OTHER_INDUSTRY
        ),
    }

    for section, label in SERVICE_GROUPS.items():

        groups[label] = [
            code for code in industries
            if ons_section(code) == section
        ]

    seen = {}

    for label, members in groups.items():

        for code in members:

            if code in seen:
                raise ValueError(
                    f"{code} appears in multiple groups"
                )

            seen[code] = label

    if set(seen) - set(industries):
        raise ValueError(
            "Unknown aggregation sectors"
        )

    return groups


def sector_mapping(groups):

    return {
        code: label
        for label, members in groups.items()
        for code in members
    }


def aggregate_matrix(matrix, groups):

    mapping = sector_mapping(groups)

    result = matrix.rename(
        index=mapping,
        columns=mapping
    )

    result = result.groupby(
        level=0,
        sort=False
    ).sum()

    return result.T.groupby(
        level=0,
        sort=False
    ).sum().T


def aggregate_series(series, groups):

    mapping = sector_mapping(groups)

    result = series.rename(index=mapping)

    return result.groupby(
        level=0,
        sort=False
    ).sum()


def aggregate_frame(frame, groups):

    mapping = sector_mapping(groups)

    result = frame.rename(
        columns=mapping
    )

    return result.T.groupby(
        level=0,
        sort=False
    ).sum(min_count=1).T


# ============================================================
# 3. READ ONS 2019 SYMMETRIC IO MATRIX
# ============================================================

def canonical(code, aliases):

    code = " ".join(str(code).split())

    if code.startswith("CPA_"):
        code = code[4:]

    return aliases.get(code, code)


def read_ons_2019(industries_module):

    expected = list(
        industries_module.ONS_SUPPLY_USE_CODES
    )

    aliases = dict(
        industries_module.ONS_PRODUCT_ALIASES
    )

    iot = pd.read_excel(
        IO_FILE,
        sheet_name="IOT",
        header=None
    )

    official = pd.read_excel(
        IO_FILE,
        sheet_name="A",
        header=None
    )

    codes = [
        canonical(v, aliases)
        for v in iot.iloc[3, 2:107]
    ]

    rows = [
        canonical(v, aliases)
        for v in iot.iloc[6:111, 0]
    ]

    if len(codes) != 105 or set(codes) != set(rows):
        raise ValueError(
            "Unexpected ONS 2019 structure"
        )

    Z = iot.iloc[
        6:111, 2:107
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    Z.index = rows
    Z.columns = codes

    Z = Z.loc[codes, codes]

    X = pd.Series(
        pd.to_numeric(
            iot.iloc[119, 2:107],
            errors="coerce"
        ).to_numpy(dtype=float),
        index=codes
    )

    if Z.isna().any().any() or X.isna().any():
        raise ValueError(
            "Missing ONS transactions/output"
        )

    a_codes = [
        canonical(v, aliases)
        for v in official.iloc[4, 2:107]
    ]

    a_rows = [
        canonical(v, aliases)
        for v in official.iloc[7:112, 0]
    ]

    A_ons = official.iloc[
        7:112, 2:107
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    A_ons.index = a_rows
    A_ons.columns = a_codes

    A_ons = A_ons.loc[codes, codes]

    diff = np.max(np.abs(
        Z.div(X, axis=1).to_numpy()
        - A_ons.to_numpy()
    ))

    print(
        f"ONS A validation difference: {diff:.3e}"
    )

    if not np.isfinite(diff) or diff > 1e-7:
        raise ValueError(
            "ONS coefficient validation failed"
        )

    def merge_code(code):

        if code in {"C254", "C25OTHER"}:
            return "C25"

        return code

    Z.index = [
        merge_code(c)
        for c in Z.index
    ]

    Z.columns = [
        merge_code(c)
        for c in Z.columns
    ]

    Z = Z.groupby(
        level=0,
        sort=False
    ).sum()

    Z = Z.T.groupby(
        level=0,
        sort=False
    ).sum().T

    X.index = [
        merge_code(c)
        for c in X.index
    ]

    X = X.groupby(
        level=0,
        sort=False
    ).sum()

    keep = [
        c for c in expected
        if c != EXCLUDED
    ]

    Z = Z.loc[keep, keep]
    X = X.loc[keep]

    if len(keep) != 103:
        raise ValueError(
            "Expected 103 sectors"
        )

    if (Z.to_numpy() < -1e-10).any():
        raise ValueError(
            "Negative IO transactions after exclusions"
        )

    if (X <= 0).any():
        raise ValueError(
            "Non-positive gross output"
        )

    return Z, X


# ============================================================
# 4. CAPITAL PRODUCTIVITY AND REPLACEMENT PURCHASES
# ============================================================

def load_capital_matrices(industries):

    package = str(ROOT / "macrocb7")

    if package not in sys.path:
        sys.path.insert(0, package)

    # Only load trusted local pickle files.
    with PROCESSED_DATA.open("rb") as handle:
        data = pickle.load(handle)

    firms = data[
        "synthetic_countries"
    ]["GBR"].firms

    stored = list(firms.industries)

    P = pd.DataFrame(
        np.asarray(
            firms.capital_inputs_productivity_matrix,
            dtype=float
        ),
        index=stored,
        columns=stored
    ).loc[industries, industries]

    D = pd.DataFrame(
        np.asarray(
            firms.capital_inputs_depreciation_matrix,
            dtype=float
        ),
        index=stored,
        columns=stored
    ).loc[industries, industries]

    return P, D


def capital_stock_weights(P):

    p = P.to_numpy(dtype=float)

    invalid = (
        np.isnan(p)
        | (p <= 0)
    )

    if invalid.any():
        raise ValueError(
            "Invalid capital productivity entries"
        )

    with np.errstate(divide="ignore"):
        stock = 1.0 / p

    stock[~np.isfinite(stock)] = 0.0

    return pd.DataFrame(
        stock,
        index=P.index,
        columns=P.columns
    )


def baseline_capital_purchases(P, D, X):

    stock = capital_stock_weights(P)

    d = D.to_numpy(dtype=float).copy()

    if not np.isfinite(d).all() or (d < 0).any():
        raise ValueError(
            "Invalid depreciation matrix"
        )

    stock_totals = stock.sum(
        axis=0
    ).to_numpy()

    depreciation_totals = d.sum(
        axis=0
    )

    rate = np.divide(
        depreciation_totals,
        stock_totals,
        out=np.zeros_like(stock_totals),
        where=stock_totals > 0
    )

    purchases = (
        stock.to_numpy()
        * rate[None, :]
        * X.reindex(P.columns).to_numpy()[None, :]
    )

    return pd.DataFrame(
        purchases,
        index=P.index,
        columns=P.columns
    )


# ============================================================
# 5. GREEN CAPITAL-GOODS ALLOCATION
# ============================================================

def green_capital_shares(P):

    stock = capital_stock_weights(P)

    missing_fossil = (
        FOSSIL_CAPITAL - set(stock.index)
    )

    if missing_fossil:
        raise ValueError(
            "Fossil capital codes not found: "
            f"{sorted(missing_fossil)}"
        )

    stock.loc[
        list(FOSSIL_CAPITAL), :
    ] = 0.0

    totals = stock.sum(axis=0)

    shares = stock.div(
        totals.replace(0, np.nan),
        axis=1
    ).fillna(0.0)

    if (
        shares.loc[list(FOSSIL_CAPITAL)]
        .to_numpy() != 0
    ).any():
        raise ValueError(
            "Fossil capital allocation remains"
        )

    return shares


def read_capex_schedule(pipeline):

    data = pipeline.process_ccc(
        firms_CAPEX=True,
        firms_energy=False,
        hh_CAPEX=False,
        hh_energy=False,
        sector_path=str(CCC_SECTOR),
        subsector_path=str(CCC_SUBSECTOR),
    )

    frame = data["firms_CAPEX"]

    required = {
        "year",
        "industry_code",
        "extra_capex_pounds",
    }

    if not required.issubset(frame.columns):
        raise ValueError(
            "CAPEX schedule must contain "
            "year, industry_code, extra_capex_pounds"
        )

    frame = frame.copy()

    frame["year"] = pd.to_numeric(
        frame["year"],
        errors="raise"
    ).astype(int)

    frame["industry_code"] = (
        frame["industry_code"]
        .astype(str)
        .str.strip()
    )

    frame["extra_capex_pounds"] = pd.to_numeric(
        frame["extra_capex_pounds"],
        errors="raise"
    )

    if not np.isfinite(
        frame["extra_capex_pounds"]
    ).all():
        raise ValueError(
            "Non-finite additional CAPEX"
        )

    return frame


def annual_green_demand(
    schedule,
    shares,
    year,
):

    selected = schedule.loc[
        schedule["year"] == year
    ]

    investment = (
        selected.groupby("industry_code")[
            "extra_capex_pounds"
        ].sum() / 1e6
    )

    unknown = (
        set(investment.index)
        - set(shares.columns)
    )

    if unknown:
        raise ValueError(
            f"Unknown investing sectors: {sorted(unknown)}"
        )

    investment = investment.reindex(
        shares.columns,
        fill_value=0.0
    )

    eligible = shares.sum(axis=0)

    invalid = investment.index[
        (investment > 0)
        & (eligible < 0.999999)
    ]

    if len(invalid):
        raise ValueError(
            "Positive investment but no eligible "
            f"capital-goods mix: {list(invalid)}"
        )

    return shares.mul(
        investment,
        axis=1
    )


def positive_additional_investment(
    schedule,
    industries,
):

    annual = schedule.groupby(
        ["year", "industry_code"]
    )["extra_capex_pounds"].sum()

    positive = annual.loc[
        annual > 0
    ]

    totals = (
        positive.groupby(
            level="industry_code"
        ).sum() / 1e6
    )

    return totals.reindex(
        industries,
        fill_value=0.0
    )


def qualifying_capital_flows(
    shares,
    investment,
):

    spending = investment.reindex(
        shares.columns,
        fill_value=0.0
    )

    flows = shares.mul(
        spending,
        axis=1
    )

    qualifies = shares.ge(
        MIN_PATH_SHARE
    )

    for investor in spending.index[
        spending <= 0
    ]:
        qualifies[investor] = False

    return flows.where(
        qualifies,
        0.0
    )


def window_green_demand(
    schedule,
    shares,
    start,
    end,
):

    matrices = [
        annual_green_demand(
            schedule,
            shares,
            year
        )
        for year in range(start, end + 1)
    ]

    return sum(matrices) / len(matrices)


# ============================================================
# 6. STRUCTURAL MEASURES
# ============================================================

def inverse_system(
    matrix,
    transpose=False,
):

    M = (
        matrix.T
        if transpose
        else matrix
    )

    rho = max(
        abs(np.linalg.eigvals(M))
    )

    if rho >= 1:
        raise ValueError(
            f"Non-productive network: rho={rho:.4f}"
        )

    return np.linalg.solve(
        np.eye(len(M)) - M,
        np.ones(len(M))
    )


def structural_measures(Z, K, X):

    nodes = list(Z.index)

    z = Z.to_numpy(dtype=float)

    k = K.loc[
        nodes, nodes
    ].to_numpy(dtype=float)

    x = X.reindex(
        nodes
    ).to_numpy(dtype=float)

    B_intermediate = (
        z / x[:, None]
    )

    B_augmented = (
        z + k
    ) / x[:, None]

    A_intermediate = (
        z / x[None, :]
    )

    U_standard = inverse_system(
        B_intermediate
    )

    U_augmented = inverse_system(
        B_augmented
    )

    D_standard = inverse_system(
        A_intermediate,
        transpose=True
    )

    return pd.DataFrame({
        "upstreamness_standard":
            U_standard,

        "upstreamness_augmented":
            U_augmented,

        "upstreamness_capital_difference":
            U_augmented - U_standard,

        "downstreamness_standard":
            D_standard,

        "gross_output": x,

        "intermediate_purchases":
            z.sum(axis=0),

        "capital_purchases":
            k.sum(axis=0),
    }, index=nodes)


def aggregate_structural_measures(
    measures,
    groups,
):

    mapping = sector_mapping(groups)

    frame = measures.copy()

    frame["node"] = [
        mapping.get(code, code)
        for code in frame.index
    ]

    records = []

    for node, group in frame.groupby(
        "node",
        sort=False
    ):

        weights = group["gross_output"]

        row = {
            "node": node,
            "gross_output": weights.sum()
        }

        for column in (
            "upstreamness_standard",
            "upstreamness_augmented",
            "upstreamness_capital_difference",
            "downstreamness_standard",
        ):

            row[column] = np.average(
                group[column],
                weights=weights
            )

        records.append(row)

    return pd.DataFrame(
        records
    ).set_index("node")


# ============================================================
# 7. SIMULATION RESULTS
# ============================================================

def experiment_id(path):

    match = re.fullmatch(
        r"exp(\d+)_combined_data\.csv",
        path.name
    )

    if match is None:
        raise ValueError(
            path.name
        )

    return match.group(1)


def read_simulation(path):

    with path.open(
        newline="",
        encoding="utf-8-sig"
    ) as handle:

        reader = csv.reader(handle)

        sectors = next(reader)
        variables = next(reader)

        requested = {
            PRODUCTION_VARIABLE
        }

        if PLOT_EMPLOYMENT:
            requested.add(
                EMPLOYMENT_VARIABLE
            )

        columns = {
            variable: [
                i for i, name in enumerate(variables)
                if (
                    name == variable
                    and i < len(sectors)
                    and sectors[i] != "Global"
                )
            ]
            for variable in requested
        }

        for variable, indices in columns.items():

            if not indices:
                raise ValueError(
                    f"Variable '{variable}' not found "
                    f"in {path.name}"
                )

        dates = []

        values = {
            variable: []
            for variable in requested
        }

        for row in reader:

            if not row or row[0] in {"", "Date"}:
                continue

            dates.append(
                row[0]
            )

            for variable, indices in columns.items():

                values[variable].append([
                    row[i] if i < len(row) else ""
                    for i in indices
                ])

    result = {}

    for variable, indices in columns.items():

        names = [
            sectors[i]
            for i in indices
        ]

        frame = pd.DataFrame(
            values[variable],
            index=pd.to_datetime(dates),
            columns=names
        ).apply(
            pd.to_numeric,
            errors="coerce"
        )

        frame = frame.sort_index()

        if frame.index.has_duplicates:
            raise ValueError(
                f"Duplicate dates in {path.name}"
            )

        if len(frame) and frame.iloc[-1].isna().any():
            frame = frame.iloc[:-1]

        result[variable] = frame

    return result


def load_simulations(folder):

    files = sorted(
        folder.glob("exp*_combined_data.csv")
    )

    if not files:
        raise FileNotFoundError(
            folder
        )

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        loaded = list(
            executor.map(
                read_simulation,
                files
            )
        )

    return {
        experiment_id(path): data
        for path, data in zip(
            files,
            loaded
        )
    }


def matched_changes(
    scenario,
    baseline,
    variable,
    start,
    end,
    groups,
):

    seeds = sorted(
        set(scenario)
        & set(baseline)
    )

    if not seeds:
        raise ValueError(
            "No matched seeds"
        )

    quarters = pd.date_range(
        f"{start}-01-01",
        f"{end}-10-01",
        freq="QS"
    )

    results = []

    for seed in seeds:

        shock = aggregate_frame(
            scenario[seed][variable],
            groups
        )

        base = aggregate_frame(
            baseline[seed][variable],
            groups
        )

        if set(shock.columns) != set(base.columns):
            raise ValueError(
                f"Sector mismatch for seed {seed}"
            )

        base = base.reindex(
            columns=shock.columns
        )

        if (
            not quarters.isin(shock.index).all()
            or not quarters.isin(base.index).all()
        ):
            raise ValueError(
                f"Incomplete window: {seed}"
            )

        s = shock.loc[
            quarters
        ]

        b = base.loc[
            quarters
        ]

        if (
            s.isna().any().any()
            or b.isna().any().any()
        ):
            raise ValueError(
                f"Missing {variable} for seed {seed}"
            )

        shock_mean = s.mean()
        base_mean = b.mean()

        change = (
            shock_mean
            / base_mean.replace(0, np.nan)
            - 1.0
        ) * 100

        change.name = seed

        results.append(
            change
        )

    return pd.DataFrame(
        results
    )


# ============================================================
# 8. INVESTMENT EXPOSURE
# ============================================================

def investment_exposure(
    Z,
    X,
    green_K,
):

    nodes = list(
        Z.index
    )

    f = green_K.reindex(
        index=nodes,
        columns=nodes,
        fill_value=0.0
    ).sum(axis=1)

    A = Z.div(
        X,
        axis=1
    ).to_numpy(dtype=float)

    dx = np.linalg.solve(
        np.eye(len(nodes)) - A,
        f.to_numpy(dtype=float)
    )

    direct = f.to_numpy(dtype=float)
    indirect = dx - direct

    output = X.reindex(
        nodes
    ).to_numpy(dtype=float)

    return pd.DataFrame({
        "direct_gbp_million":
            direct,

        "indirect_gbp_million":
            indirect,

        "total_gbp_million":
            dx,

        "direct_pct_output":
            100 * direct / output,

        "indirect_pct_output":
            100 * indirect / output,

        "total_pct_output":
            100 * dx / output,
    }, index=nodes)


def aggregate_exposure(
    exposure,
    X,
    groups,
):

    output = aggregate_series(
        X,
        groups
    )

    result = pd.DataFrame(
        index=output.index
    )

    for column in (
        "direct_gbp_million",
        "indirect_gbp_million",
        "total_gbp_million",
    ):

        result[column] = aggregate_series(
            exposure[column],
            groups
        ).reindex(output.index)

    for prefix in (
        "direct",
        "indirect",
        "total"
    ):

        result[f"{prefix}_pct_output"] = (
            100
            * result[f"{prefix}_gbp_million"]
            / output
        )

    return result


# ============================================================
# 9. FIXED STRUCTURAL EDGES
# ============================================================

def get_edges(
    matrix,
    kind,
    n_edges,
):

    totals = matrix.sum(
        axis=0
    )

    edges = []

    for purchaser in matrix.columns:

        for supplier in matrix.index:

            if purchaser == supplier:
                continue

            value = float(
                matrix.loc[
                    supplier,
                    purchaser
                ]
            )

            total = float(
                totals.loc[purchaser]
            )

            if value <= 0 or total <= 0:
                continue

            edges.append({
                "source": purchaser,
                "target": supplier,
                "kind": kind,
                "value": value,
                "share": value / total,
            })

    edges.sort(
        key=lambda e: -e["share"]
    )

    return edges[:n_edges]


def all_demand_edges(Z, K):

    return (
        get_edges(
            Z,
            "intermediate",
            N_INTERMEDIATE_EDGES
        )
        + get_edges(
            K,
            "capital",
            N_CAPITAL_EDGES
        )
    )


# ============================================================
# 10. ELECTRICITY-CENTRED INVESTMENT DISTANCE
# ============================================================

def investment_distance(
    nodes,
    focal_investor,
    capital_flows,
    intermediate,
):
    """
    Calculate shortest demand-transmission distance
    from one focal investing sector.

    Distance 0:
        Focal investor.

    Distance 1:
        Direct capital-goods suppliers.

    Distance 2+:
        Intermediate-input suppliers.

    Other CCC-targeted investors remain eligible
    to occupy any distance layer.

    Capital flows have already been qualified at
    103-sector resolution and aggregated.

    Rows = suppliers.
    Columns = purchasers.
    """

    if focal_investor not in nodes:
        raise ValueError(
            f"Focal investor '{focal_investor}' "
            "not found in plotted nodes."
        )

    distance = {
        node: np.inf
        for node in nodes
    }

    distance[focal_investor] = 0

    # --------------------------------------------------------
    # A. Direct capital-goods suppliers
    # --------------------------------------------------------

    capital_adj = {
        node: set()
        for node in nodes
    }

    for supplier in nodes:

        if supplier == focal_investor:
            continue

        if (
            capital_flows.loc[
                supplier,
                focal_investor
            ] > 0
        ):
            capital_adj[
                focal_investor
            ].add(supplier)

    # --------------------------------------------------------
    # B. Intermediate-input suppliers
    # --------------------------------------------------------

    intermediate_adj = {
        node: set()
        for node in nodes
    }

    totals = intermediate.sum(
        axis=0
    )

    for purchaser in nodes:

        total = float(
            totals.loc[purchaser]
        )

        if total <= 0:
            continue

        for supplier in nodes:

            if supplier == purchaser:
                continue

            share = (
                intermediate.loc[
                    supplier,
                    purchaser
                ] / total
            )

            if share >= MIN_PATH_SHARE:
                intermediate_adj[
                    purchaser
                ].add(supplier)

    # --------------------------------------------------------
    # C. Breadth-first search
    # --------------------------------------------------------

    queue = deque([
        focal_investor
    ])

    while queue:

        current = queue.popleft()

        current_distance = distance[
            current
        ]

        if current_distance >= MAX_DISTANCE:
            continue

        # First step: capital demand.
        # Subsequent steps: intermediate demand.

        if current_distance == 0:
            neighbours = capital_adj[current]
        else:
            neighbours = intermediate_adj[current]

        for neighbour in sorted(neighbours):

            new_distance = (
                current_distance + 1
            )

            if new_distance < distance[neighbour]:

                distance[neighbour] = (
                    new_distance
                )

                queue.append(
                    neighbour
                )

    return pd.Series(
        distance,
        name="demand_distance"
    )


def fixed_positions(
    nodes,
    distance,
    W,
):

    z = W.loc[
        nodes,
        nodes
    ].to_numpy(dtype=float).copy()

    np.fill_diagonal(
        z,
        0.0
    )

    col = z.sum(axis=0)
    row = z.sum(axis=1)

    inputs = np.divide(
        z,
        col[None, :],
        out=np.zeros_like(z),
        where=col[None, :] > 0
    ).T

    outputs = np.divide(
        z,
        row[:, None],
        out=np.zeros_like(z),
        where=row[:, None] > 0
    )

    profiles = np.hstack([
        inputs,
        outputs
    ])

    norm = np.linalg.norm(
        profiles,
        axis=1,
        keepdims=True
    )

    profiles = np.divide(
        profiles,
        norm,
        out=np.zeros_like(profiles),
        where=norm > 0
    )

    similarity = (
        profiles @ profiles.T
    )

    laplacian = (
        np.diag(
            similarity.sum(axis=1)
        )
        - similarity
    )

    if len(nodes) > 1:

        _, vectors = np.linalg.eigh(
            laplacian
        )

        x = vectors[:, 1].copy()

        if x[np.argmax(abs(x))] < 0:
            x = -x

    else:
        x = np.zeros(
            len(nodes)
        )

    layer = np.array([
        int(distance.loc[node])
        if np.isfinite(distance.loc[node])
        else MAX_DISTANCE + 1
        for node in nodes
    ])

    for level in np.unique(layer):

        members = np.where(
            layer == level
        )[0]

        members = members[
            np.argsort(
                x[members],
                kind="stable"
            )
        ]

        spacing = 0.7

        x[members] = (
            np.arange(len(members))
            - (len(members) - 1) / 2
        ) * spacing

    return {
        node: (
            float(x[i]),
            float(layer[i])
        )
        for i, node in enumerate(nodes)
    }


# ============================================================
# 11. DRAWING UTILITIES
# ============================================================

def response_area(
    value,
    maximum,
):

    if (
        not np.isfinite(value)
        or not np.isfinite(maximum)
        or maximum <= 0
    ):
        return CONTOUR_AREA

    signed = float(
        np.clip(
            value / maximum,
            -1.0,
            1.0
        )
    )

    if signed >= 0:

        return (
            CONTOUR_AREA
            + signed
            * (MAX_AREA - CONTOUR_AREA)
        )

    return (
        CONTOUR_AREA
        + signed
        * (CONTOUR_AREA - MIN_AREA)
    )


def node_padding(
    value,
    maximum,
):

    outer = max(
        response_area(value, maximum),
        CONTOUR_AREA
    )

    return float(
        np.sqrt(outer) / 2.0 + 3.0
    )


def draw_edges(
    ax,
    edges,
    positions,
    padding,
):

    for edge in sorted(
        edges,
        key=lambda e: e["share"]
    ):

        start = positions[
            edge["source"]
        ]

        end = positions[
            edge["target"]
        ]

        is_capital = (
            edge["kind"] == "capital"
        )

        colour = (
            BLUE if is_capital else GREY
        )

        linestyle = (
            "-" if is_capital else "--"
        )

        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=(
                    0.5
                    + 3.5 * edge["share"]
                ),
                linestyle=linestyle,
                color=colour,
                alpha=(
                    0.18
                    + 0.5 * edge["share"]
                ),
                connectionstyle="arc3,rad=0.10",
                shrinkA=padding[
                    edge["source"]
                ],
                shrinkB=padding[
                    edge["target"]
                ],
                zorder=1
            )
        )


def draw_nodes(
    ax,
    nodes,
    positions,
    targeted,
    focal_node,
    changes=None,
    maximum=1.0,
):

    for node in nodes:

        value = (
            float(changes.loc[node])
            if changes is not None
            else np.nan
        )

        colour = (
            BLUE
            if node in targeted
            else ORANGE
        )

        x, y = positions[node]

        # ----------------------------------------------------
        # Focal Vehicles sector: star marker
        # ----------------------------------------------------

        if node == focal_node:

            if FIXED_FOCAL_STAR_SIZE:
                area = FOCAL_STAR_AREA
            else:
                area = max(
                    response_area(value, maximum),
                    CONTOUR_AREA
                )

            ax.scatter(
                x,
                y,
                s=area,
                marker="*",
                facecolors=BLUE,
                edgecolors=FOCAL_STAR_EDGE,
                linewidths=FOCAL_STAR_LINEWIDTH,
                zorder=6
            )

            continue

        # ----------------------------------------------------
        # All other sectors: circular markers
        # ----------------------------------------------------

        ax.scatter(
            x,
            y,
            s=response_area(value, maximum),
            color=colour,
            linewidths=0,
            zorder=3
        )

        ax.scatter(
            x,
            y,
            s=CONTOUR_AREA,
            facecolors="none",
            edgecolors=CONTOUR_COLOUR,
            linewidths=1.15,
            zorder=4
        )


def draw_layer_lines(
    ax,
    positions,
    focal_name,
):

    del focal_name

    xs = [
        p[0]
        for p in positions.values()
    ]

    left = min(xs) - 1
    right = max(xs) + 1

    labels = {
        0: "Manufacture of Vehicles (C29)",
        1: "Direct capital-goods suppliers",
        2: "First upstream input tier",
        3: "Second upstream input tier",
        4: "Further upstream suppliers",
        MAX_DISTANCE + 1: "Other / unconnected sectors",
    }

    for level in range(
        MAX_PLOT_DISTANCE + 1
    ):

        ax.hlines(
            level,
            left,
            right,
            color="#CBD5E1",
            linestyle=":",
            linewidth=0.8,
            zorder=0
        )

        ax.text(
            left - 0.1,
            level,
            labels.get(
                level,
                f"Distance {level}"
            ),
            ha="right",
            va="center",
            fontsize=8,
            color="#475569"
        )


def configure_network_axes(
    ax,
    positions,
    title,
):

    xs = [
        p[0]
        for p in positions.values()
    ]

    ys = [
        p[1]
        for p in positions.values()
    ]

    ax.set_xlim(
        min(xs) - 3,
        max(xs) + 2
    )

    ax.set_ylim(
        min(ys) - 0.7,
        max(ys) + 0.7
    )

    ax.set_axis_off()

    ax.set_title(
        title,
        fontsize=12,
        pad=15
    )


def save_figure(
    fig,
    stem,
):

    stem.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    for extension in (
        "png",
        "pdf",
        "svg"
    ):

        fig.savefig(
            stem.with_suffix(
                f".{extension}"
            ),
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(
        fig
    )


# ============================================================
# 12. FIGURE 1: FIXED STRUCTURAL NETWORK
# ============================================================

def figure_1(
    nodes,
    edges,
    positions,
    distance,
    targeted,
    focal_node,
):

    fig, ax = plt.subplots(
        figsize=(18, 11)
    )

    padding = {
        node: (
            np.sqrt(FOCAL_STAR_AREA) / 2 + 5
            if node == focal_node
            else node_padding(np.nan, 1.0)
        )
        for node in nodes
    }

    draw_layer_lines(
        ax,
        positions,
        FOCAL_NAME
    )

    draw_edges(
        ax,
        edges,
        positions,
        padding
    )

    draw_nodes(
        ax,
        nodes,
        positions,
        targeted,
        focal_node
    )

    configure_network_axes(
        ax,
        positions,
        (
            "2019 UK intermediate and capital-demand "
            f"network centred on {FOCAL_NAME}"
        )
    )

    handles = [
        Line2D(
            [0], [0],
            marker="*",
            linestyle="None",
            markerfacecolor=BLUE,
            markeredgecolor=FOCAL_STAR_EDGE,
            markersize=15,
            label=f"{FOCAL_NAME} (focal investor)"
        ),
        Patch(
            facecolor=BLUE,
            label="Other CCC-targeted investor"
        ),
        Patch(
            facecolor=ORANGE,
            label="Untargeted sector"
        ),
        Line2D(
            [0], [0],
            color=BLUE,
            lw=2,
            label="Capital purchases"
        ),
        Line2D(
            [0], [0],
            color=GREY,
            lw=2,
            linestyle="--",
            label="Intermediate purchases"
        ),
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False
    )

    fig.subplots_adjust(
        bottom=0.12
    )

    save_figure(
        fig,
        OUT_DIR / (
            f"figure_1_structural_network_{FOCAL_INVESTOR}"
        )
    )


# ============================================================
# 13. FIGURE 2: PRODUCTION / EMPLOYMENT RESPONSES
# ============================================================

def figure_2(
    nodes,
    edges,
    positions,
    distance,
    targeted,
    focal_node,
    responses,
):

    sample = next(
        iter(responses.values())
    )

    variables = [
        name
        for name in ("production", "employment")
        if name in sample
    ]

    fig, axes = plt.subplots(
        len(variables),
        3,
        figsize=(
            22,
            6.5 * len(variables)
        ),
        squeeze=False
    )

    for row, variable in enumerate(
        variables
    ):

        maximum = max(
            responses[period][variable]
            .reindex(nodes)
            .abs()
            .max()
            for period in responses
        )

        for col, period in enumerate(
            responses
        ):

            ax = axes[row, col]

            padding = {
                node: (
                    np.sqrt(FOCAL_STAR_AREA) / 2 + 5
                    if node == focal_node
                    else node_padding(
                        float(
                            responses[period][variable].loc[node]
                        ),
                        maximum
                    )
                )
                for node in nodes
            }

            draw_layer_lines(
                ax,
                positions,
                FOCAL_NAME
            )

            draw_edges(
                ax,
                edges,
                positions,
                padding
            )

            draw_nodes(
                ax,
                nodes,
                positions,
                targeted,
                focal_node,
                changes=responses[period][variable],
                maximum=maximum
            )

            configure_network_axes(
                ax,
                positions,
                f"{variable.title()} | {period}"
            )

    title = (
        f"CB7 production responses relative to Baseline "
        f"({FOCAL_NAME}-centred network)"
    )

    if "employment" in variables:
        title = (
            "CB7 production and employment responses "
            f"relative to Baseline ({FOCAL_NAME}-centred)"
        )

    fig.suptitle(
        title,
        fontsize=17,
        y=0.99
    )

    fig.text(
        0.5,
        0.02,
        (
            f"Fixed 2019 network centred on {FOCAL_NAME}. "
            "The dark outline is the baseline reference size. "
            "The coloured area shrinks when production falls "
            "and grows when it rises. "
            "Blue indicates CCC-targeted investment."
        ),
        ha="center",
        fontsize=10
    )

    fig.tight_layout(
        rect=(0, 0.05, 1, 0.96)
    )

    stem = (
        f"figure_2_production_{FOCAL_INVESTOR}"
    )

    if "employment" in variables:
        stem = (
            f"figure_2_production_employment_"
            f"{FOCAL_INVESTOR}"
        )

    save_figure(
        fig,
        OUT_DIR / stem
    )


# ============================================================
# 14. FIGURE 3: INVESTMENT EXPOSURE
# ============================================================

def figure_3(
    responses,
    exposures,
    targeted,
):

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 16)
    )

    for row, period in enumerate(
        responses
    ):

        employment = (
            responses[period]["employment"]
        )

        exposure = exposures[period]

        for col, kind in enumerate(
            ("direct", "indirect")
        ):

            ax = axes[row, col]

            x = exposure[
                f"{kind}_pct_output"
            ]

            y = employment.reindex(
                x.index
            )

            valid = (
                np.isfinite(x)
                & np.isfinite(y)
            )

            colours = [
                BLUE
                if node in targeted
                else ORANGE
                for node in x.index[valid]
            ]

            ax.scatter(
                x[valid],
                y[valid],
                c=colours,
                s=45,
                alpha=0.8,
                edgecolors="white",
                linewidths=0.5
            )

            ax.axhline(
                0,
                color="grey",
                linestyle=":",
                linewidth=1
            )

            ax.set_xlabel(
                f"{kind.title()} investment exposure "
                "(% of 2019 gross output)"
            )

            ax.set_ylabel(
                "Employment change vs Baseline (%)"
            )

            ax.set_title(
                f"{period} | {kind.title()} exposure"
            )

            ax.grid(
                alpha=0.15
            )

            if valid.sum() >= 3:

                correlation = (
                    x[valid].corr(
                        y[valid]
                    )
                )

                ax.text(
                    0.04,
                    0.96,
                    f"Pearson r = {correlation:.2f}",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=9
                )

    fig.suptitle(
        "Investment-demand exposure and "
        "simulated employment responses",
        fontsize=16
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.97)
    )

    save_figure(
        fig,
        OUT_DIR / (
            f"figure_3_exposure_employment_"
            f"{FOCAL_INVESTOR}"
        )
    )


# ============================================================
# 15. MAIN
# ============================================================

def main():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading project configuration...")

    industries_module = load_module(
        INDUSTRIES_MODULE,
        "industries"
    )

    pipeline = load_module(
        CCC_PIPELINE,
        "ccc_pipeline"
    )

    industries = list(
        industries_module.ONS_INDUSTRIES
    )

    if FOCAL_INVESTOR not in industries:
        raise ValueError(
            f"Focal sector {FOCAL_INVESTOR} "
            "not found in model industries."
        )

    groups = aggregation_groups(
        pipeline,
        industries
    )

    mapping = sector_mapping(
        groups
    )

    nodes = list(dict.fromkeys(
        mapping.get(code, code)
        for code in industries
    ))

    focal_node = mapping.get(
        FOCAL_INVESTOR,
        FOCAL_INVESTOR
    )

    print(
        f"Focal investor: {FOCAL_INVESTOR} "
        f"-> plotted node '{focal_node}'"
    )

    # --------------------------------------------------------
    # A. ONS 2019 IO data
    # --------------------------------------------------------

    print(
        "Reading ONS 2019 IO table..."
    )

    Z, X = read_ons_2019(
        industries_module
    )

    Z = Z.loc[
        industries,
        industries
    ]

    X = X.loc[
        industries
    ]

    # --------------------------------------------------------
    # B. Capital matrices
    # --------------------------------------------------------

    print(
        "Reading capital matrices..."
    )

    P, D = load_capital_matrices(
        industries
    )

    K = baseline_capital_purchases(
        P,
        D,
        X
    )

    green_shares = green_capital_shares(
        P
    )

    schedule = read_capex_schedule(
        pipeline
    )

    unknown_targets = (
        set(schedule["industry_code"])
        - set(industries)
    )

    if unknown_targets:
        raise ValueError(
            f"Unknown CCC investing sectors: "
            f"{sorted(unknown_targets)}"
        )

    targeted_industries = set(
        schedule.loc[
            schedule["extra_capex_pounds"] > 0,
            "industry_code"
        ]
    )

    targeted = {
        mapping.get(code, code)
        for code in targeted_industries
    }

    if FOCAL_INVESTOR not in targeted_industries:
        print(
            "Warning: focal sector has no positive "
            "additional investment in the schedule."
        )

    # --------------------------------------------------------
    # C. Structural measures
    # --------------------------------------------------------

    measures = structural_measures(
        Z,
        K,
        X
    )

    measures.to_csv(
        OUT_DIR / "structural_measures_2019.csv"
    )

    node_measures = aggregate_structural_measures(
        measures,
        groups
    )

    # --------------------------------------------------------
    # D. Fixed structural network
    # --------------------------------------------------------

    node_Z = aggregate_matrix(
        Z,
        groups
    ).loc[nodes, nodes]

    node_K = aggregate_matrix(
        K,
        groups
    ).loc[nodes, nodes]

    W = node_Z + node_K

    edges = all_demand_edges(
        node_Z,
        node_K
    )

    # --------------------------------------------------------
    # E. Qualify capital flows at 103-sector resolution
    # --------------------------------------------------------

    investment = positive_additional_investment(
        schedule,
        industries
    )

    capital_flows = qualifying_capital_flows(
        green_shares,
        investment
    )

    # Keep ONLY the focal investor's extra investment
    # when calculating the distance layers.
    focal_capital_flows = capital_flows.copy()

    other_investors = [
        code
        for code in focal_capital_flows.columns
        if code != FOCAL_INVESTOR
    ]

    focal_capital_flows.loc[
        :,
        other_investors
    ] = 0.0

    node_capital_flows = aggregate_matrix(
        focal_capital_flows,
        groups
    ).loc[nodes, nodes]

    print(
        "Qualifying focal capital suppliers: "
        f"{int((focal_capital_flows[FOCAL_INVESTOR] > 0).sum())}"
    )

    # --------------------------------------------------------
    # F. Vehicles-centred distance and fixed positions
    # --------------------------------------------------------

    distance = investment_distance(
        nodes=nodes,
        focal_investor=focal_node,
        capital_flows=node_capital_flows,
        intermediate=node_Z
    )

    positions = fixed_positions(
        nodes,
        distance,
        W
    )

    print("\nInvestment-distance distribution:")

    for level in range(MAX_DISTANCE + 1):

        count = int(
            (distance == level).sum()
        )

        print(
            f"  Distance {level}: {count} nodes"
        )

    print(
        "  Other / unconnected: "
        f"{int(np.isinf(distance).sum())} nodes"
    )

    # --------------------------------------------------------
    # G. Export network data
    # --------------------------------------------------------

    pd.DataFrame(
        edges
    ).to_csv(
        OUT_DIR / (
            f"network_edges_2019_{FOCAL_INVESTOR}.csv"
        ),
        index=False
    )

    pd.DataFrame([
        {
            "node": node,
            "x": positions[node][0],
            "y": positions[node][1],
            "investment_distance": distance.loc[node],
            "is_focal_investor": node == focal_node,
            "ccc_targeted": node in targeted,
            "upstreamness_standard":
                node_measures.loc[
                    node,
                    "upstreamness_standard"
                ],
            "upstreamness_augmented":
                node_measures.loc[
                    node,
                    "upstreamness_augmented"
                ],
        }
        for node in nodes
    ]).to_csv(
        OUT_DIR / (
            f"network_positions_2019_{FOCAL_INVESTOR}.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # H. Read simulations
    # --------------------------------------------------------

    print(
        "Reading scenario simulations..."
    )

    scenario = load_simulations(
        SCENARIO_DIR
    )

    print(
        "Reading baseline simulations..."
    )

    baseline = load_simulations(
        BASELINE_DIR
    )

    responses = {}
    exposures = {}

    # --------------------------------------------------------
    # I. Calculate period-specific responses
    # --------------------------------------------------------

    for start, end in WINDOWS:

        period = f"{start}-{end}"

        print(
            f"Calculating {period}..."
        )

        production = matched_changes(
            scenario,
            baseline,
            PRODUCTION_VARIABLE,
            start,
            end,
            groups
        ).median(axis=0).reindex(nodes)

        responses[period] = {
            "production": production
        }

        if PLOT_EMPLOYMENT:

            responses[period]["employment"] = (
                matched_changes(
                    scenario,
                    baseline,
                    EMPLOYMENT_VARIABLE,
                    start,
                    end,
                    groups
                ).median(axis=0).reindex(nodes)
            )

        green_K = window_green_demand(
            schedule,
            green_shares,
            start,
            end
        )

        exposure = investment_exposure(
            Z,
            X,
            green_K
        )

        exposures[period] = aggregate_exposure(
            exposure,
            X,
            groups
        ).reindex(nodes)

        table = exposures[period].copy()

        table["production_change_pct"] = (
            production
        )

        if PLOT_EMPLOYMENT:

            table["employment_change_pct"] = (
                responses[period]["employment"]
            )

        table["investment_distance"] = (
            distance.reindex(nodes)
        )

        table["is_focal_investor"] = [
            node == focal_node
            for node in nodes
        ]

        table["targeted_investor"] = [
            node in targeted
            for node in nodes
        ]

        table.to_csv(
            OUT_DIR / (
                f"sector_results_{period}_"
                f"{FOCAL_INVESTOR}.csv"
            )
        )

    # --------------------------------------------------------
    # J. Generate figures
    # --------------------------------------------------------

    print(
        "Generating Figure 1..."
    )

    visible = [
        node for node in nodes
        if np.isfinite(distance.loc[node])
        and distance.loc[node] <= MAX_PLOT_DISTANCE
    ]

    visible_set = set(visible)

    visible_edges = [
        edge for edge in edges
        if edge["source"] in visible_set
        and edge["target"] in visible_set
    ]

    visible_positions = {
        node: positions[node]
        for node in visible
    }

    print(
        "Plotted nodes through the second "
        f"upstream tier: {len(visible)}"
    )

    figure_1(
        visible,
        visible_edges,
        visible_positions,
        distance,
        targeted,
        focal_node
    )

    print(
        "Generating Figure 2..."
    )

    figure_2(
        visible,
        visible_edges,
        visible_positions,
        distance,
        targeted,
        focal_node,
        responses
    )

    if PLOT_EMPLOYMENT:

        print(
            "Generating Figure 3..."
        )

        figure_3(
            responses,
            exposures,
            targeted
        )

    print(
        "\nAll figures generated."
    )

    print(
        f"Output directory: {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
