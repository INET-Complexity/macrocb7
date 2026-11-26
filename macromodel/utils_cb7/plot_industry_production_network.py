
"""
C29-ONLY DECARBONISATION INVESTMENT NETWORK
==========================================

Figure 1:
    C29 investment-demand supply chain, fixed using
    2019 ONS intermediate-input relationships and
    the model's green capital-goods allocation.

Figure 2:
    Production responses relative to matched Baseline.
    One figure per carbon-budget period.

Figure 3:
    Direct and indirect C29 investment exposure versus
    employment response (optional). One figure per
    carbon-budget period.

LAYERS
------
0: C29, focal investing industry
1: Direct suppliers of C29's green capital goods
2: Intermediate suppliers to layer 1
3: Intermediate suppliers to layer 2

The figure contains only reachable nodes through layer 3.
Service groups in PLOT_EXCLUDED_NODES are omitted from
the figures. They remain in the network, exposure,
and response calculations.

ARROWS
------
Solid blue: C29 -> capital-goods suppliers
Dashed grey: purchaser -> intermediate-input supplier

NODE COLOURS
------------
Blue star: C29
Orange circles: other sectors

NODE SIZES
----------
Fixed dark contour: zero-deviation reference
Coloured marker: signed production deviation
Expansion -> larger
Contraction -> smaller

IMPORTANT
---------
Set SCENARIO_NAME to the actual C29-only simulation
directory before running.

Only the additional CAPEX schedule for C29 is used
to construct investment exposure.

Install:
    pip install numpy pandas matplotlib openpyxl
"""

from __future__ import annotations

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
from matplotlib.patches import FancyArrowPatch


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

SCENARIO_NAME = "firms_CAPEX_sub_C29"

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

CCC_SECTOR = (
    ROOT / "dev/data/raw_data/CCC/CCC_sector.csv"
)

CCC_SUBSECTOR = (
    ROOT / "dev/data/raw_data/CCC/CCC_subsector.csv"
)

OUT_DIR = (
    ROOT
    / "dev/results/scenario/"
    "investment_network_figures/C29_only"
)

WINDOWS = [
    (2028, 2032),
    (2033, 2037),
    (2038, 2042),
]

FOCAL_INVESTOR = "C29"
FOCAL_NAME = "Manufacture of Motor Vehicles"

EXCLUDED_SECTOR = "L68A"

FOSSIL_CAPITAL = {
    "B05",
    "C19",
    "B06 & B07",
    "D352_3",
}

PRODUCTION_VARIABLE = "production"

PLOT_EMPLOYMENT = False

# Must be sectoral employment, not aggregate unemployment.
EMPLOYMENT_VARIABLE = "employment"

# Keep existing aggregation convention.
USE_AGGREGATION = True

# Network selection.
MIN_CAPITAL_SHARE = 0.01
MIN_INTERMEDIATE_SHARE = 0.01

# Direct capital suppliers plus two upstream tiers.
MAX_PLOT_DISTANCE = 3

# Plot all qualifying links between consecutive layers.
# Optionally limit clutter by reducing this value.
MAX_EDGES_PER_LAYER = None

# Aggregated nodes left out of the figures only.
# Reachability, exposure, and production responses
# are still calculated with these nodes included.
PLOT_EXCLUDED_NODES = {
    "Real estate",
    "Information",
    "Professional",
    "Public admin",
    "Admin",
    "Finance",
    "Hospitality",
}

# Optional label control.
LABEL_ALL_NODES = True
LABEL_FONT_SIZE = 8

MAX_WORKERS = 8

BLUE = "#2F6FED"
ORANGE = "#F08A24"
GREY = "#64748B"
DARK = "#1E293B"

MIN_AREA = 40.0
CONTOUR_AREA = 220.0
MAX_AREA = 700.0

FOCAL_STAR_AREA = 850.0

# True keeps C29's star constant across panels.
FIXED_FOCAL_STAR_SIZE = True

# Same node-size scale across all periods.
# None uses the largest absolute observed response.
RESPONSE_SCALE = None

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "white",
})


# ============================================================
# 2. PROJECT MODULES
# ============================================================

def load_module(path, name):

    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    if spec is None or spec.loader is None:
        raise ImportError(path)

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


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
        "Food and drink": list(pipeline.FOOD_AND_DRINK),
        "Chemicals": list(pipeline.CHEMICALS),
        "Other industry": list(pipeline.OTHER_INDUSTRY),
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
                    f"Duplicate aggregation sector: {code}"
                )

            seen[code] = label

    if set(seen) - set(industries):
        raise ValueError("Unknown aggregation sectors")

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
        level=0, sort=False
    ).sum()

    return result.T.groupby(
        level=0, sort=False
    ).sum().T


def aggregate_series(series, groups):

    return series.rename(
        index=sector_mapping(groups)
    ).groupby(level=0, sort=False).sum()


def aggregate_frame(frame, groups):

    result = frame.rename(
        columns=sector_mapping(groups)
    )

    return result.T.groupby(
        level=0, sort=False
    ).sum(min_count=1).T


# ============================================================
# 3. ONS 2019 IO TABLE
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

    if (
        len(codes) != 105
        or len(set(codes)) != 105
        or set(codes) != set(rows)
    ):
        raise ValueError(
            "Unexpected ONS 2019 IO structure"
        )

    Z = iot.iloc[6:111, 2:107].apply(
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

    A_ons = official.iloc[7:112, 2:107].apply(
        pd.to_numeric,
        errors="coerce"
    )

    A_ons.index = [
        canonical(v, aliases)
        for v in official.iloc[7:112, 0]
    ]

    A_ons.columns = [
        canonical(v, aliases)
        for v in official.iloc[4, 2:107]
    ]

    A_ons = A_ons.loc[codes, codes]

    if (
        Z.isna().any().any()
        or X.isna().any()
        or A_ons.isna().any().any()
    ):
        raise ValueError("Missing ONS data")

    difference = np.max(np.abs(
        Z.div(X, axis=1).to_numpy()
        - A_ons.to_numpy()
    ))

    print(
        f"ONS coefficient difference: {difference:.3e}"
    )

    if not np.isfinite(difference) or difference > 1e-7:
        raise ValueError(
            "ONS coefficient validation failed"
        )

    def merge_code(code):
        if code in {"C254", "C25OTHER"}:
            return "C25"
        return code

    Z.index = [merge_code(c) for c in Z.index]
    Z.columns = [merge_code(c) for c in Z.columns]

    Z = Z.groupby(level=0, sort=False).sum()
    Z = Z.T.groupby(level=0, sort=False).sum().T

    X.index = [merge_code(c) for c in X.index]
    X = X.groupby(level=0, sort=False).sum()

    keep = [
        code for code in expected
        if code != EXCLUDED_SECTOR
    ]

    if len(keep) != 103:
        raise ValueError("Expected 103 sectors")

    Z = Z.loc[keep, keep]
    X = X.loc[keep]

    if (Z.to_numpy() < -1e-10).any():
        raise ValueError("Negative IO transactions")

    if (X <= 0).any():
        raise ValueError("Non-positive gross output")

    return Z, X


# ============================================================
# 4. CAPITAL MATRICES
# ============================================================

def load_capital_matrices(industries):

    package = str(ROOT / "macrocb7")

    if package not in sys.path:
        sys.path.insert(0, package)

    # Only load trusted, locally generated pickle data.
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

    values = P.to_numpy(dtype=float)

    if np.isnan(values).any() or (values <= 0).any():
        raise ValueError(
            "Invalid capital productivity values"
        )

    with np.errstate(divide="ignore"):
        stock = 1.0 / values

    stock[~np.isfinite(stock)] = 0.0

    return pd.DataFrame(
        stock,
        index=P.index,
        columns=P.columns
    )


def baseline_capital_purchases(P, D, X):

    stock = capital_stock_weights(P)

    d = D.to_numpy(dtype=float)

    if not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Invalid depreciation matrix")

    stock_total = stock.sum(axis=0).to_numpy()
    depreciation_total = d.sum(axis=0)

    rate = np.divide(
        depreciation_total,
        stock_total,
        out=np.zeros_like(stock_total),
        where=stock_total > 0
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


def green_capital_shares(P):

    stock = capital_stock_weights(P)

    missing = FOSSIL_CAPITAL - set(stock.index)

    if missing:
        raise ValueError(
            f"Missing fossil capital sectors: {missing}"
        )

    stock.loc[list(FOSSIL_CAPITAL), :] = 0.0

    totals = stock.sum(axis=0)

    shares = stock.div(
        totals.replace(0, np.nan),
        axis=1
    ).fillna(0.0)

    return shares


# ============================================================
# 5. C29-ONLY ADDITIONAL CAPEX
# ============================================================

def read_c29_capex_schedule(pipeline):
    """
    Read the existing CCC firm CAPEX schedule,
    then retain C29 only.

    This schedule is used to reconstruct the C29
    investment demand, not to identify all targets.
    """

    data = pipeline.process_ccc(
        firms_CAPEX=True,
        firms_energy=False,
        hh_CAPEX=False,
        hh_energy=False,
        sector_path=str(CCC_SECTOR),
        subsector_path=str(CCC_SUBSECTOR),
    )

    frame = data["firms_CAPEX"].copy()

    required = {
        "year",
        "industry_code",
        "extra_capex_pounds",
    }

    if not required.issubset(frame.columns):
        raise ValueError(
            f"Missing CAPEX fields: {required - set(frame.columns)}"
        )

    frame["industry_code"] = (
        frame["industry_code"].astype(str).str.strip()
    )

    frame["year"] = pd.to_numeric(
        frame["year"],
        errors="raise"
    ).astype(int)

    frame["extra_capex_pounds"] = pd.to_numeric(
        frame["extra_capex_pounds"],
        errors="raise"
    )

    if not np.isfinite(
        frame["extra_capex_pounds"]
    ).all():
        raise ValueError("Non-finite CAPEX")

    frame = frame.loc[
        frame["industry_code"] == FOCAL_INVESTOR
    ].copy()

    if frame.empty:
        raise ValueError(
            "C29 is absent from the CCC CAPEX schedule"
        )

    if (frame["extra_capex_pounds"] < 0).any():
        raise ValueError(
            "Negative C29 CAPEX; check schedule conventions"
        )

    return frame


def annual_c29_green_demand(schedule, shares, year):
    """
    Annual additional capital-goods demand from C29.

    Values in GBP million.
    """

    investment = (
        schedule.loc[
            schedule["year"] == year,
            "extra_capex_pounds"
        ].sum() / 1e6
    )

    result = pd.DataFrame(
        0.0,
        index=shares.index,
        columns=shares.columns
    )

    if investment > 0:

        weights = shares[FOCAL_INVESTOR]

        if not np.isclose(weights.sum(), 1.0):
            raise ValueError(
                "C29 eligible capital shares do not sum to one"
            )

        result[FOCAL_INVESTOR] = (
            weights * investment
        )

    return result


def window_c29_green_demand(
    schedule,
    shares,
    start,
    end
):
    """
    Average annual C29 green capital demand
    within the carbon-budget window.
    """

    matrices = [
        annual_c29_green_demand(
            schedule, shares, year
        )
        for year in range(start, end + 1)
    ]

    return sum(matrices) / len(matrices)


def full_c29_green_demand(schedule, shares):
    """
    Total additional C29 investment over the
    years in the schedule.

    Used to establish fixed direct-capital links.
    """

    years = sorted(schedule["year"].unique())

    return sum(
        annual_c29_green_demand(
            schedule, shares, year
        )
        for year in years
    )


# ============================================================
# 6. C29 DEMAND-DISTANCE NETWORK
# ============================================================

def build_c29_network(
    node_Z,
    node_green_K,
    focal_node,
):
    """
    Build a shortest-path demand network.

    Capital step:
        C29 -> eligible capital suppliers

    Subsequent steps:
        purchaser -> intermediate suppliers

    Returns:
        distance Series
        selected edge list

    Edges are selected from the focal supply chain,
    not from the strongest economy-wide links.
    """

    nodes = list(node_Z.index)

    if focal_node not in nodes:
        raise ValueError(
            "Focal node missing from plotted network"
        )

    distance = {
        node: np.inf
        for node in nodes
    }

    distance[focal_node] = 0

    capital_adj = {
        node: []
        for node in nodes
    }

    intermediate_adj = {
        node: []
        for node in nodes
    }

    # --------------------------------------------------------
    # Direct C29 capital-goods suppliers
    # --------------------------------------------------------

    capital_total = float(
        node_green_K[focal_node].sum()
    )

    if capital_total <= 0:
        raise ValueError(
            "No positive C29 capital demand"
        )

    for supplier in nodes:

        if supplier == focal_node:
            continue

        value = float(
            node_green_K.loc[supplier, focal_node]
        )

        share = value / capital_total

        if share >= MIN_CAPITAL_SHARE:

            capital_adj[focal_node].append({
                "source": focal_node,
                "target": supplier,
                "kind": "capital",
                "value": value,
                "share": share,
            })

    # --------------------------------------------------------
    # Intermediate-input relationships
    # --------------------------------------------------------

    totals = node_Z.sum(axis=0)

    for purchaser in nodes:

        total = float(totals.loc[purchaser])

        if total <= 0:
            continue

        for supplier in nodes:

            if supplier == purchaser:
                continue

            value = float(
                node_Z.loc[supplier, purchaser]
            )

            share = value / total

            if share >= MIN_INTERMEDIATE_SHARE:

                intermediate_adj[purchaser].append({
                    "source": purchaser,
                    "target": supplier,
                    "kind": "intermediate",
                    "value": value,
                    "share": share,
                })

    # --------------------------------------------------------
    # Breadth-first search
    # --------------------------------------------------------

    queue = deque([focal_node])

    while queue:

        current = queue.popleft()

        level = distance[current]

        if level >= MAX_PLOT_DISTANCE:
            continue

        links = (
            capital_adj[current]
            if level == 0
            else intermediate_adj[current]
        )

        for edge in links:

            supplier = edge["target"]

            new_distance = level + 1

            if new_distance < distance[supplier]:

                distance[supplier] = new_distance

                queue.append(supplier)

    distance = pd.Series(
        distance,
        name="investment_distance"
    )

    # --------------------------------------------------------
    # Retain links that advance between adjacent tiers.
    #
    # This removes lateral, backward and cross-layer
    # relationships that would obscure the cascade.
    # --------------------------------------------------------

    edges = []

    for purchaser in nodes:

        level = distance.loc[purchaser]

        if not np.isfinite(level):
            continue

        if level >= MAX_PLOT_DISTANCE:
            continue

        candidates = (
            capital_adj[purchaser]
            if level == 0
            else intermediate_adj[purchaser]
        )

        candidates = sorted(
            candidates,
            key=lambda edge: -edge["share"]
        )

        if MAX_EDGES_PER_LAYER is not None:
            candidates = candidates[
                :MAX_EDGES_PER_LAYER
            ]

        for edge in candidates:

            supplier = edge["target"]

            if distance.loc[supplier] == level + 1:
                edges.append(edge)

    return distance, edges


# ============================================================
# 7. FIXED NETWORK POSITIONS
# ============================================================

def fixed_positions(nodes, distance, W):
    """
    Vertical:
        C29 demand distance.

    Horizontal:
        Similarity in 2019 combined purchasing profiles.

    The layout is independent of simulation responses.
    """

    matrix = W.loc[
        nodes, nodes
    ].to_numpy(dtype=float).copy()

    np.fill_diagonal(matrix, 0.0)

    row = matrix.sum(axis=1)
    col = matrix.sum(axis=0)

    inputs = np.divide(
        matrix,
        col[None, :],
        out=np.zeros_like(matrix),
        where=col[None, :] > 0
    ).T

    outputs = np.divide(
        matrix,
        row[:, None],
        out=np.zeros_like(matrix),
        where=row[:, None] > 0
    )

    profiles = np.hstack([
        inputs, outputs
    ])

    norms = np.linalg.norm(
        profiles,
        axis=1,
        keepdims=True
    )

    profiles = np.divide(
        profiles,
        norms,
        out=np.zeros_like(profiles),
        where=norms > 0
    )

    similarity = profiles @ profiles.T

    laplacian = (
        np.diag(similarity.sum(axis=1))
        - similarity
    )

    if len(nodes) > 1:

        _, vectors = np.linalg.eigh(laplacian)

        horizontal = vectors[:, 1].copy()

        if horizontal[
            np.argmax(abs(horizontal))
        ] < 0:
            horizontal *= -1

    else:
        horizontal = np.zeros(len(nodes))

    vertical = np.array([
        int(distance.loc[node])
        for node in nodes
    ])

    for level in np.unique(vertical):

        members = np.where(
            vertical == level
        )[0]

        members = members[
            np.argsort(
                horizontal[members],
                kind="stable"
            )
        ]

        horizontal[members] = (
            np.arange(len(members))
            - (len(members) - 1) / 2
        ) * 0.85

    return {
        node: (
            float(horizontal[i]),
            float(vertical[i])
        )
        for i, node in enumerate(nodes)
    }


# ============================================================
# 8. SIMULATION RESULTS
# ============================================================

def experiment_id(path):

    match = re.fullmatch(
        r"exp(\d+)_combined_data\.csv",
        path.name
    )

    if match is None:
        raise ValueError(path.name)

    return match.group(1)


def read_simulation(path):

    requested = [PRODUCTION_VARIABLE]

    if PLOT_EMPLOYMENT:
        requested.append(EMPLOYMENT_VARIABLE)

    with path.open(
        newline="",
        encoding="utf-8-sig"
    ) as handle:

        reader = csv.reader(handle)

        sectors = next(reader)
        variables = next(reader)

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
                    f"{variable} not found in {path.name}"
                )

        dates = []

        values = {
            variable: []
            for variable in requested
        }

        for row in reader:

            if not row or row[0] in {"", "Date"}:
                continue

            dates.append(row[0])

            for variable, indices in columns.items():

                values[variable].append([
                    row[i] if i < len(row) else ""
                    for i in indices
                ])

    result = {}

    for variable, indices in columns.items():

        names = [
            sectors[i] for i in indices
        ]

        if len(set(names)) != len(names):
            raise ValueError(
                f"Duplicate {variable} sector columns"
            )

        frame = pd.DataFrame(
            values[variable],
            index=pd.to_datetime(dates),
            columns=names
        ).apply(
            pd.to_numeric,
            errors="coerce"
        ).sort_index()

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
        raise FileNotFoundError(folder)

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        loaded = list(
            executor.map(read_simulation, files)
        )

    seeds = [
        experiment_id(path)
        for path in files
    ]

    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate experiment IDs")

    return dict(zip(seeds, loaded))


def matched_changes(
    scenario,
    baseline,
    variable,
    start,
    end,
    groups,
):

    seeds = sorted(
        set(scenario) & set(baseline)
    )

    if not seeds:
        raise ValueError("No matched seeds")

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
                f"Incomplete window for seed {seed}"
            )

        s = shock.loc[quarters]
        b = base.loc[quarters]

        if (
            s.isna().any().any()
            or b.isna().any().any()
        ):
            raise ValueError(
                f"Missing {variable} for seed {seed}"
            )

        change = (
            s.mean()
            / b.mean().replace(0, np.nan)
            - 1
        ) * 100

        change.name = seed

        results.append(change)

    return pd.DataFrame(results)


# ============================================================
# 9. C29 INVESTMENT EXPOSURE
# ============================================================

def investment_exposure(Z, X, green_K):
    """
    Direct demand:
        f = additional C29 capital-goods demand

    Indirect demand:
        (I-A)^(-1)f - f

    This is a fixed-coefficient accounting benchmark.
    """

    nodes = list(Z.index)

    f = green_K.reindex(
        index=nodes,
        columns=nodes,
        fill_value=0.0
    ).sum(axis=1)

    A = Z.div(
        X,
        axis=1
    ).to_numpy(dtype=float)

    if max(abs(np.linalg.eigvals(A))) >= 1:
        raise ValueError(
            "Intermediate IO system not productive"
        )

    total = np.linalg.solve(
        np.eye(len(nodes)) - A,
        f.to_numpy(dtype=float)
    )

    direct = f.to_numpy(dtype=float)
    indirect = total - direct

    output = X.reindex(
        nodes
    ).to_numpy(dtype=float)

    return pd.DataFrame({
        "direct_gbp_million": direct,
        "indirect_gbp_million": indirect,
        "total_gbp_million": total,
        "direct_pct_output": 100 * direct / output,
        "indirect_pct_output": 100 * indirect / output,
        "total_pct_output": 100 * total / output,
    }, index=nodes)


def aggregate_exposure(exposure, X, groups):

    output = aggregate_series(X, groups)

    result = pd.DataFrame(
        index=output.index
    )

    for kind in ("direct", "indirect", "total"):

        column = f"{kind}_gbp_million"

        result[column] = aggregate_series(
            exposure[column],
            groups
        ).reindex(output.index)

        result[f"{kind}_pct_output"] = (
            100 * result[column] / output
        )

    return result


# ============================================================
# 10. PLOTTING
# ============================================================

def response_area(value, maximum):

    if (
        not np.isfinite(value)
        or not np.isfinite(maximum)
        or maximum <= 0
    ):
        return CONTOUR_AREA

    signed = float(np.clip(
        value / maximum,
        -1,
        1
    ))

    if signed >= 0:
        return (
            CONTOUR_AREA
            + signed * (MAX_AREA - CONTOUR_AREA)
        )

    return (
        CONTOUR_AREA
        + signed * (CONTOUR_AREA - MIN_AREA)
    )


def draw_layers(ax, positions):

    xs = [p[0] for p in positions.values()]

    left = min(xs) - 0.7
    right = max(xs) + 0.7

    labels = {
        0: "C29: Investing industry",
        1: "Direct capital-goods suppliers",
        2: "First upstream input tier",
        3: "Second upstream input tier",
    }

    for level in range(MAX_PLOT_DISTANCE + 1):

        ax.hlines(
            level,
            left,
            right,
            colors="#CBD5E1",
            linestyles="dashed",
            linewidth=0.8,
            zorder=0
        )

        ax.text(
            left - 0.15,
            level,
            labels[level],
            ha="right",
            va="center",
            fontsize=9,
            color="#475569"
        )


def point_padding(ax, points):

    offset = points * ax.figure.dpi / 72.0

    origin = ax.transData.transform((0.0, 0.0))

    shifted = ax.transData.inverted().transform((
        origin[0] + offset,
        origin[1] + offset,
    ))

    return (
        abs(shifted[0]),
        abs(shifted[1]),
    )


def label_clearance_boxes(ax, artists, positions):
    """
    Data-coordinate box around each node's labels.

    The box runs from the sector name through the
    percent change and includes the node centre, so
    an arrow can start and stop on its boundary.
    """

    if not artists:
        return {}

    figure = ax.figure

    figure.canvas.draw()

    renderer = figure.canvas.get_renderer()

    inverse = ax.transData.inverted()

    pad_x, pad_y = point_padding(ax, 6.0)

    boxes = {}

    for node, texts in artists.items():

        bounds = [
            text.get_window_extent(
                renderer
            ).transformed(inverse)
            for text in texts
        ]

        x, y = positions[node]

        xmin = min(box.x0 for box in bounds)
        xmax = max(box.x1 for box in bounds)
        ymin = min(box.y0 for box in bounds)
        ymax = max(box.y1 for box in bounds)

        boxes[node] = (
            min(xmin, x) - pad_x,
            min(ymin, y) - pad_y,
            max(xmax, x) + pad_x,
            max(ymax, y) + pad_y,
        )

    return boxes


def first_boundary_hit(start, end, box):

    x0, y0 = start
    x1, y1 = end

    xmin, ymin, xmax, ymax = box

    dx = x1 - x0
    dy = y1 - y0

    hits = []

    def consider(t):

        if t <= 1e-8 or t >= 1.0:
            return

        x = x0 + t * dx
        y = y0 + t * dy

        inside_x = (
            xmin - 1e-6 <= x <= xmax + 1e-6
        )

        inside_y = (
            ymin - 1e-6 <= y <= ymax + 1e-6
        )

        if inside_x and inside_y:
            hits.append(t)

    if abs(dx) > 1e-12:
        consider((xmin - x0) / dx)
        consider((xmax - x0) / dx)

    if abs(dy) > 1e-12:
        consider((ymin - y0) / dy)
        consider((ymax - y0) / dy)

    if not hits:
        return start, 0.0

    t = min(hits)

    return (
        (x0 + t * dx, y0 + t * dy),
        t,
    )


def clipped_endpoints(
    source,
    target,
    source_box,
    target_box,
):

    if source_box is None or target_box is None:
        return None

    start, t0 = first_boundary_hit(
        source,
        target,
        source_box,
    )

    end, t1 = first_boundary_hit(
        source,
        target,
        target_box,
    )

    if t0 <= 0 or t1 <= 0 or t0 >= t1:
        return None

    return start, end


def draw_edges(ax, edges, positions, boxes=None):

    for edge in sorted(
        edges,
        key=lambda e: e["share"]
    ):

        start = positions[edge["source"]]
        end = positions[edge["target"]]

        shrink = 12

        if boxes:

            clipped = clipped_endpoints(
                start,
                end,
                boxes.get(edge["source"]),
                boxes.get(edge["target"]),
            )

            if clipped is not None:
                start, end = clipped
                shrink = 0

        capital = edge["kind"] == "capital"

        colour = BLUE if capital else GREY

        linestyle = "-" if capital else "--"

        share = edge["share"]

        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=0.8 + 4 * share,
                linestyle=linestyle,
                color=colour,
                alpha=0.30 + 0.55 * share,
                connectionstyle="arc3,rad=0.08",
                shrinkA=shrink,
                shrinkB=shrink,
                zorder=1
            )
        )


def draw_nodes(
    ax,
    nodes,
    positions,
    focal_node,
    changes=None,
    maximum=1.0
):

    for node in nodes:

        x, y = positions[node]

        value = (
            float(changes.loc[node])
            if changes is not None
            else np.nan
        )

        if node == focal_node:

            area = (
                FOCAL_STAR_AREA
                if FIXED_FOCAL_STAR_SIZE
                else response_area(value, maximum)
            )

            ax.scatter(
                x,
                y,
                s=area,
                marker="*",
                facecolors=BLUE,
                edgecolors=DARK,
                linewidths=2,
                zorder=5
            )

            continue

        ax.scatter(
            x,
            y,
            s=response_area(value, maximum),
            facecolors=ORANGE,
            edgecolors="none",
            zorder=3
        )

        ax.scatter(
            x,
            y,
            s=CONTOUR_AREA,
            facecolors="none",
            edgecolors=DARK,
            linewidths=1.2,
            zorder=4
        )


def draw_labels(ax, nodes, positions, changes=None):

    artists = {}

    if not LABEL_ALL_NODES:
        return artists

    for node in nodes:

        x, y = positions[node]

        texts = []

        texts.append(ax.annotate(
            node,
            xy=(x, y),
            xytext=(0, 13),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=LABEL_FONT_SIZE,
            color="black",
            zorder=6
        ))

        if changes is not None:

            value = changes.loc[node]

            if pd.notna(value):

                texts.append(ax.annotate(
                    f"{value:+.1f}%",
                    xy=(x, y),
                    xytext=(0, -13),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=LABEL_FONT_SIZE,
                    color="black",
                    zorder=6
                ))

        artists[node] = texts

    return artists


def configure_axes(ax, positions, title):

    xs = [p[0] for p in positions.values()]

    ax.set_xlim(
        min(xs) - 3.5,
        max(xs) + 1.2
    )

    ax.set_ylim(
        -0.6,
        MAX_PLOT_DISTANCE + 0.7
    )

    ax.set_axis_off()
    ax.set_title(title, fontsize=12)


def save_figure(fig, stem):

    stem.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    for extension in ("png", "pdf", "svg"):

        fig.savefig(
            stem.with_suffix(f".{extension}"),
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)


# ============================================================
# 11. FIGURE 1
# ============================================================

def figure_1(nodes, edges, positions, focal_node):

    fig, ax = plt.subplots(figsize=(18, 10))

    draw_layers(ax, positions)

    draw_nodes(
        ax, nodes, positions, focal_node
    )

    artists = draw_labels(ax, nodes, positions)

    configure_axes(
        ax,
        positions,
        "C29 additional investment: direct capital "
        "and upstream supply-chain relationships"
    )

    handles = [
        Line2D(
            [0], [0],
            marker="*",
            linestyle="None",
            markerfacecolor=BLUE,
            markeredgecolor=DARK,
            markersize=15,
            label="C29: investing industry"
        ),
        Line2D(
            [0], [0],
            marker="o",
            linestyle="None",
            markerfacecolor=ORANGE,
            markeredgecolor=DARK,
            markersize=9,
            label="Supplier"
        ),
        Line2D(
            [0], [0],
            color=BLUE,
            lw=2.5,
            label="Direct capital demand"
        ),
        Line2D(
            [0], [0],
            color=GREY,
            lw=2,
            linestyle="--",
            label="Intermediate-input demand"
        ),
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False
    )

    fig.subplots_adjust(bottom=0.12)

    draw_edges(
        ax,
        edges,
        positions,
        label_clearance_boxes(
            ax,
            artists,
            positions
        )
    )

    save_figure(
        fig,
        OUT_DIR / "figure_1_C29_supply_chain"
    )


# ============================================================
# 12. FIGURE 2
# ============================================================

def figure_2(
    nodes,
    edges,
    positions,
    focal_node,
    responses
):

    variables = ["production"]

    if PLOT_EMPLOYMENT:
        variables.append("employment")

    periods = list(responses)

    # One size scale for every period, so marker areas
    # remain comparable across the separate figures.
    scale = {}

    for variable in variables:

        observed_max = max(
            responses[p][variable]
            .reindex(nodes)
            .abs()
            .max()
            for p in periods
        )

        scale[variable] = (
            RESPONSE_SCALE
            if RESPONSE_SCALE is not None
            else observed_max
        )

    for period in periods:

        fig, axes = plt.subplots(
            len(variables),
            1,
            figsize=(18, 10 * len(variables)),
            squeeze=False
        )

        panels = []

        for row, variable in enumerate(variables):

            ax = axes[row, 0]

            changes = responses[period][variable]

            draw_layers(ax, positions)

            draw_nodes(
                ax,
                nodes,
                positions,
                focal_node,
                changes,
                scale[variable]
            )

            artists = draw_labels(
                ax,
                nodes,
                positions,
                changes
            )

            configure_axes(
                ax,
                positions,
                f"{variable.title()} | {period}"
            )

            panels.append((ax, artists))

        fig.suptitle(
            "C29-only CAPEX scenario: production responses "
            f"relative to Baseline, {period}",
            fontsize=16,
            y=0.99
        )

        fig.text(
            0.5,
            0.025,
            "Fixed 2019 C29 supply chain. "
            "Coloured marker area shows signed percentage "
            "deviation from Baseline; dark contour denotes "
            "the zero-deviation reference.",
            ha="center",
            fontsize=9
        )

        fig.tight_layout(
            rect=(0, 0.06, 1, 0.96)
        )

        for ax, artists in panels:

            draw_edges(
                ax,
                edges,
                positions,
                label_clearance_boxes(
                    ax,
                    artists,
                    positions
                )
            )

        save_figure(
            fig,
            OUT_DIR / f"figure_2_C29_production_responses_{period}"
        )


# ============================================================
# 13. FIGURE 3 (OPTIONAL)
# ============================================================

def figure_3(responses, exposures, nodes):

    if not PLOT_EMPLOYMENT:
        return

    periods = list(responses)

    for period in periods:

        employment = responses[period]["employment"]

        exposure = exposures[period]

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(13, 5),
            squeeze=False
        )

        for col, kind in enumerate(
            ("direct", "indirect")
        ):

            ax = axes[0, col]

            x = exposure.loc[
                nodes,
                f"{kind}_pct_output"
            ]

            y = employment.reindex(nodes)

            valid = (
                np.isfinite(x)
                & np.isfinite(y)
            )

            ax.scatter(
                x[valid],
                y[valid],
                color=ORANGE,
                s=55,
                alpha=0.8
            )

            ax.axhline(
                0,
                color=GREY,
                linestyle=":"
            )

            if valid.sum() >= 3:
                if (
                    x[valid].std() > 0
                    and y[valid].std() > 0
                ):
                    correlation = x[valid].corr(y[valid])

                    ax.text(
                        0.04,
                        0.95,
                        f"Pearson r = {correlation:.2f}",
                        transform=ax.transAxes,
                        va="top"
                    )

            ax.set_title(
                f"{period}: {kind.title()} exposure"
            )

            ax.set_xlabel(
                "C29 investment exposure "
                "(% of 2019 gross output)"
            )

            ax.set_ylabel(
                "Employment deviation (%)"
            )

            ax.grid(alpha=0.15)

        fig.suptitle(
            "C29 investment-demand exposure and employment, "
            f"{period}",
            fontsize=16
        )

        fig.tight_layout(
            rect=(0, 0, 1, 0.94)
        )

        save_figure(
            fig,
            OUT_DIR
            / f"figure_3_C29_exposure_employment_{period}"
        )


# ============================================================
# 14. MAIN
# ============================================================

def main():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if SCENARIO_NAME == "REPLACE_WITH_C29_ONLY_SCENARIO":
        raise ValueError(
            "Set SCENARIO_NAME to your actual "
            "C29-only simulation directory."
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
            "C29 not found in model industries"
        )

    groups = aggregation_groups(
        pipeline,
        industries
    )

    mapping = sector_mapping(groups)

    nodes = list(dict.fromkeys(
        mapping.get(code, code)
        for code in industries
    ))

    missing_exclusions = PLOT_EXCLUDED_NODES - set(nodes)

    if missing_exclusions:
        print(
            "Warning: plot exclusions not in the node list: "
            + ", ".join(sorted(missing_exclusions))
        )

    focal_node = mapping.get(
        FOCAL_INVESTOR,
        FOCAL_INVESTOR
    )

    if focal_node != FOCAL_INVESTOR:
        print(
            "Warning: C29 is part of an aggregated "
            f"plotted node: {focal_node}"
        )

    # --------------------------------------------------------
    # 2019 IO and capital data
    # --------------------------------------------------------

    print("Reading ONS 2019 data...")

    Z, X = read_ons_2019(
        industries_module
    )

    Z = Z.loc[industries, industries]
    X = X.loc[industries]

    print("Reading capital matrices...")

    P, D = load_capital_matrices(
        industries
    )

    K = baseline_capital_purchases(
        P, D, X
    )

    green_shares = green_capital_shares(P)

    # --------------------------------------------------------
    # C29-only additional investment
    # --------------------------------------------------------

    print("Reading C29 CAPEX schedule...")

    schedule = read_c29_capex_schedule(
        pipeline
    )

    green_K_total = full_c29_green_demand(
        schedule,
        green_shares
    )

    if green_K_total[FOCAL_INVESTOR].sum() <= 0:
        raise ValueError(
            "No positive additional C29 investment"
        )

    # --------------------------------------------------------
    # Aggregate structural relationships
    # --------------------------------------------------------

    node_Z = aggregate_matrix(
        Z, groups
    ).loc[nodes, nodes]

    node_K = aggregate_matrix(
        K, groups
    ).loc[nodes, nodes]

    node_green_K = aggregate_matrix(
        green_K_total, groups
    ).loc[nodes, nodes]

    W = node_Z + node_K

    # --------------------------------------------------------
    # Fixed C29-specific network
    # --------------------------------------------------------

    print("Building C29 demand network...")

    distance, edges = build_c29_network(
        node_Z,
        node_green_K,
        focal_node
    )

    reachable = [
        node for node in nodes
        if (
            np.isfinite(distance.loc[node])
            and distance.loc[node] <= MAX_PLOT_DISTANCE
        )
    ]

    reachable_set = set(reachable)

    edges = [
        edge for edge in edges
        if (
            edge["source"] in reachable_set
            and edge["target"] in reachable_set
        )
    ]

    plotted = [
        node for node in reachable
        if node not in PLOT_EXCLUDED_NODES
    ]

    plotted_set = set(plotted)

    plot_edges = [
        edge for edge in edges
        if (
            edge["source"] in plotted_set
            and edge["target"] in plotted_set
        )
    ]

    positions = fixed_positions(
        plotted,
        distance,
        W
    )

    print("\nC29 supply-chain layers:")

    for level in range(MAX_PLOT_DISTANCE + 1):

        count = int(
            (distance.loc[plotted] == level).sum()
        )

        print(
            f"  Distance {level}: {count} sectors"
        )

    omitted = [
        node for node in reachable
        if node in PLOT_EXCLUDED_NODES
    ]

    print(f"  Total plotted sectors: {len(plotted)}")
    print(f"  Total plotted links: {len(plot_edges)}")

    if omitted:
        print(
            "  Omitted from figures only: "
            + ", ".join(omitted)
        )

    # --------------------------------------------------------
    # Export fixed network
    # --------------------------------------------------------

    pd.DataFrame(edges).to_csv(
        OUT_DIR / "C29_network_edges.csv",
        index=False
    )

    pd.DataFrame([
        {
            "node": node,
            "x": positions[node][0],
            "y": positions[node][1],
            "distance": distance.loc[node],
            "is_focal": node == focal_node,
        }
        for node in plotted
    ]).to_csv(
        OUT_DIR / "C29_network_positions.csv",
        index=False
    )

    # --------------------------------------------------------
    # Read C29-only simulation results
    # --------------------------------------------------------

    print("Reading C29-only simulations...")

    scenario = load_simulations(
        SCENARIO_DIR
    )

    print("Reading Baseline simulations...")

    baseline = load_simulations(
        BASELINE_DIR
    )

    responses = {}
    exposures = {}

    # --------------------------------------------------------
    # Carbon-budget periods
    # --------------------------------------------------------

    for start, end in WINDOWS:

        period = f"{start}-{end}"

        print(f"Calculating {period}...")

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

            employment = matched_changes(
                scenario,
                baseline,
                EMPLOYMENT_VARIABLE,
                start,
                end,
                groups
            ).median(axis=0).reindex(nodes)

            responses[period]["employment"] = employment

        # C29-only investment exposure.
        green_K = window_c29_green_demand(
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

        table["production_change_pct"] = production

        if PLOT_EMPLOYMENT:
            table["employment_change_pct"] = (
                responses[period]["employment"]
            )

        table["distance_from_C29"] = (
            distance.reindex(nodes)
        )

        table["plotted"] = [
            node in plotted_set
            for node in nodes
        ]

        table.to_csv(
            OUT_DIR / f"C29_sector_results_{period}.csv"
        )

    # --------------------------------------------------------
    # Figures
    # --------------------------------------------------------

    print("Generating Figure 1...")

    figure_1(
        plotted,
        plot_edges,
        positions,
        focal_node
    )

    print("Generating Figure 2...")

    figure_2(
        plotted,
        plot_edges,
        positions,
        focal_node,
        responses
    )

    if PLOT_EMPLOYMENT:

        print("Generating Figure 3...")

        figure_3(
            responses,
            exposures,
            plotted
        )

    print("\nC29 network analysis complete.")
    print(f"Outputs: {OUT_DIR}")


if __name__ == "__main__":
    main()
