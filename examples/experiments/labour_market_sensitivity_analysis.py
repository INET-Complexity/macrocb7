#!/usr/bin/env python3
"""
Local (OAT) and global (Saltelli–Sobol) sensitivity plus PRCC for labour-market parameters.

Maps :math:`\\theta \\mapsto Y(\\theta)` where :math:`\\theta` follows
:data:`DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES` (see ``parameter_recovery/configuration.py``)
and :math:`Y` is a vector of macro + micro labour moments (unemployment, wages, hiring).

**Design**

- **OAT**: one-at-a-time finite differences at baseline :math:`\\theta^*`, with optional sensitivity
  curves and tornado plots.
- **Sobol**: quasi-random matrices :math:`A`, :math:`B` and hybrid :math:`A_B^{(j)}` (Saltelli
  scheme); first-order :math:`S_j` and total-order :math:`S_j^{(T)}` per output dimension.
- **PRCC**: rank transform + partial correlation (residuals of linear regressions on other inputs).

**Usage**

Toy (no DataWrapper, fast sanity check)::

    PYTHONPATH=. python examples/experiments/labour_market_sensitivity_analysis.py --mode toy \\
        --analysis all --n-base 256

ABM (requires ``pre_data`` pickle)::

    PYTHONPATH=. python examples/experiments/labour_market_sensitivity_analysis.py --mode abm \\
        --pickle-path /path/to/pre_data.pkl --country FRA --analysis oat --t-max 20

Outputs: ``sensitivity_summary.json`` and figures under ``--out-dir`` (default
``examples/experiments/validation_output/labour_sensitivity``).

Parameter bounds for ``--mode abm`` come from
:data:`examples.experiments.parameter_recovery.constants.LABOUR_EXPLORATION_BOUNDS_LOW` /
:data:`LABOUR_EXPLORATION_BOUNDS_HIGH` (conservative box vs the old wide prior: avoids Poledna
clearing failures when firms would otherwise end with zero employees).

**Saltelli / PRCC (default):** before each simulation, ``for_global_variance_sa=True`` pins
``random_firing_probability`` to the box **minimum** (typically 0), ``individuals_quitting_temperature``
to **1.0**, and clamps labour-input shifters to **±0.03**. Other coordinates still vary on the Sobol
lattice; Sobol indices for the pinned / clamped entries are **not** those of the full exploratory
box (use OAT or ``--no-global-sa-pin-separation`` if you accept Poledna assert risk).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.stats import qmc

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from examples.experiments.parameter_recovery.configuration import (
    apply_labour_exploration_joint_constraints,
)
from examples.experiments.parameter_recovery.constants import (
    DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES,
    LABOUR_EXPLORATION_BOUNDS_HIGH,
    LABOUR_EXPLORATION_BOUNDS_LOW,
)

# ---------------------------------------------------------------------------
# Output vector Y (order fixed for JSON / plots)
# ---------------------------------------------------------------------------

LABOUR_SENSITIVITY_OUTPUT_NAMES: tuple[str, ...] = (
    "mean_unemployment_rate",
    "std_unemployment_rate",
    "mean_log_aggregate_wage",
    "std_log_aggregate_wage",
    "log_wage_variance_employed",
    "mean_hiring_rate",
    "std_hiring_rate",
)


def _flatten_ts_scalar(ts: Any, key: str) -> np.ndarray:
    """Time series history for keys stored as ``[scalar]`` per step."""
    hist = ts.historic(key)
    out: list[float] = []
    for x in hist:
        a = np.asarray(x, dtype=float).ravel()
        out.append(float(a[0]) if a.size else np.nan)
    return np.asarray(out, dtype=float)


def labour_calibration_moments_observer(
    country_key: str,
    *,
    burn_in: int = 3,
) -> Callable[[Any], np.ndarray]:
    """
    Summary statistics aligned with :data:`LABOUR_SENSITIVITY_OUTPUT_NAMES`.

    - Unemployment: mean / std of the rate over post-burn-in periods.
    - Wages: mean / std of log aggregate firm wages (macro series).
    - Dispersion: variance of log wage among employed at the **last** period (cross-section).
    - Hiring: mean / std of hires / employment before clearing (per period).
    """
    from macromodel.agents.individuals.individual_properties import ActivityStatus

    def _obs(simulation: Any) -> np.ndarray:
        c = simulation.countries[country_key]
        econ = c.economy
        firms = c.firms
        lm = c.labour_market

        ur = _flatten_ts_scalar(econ.ts, "unemployment_rate")
        tw = np.asarray(firms.ts.get_aggregate("total_wage"), dtype=float).ravel()
        emp = _flatten_ts_scalar(lm.ts, "num_employed_individuals_before_clearing")
        join = _flatten_ts_scalar(lm.ts, "num_individuals_newly_joining")

        n = min(len(ur), len(tw), len(emp), len(join))
        if n <= burn_in + 1:
            raise RuntimeError(f"insufficient time steps for burn_in={burn_in} (have {n})")
        sl = slice(burn_in, n)
        ur_u = ur[sl]
        tw_u = tw[sl]
        emp_u = np.maximum(emp[sl], 1.0)
        join_u = join[sl]
        hire = join_u / emp_u

        log_tw = np.log(np.maximum(tw_u, 1e-12))

        # Cross-sectional log-wage variance (employed) at terminal snapshot
        ind = c.individuals
        econ_c = c.economy
        cpi = float(np.asarray(econ_c.ts.current("cpi")).ravel()[0])
        emp_inc = np.asarray(ind.ts.current("employee_income"), dtype=float).ravel()
        activity = ind.states["Activity Status"]

        act = np.asarray([int(x.value) if hasattr(x, "value") else int(x) for x in np.asarray(activity).ravel()])
        emp_mask = act == int(ActivityStatus.EMPLOYED.value)
        scale = float(getattr(c, "scale", 1.0))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        wage = np.where(emp_mask, (cpi * emp_inc) / scale, np.nan)
        w = wage[emp_mask & np.isfinite(wage) & (wage > 0)]
        if w.size >= 2:
            lw_var = float(np.var(np.log(w)))
        else:
            lw_var = 0.0

        y = np.array(
            [
                float(np.mean(ur_u)),
                float(np.std(ur_u, ddof=1)) if ur_u.size > 1 else 0.0,
                float(np.mean(log_tw)),
                float(np.std(log_tw, ddof=1)) if log_tw.size > 1 else 0.0,
                lw_var,
                float(np.mean(hire)),
                float(np.std(hire, ddof=1)) if hire.size > 1 else 0.0,
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(y)):
            raise RuntimeError("labour_calibration_moments_observer produced non-finite values")
        return y

    return _obs


def make_abm_simulate_fn_labour_moments(
    datawrapper: Any,
    base_configuration: Any,
    target_country: str,
    param_names: Sequence[str],
    *,
    burn_in: int = 3,
) -> Callable[[np.ndarray, int], np.ndarray]:
    """Same as :func:`make_abm_simulate_fn` but with :func:`labour_calibration_moments_observer`."""
    from examples.experiments.parameter_recovery.abm_bridge import make_abm_simulate_fn

    observer = labour_calibration_moments_observer(target_country, burn_in=burn_in)
    return make_abm_simulate_fn(
        datawrapper,
        base_configuration,
        target_country,
        param_names,
        observer=observer,
        extended_observer=False,
    )


def _unit_to_bounds(
    u: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    """Map ``u`` in ``[0,1]^p`` to ``[low, high]`` elementwise."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    lo = np.asarray(low, dtype=float)
    hi = np.asarray(high, dtype=float)
    return lo + u * (hi - lo)


def _default_bounds(param_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Exploration box from :data:`LABOUR_EXPLORATION_BOUNDS_LOW` / ``_HIGH`` (see ``constants.py``)."""
    low = np.asarray(LABOUR_EXPLORATION_BOUNDS_LOW, dtype=float)
    high = np.asarray(LABOUR_EXPLORATION_BOUNDS_HIGH, dtype=float)
    p = len(tuple(param_names))
    if p > low.shape[0]:
        raise ValueError(f"param_names length {p} exceeds LABOUR_EXPLORATION_BOUNDS_* ({low.shape[0]})")
    return low[:p].copy(), high[:p].copy()


def _apply_joint_to_rows(
    mat: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    param_names: Sequence[str],
) -> np.ndarray:
    m = np.asarray(mat, dtype=float)
    out = np.empty_like(m)
    for i in range(m.shape[0]):
        out[i] = apply_labour_exploration_joint_constraints(m[i], low, high, param_names)
    return out


def sample_sobol_ab_matrices(
    p: int,
    n_base: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Two independent Sobol' samples in ``[0,1]^p`` of size ``n_base`` (skip first row = 0).
    """
    eng = qmc.Sobol(d=p, scramble=True, seed=int(rng.integers(0, 2**31 - 1)))
    a = eng.random(n_base)
    eng2 = qmc.Sobol(d=p, scramble=True, seed=int(rng.integers(0, 2**31 - 1)))
    b = eng2.random(n_base)
    return a, b


def build_saltelli_hybrid(
    a: np.ndarray,
    b: np.ndarray,
    j: int,
) -> np.ndarray:
    """Return matrix ``A_B^{(j)}` (Saltelli): ``A`` with column ``j`` replaced by ``B[:, j]``."""
    c = np.array(a, copy=True)
    c[:, j] = b[:, j]
    return c


def saltelli_sobol_indices(
    y_a: np.ndarray,
    y_b: np.ndarray,
    y_ab_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """
    First- and total-order Sobol indices per output dimension.

    Parameters
    ----------
    y_a, y_b
        Shape ``(N, k)`` model outputs for matrices A and B.
    y_ab_list
        Length ``p`` list of ``(N, k)`` outputs for ``A_B^{(j)}``.

    Returns
    -------
    s1, st
        Each ``(p, k)`` — first-order and total-order indices.

    Notes
    -----
    Uses Saltelli estimators (see e.g. Saltelli 2010): with
    :math:`V = \\mathrm{Var}(f)`, :math:`S_i = \\mathbb{E}[\\,f_B(f_{A_B^i}-f_A)\\,]/V`,
    :math:`S_{T,i} = \\mathbb{E}[\\,(f_A-f_{A_B^i})^2\\,]/(2V)`.
    """
    y_a = np.asarray(y_a, dtype=float)
    y_b = np.asarray(y_b, dtype=float)
    n, k = y_a.shape
    if y_b.shape != (n, k):
        raise ValueError("y_a and y_b shape mismatch")
    p = len(y_ab_list)
    s1 = np.zeros((p, k), dtype=float)
    st = np.zeros((p, k), dtype=float)
    for o in range(k):
        fa = y_a[:, o]
        fb = y_b[:, o]
        v = np.var(np.concatenate([fa, fb]), ddof=1)
        if v <= 0.0 or not np.isfinite(v):
            v = np.finfo(float).eps
        for j in range(p):
            fab = np.asarray(y_ab_list[j], dtype=float)[:, o]
            s1[j, o] = float(np.mean(fb * (fab - fa)) / v)
            st[j, o] = float(np.mean((fa - fab) ** 2) / (2.0 * v))
    return np.clip(s1, 0.0, 1.0), np.clip(st, 0.0, 1.0)


def prcc_matrix(
    theta: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """
    Partial rank correlation coefficients: parameters × outputs.

    Rank-transform each column, then PRCC for each pair (output o, param j) is
    Pearson correlation between residuals of rank(X_j) and rank(Y_o) after regressing
    on other rank(X_{-j}).
    """
    x = np.asarray(theta, dtype=float)
    yv = np.asarray(y, dtype=float)
    n, p = x.shape
    if yv.shape[0] != n:
        raise ValueError("theta and y rows must match")
    k = yv.shape[1]
    rx = np.zeros_like(x)
    for j in range(p):
        rx[:, j] = stats.rankdata(x[:, j]) / (n + 1.0)
    ry = np.zeros_like(yv)
    for o in range(k):
        ry[:, o] = stats.rankdata(yv[:, o]) / (n + 1.0)

    out = np.zeros((p, k), dtype=float)
    for o in range(k):
        ycol = ry[:, o]
        for j in range(p):
            cols = [i for i in range(p) if i != j]
            if not cols:
                out[j, o] = float(np.corrcoef(rx[:, j], ycol)[0, 1]) if p == 1 else 1.0
                continue
            xo = rx[:, cols]
            xj = rx[:, j]
            beta_y, _, _, _ = np.linalg.lstsq(xo, ycol, rcond=None)
            beta_x, _, _, _ = np.linalg.lstsq(xo, xj, rcond=None)
            ry_res = ycol - xo @ beta_y
            rx_res = xj - xo @ beta_x
            num = np.dot(rx_res, ry_res)
            den = np.linalg.norm(rx_res) * np.linalg.norm(ry_res)
            out[j, o] = float(num / den) if den > 0.0 else 0.0
    return out


def run_oat(
    simulate_fn: Callable[[np.ndarray, int], np.ndarray],
    theta_star: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    *,
    n_grid: int = 12,
    delta_rel: float | None = None,
    base_seed: int = 0,
    param_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """One-at-a-time: finite-difference gradient at ``theta_star`` and optional sensitivity curves."""
    theta_star = np.asarray(theta_star, dtype=float).ravel()
    p = theta_star.shape[0]
    low = np.asarray(low, dtype=float).ravel()
    high = np.asarray(high, dtype=float).ravel()
    if param_names is not None:
        theta_star = apply_labour_exploration_joint_constraints(theta_star, low, high, param_names)
    y0 = simulate_fn(theta_star, base_seed)
    k_out = int(y0.shape[0])
    grad = np.zeros((p, k_out), dtype=float)
    curves: dict[str, dict[str, list[float]]] = {}

    for j in range(p):
        span = high[j] - low[j]
        if delta_rel is not None:
            delta = float(delta_rel) * span
        else:
            delta = max(1e-6 * span, 1e-8)
        h = min(delta, 0.5 * span)
        if h <= 0.0:
            h = 1e-8
        t_plus = theta_star.copy()
        t_plus[j] = np.clip(theta_star[j] + h, low[j], high[j])
        if param_names is not None:
            t_plus = apply_labour_exploration_joint_constraints(t_plus, low, high, param_names)
        t_minus = theta_star.copy()
        t_minus[j] = np.clip(theta_star[j] - h, low[j], high[j])
        if param_names is not None:
            t_minus = apply_labour_exploration_joint_constraints(t_minus, low, high, param_names)
        y_p = simulate_fn(t_plus, base_seed + 1 + j)
        y_m = simulate_fn(t_minus, base_seed + 100 + j)
        denom = t_plus[j] - t_minus[j]
        if abs(denom) < 1e-12:
            grad[j, :] = 0.0
        else:
            grad[j, :] = (y_p - y_m) / denom

        # Curve along j
        grid = np.linspace(low[j], high[j], n_grid)
        ys = []
        for ig, val in enumerate(grid):
            tt = theta_star.copy()
            tt[j] = float(val)
            if param_names is not None:
                tt = apply_labour_exploration_joint_constraints(tt, low, high, param_names)
            ys.append(simulate_fn(tt, base_seed + 300 + j * n_grid + ig).tolist())
        curves[f"param_{j}"] = {"name": f"p{j}", "theta_grid": grid.tolist(), "y": ys}

    return {
        "gradient": grad.tolist(),
        "y_baseline": y0.tolist(),
        "param_index_curves": curves,
    }


def run_sobol(
    simulate_fn: Callable[[np.ndarray, int], np.ndarray],
    low: np.ndarray,
    high: np.ndarray,
    *,
    n_base: int,
    base_seed: int,
    param_names: Sequence[str] | None = None,
    pin_separation_for_global_sa: bool = True,
) -> dict[str, Any]:
    """
    Saltelli–Sobol with ``n_base`` rows per matrix; ``n_base * (2 + p)`` model evaluations.

    Quasi-random points are drawn in ``[low, high]^p`` (Sobol in unit cube, then scaled), then
    :func:`apply_labour_exploration_joint_constraints` is applied row-wise. If
    ``pin_separation_for_global_sa`` is True (default for ABM), each row is further projected with
    ``for_global_variance_sa=True`` **immediately before** ``simulate_fn`` so Poledna clearing
    does not assert on stochastic separations; Sobol columns for random firing / quit temperature
    then do not vary **across evaluations** (indices for those inputs are trivial).
    """
    rng = np.random.default_rng(base_seed)
    p = len(low)
    a_u, b_u = sample_sobol_ab_matrices(p, n_base, rng)
    a = _unit_to_bounds(a_u, low, high)
    b = _unit_to_bounds(b_u, low, high)
    if param_names is not None:
        a = _apply_joint_to_rows(a, low, high, param_names)
        b = _apply_joint_to_rows(b, low, high, param_names)

    def _row_for_sim(row: np.ndarray) -> np.ndarray:
        r = np.asarray(row, dtype=float).ravel()
        if param_names is not None and pin_separation_for_global_sa:
            return apply_labour_exploration_joint_constraints(
                r, low, high, param_names, for_global_variance_sa=True
            )
        return r

    def _eval_matrix(mat: np.ndarray, seed0: int) -> np.ndarray:
        rows = []
        for i in range(mat.shape[0]):
            rows.append(simulate_fn(_row_for_sim(mat[i]), seed0 + i))
        return np.stack(rows, axis=0)

    y_a = _eval_matrix(a, base_seed + 10_000)
    y_b = _eval_matrix(b, base_seed + 20_000)

    y_ab_list: list[np.ndarray] = []
    for j in range(p):
        ab = build_saltelli_hybrid(a, b, j)
        if param_names is not None:
            ab = _apply_joint_to_rows(ab, low, high, param_names)
        y_ab_list.append(_eval_matrix(ab, base_seed + 30_000 + j * n_base))

    s1, st = saltelli_sobol_indices(y_a, y_b, y_ab_list)
    return {
        "S1": s1.tolist(),
        "ST": st.tolist(),
        "n_base": n_base,
        "evaluations": int(n_base * (2 + p)),
    }


def run_prcc(
    simulate_fn: Callable[[np.ndarray, int], np.ndarray],
    low: np.ndarray,
    high: np.ndarray,
    *,
    n_samples: int,
    base_seed: int,
    param_names: Sequence[str] | None = None,
    pin_separation_for_global_sa: bool = True,
) -> dict[str, Any]:
    """Monte Carlo sample in the box; rank-based PRCC."""
    rng = np.random.default_rng(base_seed)
    p = len(low)
    u = rng.uniform(0.0, 1.0, size=(n_samples, p))
    theta = _unit_to_bounds(u, low, high)
    if param_names is not None:
        theta = _apply_joint_to_rows(theta, low, high, param_names)
    y = np.zeros((n_samples, len(LABOUR_SENSITIVITY_OUTPUT_NAMES)), dtype=float)
    theta_effective = np.asarray(theta, dtype=float).copy()
    for i in range(n_samples):
        row = theta[i].copy()
        if param_names is not None and pin_separation_for_global_sa:
            row = apply_labour_exploration_joint_constraints(
                row, low, high, param_names, for_global_variance_sa=True
            )
        theta_effective[i] = row
        y[i] = simulate_fn(row, base_seed + 40_000 + i)
    prcc = prcc_matrix(theta_effective, y)
    return {"PRCC": prcc.tolist(), "n_samples": n_samples}


def plot_tornado(
    param_names: Sequence[str],
    output_names: Sequence[str],
    grad: np.ndarray,
    path: Path,
) -> None:
    """Bar chart of |gradient| per parameter for each output (one file per output)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    g = np.asarray(grad, dtype=float)
    p, k = g.shape
    for o in range(k):
        mag = np.abs(g[:, o])
        order = np.argsort(mag)[::-1]
        fig, ax = plt.subplots(figsize=(7.0, max(3.0, 0.35 * p)))
        ypos = np.arange(p)
        ax.barh(ypos[::-1], mag[order][::-1], color="steelblue")
        ax.set_yticks(ypos)
        ax.set_yticklabels([param_names[i] for i in order])
        ax.set_xlabel("|∂Y/∂θ| (OAT)")
        ax.set_title(f"Tornado — {output_names[o]}")
        fig.tight_layout()
        fig.savefig(path.parent / f"tornado_{output_names[o]}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def plot_sobol_bars(
    param_names: Sequence[str],
    output_names: Sequence[str],
    s1: np.ndarray,
    st: np.ndarray,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p, k = s1.shape
    for o in range(k):
        fig, ax = plt.subplots(figsize=(8.0, max(3.0, 0.35 * p)))
        ypos = np.arange(p)
        w = 0.35
        ax.barh(ypos - w / 2, s1[:, o], height=w, label="S1", color="tab:blue")
        ax.barh(ypos + w / 2, st[:, o], height=w, label="ST", color="tab:orange")
        ax.set_yticks(ypos)
        ax.set_yticklabels(list(param_names))
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Sobol index")
        ax.set_title(f"{output_names[o]}")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / f"sobol_{output_names[o]}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def plot_prcc_heatmap(
    prcc: np.ndarray,
    param_names: Sequence[str],
    output_names: Sequence[str],
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(max(8.0, 0.45 * len(output_names)), max(4.0, 0.35 * len(param_names))))
    im = ax.imshow(prcc, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(output_names)), labels=list(output_names), rotation=45, ha="right")
    ax.set_yticks(range(len(param_names)), labels=list(param_names))
    ax.set_title("PRCC (partial rank correlation)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def toy_forward(theta: np.ndarray) -> np.ndarray:
    """Smooth nonlinear test map for unit tests / quick plots (no ABM)."""
    t = np.asarray(theta, dtype=float).ravel()
    p = t.shape[0]
    y0 = np.sum(t**2) + (0.1 * t[0] * t[1] if p > 1 else 0.0)
    y1 = np.exp(-0.1 * np.mean(t))
    y2 = np.log1p(np.abs(np.sum(t)))
    y3 = float(np.std(t)) if p > 1 else 0.0
    y4 = float(np.prod(t[: min(3, p)] + 1.0))
    y5 = float(np.linalg.norm(t) ** 0.5)
    y6 = float(np.sin(np.mean(t)))
    return np.array([y0, y1, y2, y3, y4, y5, y6], dtype=float)


def main_toy(
    *,
    analysis: str,
    n_base: int,
    n_oat_grid: int,
    out_dir: Path,
    base_seed: int,
) -> dict[str, Any]:
    p = len(LABOUR_SENSITIVITY_OUTPUT_NAMES)
    low = np.zeros(p, dtype=float)
    high = np.ones(p, dtype=float)
    theta_star = 0.5 * (low + high)
    dim_names = tuple(f"dim{i}" for i in range(p))

    def sim(th: np.ndarray, seed: int) -> np.ndarray:
        del seed
        return toy_forward(th)

    summary: dict[str, Any] = {"mode": "toy", "output_names": list(LABOUR_SENSITIVITY_OUTPUT_NAMES)}
    if analysis in ("oat", "all"):
        summary["oat"] = run_oat(sim, theta_star, low, high, n_grid=n_oat_grid, base_seed=base_seed)
        plot_tornado(
            dim_names,
            LABOUR_SENSITIVITY_OUTPUT_NAMES,
            np.asarray(summary["oat"]["gradient"]),
            out_dir / "tornado_placeholder.png",
        )
    if analysis in ("sobol", "all"):
        summary["sobol"] = run_sobol(sim, low, high, n_base=n_base, base_seed=base_seed)
        plot_sobol_bars(
            dim_names,
            LABOUR_SENSITIVITY_OUTPUT_NAMES,
            np.asarray(summary["sobol"]["S1"]),
            np.asarray(summary["sobol"]["ST"]),
            out_dir,
        )
    if analysis in ("prcc", "all"):
        summary["prcc"] = run_prcc(sim, low, high, n_samples=max(256, n_base), base_seed=base_seed)
        plot_prcc_heatmap(
            np.asarray(summary["prcc"]["PRCC"]),
            dim_names,
            LABOUR_SENSITIVITY_OUTPUT_NAMES,
            out_dir / "prcc_heatmap.png",
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "sensitivity_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main_abm(
    pickle_path: Path,
    *,
    country: str,
    t_max: int,
    analysis: str,
    n_base: int,
    n_oat_grid: int,
    out_dir: Path,
    base_seed: int,
    burn_in: int,
    param_names: Sequence[str] | None = None,
    pin_separation_for_global_sa: bool = True,
) -> dict[str, Any]:
    from macro_data import DataWrapper

    from examples.experiments.parameter_recovery.abm_bridge import build_base_simulation_configuration
    from examples.experiments.parameter_recovery.configuration import read_theta_vector

    names = tuple(param_names) if param_names is not None else DEFAULT_LABOUR_CALIBRATION_PARAM_NAMES
    data = DataWrapper.init_from_pickle(path=pickle_path)
    base_cfg = build_base_simulation_configuration(data, t_max=t_max, seed=0)
    cc0 = base_cfg.country_configurations[country]
    theta_star = read_theta_vector(cc0, names)
    low, high = _default_bounds(names)

    simulate_fn = make_abm_simulate_fn_labour_moments(
        data,
        base_cfg,
        country,
        names,
        burn_in=burn_in,
    )

    summary: dict[str, Any] = {
        "mode": "abm",
        "country": country,
        "param_names": list(names),
        "output_names": list(LABOUR_SENSITIVITY_OUTPUT_NAMES),
        "theta_star": theta_star.tolist(),
        "bounds_low": low.tolist(),
        "bounds_high": high.tolist(),
        "global_sa_separation_pinned": pin_separation_for_global_sa,
    }

    if analysis in ("oat", "all"):
        summary["oat"] = run_oat(
            simulate_fn,
            theta_star,
            low,
            high,
            n_grid=n_oat_grid,
            base_seed=base_seed,
            param_names=names,
        )
        plot_tornado(
            names,
            LABOUR_SENSITIVITY_OUTPUT_NAMES,
            np.asarray(summary["oat"]["gradient"]),
            out_dir / "tornado_placeholder.png",
        )
    if analysis in ("sobol", "all"):
        summary["sobol"] = run_sobol(
            simulate_fn,
            low,
            high,
            n_base=n_base,
            base_seed=base_seed,
            param_names=names,
            pin_separation_for_global_sa=pin_separation_for_global_sa,
        )
        plot_sobol_bars(
            names,
            LABOUR_SENSITIVITY_OUTPUT_NAMES,
            np.asarray(summary["sobol"]["S1"]),
            np.asarray(summary["sobol"]["ST"]),
            out_dir,
        )
    if analysis in ("prcc", "all"):
        summary["prcc"] = run_prcc(
            simulate_fn,
            low,
            high,
            n_samples=max(256, n_base),
            base_seed=base_seed,
            param_names=names,
            pin_separation_for_global_sa=pin_separation_for_global_sa,
        )
        plot_prcc_heatmap(
            np.asarray(summary["prcc"]["PRCC"]),
            names,
            LABOUR_SENSITIVITY_OUTPUT_NAMES,
            out_dir / "prcc_heatmap.png",
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "sensitivity_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Labour-market sensitivity (OAT, Sobol, PRCC).")
    parser.add_argument("--mode", choices=("toy", "abm"), default="toy")
    parser.add_argument("--pickle-path", type=Path, default=None, help="pre_data.pkl for --mode abm")
    parser.add_argument("--country", type=str, default="FRA")
    parser.add_argument("--t-max", type=int, default=20)
    parser.add_argument("--analysis", choices=("oat", "sobol", "prcc", "all"), default="all")
    parser.add_argument("--n-base", type=int, default=128, help="Sobol base sample size (per A matrix)")
    parser.add_argument("--n-oat-grid", type=int, default=12, help="points per OAT curve")
    parser.add_argument("--burn-in", type=int, default=3, help="periods dropped for macro moments")
    parser.add_argument("--out-dir", type=Path, default=_REPO / "examples/experiments/validation_output/labour_sensitivity")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-global-sa-pin-separation",
        action="store_true",
        help=(
            "Sobol/PRCC only: do not pin random_firing_probability (→low) and quit temperature (→1.0); "
            "full box variation but higher risk of Poledna no_zero_employees."
        ),
    )
    args = parser.parse_args()

    if args.mode == "abm" and args.pickle_path is None:
        parser.error("--mode abm requires --pickle-path")

    if args.mode == "toy":
        main_toy(
            analysis=args.analysis,
            n_base=args.n_base,
            n_oat_grid=args.n_oat_grid,
            out_dir=args.out_dir,
            base_seed=args.seed,
        )
    else:
        main_abm(
            args.pickle_path,
            country=args.country,
            t_max=args.t_max,
            analysis=args.analysis,
            n_base=args.n_base,
            n_oat_grid=args.n_oat_grid,
            out_dir=args.out_dir,
            base_seed=args.seed,
            burn_in=args.burn_in,
            pin_separation_for_global_sa=not args.no_global_sa_pin_separation,
        )
    print("Wrote", args.out_dir / "sensitivity_summary.json")


if __name__ == "__main__":
    main()
