#!/usr/bin/env python3
"""
Re-build figures from ``sensitivity_summary.json`` (written by
``labour_market_sensitivity_analysis.py``) without re-running the ABM.

Plots produced (when the corresponding block exists in the JSON):

- **OAT**: ``tornado_<output_name>.png`` for each output in ``output_names``
- **Sobol**: ``sobol_<output_name>.png``
- **PRCC**: ``prcc_heatmap.png``

Example::

    PYTHONPATH=. python examples/experiments/plot_sensitivity_summary.py \\
        --json examples/experiments/validation_output/labour_sensitivity/sensitivity_summary.json \\
        --out-dir examples/experiments/validation_output/labour_sensitivity
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from examples.experiments.labour_market_sensitivity_analysis import (
    plot_prcc_heatmap,
    plot_sobol_bars,
    plot_tornado,
)


def load_summary(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_from_summary(
    summary: dict[str, Any],
    out_dir: Path,
    *,
    tornado_anchor: str = "tornado_placeholder.png",
) -> list[Path]:
    """
    Generate all figures implied by ``summary``. Returns list of written PNG paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    param_names = summary["param_names"]
    output_names = summary["output_names"]
    written: list[Path] = []

    if "oat" in summary and "gradient" in summary["oat"]:
        grad = np.asarray(summary["oat"]["gradient"], dtype=float)
        anchor = out_dir / tornado_anchor
        plot_tornado(param_names, output_names, grad, anchor)
        for name in output_names:
            p = out_dir / f"tornado_{name}.png"
            if p.exists():
                written.append(p)

    if "sobol" in summary and "S1" in summary["sobol"] and "ST" in summary["sobol"]:
        s1 = np.asarray(summary["sobol"]["S1"], dtype=float)
        st = np.asarray(summary["sobol"]["ST"], dtype=float)
        plot_sobol_bars(param_names, output_names, s1, st, out_dir)
        for name in output_names:
            p = out_dir / f"sobol_{name}.png"
            if p.exists():
                written.append(p)

    if "prcc" in summary and "PRCC" in summary["prcc"]:
        prcc = np.asarray(summary["prcc"]["PRCC"], dtype=float)
        prcc_path = out_dir / "prcc_heatmap.png"
        plot_prcc_heatmap(prcc, param_names, output_names, prcc_path)
        if prcc_path.exists():
            written.append(prcc_path)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot labour sensitivity results from JSON.")
    parser.add_argument(
        "--json",
        type=Path,
        default=_REPO / "examples/experiments/validation_output/labour_sensitivity/sensitivity_summary.json",
        help="Path to sensitivity_summary.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for PNGs (default: same directory as --json)",
    )
    args = parser.parse_args()
    json_path = args.json.resolve()
    if not json_path.is_file():
        raise SystemExit(f"JSON not found: {json_path}")

    out_dir = args.out_dir.resolve() if args.out_dir is not None else json_path.parent
    summary = load_summary(json_path)
    paths = plot_from_summary(summary, out_dir)
    print(f"Read {json_path}")
    if not paths:
        print("No plots written (missing oat/sobol/prcc blocks in JSON).")
    else:
        print(f"Wrote {len(paths)} figure(s) under {out_dir}:")
        for p in sorted(paths):
            print(" ", p)


if __name__ == "__main__":
    main()
