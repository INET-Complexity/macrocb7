#!/usr/bin/env bash
# Local All sensitivity for labour-market parameters (ABM). Edit PICKLE_PATH or set env PRE_DATA_PICKLE.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}"

PICKLE_PATH="${PRE_DATA_PICKLE:-/media/marves/ABM_DATA/oxford/inet/output/pre_data_lm_single_firm_false.pkl}"
OUT_DIR="${OUT_DIR:-${ROOT}/examples/experiments/validation_output/labour_sensitivity}"
COUNTRY="${COUNTRY:-FRA}"
T_MAX="${T_MAX:-20}"
ANALYSIS="${ANALYSIS:-all}"

python "${ROOT}/examples/experiments/labour_market_sensitivity_analysis.py" \
  --mode abm \
  --pickle-path "${PICKLE_PATH}" \
  --country "${COUNTRY}" \
  --analysis "${ANALYSIS}" \
  --t-max "${T_MAX}" \
  --out-dir "${OUT_DIR}"
