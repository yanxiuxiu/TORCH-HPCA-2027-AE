#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

cd "${ROOT_DIR}"
PYTHON="${PYTHON}" bash scripts/run_noise.sh
PYTHON="${PYTHON}" bash scripts/run_flex_tile.sh
PYTHON="${PYTHON}" bash scripts/run_power_breakdown.sh
PYTHON="${PYTHON}" bash scripts/run_prefill.sh --full
PYTHON="${PYTHON}" bash scripts/run_memory.sh
PYTHON="${PYTHON}" bash scripts/run_accuracy.sh
"${PYTHON}" src/thermal/plot_thermal.py fluctuations
"${PYTHON}" src/thermal/plot_thermal.py cooling
"${PYTHON}" src/thermal/verify.py
PYTHON="${PYTHON}" bash scripts/run_ablation.sh
echo "All quick reproduction and verification checks PASSED."
