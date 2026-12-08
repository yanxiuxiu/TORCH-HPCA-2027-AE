#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

cd "${ROOT_DIR}"
"${PYTHON}" src/noise/plot_noise.py --data-dir data/reference/noise --output-dir outputs/noise/figures
"${PYTHON}" src/flex_tile/simulate.py --verify
PYTHON="${PYTHON}" bash scripts/run_power_breakdown.sh
PYTHON="${PYTHON}" bash scripts/run_prefill.sh
"${PYTHON}" src/thermal/plot_thermal.py fluctuations
"${PYTHON}" src/thermal/plot_thermal.py cooling
"${PYTHON}" src/thermal/verify.py
PYTHON="${PYTHON}" bash scripts/run_ablation.sh
