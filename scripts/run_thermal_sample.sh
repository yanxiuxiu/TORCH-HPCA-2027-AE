#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
JOBS="${JOBS:-4}"

cd "${ROOT_DIR}"
bash scripts/build_solver.sh

export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${JOBS}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${JOBS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${JOBS}}"

"${PYTHON}" src/thermal/simulate_fig17.py
"${PYTHON}" src/thermal/replay.py 15 --tile 512 --model OPT175B --batch 16 --layout hom --map
"${PYTHON}" src/thermal/replay.py 15 --tile 512 --model OPT175B --batch 16 --layout 2x2 --map
"${PYTHON}" src/thermal/replay.py 16 --tile 256 --model GPT76B --batch 128 --layout 2x3 --factor 2
