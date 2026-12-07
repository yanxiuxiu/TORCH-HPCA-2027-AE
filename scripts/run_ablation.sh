#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

cd "${ROOT_DIR}"
exec "${PYTHON}" -B src/ablation/run.py --config configs/ablation.yaml --out-dir outputs/ablation "$@"
