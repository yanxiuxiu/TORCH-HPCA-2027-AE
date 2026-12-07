#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

cd "${ROOT_DIR}"
"${PYTHON}" -B src/prefill/run.py --config configs/prefill.yaml --out-dir outputs/prefill "$@"
