#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

exec "${PYTHON:-python3}" -B src/power_breakdown/run.py --config configs/power_breakdown.yaml "$@"
