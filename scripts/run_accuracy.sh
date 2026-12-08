#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

cd "${ROOT_DIR}"
if [[ $# -eq 0 ]]; then
    "${PYTHON}" -B src/accuracy/run.py table --reference
    "${PYTHON}" -B src/accuracy/run.py run llama --task wikitext2 --dry-run
else
    exec "${PYTHON}" -B src/accuracy/run.py "$@"
fi
