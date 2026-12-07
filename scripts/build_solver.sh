#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${JOBS:-4}"

MAKE_ARGS=(-C "${ROOT_DIR}/third_party/hotspot" "-j${JOBS}" "SUPERLU=1" "export")
if [[ -n "${SLU_HEADER:-}" ]]; then
    MAKE_ARGS+=("SLU_HEADER=${SLU_HEADER}")
fi
if [[ -n "${LIBS:-}" ]]; then
    MAKE_ARGS+=("LIBS=${LIBS}")
fi

make "${MAKE_ARGS[@]}"
