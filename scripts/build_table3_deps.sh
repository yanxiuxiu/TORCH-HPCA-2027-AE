#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
JOBS="${JOBS:-4}"
DEPS_DIR="${DEPS_DIR:-${ROOT_DIR}/outputs/deps}"
RAMULATOR_COMMIT="72427a1bba3771564c4fb0e494ba02242fd1eaa7"

mkdir -p "${DEPS_DIR}"

if [[ ! -d "${DEPS_DIR}/ns-3.47" ]]; then
    git clone --depth 1 --branch ns-3.47 https://github.com/nsnam/ns-3-dev-git.git "${DEPS_DIR}/ns-3.47"
fi
(
    cd "${DEPS_DIR}/ns-3.47"
    ./ns3 configure --enable-modules=core --build-profile=release --disable-examples --disable-tests
    ./ns3 build core -j "${JOBS}"
)

if [[ ! -d "${DEPS_DIR}/ramulator2" ]]; then
    git init "${DEPS_DIR}/ramulator2"
    git -C "${DEPS_DIR}/ramulator2" fetch --depth 1 https://github.com/CMU-SAFARI/ramulator2.git "${RAMULATOR_COMMIT}"
    git -C "${DEPS_DIR}/ramulator2" checkout --detach FETCH_HEAD
fi
cmake -S "${DEPS_DIR}/ramulator2" -B "${DEPS_DIR}/ramulator-build" -DPython_EXECUTABLE="$(command -v "${PYTHON}")"
cmake --build "${DEPS_DIR}/ramulator-build" --parallel "${JOBS}"

echo "Built ns-3.47 at ${DEPS_DIR}/ns-3.47 and Ramulator 2.1.0 at ${DEPS_DIR}/ramulator2"
