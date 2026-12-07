# Table III — Memory validation

Run `bash scripts/run_memory.sh` from the repository root. The default mode recomputes the eight TORCH latencies and their errors against the archived reference; it does not run either simulator. The only Python dependency for this check is PyYAML, already in the repository's requirements.

| Quantity in the CSV | How it is obtained |
| --- | --- |
| `torch_us` | Analytical HBM latency. For a cold 16-core row transferring a total of 16 × payload bytes, add the HBM startup and the refresh pauses to transfer time at 409.6 GB/s. The refresh count is solved against the resulting completion time. |
| `native_us` | Ramulator completion time for the same total load on eight physical channels. The frontend drains all callbacks; on writes it then advances 24 simulation ticks (7.5 ns) through the final data burst. |
| `ref_us` | ns-3 end-to-end latency with the HBM endpoint run at the corresponding native rate, 16 × payload bytes / native completion time. The read timer stops after the last SRAM write; the write timer stops after the last HBM write. |
| `error_pct` | 100 × abs(TORCH − Ref.) / Ref., using the unrounded values. |

The native run uses HBM3_16Gb_8hi / HBM3_6400Mbps, FRFCFS-RowHit, open-row policy and all-bank refresh. Each channel has separate 32-entry read and write queues with 32 B per request. The trace is generated deterministically from the preset geometry: interleave channels and banks and stagger row crossings; no application trace is required. The analytical cold-start values are 33.4375 ns (read) and 17.1875 ns (write).

The ns-3 programs link only the core scheduler. They model one active row and one cold batch: store-and-forward at 500 GB/s per direction plus 20 ns per hop, 4 KiB chunks, 64 KiB FIFO credit buffers, and 32 MB/core SRAM at 2 TB/s. Reads issue farthest destination first in each round; all write sources start together. The only coupling is one scalar GB/s rate per direction and payload. That rate already incorporates DRAM startup and refresh; the extra ns-3 HBM startup is zero. This does not transfer individual DRAM events or refresh pauses to ns-3.

## Run the simulators

Build Ramulator 2.1.0 at the pinned commit and the default-profile ns-3.47 core. Table III's citation names Ramulator 2.0; the archival run configuration identifies the actual 2.1.0 commit. The two upstream simulators are fetched separately. Ubuntu 24.04 build packages: `build-essential cmake git python3-dev python3-venv`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

deps=outputs/memory/deps
mkdir -p "$deps"
git init "$deps/ramulator2"
git -C "$deps/ramulator2" fetch --depth 1 https://github.com/CMU-SAFARI/ramulator2.git 72427a1bba3771564c4fb0e494ba02242fd1eaa7
git -C "$deps/ramulator2" checkout --detach FETCH_HEAD
cmake -S "$deps/ramulator2" -B "$deps/ramulator-build" -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$deps/ramulator-build" --parallel 4

git clone --depth 1 --branch ns-3.47 https://github.com/nsnam/ns-3-dev-git.git "$deps/ns-3.47"
(cd "$deps/ns-3.47" && ./ns3 configure --enable-modules=core --build-profile=default && ./ns3 build core -j 4)

bash scripts/run_memory.sh --full --ramulator-root "$deps/ramulator2" --ns3-root "$deps/ns-3.47"
```

Use the same Python minor version to build and run Ramulator's bindings. Use the same C++ toolchain for the simulator builds and the module (`CXX` if not `g++`). To rerun only the mesh with the archived native rates, use `bash scripts/run_memory.sh --mesh-only --ns3-root "$deps/ns-3.47"`. Each mode writes a numerical CSV and a verification summary to its directory under `outputs/memory/`; full mode also writes native counters and both simulator modes write mesh timings and build/run logs.

## Reference provenance and paper display

The full-precision reference is from the 2026-10-11 queue-unified run, cross-checked against the raw native and ns-3 outputs and the paper-table writeback archive. The `paper_*` columns transcribe the attached paper's Table III (p. 7); the other columns preserve archive precision. All eight printed errors agree when rounded to two decimal places. Five printed latencies are 0.01 μs lower than rounding the corresponding archived value (paper / rounded):

- W 0.5 MB/core TORCH: 21.56 / 21.57
- W 4 MB/core Ref.: 176.44 / 176.45
- R 1 MB/core TORCH: 43.64 / 43.65
- R 2 MB/core Ref.: 90.85 / 90.86
- R 4 MB/core TORCH: 174.48 / 174.49

Table III lists a 24 GB stack. The archived timing experiment instead instantiates eight active channels of the pinned preset, with 1 GiB of address geometry per channel; the largest case sends only 8 MB to each channel. This reproduces the measured timing configuration, not a 24 GB stack-capacity validation. The paper's 120-point sweep and the communication rows are outside this module.
