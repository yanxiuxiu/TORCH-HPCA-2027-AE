# Table III communication validation

This module replays the archived TE (inter-chip Transfer), GA (intra-chip Gather), and RA (intra-chip RippleFlow communication) measurements. RA sends six independent one-hop flows; the traffic reaching core 7 from core 3 ends there. The 7→6 flow sends core 7's own data. No GEMM or arithmetic reduction is simulated. Each flow carries the stated decimal MB/core (1 MB = 1,000,000 bytes). Timing ends at the last destination SRAM write; source preloading is untimed.

## Reference datasets

- `representative_9points.csv`: the nine Table III communication rows at 0.5, 1 and 2 MB/core, plus the exact ns-3 completion ticks. `torch_us`, `reference_us` and `error_percent` preserve the published display values; `simulation_us` is the exact decimal conversion of integer `completion_time_fs`. The archive does not supply unrounded TORCH times, so the published Error column is transcribed, not recomputed from rounded TORCH values. As a rounding check, using ns-3 as the denominator, all nine implied TORCH values (exact ns-3 time × (1 − Error/100)) round to the printed TORCH times.
- `communication_300points.csv`: the three archived P1024 / B64KiB curves (1,024-byte packets and 65,536 bytes of forwarding SRAM per core). TE spans 0.04–4 MB/core in 0.04 MB steps; GA/RA span 0.02–2 MB/core in 0.02 MB steps. Each time was checked against its original run summary. `effective_GBps` is delivered payload divided by stage completion time, not the throughput of one link.
- The TE 0.5 MB/core row was **measured separately**, not interpolated: the archive identifies its source as `results/raw/TE/buffer_sweep/TE-n500000-p1024-b65536`. The other TE representative rows also originate in `buffer_sweep`; GA representatives are from `tensor_buffer_sweep`, and RA representatives are from `primary_64KiB`. All eight overlapping points agree with the main curve at integer-fs precision.
- The original archive records ns-3 **3.47**. Its separate verification report describes an earlier **3.46** re-run of 300 curve and nine representative points. The commands below run the **3.47** core again and produce a new verification report.

The paper's Table III parameters list a 4 KiB chunk and 120 points/event over 0.05–6 MB/core. The supplied measurements and benchmark use 1 KiB packets and the 100-point grids above. They reproduce the nine displayed reference latencies and the archived curves, not that separately described parameter sweep.

## Run on Linux

Install the repo's existing PyYAML dependency and use a C++20 compiler. Build only the core from the [ns-3.47 source release](https://www.nsnam.org/releases/ns-3-47/):

```bash
# In the extracted ns-3.47 source directory
./ns3 configure --build-profile=release --enable-modules=core --disable-examples --disable-tests
./ns3 build -j 4
export NS3_ROOT="$(pwd)"
```

From the AE repo root:

```bash
bash scripts/run_communication.sh          # all nine Table III communication points
bash scripts/run_communication.sh --full   # nine points plus 300 archived curve points
```

Both modes run the simulator and check integer completion times, routing, payload conservation, link traffic, and SRAM accounting. Each invocation writes a fresh `outputs/communication/run-*/` directory with the regenerated CSVs, per-run measurements and `run_report.json`. The new CSV carries forward the published TORCH/Error fields and regenerates the ns-3 measurement fields.
