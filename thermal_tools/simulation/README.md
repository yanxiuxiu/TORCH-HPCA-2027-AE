# Shared Thermal Simulation Engine (HotSpot + PARDISO)

This directory hosts the shared HotSpot C solver (used by **Fig. 15, Fig. 16, and Fig. 17**) together with the sparse projected transient solver and archived floorplan/timing inputs for **Fig. 15–16**.

Per-figure replay instructions are in [`fig15_experiment/README.md`](../../fig15_experiment/README.md), [`fig16_experiment/README.md`](../../fig16_experiment/README.md), and [`fig17_experiment/README.md`](../../fig17_experiment/README.md).

## Building the Shared Solver

From the **repository root**:

```bash
python3 -m pip install -r thermal_tools/simulation/requirements.txt
make -C thermal_tools/simulation/solver -j4 SUPERLU=1 export
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
```

Building the `export` target builds both:
- `thermal_tools/simulation/solver/hotspot` (used by Fig. 17)
- `thermal_tools/simulation/solver/export` (RC network exporter used by Fig. 15–16)

### System Dependencies

- **Ubuntu/Debian**: `sudo apt-get install build-essential libsuperlu-dev libblas-dev`
- **Intel oneMKL (Fig. 15–16 only)**: `libmkl_rt.so` (e.g., `pip install mkl` or Intel oneAPI). Override the library path with `MKL_RT=/path/to/libmkl_rt.so` if needed.
- **Custom SuperLU / BLAS paths**:

```bash
make -C thermal_tools/simulation/solver SUPERLU=1 export \
  SLU_HEADER=/opt/solver/include \
  LIBS='-lm -L/opt/solver/lib -Wl,-rpath,/opt/solver/lib -lsuperlu -lblas'
```

## Methodology & Archived Inputs

- HotSpot C source is redistributed under [`solver/LICENSE`](solver/LICENSE); no precompiled binaries or intermediate matrices are committed.
- For Fig. 15–16, `export` extracts the 256×256 RC network from floorplans/configs, recomputes steady-state initial temperatures from archived average power, and projects transient responses with shifted PARDISO solves driven by native operator timing traces (Code / Method 2). Optical and analog layers maintain their time-averaged powers; `2×3`/`3×3` fixed-total-compute cases add per-core communication power during electrical communication or HBM access (counted once when overlapping).
- `ΔT` is the maximum single-cell peak-to-peak temperature swing over candidate MZM cells. Replay verifies calibrated temperatures and swings using archived `R` values rather than re-running the calibration search.
- Because 256×256 RC assembly and projection take several minutes per case, start by validating one representative case before running sweeps.

### Bundled Input Directories

`fig15_experiment/scripts/simulate.py` and `fig16_experiment/scripts/simulate.py` read these directories by default:

- `cases/`: Eight `<tile>_<layout>` directories (`{256,512}_{hom,2x2,2x3,3x3}`), each containing `wafer_hotspot.config`, `roi.npz`, and `inputs/` (layer stack `.lcf`, `.flp` floorplans, `steps.ptrace`, and `basis_<panel>.ptrace.gz`).
- `timing/`: Four compressed CSVs (`{GPT76B,OPT175B}_B{256,512}_8block_reuse_10layers_1xb{256,512}.csv.gz`), where `B256` / `B512` correspond to paper labels `B=16` / `B=128`.

Pass `--case-dir` / `--trace-dir` only when using custom inputs.
