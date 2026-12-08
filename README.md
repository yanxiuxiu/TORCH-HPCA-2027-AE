# TORCH — HPCA 2027 Artifact Evaluation

Self-contained artifact package for **TORCH** (HPCA 2027).

## Structure

- `configs/` — YAML simulation parameters (`noise.yaml`, `flex_tile.yaml`, `power_breakdown.yaml`, `prefill.yaml`, `communication.yaml`, `memory.yaml`, `thermal.yaml`, `ablation.yaml`, `accuracy.yaml`)
- `scripts/` — Fixed entry-point scripts (`run_quick.sh`, `run_noise.sh`, `run_flex_tile.sh`, `run_power_breakdown.sh`, `run_prefill.sh`, `run_communication.sh`, `run_memory.sh`, `run_accuracy.sh`, `run_ablation.sh`, `redraw_all.sh`, `build_solver.sh`, `build_table3_deps.sh`, `run_thermal_sample.sh`)
- `src/` — TORCH simulation, plotting, and verification code (`noise/`, `flex_tile/`, `power_breakdown/`, `prefill/`, `communication/`, `memory/`, `thermal/`, `ablation/`, `accuracy/`)
- `third_party/` — Shared HotSpot C solver (`hotspot/`) and SmoothQuant (`smoothquant/`)
- `data/inputs/` — Simulation inputs (schematics, prefill traces, floorplans, timing traces)
- `data/reference/` — Archived reference datasets for automated verification and fast redrawing
- `figures/` — Pre-generated paper figures
- `outputs/` — Generated outputs (created at runtime)

## Quick Start

### Docker (Recommended)

The image pre-builds `third_party/hotspot/` and verifies `oneMKL` loading during `docker build`:

```bash
docker build -t torch-hpca27-ae .
docker run --rm torch-hpca27-ae bash scripts/run_quick.sh
docker run --rm torch-hpca27-ae bash scripts/run_thermal_sample.sh
```

### Native Linux / WSL

**1. Kick-the-Tires & lightweight verification** — requires Python 3.10+, Ghostscript, and Carlito (metric-compatible Calibri font): `apt-get install ghostscript fonts-crosextra-carlito`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash scripts/run_quick.sh
```

`run_quick.sh` runs `noise`, `flex_tile` (`--verify`), `power_breakdown`, `prefill --full` (60 baseline + 12 TORCH cases), `memory` (Table III analytical check), `accuracy` (Table V reference summary + dry-run plan), redraws Fig. 17–18 from `data/reference/`, runs `src/thermal/verify.py`, and derives the Fig. 14 ablation figure (`ablation`) from the upstream outputs.

**2. Table III ns-3 & Ramulator replay (optional)** — requires `build-essential cmake git python3-dev`:

```bash
bash scripts/build_table3_deps.sh
NS3_ROOT=outputs/deps/ns-3.47 bash scripts/run_communication.sh          # 9 Table III points (--full adds 300 curve points)
bash scripts/run_memory.sh --full --ramulator-root outputs/deps/ramulator2 --ns3-root outputs/deps/ns-3.47
```

**3. Thermal physics replay (optional)** — requires GCC, Make, SuperLU, BLAS (`apt-get install build-essential libsuperlu-dev libblas-dev`), and Intel oneMKL (`pip install mkl`, Fig. 15–16 only):

```bash
bash scripts/run_thermal_sample.sh
```

Single-case examples:

```bash
bash scripts/run_prefill.sh --full
python3 src/thermal/replay.py 15 --tile 512 --model OPT175B --batch 16 --layout hom --map
python3 src/thermal/replay.py 16 --tile 256 --model GPT76B --batch 128 --layout 2x3 --factor 2
```

**4. Table V GPU accuracy replay (optional)** — requires NVIDIA 80 GB GPUs (1 GPU for Llama 2 7B, 3 GPUs for Qwen3-30B-A3B, 4 GPUs for OPT-175B), ~450 GB disk for checkpoints under `models/`, PyTorch 2.5.1 (CUDA 12.4), and `pip install -r requirements-gpu.txt`:

```bash
bash scripts/run_accuracy.sh run llama --gpus 0
bash scripts/run_accuracy.sh run qwen --gpus 0,1,2
bash scripts/run_accuracy.sh run opt --gpus 0,1,2,3
bash scripts/run_accuracy.sh table
```

`Makefile` wraps the same scripts (`make quick`, `make redraw`, `make prefill-full`, `make table3-deps`, `make communication`, `make memory-full`, `make accuracy`, `make solver`, `make thermal-sample`, `make clean`). Override `SLU_HEADER`, `LIBS`, or `MKL_RT` when SuperLU/BLAS/oneMKL live outside default paths.

## License

Released under the [MIT License](LICENSE). Bundled HotSpot C sources under `third_party/hotspot/` follow [`third_party/hotspot/LICENSE`](third_party/hotspot/LICENSE).
