# TORCH — HPCA 2027 Artifact Evaluation

Self-contained artifact package for **TORCH** (HPCA 2027).

## Structure

- `src/` — Simulation, plotting, and verification scripts (`noise/`, `flex_tile/`, `thermal/`)
- `solver/` — Shared HotSpot C source (`hotspot` for Fig. 17, `export` for Fig. 15–16)
- `data/` — Configs, archived reference datasets, and thermal simulation inputs
- `figures/` — Pre-generated paper figures
- `outputs/` — Generated outputs (created at runtime)

## Quick Start

### Docker (Recommended)

```bash
docker build -t torch-hpca27-ae .
docker run --rm torch-hpca27-ae make quick
docker run --rm torch-hpca27-ae make thermal-sample
```

### Native Linux / WSL

**1. Lightweight reproduction & verification (`make quick`)** — requires Python 3.10+ and Ghostscript (`apt-get install ghostscript`):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
make quick
```

`make quick` runs `src/noise/reproduce.py`, `src/flex_tile/simulate.py --verify`, redraws Fig. 15–17 from `data/thermal/`, and checks all outputs via `src/thermal/verify.py`.

**2. Full thermal replay (optional)** — requires GCC, Make, SuperLU, BLAS (`apt-get install build-essential libsuperlu-dev libblas-dev`), and Intel oneMKL (`libmkl_rt.so`, Fig. 15–16 only):

```bash
make solver
make thermal-sample
```

Single-case examples:

```bash
python3 src/thermal/replay.py 15 --tile 512 --model OPT175B --batch 16 --layout hom --map
python3 src/thermal/replay.py 16 --tile 256 --model GPT76B --batch 128 --layout 2x3 --factor 2
python3 src/thermal/simulate_fig17.py
```

## Notes

- **Batch labels (Fig. 15–16)**: Paper labels `B=16` / `B=128` correspond to timing-trace IDs `batch=256` / `512` in `data/thermal/`. CLI flags (`--batch 16` / `128`) accept paper labels.
- **Custom solver paths**: Override `SLU_HEADER`, `LIBS`, or `MKL_RT` if SuperLU/BLAS/oneMKL are installed outside default system paths.
- **Redraw only**: Run `make redraw` to regenerate all figures from `data/` without re-running simulations.

## License

Released under the [MIT License](LICENSE). Bundled HotSpot C sources under `solver/` follow [`solver/LICENSE`](solver/LICENSE).
