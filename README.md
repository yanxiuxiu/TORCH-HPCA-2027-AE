# TORCH — HPCA 2027 Artifact Evaluation

Self-contained artifact package for **TORCH** (HPCA 2027), including archived reference data, figures, redraw/verification scripts, and full simulation entry points.

## Overview

| Experiment | Directory | Output / Figure | Quick Command |
| --- | --- | --- | --- |
| Noise & SNR Analysis | `noise_experiment/` | [`exp_NoiseAnalysis.pdf`](noise_experiment/figures/exp_NoiseAnalysis.pdf) | `make noise` |
| Flexible Tile Power Breakdown | `flex_tile_experiment/` | [`power_breakdown.pdf`](flex_tile_experiment/reference/power_breakdown.pdf), [`flexible_tile.xlsx`](flex_tile_experiment/reference/flexible_tile.xlsx) | `make flex-tile` |
| Fig. 15 — MZM Temp. Fluctuations | `fig15_experiment/` | [`exp_temp_fluctuations_Compressed_ae.pdf`](fig15_experiment/figures/exp_temp_fluctuations_Compressed_ae.pdf) | `python3 fig15_experiment/scripts/redraw.py` |
| Fig. 16 — Cooling Sensitivity | `fig16_experiment/` | [`exp_cooling_sensitivity_ae.pdf`](fig16_experiment/figures/exp_cooling_sensitivity_ae.pdf) | `python3 fig16_experiment/scripts/redraw.py` |
| Fig. 17 — Power & MZM Trace | `fig17_experiment/` | [`exp_powertrace_ae.pdf`](fig17_experiment/figures/exp_powertrace_ae.pdf) | `python3 fig17_experiment/scripts/redraw.py` |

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

`make quick` runs `noise_experiment`, `flex_tile_experiment` (`--verify`), redraws Fig. 15–17 from archived data, and runs `thermal_tools/verify.py`.

**2. Full thermal replay (optional)** — requires GCC, Make, SuperLU, BLAS (`apt-get install build-essential libsuperlu-dev libblas-dev`), and Intel oneMKL (`libmkl_rt.so`, Fig. 15–16 only):

```bash
make solver
make thermal-sample
```

Single-case examples (run from repository root):

```bash
python3 fig15_experiment/scripts/simulate.py --tile 512 --model OPT175B --batch 16 --layout hom --map
python3 fig16_experiment/scripts/simulate.py --tile 256 --model GPT76B --batch 128 --layout 2x3 --factor 2
python3 fig17_experiment/scripts/simulate.py
```

## Notes

- **Batch labels (Fig. 15–16)**: Paper labels `B=16` / `B=128` correspond to timing-trace IDs `batch=256` / `512` in the archived JSON/CSV files. CLI flags (`--batch 16` / `128`) use the paper labels.
- **Shared solver**: `thermal_tools/simulation/solver/` builds both `hotspot` (Fig. 17) and `export` (Fig. 15–16). Override `SLU_HEADER`, `LIBS`, or `MKL_RT` if SuperLU/BLAS/oneMKL are installed in non-default paths.
- **Redraw only**: Run `make redraw` to regenerate all figures from `reference/` without re-running simulations.

## License

Released under the [MIT License](LICENSE). Bundled HotSpot C sources under `thermal_tools/simulation/solver/` follow [`thermal_tools/simulation/solver/LICENSE`](thermal_tools/simulation/solver/LICENSE).
